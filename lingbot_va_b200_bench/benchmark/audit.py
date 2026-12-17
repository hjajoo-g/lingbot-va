# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Opt-in integrity audits for B200 baseline benchmark runs (strict pretrained weight load,
# CPU weight fingerprint, cross-rank parameter sync check, padded-token gradient check,
# 30-layer forward/backward counters, and step-0 batch statistics).
import hashlib
import math
import os

import torch
import torch.distributed as dist

from benchmark import resolve_lingbot_va_root
from benchmark.det import keyed_generator

resolve_lingbot_va_root()

from dataset.pack_dataset import pack_collate
from modules.model import WanTransformer3DModel

# Official robbyant/lingbot-va-base ships 841 keys: all 839 WanTransformer3DModel keys
# (using patch_embedding_mlp.*) plus 2 unused legacy Conv3d patch_embedding.* keys.
KNOWN_UNUSED_CKPT_KEYS = frozenset({"patch_embedding.weight", "patch_embedding.bias"})


def manifest_sha256(root: str, manifest: str = "MANIFEST.jsonl") -> str:
    path = manifest if os.path.isabs(manifest) else os.path.join(root, manifest)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_transformer_strict(transformer_path: str, torch_dtype, torch_device, **kwargs):
    """Load WanTransformer3DModel and verify all 839 keys load cleanly (allowlisting only the 2 legacy keys)."""
    model, info = WanTransformer3DModel.from_pretrained(
        transformer_path,
        torch_dtype=torch_dtype,
        output_loading_info=True,
        **kwargs,
    )
    missing = info.get("missing_keys", [])
    unexpected = info.get("unexpected_keys", [])
    mismatched = info.get("mismatched_keys", [])
    extra_unexpected = [k for k in unexpected if k not in KNOWN_UNUSED_CKPT_KEYS]
    if missing or extra_unexpected or mismatched:
        raise RuntimeError(
            f"Strict pretrained load failed for {transformer_path}: "
            f"missing={missing}, unexpected={unexpected}, mismatched={mismatched}"
        )
    clean_info = {
        k: list(v) for k, v in info.items()
        if k in ("missing_keys", "unexpected_keys", "mismatched_keys")
    }
    return model.to(torch_device), clean_info


def model_weight_fingerprint_cpu(model: torch.nn.Module, transformer_path: str) -> dict:
    """Compute weight statistics and shard digests on CPU before FSDP2 sharding."""
    sd = model.state_dict()
    n_params = sum(v.numel() for v in sd.values())
    abs_sum = 0.0
    sq_sum = 0.0
    for v in sd.values():
        vf = v.detach().float()
        abs_sum += float(vf.abs().sum().item())
        sq_sum += float(vf.pow(2).sum().item())

    def _stat(name):
        t = sd[name].detach().float()
        return {
            "shape": list(t.shape),
            "mean": round(float(t.mean().item()), 8),
            "std": round(float(t.std().item()), 8),
            "norm": round(float(t.norm().item()), 6),
        }

    st_files = []
    if os.path.isdir(transformer_path):
        for fn in sorted(os.listdir(transformer_path)):
            if fn.endswith(".safetensors"):
                fp = os.path.join(transformer_path, fn)
                h = hashlib.sha256()
                with open(fp, "rb") as f:
                    h.update(f.read(1 << 20))
                st_files.append({
                    "file": fn,
                    "size_bytes": os.path.getsize(fp),
                    "head_1mb_sha256": h.hexdigest()[:16],
                })

    return {
        "transformer_path": transformer_path,
        "num_keys": len(sd),
        "total_params": int(n_params),
        "global_abs_sum": round(abs_sum, 4),
        "global_l2_norm": round(math.sqrt(sq_sum), 4),
        "b0_attn1_to_q": _stat("blocks.0.attn1.to_q.weight"),
        "b29_ffn_w2": _stat("blocks.29.ffn.net.2.weight"),
        "patch_embedding_mlp": _stat("patch_embedding_mlp.weight"),
        "proj_out": _stat("proj_out.weight"),
        "action_proj_out": _stat("action_proj_out.weight"),
        "safetensors_files": st_files,
    }


def cross_rank_param_sync_check(model: torch.nn.Module, device: torch.device) -> dict:
    """Verify all ranks hold bit-identical, finite parameters and compute global shard abs sum."""
    targets = [
        ("b0_to_out", model.blocks[0].attn1.to_out[0].weight),
        ("b29_ffn_w2", model.blocks[-1].ffn.net[2].weight),
    ]
    out = {}
    all_finite = True
    for name, p in targets:
        t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()
        tf = t.detach().float()
        if not bool(torch.isfinite(tf).all().item()):
            all_finite = False
        s = tf.sum().double().to(device)
        sq = tf.pow(2).sum().double().to(device)
        if dist.is_initialized():
            s_max, s_min = s.clone(), s.clone()
            sq_max, sq_min = sq.clone(), sq.clone()
            dist.all_reduce(s_max, op=dist.ReduceOp.MAX)
            dist.all_reduce(s_min, op=dist.ReduceOp.MIN)
            dist.all_reduce(sq_max, op=dist.ReduceOp.MAX)
            dist.all_reduce(sq_min, op=dist.ReduceOp.MIN)
            out[f"{name}_sum"] = round(float(s.item()), 6)
            out[f"{name}_max_rank_diff"] = float((s_max - s_min).abs().item())
            out[f"{name}_sq_max_rank_diff"] = float((sq_max - sq_min).abs().item())
        else:
            out[f"{name}_sum"] = round(float(s.item()), 6)
            out[f"{name}_max_rank_diff"] = 0.0
            out[f"{name}_sq_max_rank_diff"] = 0.0

    local_abs = torch.zeros(1, dtype=torch.float64, device=device)
    for p in model.parameters():
        lt = p.to_local() if hasattr(p, "to_local") else p.detach()
        if not bool(torch.isfinite(lt).all().item()):
            all_finite = False
        local_abs += lt.detach().float().abs().sum().double()
    if dist.is_initialized():
        dist.all_reduce(local_abs, op=dist.ReduceOp.SUM)
    out["global_shard_abs_sum"] = round(float(local_abs.item()), 4)
    out["all_finite"] = all_finite
    return out


def attach_layer_counters(transformer: torch.nn.Module):
    """Attach forward and full-backward execution counters to every transformer block."""
    n = len(transformer.blocks)
    fwd_counts = [0] * n
    bwd_counts = [0] * n
    hooks = []
    for bi, blk in enumerate(transformer.blocks):
        def _fh(m, inp, out, i=bi):
            fwd_counts[i] += 1
        def _bh(m, gi, go, i=bi):
            bwd_counts[i] += 1
        hooks.append(blk.register_forward_hook(_fh))
        hooks.append(blk.register_full_backward_hook(_bh))
    return fwd_counts, bwd_counts, hooks


def summarize_step0_batch(batch: dict) -> dict:
    def _ts(t):
        tf = t.detach().float()
        return {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "mean": round(float(tf.mean().item()), 6),
            "std": round(float(tf.std().item()), 6),
            "min": round(float(tf.min().item()), 6),
            "max": round(float(tf.max().item()), 6),
        }
    return {
        "row_ids": batch.get("row_ids", []),
        "clip_frame_counts": batch.get("clip_frame_counts", []),
        "latents": _ts(batch["latents"]),
        "actions": _ts(batch["actions"]),
        "text_emb": _ts(batch["text_emb"]),
        "actions_mask_active_frac": round(float(batch["actions_mask"].float().mean().item()), 4),
    }


def run_pad_grad_audit(trainer) -> dict:
    """One-shot post-loop check proving padded tail tokens have exact 0.0 gradient."""
    raw_item = trainer.train_dataset[trainer.config.rank % len(trainer.train_dataset)]
    is_pack = getattr(trainer.config, "data_source", "pack") == "pack"
    batch = pack_collate([raw_item]) if is_pack else {
        k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in raw_item.items()
    }
    batch = trainer.convert_input_format(batch)
    g = keyed_generator("lbva-pad-audit", trainer.seed, trainer.config.rank)
    inp, meta = trainer.prepare_benchmark_input(batch, generator=g)
    unpad_L, pad_L = meta["unpadded_L"], meta["padded_L"]
    if pad_L == unpad_L:
        inp["target_seq_len"] = unpad_L + 128
        pad_L = unpad_L + 128

    box = {}
    def _pre(mod, args):
        hs = args[0]
        hs.retain_grad()
        box["hs"] = hs
        return args

    hk = trainer.transformer.blocks[0].register_forward_pre_hook(_pre)
    trainer.transformer.set_requires_gradient_sync(False)
    out = trainer.transformer(inp, train_mode=True)
    hk.remove()
    ll, al = trainer.compute_loss(inp, out)
    (ll + al).backward()
    pad_g = float(box["hs"].grad[:, unpad_L:, :].abs().max().item())
    valid_g = float(box["hs"].grad[:, :unpad_L, :].abs().max().item())
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.transformer.set_requires_gradient_sync(True)
    del out, ll, al, box, inp, batch

    t_pad = torch.tensor([pad_g], dtype=torch.float64, device=trainer.device)
    if dist.is_initialized():
        dist.all_reduce(t_pad, op=dist.ReduceOp.MAX)
        dist.barrier()
    return {
        "pad_grad_max_all_ranks": float(t_pad.item()),
        "valid_grad_max_r0": round(valid_g, 6),
        "checked_unpadded_L_r0": unpad_L,
        "checked_padded_L_r0": pad_L,
    }


def build_audit_record(
    load_info,
    weight_fingerprint,
    pad_audit,
    init_sync,
    final_sync,
    fwd_counts,
    bwd_counts,
    expected_bwd: int,
    step0_rank_row_ids,
    step0_batch_stats,
) -> dict:
    flat_s0 = [tuple(x) for x in (step0_rank_row_ids or [])]
    return {
        "strict_load_info": load_info,
        "pretrained_weight_fingerprint": weight_fingerprint,
        "pad_grad_audit": pad_audit,
        "init_sync": init_sync,
        "final_sync": final_sync,
        "params_changed": final_sync["global_shard_abs_sum"] != init_sync["global_shard_abs_sum"],
        "all_30L_bwd_exact": all(c == expected_bwd for c in bwd_counts) and len(bwd_counts) == 30,
        "all_30L_fwd_ge_expected": all(c >= expected_bwd for c in fwd_counts) and len(fwd_counts) == 30,
        "fwd_counts_30L": fwd_counts,
        "bwd_counts_30L": bwd_counts,
        "step0_distinct_rank_batches": len(set(flat_s0)),
        "step0_rank_row_ids_sample": (step0_rank_row_ids or [])[:8],
        "step0_batch_tensor_stats_r0": step0_batch_stats,
    }
