#!/usr/bin/env python3
# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Standalone B200 baseline benchmark runner subclassing core wan_va.train.Trainer.
# Adds barrier-synced full-step timing, exact unpadded MFU/FLOP accounting, per-step JSONL
# and summary JSON output, Dynamo compile stats, deterministic det_v1 / upstream_random
# schedules, bucket/fixed padding, --set CLI overrides, and opt-in integrity audits
# (--set run_audit=True, default False) without duplicating any core training math.
import argparse
import ast
import copy
import gc
import json
import os
import socket
import sys
import time
from pathlib import Path

BENCH_DIR = str(Path(__file__).resolve().parent)
BENCH_ROOT = str(Path(__file__).resolve().parent.parent)
# Avoid benchmark/configs.py shadowing wan_va/configs/ when invoked as a script.
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != BENCH_DIR]
if BENCH_ROOT not in sys.path:
    sys.path.insert(0, BENCH_ROOT)

import torch
import torch.distributed as dist

from benchmark import audit as au
from benchmark import metrics as bm
from benchmark import resolve_lingbot_va_root

CORE_ROOT = resolve_lingbot_va_root()

from benchmark.configs import BENCH_CONFIGS
from benchmark.det import (
    StepSampler,
    det_v1_schedule,
    keyed_generator,
    sample_timestep_id_keyed,
    train_sample_generator,
)
from dataset.pack_dataset import PackDataset
from distributed.util import dist_mean, init_distributed
from utils import init_logger, logger
from wan_va.train import Trainer


class BenchmarkTrainer(Trainer):
    """Thin benchmark wrapper around core Trainer with exact telemetry and opt-in audits."""

    def __init__(self, config):
        bm.raise_compile_metrics_limit()

        self.seed = int(getattr(config, "seed", 42))
        self.deterministic_inputs = bool(getattr(config, "deterministic_inputs", True))
        self.chunk_window_schedule = getattr(config, "chunk_window_schedule", "det_v1")
        self.force_window_size = getattr(config, "force_window_size", None)
        self.sample_order = getattr(config, "sample_order", "det_v1")
        self.pad_mode = getattr(config, "pad_mode", "mod128")
        self.pad_buckets = getattr(config, "pad_buckets", None)
        self.run_audit = bool(getattr(config, "run_audit", False))
        self.strict_pretrained_load = bool(getattr(config, "strict_pretrained_load", True))

        self.load_info = None
        self.weight_fingerprint = None
        self.n_params = 0
        self.n_keys = 0

        self._upstream_cw_gen = keyed_generator("lbva-upstream-cw", self.seed, config.rank)
        if self.deterministic_inputs:
            torch.manual_seed(self.seed + config.rank)

        super().__init__(config)
        self.gradient_accumulation_steps = int(self.gradient_accumulation_steps)

        self.episode_dist = None
        self.pack_stats = None
        self.pack_manifest_sha = None
        if isinstance(self.train_dataset, PackDataset):
            pack_manifest = getattr(config, "pack_manifest", "MANIFEST.jsonl")
            self.pack_manifest_sha = au.manifest_sha256(config.pack_root, pack_manifest)
            self.episode_dist = bm.summarize_episode_lengths(
                self.train_dataset.episode_frame_counts,
                self.train_dataset.lpf,
                self.train_dataset.apf,
            )
            self.pack_stats = self.train_dataset.pack_stats
            if self.pad_mode == "fixed" and self.pad_to_seq_len is None:
                self.pad_to_seq_len = ((self.train_dataset.max_item_tokens + 127) // 128) * 128
            if config.rank == 0:
                logger.info(
                    f"PackDataset ({self.train_dataset.packing_mode}): {len(self.train_dataset)} items "
                    f"from {self.episode_dist['count']} episodes | "
                    f"frames min/p50/p95/max={self.episode_dist['frames']['min']}/"
                    f"{self.episode_dist['frames']['p50']}/{self.episode_dist['frames']['p95']}/"
                    f"{self.episode_dist['frames']['max']} | "
                    f"pad_mode={self.pad_mode} pad_to_seq_len={self.pad_to_seq_len}"
                )
                if self.pack_stats:
                    logger.info(f"Pack stats: {self.pack_stats}")

        self.metrics_dir = Path(getattr(config, "metrics_dir", None) or config.save_root)
        if config.rank == 0:
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
        if dist.is_initialized():
            dist.barrier()

        self.init_sync_check = (
            au.cross_rank_param_sync_check(self.transformer, self.device) if self.run_audit else None
        )

    def _load_model(self, transformer_path):
        attn_mode = getattr(self.config, "attn_mode", "flex")
        if self.strict_pretrained_load:
            model, self.load_info = au.load_transformer_strict(
                transformer_path, torch_dtype=torch.float32, torch_device="cpu", attn_mode=attn_mode,
            )
        else:
            model = super()._load_model(transformer_path)
        self.n_params = sum(p.numel() for p in model.parameters())
        self.n_keys = len(model.state_dict())
        if self.run_audit and self.config.rank == 0:
            self.weight_fingerprint = au.model_weight_fingerprint_cpu(model, transformer_path)
            logger.info(
                f"[AUDIT] Pretrained weights: abs_sum={self.weight_fingerprint['global_abs_sum']} "
                f"l2={self.weight_fingerprint['global_l2_norm']} "
                f"b0.q.std={self.weight_fingerprint['b0_attn1_to_q']['std']}"
            )
        if self.config.rank == 0:
            logger.info(f"Loaded transformer: {self.n_params:,} params, {self.n_keys} keys")
        return model

    def _build_sampler(self, dataset, config):
        if self.sample_order == "det_v1":
            return StepSampler(
                len(dataset), self.seed, config.rank, config.world_size,
                batch_size=config.batch_size, start=0, shuffle=True,
            )
        return super()._build_sampler(dataset, config)

    def _sample_timestep_id(self, batch_size, generator=None, min_timestep_bd=0.0,
                            max_timestep_bd=1.0, num_train_timesteps=1000):
        if generator is not None:
            return sample_timestep_id_keyed(
                batch_size, generator, min_timestep_bd, max_timestep_bd, num_train_timesteps
            )
        return super()._sample_timestep_id(
            batch_size, generator, min_timestep_bd, max_timestep_bd, num_train_timesteps
        )

    def _draw_chunk_window(self):
        if self.chunk_window_schedule == "det_v1":
            return det_v1_schedule(self.seed, self.step, self.force_window_size)
        if self.chunk_window_schedule == "upstream_random":
            cs = int(torch.randint(1, 5, (1,), generator=self._upstream_cw_gen).item())
            ws = int(torch.randint(4, 65, (1,), generator=self._upstream_cw_gen).item())
            if self.force_window_size is not None:
                ws = int(self.force_window_size)
            return cs, ws
        raise ValueError(f"Unknown chunk_window_schedule: {self.chunk_window_schedule!r}")

    def _resolve_target_seq_len(self, unpadded_L):
        if self.pad_mode == "mod128":
            return None
        if self.pad_mode == "fixed":
            return int(self.pad_to_seq_len)
        if self.pad_mode == "bucket":
            assert self.pad_buckets, "pad_mode='bucket' requires non-empty pad_buckets"
            for b in sorted(int(x) for x in self.pad_buckets):
                if b >= unpadded_L:
                    return ((b + 127) // 128) * 128
            return ((unpadded_L + 127) // 128) * 128
        raise ValueError(f"Unknown pad_mode: {self.pad_mode!r} (expected 'mod128', 'fixed', or 'bucket')")

    def prepare_benchmark_input(self, batch_dict, generator=None):
        """Call core _prepare_input_dict and return (input_dict, accounting_meta)."""
        inp = self._prepare_input_dict(batch_dict, generator=generator)
        B, _, L_F, L_H, L_W = batch_dict["latents"].shape
        _, _, _, A_H, A_W = batch_dict["actions"].shape
        lpf = (L_H // self.patch_size[1]) * (L_W // self.patch_size[2])
        apf = A_H * A_W
        fcs = inp["clip_frame_counts"] if inp["clip_frame_counts"] is not None else [L_F] * B
        unpadded_L = 2 * sum(fcs) * (lpf + apf)
        tgt = inp["target_seq_len"]
        padded_L = ((max(unpadded_L, tgt) + 127) // 128) * 128 if tgt is not None else ((unpadded_L + 127) // 128) * 128
        meta = {
            "lpf": lpf, "apf": apf, "fcs": [int(f) for f in fcs],
            "unpadded_L": int(unpadded_L), "padded_L": int(padded_L),
            "chunk_size": int(inp["chunk_size"]), "window_size": int(inp["window_size"]),
            "row_ids": batch_dict.get("row_ids", []),
        }
        return inp, meta

    def train(self):
        """Run training loop with CUDA-synced full-step timing, exact MFU, and opt-in audits."""
        cfg = self.config
        rank, world_size = cfg.rank, cfg.world_size
        ga = self.gradient_accumulation_steps
        run_name = getattr(cfg, "run_name", "baseline")
        warmup_bench = int(getattr(cfg, "warmup_steps_bench", 5))

        my_host = socket.gethostname()
        if dist.is_initialized():
            all_hosts = [None] * world_size
            dist.all_gather_object(all_hosts, my_host)
        else:
            all_hosts = [my_host]
        distinct_hosts = sorted(set(all_hosts))

        if self.run_audit:
            fwd_counts, bwd_counts, hooks = au.attach_layer_counters(self.transformer)
        else:
            fwd_counts, bwd_counts, hooks = [], [], []

        jsonl_path = str(self.metrics_dir / f"{run_name}_steps.jsonl")
        summary_path = str(self.metrics_dir / f"{run_name}_summary.json")
        writer = bm.JsonlWriter(jsonl_path, enabled=(rank == 0))

        self.transformer.train()
        self.optimizer.zero_grad(set_to_none=True)
        prev_recomp, _ = bm.compile_stats()
        prev_recomp = prev_recomp or 0
        step_records = []
        step0_rank_row_ids = None
        step0_batch_stats = None

        if rank == 0:
            logger.info(
                f"Starting benchmark: run={run_name} steps={cfg.num_steps} (warmup={warmup_bench}) "
                f"world_size={world_size} nodes={len(distinct_hosts)} ga={ga} GBS={world_size*cfg.batch_size*ga} "
                f"schedule={self.chunk_window_schedule} force_win={self.force_window_size} seed={self.seed} "
                f"run_audit={self.run_audit}"
            )

        while self.step < cfg.num_steps:
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t_step0 = time.perf_counter()

            acc_lat, acc_act = [], []
            local_unpad = local_pad = local_eps = local_sa = local_xa = 0
            local_cs, local_ws, local_rids, local_fcs, local_mbs = [], [], [], [], []
            data_s = 0.0

            for m_idx in range(ga):
                td0 = time.perf_counter()
                batch = self._get_next_batch()
                data_s += time.perf_counter() - td0

                if self.step == 0 and m_idx == 0 and rank == 0 and self.run_audit:
                    step0_batch_stats = au.summarize_step0_batch(batch)

                batch = self.convert_input_format(batch)
                micro_pos = m_idx * world_size + rank
                gen = train_sample_generator(self.seed, self.step, micro_pos) if self.deterministic_inputs else None
                inp, meta = self.prepare_benchmark_input(batch, generator=gen)

                self.transformer.set_requires_gradient_sync((m_idx + 1) == ga)
                out = self.transformer(inp, train_mode=True)
                ll, al = self.compute_loss(inp, out)
                (ll + al).backward()

                acc_lat.append(ll.detach())
                acc_act.append(al.detach())

                sa_p, xa_p, ul = bm.exact_df_pairs_packed(
                    meta["fcs"], meta["lpf"], meta["apf"], meta["chunk_size"], meta["window_size"]
                )
                assert ul == meta["unpadded_L"]
                local_unpad += ul
                local_pad += meta["padded_L"]
                local_eps += len(meta["fcs"])
                local_sa += sa_p
                local_xa += xa_p
                local_cs.append(meta["chunk_size"])
                local_ws.append(meta["window_size"])
                local_rids.extend(meta["row_ids"][:4])
                local_fcs.extend(meta["fcs"])
                local_mbs.append({
                    "r": rank, "m": m_idx, "fcs": meta["fcs"],
                    "u": int(ul), "p": int(meta["padded_L"]),
                    "c": int(meta["chunk_size"]), "w": int(meta["window_size"]),
                })

            total_norm = torch.nn.utils.clip_grad_norm_(self.transformer.parameters(), 2.0)
            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            lr = self.lr_scheduler.get_last_lr()[0]

            torch.cuda.synchronize()
            dt_local = time.perf_counter() - t_step0

            lat_loss_val = float(dist_mean(torch.stack(acc_lat).sum()).cpu().item())
            act_loss_val = float(dist_mean(torch.stack(acc_act).sum()).cpu().item())
            tot_loss_val = lat_loss_val + act_loss_val
            gn_val = float(total_norm.full_tensor().item() if hasattr(total_norm, "full_tensor") else total_norm.item())

            pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
            pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
            end_alloc = torch.cuda.memory_allocated() / (1024 ** 3)

            if self.step % cfg.gc_interval == 0 and self.step > 0:
                torch.cuda.empty_cache()
                gc.collect()

            cur_recomp, graph_breaks = bm.compile_stats()
            recomp_delta = (cur_recomp - prev_recomp) if cur_recomp is not None else None
            if cur_recomp is not None:
                prev_recomp = cur_recomp

            rank_payload = {
                "dt": dt_local, "data_s": data_s,
                "unpad": local_unpad, "pad": local_pad, "eps": local_eps,
                "sa": local_sa, "xa": local_xa,
                "cs": local_cs, "ws": local_ws,
                "pk_a": pk_alloc, "pk_r": pk_res,
                "recomp_d": recomp_delta or 0,
                "rids": local_rids if self.step == 0 else [],
                "mbs": local_mbs,
                "lpf": meta["lpf"], "apf": meta["apf"],
            }
            if dist.is_initialized():
                gathered = [None] * world_size
                dist.all_gather_object(gathered, rank_payload)
            else:
                gathered = [rank_payload]

            if rank == 0:
                dt_max = max(x["dt"] for x in gathered)
                dt_min = min(x["dt"] for x in gathered)
                g_unpad = sum(x["unpad"] for x in gathered)
                g_pad = sum(x["pad"] for x in gathered)
                g_eps = sum(x["eps"] for x in gathered)
                g_sa = sum(x["sa"] for x in gathered)
                g_xa = sum(x["xa"] for x in gathered)
                unpads_r = [x["unpad"] for x in gathered]
                skew = max(unpads_r) / max(g_unpad / world_size, 1.0)
                lin_f, sa_f, xa_f, full_f = bm.compute_exact_flops(
                    self.n_params, g_unpad, g_sa, g_xa, num_layers=len(self.transformer.blocks),
                )
                denom = world_size * dt_max * bm.B200_BF16_PEAK_FLOPS
                cs_seen = sorted({c for x in gathered for c in x["cs"]})
                ws_seen = sorted({w for x in gathered for w in x["ws"]})
                if self.step == 0:
                    step0_rank_row_ids = [x["rids"] for x in gathered]

                rec = {
                    "step": self.step,
                    "is_warmup": self.step < warmup_bench,
                    "step_s_max": round(dt_max, 5),
                    "step_s_min": round(dt_min, 5),
                    "step_s_r0": round(dt_local, 5),
                    "data_s_max": round(max(x["data_s"] for x in gathered), 5),
                    "chunk_size_r0": local_cs[0],
                    "window_size_r0": local_ws[0],
                    "chunk_sizes_seen": cs_seen,
                    "window_sizes_seen": ws_seen,
                    "global_unpadded_tokens": int(g_unpad),
                    "global_padded_tokens": int(g_pad),
                    "rank_unpadded_min": int(min(unpads_r)),
                    "rank_unpadded_max": int(max(unpads_r)),
                    "rank_len_skew_max_over_mean": round(skew, 4),
                    "padding_ratio": round(1.0 - g_unpad / max(g_pad, 1), 5),
                    "global_episodes": int(g_eps),
                    "lpf": int(gathered[0]["lpf"]),
                    "apf": int(gathered[0]["apf"]),
                    "r0_clip_frame_counts": local_fcs,
                    "microbatches": [mb for x in gathered for mb in x["mbs"]],
                    "global_sa_pairs": int(g_sa),
                    "global_xa_pairs": int(g_xa),
                    "global_lin_flops_T": round(lin_f / 1e12, 3),
                    "global_sa_flops_T": round(sa_f / 1e12, 3),
                    "global_xa_flops_T": round(xa_f / 1e12, 3),
                    "global_full_flops_T": round(full_f / 1e12, 3),
                    "unpadded_tok_s_per_gpu": round(g_unpad / (world_size * dt_max), 2),
                    "total_unpadded_tok_s": round(g_unpad / dt_max, 2),
                    "padded_tok_s_per_gpu": round(g_pad / (world_size * dt_max), 2),
                    "episodes_per_s": round(g_eps / dt_max, 4),
                    "lin_mfu_pct": round(100.0 * lin_f / denom, 3),
                    "full_mfu_pct": round(100.0 * full_f / denom, 3),
                    "latent_loss": round(lat_loss_val, 6),
                    "action_loss": round(act_loss_val, 6),
                    "total_loss": round(tot_loss_val, 6),
                    "grad_norm": round(gn_val, 5),
                    "lr": lr,
                    "peak_alloc_gib_max": round(max(x["pk_a"] for x in gathered), 3),
                    "peak_reserved_gib_max": round(max(x["pk_r"] for x in gathered), 3),
                    "end_alloc_gib_r0": round(end_alloc, 3),
                    "recompiles_delta": recomp_delta,
                    "recompiles_delta_max_rank": int(max(x["recomp_d"] for x in gathered)),
                    "recompiles_total": cur_recomp,
                    "graph_breaks": graph_breaks,
                }
                step_records.append(rec)
                writer.write(rec)
                tag = "W" if rec["is_warmup"] else "S"
                cw_s = (
                    f"c={cs_seen[0]} w={ws_seen[0]}"
                    if (len(cs_seen) == 1 and len(ws_seen) == 1)
                    else f"c={cs_seen} w={ws_seen[0]}..{ws_seen[-1]}({len(ws_seen)})"
                )
                logger.info(
                    f"[{tag} {self.step:03d}] {cw_s} | dt={dt_max:.4f}s (min {dt_min:.4f}s) | "
                    f"L={g_unpad//(world_size*ga)}/{g_pad//(world_size*ga)} (pad={100*rec['padding_ratio']:.1f}% skew={skew:.2f}x ep={g_eps}) | "
                    f"tok/s/G={rec['unpadded_tok_s_per_gpu']:.1f} | LinMFU={rec['lin_mfu_pct']:.2f}% FullMFU={rec['full_mfu_pct']:.2f}% | "
                    f"loss={tot_loss_val:.5f} (v={lat_loss_val:.5f} a={act_loss_val:.5f}) gn={gn_val:.3f} | "
                    f"HBM={rec['peak_alloc_gib_max']:.1f}/{rec['peak_reserved_gib_max']:.1f}G rc+={rec['recompiles_delta']}"
                )
                if cfg.enable_wandb:
                    self.wandb.log({
                        "loss_metrics/global_avg_video_loss": lat_loss_val,
                        "loss_metrics/global_avg_action_loss": act_loss_val,
                        "grad_norm": gn_val, "lr": lr, "step_s_max": dt_max,
                        "unpadded_tok_s_per_gpu": rec["unpadded_tok_s_per_gpu"],
                        "full_mfu_pct": rec["full_mfu_pct"],
                    }, step=self.step)

            self.step += 1
            if self.step % cfg.save_interval == 0:
                self.save_checkpoint()

        for h in hooks:
            h.remove()

        final_sync = au.cross_rank_param_sync_check(self.transformer, self.device) if self.run_audit else None
        pad_audit = None
        if self.run_audit:
            pad_audit = au.run_pad_grad_audit(self)
            if rank == 0:
                logger.info(f"[AUDIT] Pad grad check: {pad_audit}")

        if rank == 0:
            writer.close()
            ss = bm.summarize_steps(step_records, warmup_bench, self.n_params, world_size)
            sha, dirty = bm.git_sha_dirty(CORE_ROOT)
            audit_obj = None
            if self.run_audit:
                audit_obj = au.build_audit_record(
                    self.load_info, self.weight_fingerprint, pad_audit,
                    self.init_sync_check, final_sync, fwd_counts, bwd_counts,
                    cfg.num_steps * ga, step0_rank_row_ids, step0_batch_stats,
                )
            nccl_env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}
            cfg_safe = {
                k: (str(v) if isinstance(v, torch.dtype) else v)
                for k, v in cfg.items()
                if k not in ("norm_stat",) and isinstance(
                    v, (str, int, float, bool, list, tuple, dict, type(None), torch.dtype)
                )
            }
            summary_obj = {
                "timestamp_utc": bm.utc_now_iso(),
                "run_name": run_name,
                "track": "BF16_BASELINE",
                "git_sha": sha,
                "git_dirty": dirty,
                "world_size": world_size,
                "num_nodes": len(distinct_hosts),
                "node_hostnames": distinct_hosts,
                "global_batch_size": world_size * cfg.batch_size * ga,
                "grad_accum": ga,
                "n_params": self.n_params,
                "n_keys": self.n_keys,
                "peak_flops_per_gpu": bm.B200_BF16_PEAK_FLOPS,
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_mem_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "nccl_version": ".".join(str(x) for x in torch.cuda.nccl.version()),
                "cudnn_version": torch.backends.cudnn.version(),
                "nccl_env": nccl_env,
                "pack_manifest_sha256": self.pack_manifest_sha,
                "episode_length_distribution": self.episode_dist,
                "pack_stats": self.pack_stats,
                "config": cfg_safe,
                "steady_state": ss,
                "audit": audit_obj,
                "steps": step_records,
            }
            with open(summary_path, "w") as f:
                json.dump(summary_obj, f, indent=2)
            logger.info(
                f"[SUMMARY] {run_name} | nodes={len(distinct_hosts)} WS={world_size} GBS={world_size*cfg.batch_size*ga} | "
                f"med={ss.get('step_s_median')}s mean={ss.get('step_s_mean')}s (p10={ss.get('step_s_p10')} p90={ss.get('step_s_p90')}) | "
                f"unpad_tok/s/G={ss.get('unpadded_tok_s_per_gpu_agg')} (tot={ss.get('total_unpadded_tok_s_agg')}) ep/s={ss.get('episodes_per_s_agg')} | "
                f"pad={100*(ss.get('padding_ratio_agg') or 0):.2f}% skew={ss.get('mean_rank_len_skew')}x | "
                f"LinMFU={ss.get('lin_mfu_pct_agg')}% FullMFU={ss.get('full_mfu_pct_agg')}% | "
                f"HBM={ss.get('peak_alloc_gib_max')}/{ss.get('peak_reserved_gib_max')}G | "
                f"ss_recomp={ss.get('steady_recompiles')} win_cnt={ss.get('n_distinct_window_sizes_steady')} | "
                f"saved={summary_path}"
            )
            if audit_obj:
                logger.info(
                    f"[AUDIT-FINAL] 30L_bwd={audit_obj['all_30L_bwd_exact']} changed={audit_obj['params_changed']} "
                    f"pad_g={audit_obj['pad_grad_audit']['pad_grad_max_all_ranks']} "
                    f"b0_sync_diff={final_sync['b0_to_out_max_rank_diff']} "
                    f"b29_sync_diff={final_sync['b29_ffn_w2_max_rank_diff']} "
                    f"finite={final_sync['all_finite']} s0_distinct_ranks={audit_obj['step0_distinct_rank_batches']}/{world_size}"
                )
        if dist.is_initialized():
            dist.barrier()


def _parse_override(text: str):
    key, sep, raw = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {text!r}")
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    return key.strip(), value


def run(args):
    config = copy.deepcopy(BENCH_CONFIGS[args.config_name])
    config.config_name = args.config_name
    for key, value in args.set or []:
        config[key] = value

    rank = int(os.getenv("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    init_distributed(world_size, local_rank, rank)
    config.rank = rank
    config.local_rank = local_rank
    config.world_size = world_size

    if args.save_root is not None:
        config.save_root = args.save_root

    trainer = BenchmarkTrainer(config)
    trainer.train()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="LingBot-VA B200 Baseline Benchmark Runner")
    parser.add_argument("--config-name", type=str, default="robotwin_baseline", help="Config preset name")
    parser.add_argument("--save-root", type=str, default=None, help="Root directory for outputs and checkpoints")
    parser.add_argument(
        "--set", type=_parse_override, action="append",
        help="Override config field as key=value (repeatable, e.g. --set seed=42 --set run_audit=True)",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    init_logger()
    main()
