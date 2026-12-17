# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Exact FLOP, MFU, compile-stat, and JSONL/summary metrics helpers for B200 baseline benchmarking.
# All throughput and MFU figures count ONLY real unpadded tokens and exact unmasked attention pairs
# (never padding tokens, never masked attention zeros, never activation-checkpoint recompute).
import datetime
import json
import os
import statistics
import subprocess

import torch

B200_BF16_PEAK_FLOPS = 2.25e15  # 2,250 TFLOP/s dense BF16 per NVIDIA B200


def exact_df_pairs_1clip(F_len: int, lpf: int, apf: int, chunk_size: int, window_size: int, text_len: int = 512):
    """Exact count of unmasked (query, key) pairs for one episode under upstream Diffusion-Forcing mask.

    Matches WanTransformer3DModel FlexAttnFunc._get_mask_mod:
    - Latent frames f in [0..F-1] have fid = (f // chunk_size) * 2, count = lpf tokens each.
    - Action frames f in [0..F-1] have fid = (f // chunk_size) * 2 + 1, count = apf tokens each.
    - clean->clean: fk <= fq and |fq - fk| <= W
    - noisy->clean: fk <  fq and |fq - fk| <= W
    - noisy->noisy: fk == fq
    - Cross-attention: every real token attends to its own episode's text_len (512) tokens.
    """
    n_chunks = (F_len + chunk_size - 1) // chunk_size
    groups = []  # (fid, count)
    for c in range(n_chunks):
        nf = min(F_len, (c + 1) * chunk_size) - c * chunk_size
        groups.append((2 * c, nf * lpf))
        groups.append((2 * c + 1, nf * apf))

    sa_pairs = 0
    for fq, cq in groups:
        # noisy->noisy self-block
        sa_pairs += cq * cq
        for fk, ck in groups:
            if fk <= fq and (fq - fk) <= window_size:
                # clean->clean
                sa_pairs += cq * ck
                if fk < fq:
                    # noisy->clean
                    sa_pairs += cq * ck
    unpadded_L = 2 * F_len * (lpf + apf)
    xa_pairs = unpadded_L * text_len
    return int(sa_pairs), int(xa_pairs), int(unpadded_L)


def exact_df_pairs_packed(
    clip_frame_counts, lpf: int, apf: int, chunk_size: int, window_size: int, text_len: int = 512
):
    """Exact unmasked (sa_pairs, xa_pairs, unpadded_L) summed across isolated episodes in a pack."""
    sa_tot = 0
    xa_tot = 0
    l_tot = 0
    for f_len in clip_frame_counts:
        sa, xa, ul = exact_df_pairs_1clip(int(f_len), lpf, apf, chunk_size, window_size, text_len)
        sa_tot += sa
        xa_tot += xa
        l_tot += ul
    return sa_tot, xa_tot, l_tot


def compute_exact_flops(
    n_params: int,
    unpadded_L: int,
    sa_pairs: int,
    xa_pairs: int,
    num_layers: int = 30,
    num_heads: int = 24,
    head_dim: int = 128,
):
    """Return (lin_flops, sa_flops, xa_flops, full_flops) for fwd+bwd (no AC recompute)."""
    lin = 6.0 * n_params * unpadded_L
    # Per layer, per head, per unmasked (q,k) pair: fwd=4*Dh, bwd=8*Dh -> 12*Dh total.
    attn_coeff = 12.0 * num_layers * num_heads * head_dim
    sa = attn_coeff * sa_pairs
    xa = attn_coeff * xa_pairs
    return lin, sa, xa, lin + sa + xa


def compile_stats():
    """Return (recompiles, graph_breaks) from torch._dynamo bookkeeping."""
    try:
        from torch._dynamo.utils import counters, get_compilation_metrics
    except ImportError:
        return None, None
    graph_breaks = int(sum(counters["graph_break"].values()))
    recompiles = 0
    for m in get_compilation_metrics():
        cid = str(m.compile_id or "")
        parts = cid.split("/")
        if len(parts) >= 2:
            attempt = parts[1].split("_")[0]
            if attempt.isdigit() and int(attempt) > 0:
                recompiles += 1
    return recompiles, graph_breaks


def raise_compile_metrics_limit(limit: int = 100000):
    try:
        from torch._dynamo.utils import set_compilation_metrics_limit
        set_compilation_metrics_limit(limit)
    except ImportError:
        pass


def git_sha_dirty(repo_dir: str):
    def _run(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", repo_dir, *args], text=True, stderr=subprocess.DEVNULL, timeout=10
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    sha = _run("rev-parse", "HEAD")
    st = _run("status", "--porcelain", "--untracked-files=no")
    if sha is None:
        # Fallback for minimal containers without the git binary (dirty stays None).
        head_path = os.path.join(repo_dir, ".git", "HEAD")
        if os.path.isfile(head_path):
            ref = open(head_path).read().strip()
            if ref.startswith("ref: "):
                ref_file = os.path.join(repo_dir, ".git", ref[5:].strip())
                if os.path.isfile(ref_file):
                    sha = open(ref_file).read().strip()
            elif len(ref) >= 7:
                sha = ref
    return sha, (None if st is None else bool(st))


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def quantile(sorted_vals, q: float):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_steps(step_records, warmup_steps: int, n_params: int, world_size: int, peak_flops: float = B200_BF16_PEAK_FLOPS):
    """Aggregate steady-state (step >= warmup_steps) timing, throughput, skew, and MFU."""
    ss = [r for r in step_records if r["step"] >= warmup_steps]
    if not ss:
        return {}
    dts = sorted(r["step_s_max"] for r in ss)
    dt_sum = sum(r["step_s_max"] for r in ss)
    unpad_sum = sum(r["global_unpadded_tokens"] for r in ss)
    pad_sum = sum(r["global_padded_tokens"] for r in ss)
    ep_sum = sum(r["global_episodes"] for r in ss)
    lin_sum = sum(r["global_lin_flops_T"] * 1e12 for r in ss)
    full_sum = sum(r["global_full_flops_T"] * 1e12 for r in ss)
    skews = [r["rank_len_skew_max_over_mean"] for r in ss]
    straggler_gaps = [r["step_s_max"] - r["step_s_min"] for r in ss]

    tok_s_gpu_agg = unpad_sum / (world_size * dt_sum)
    pad_tok_s_gpu_agg = pad_sum / (world_size * dt_sum)
    per_step_tok_s_gpu = sorted(r["unpadded_tok_s_per_gpu"] for r in ss)
    per_step_lin_mfu = sorted(r["lin_mfu_pct"] for r in ss)
    per_step_full_mfu = sorted(r["full_mfu_pct"] for r in ss)

    return {
        "n_steady_steps": len(ss),
        "warmup_steps": warmup_steps,
        "step_s_median": round(statistics.median(dts), 5),
        "step_s_mean": round(dt_sum / len(ss), 5),
        "step_s_p10": round(quantile(dts, 0.10), 5),
        "step_s_p90": round(quantile(dts, 0.90), 5),
        "step_s_min": round(dts[0], 5),
        "step_s_max": round(dts[-1], 5),
        "step0_s_max": round(step_records[0]["step_s_max"], 5) if step_records else None,
        "warmup_total_s": round(sum(r["step_s_max"] for r in step_records if r["step"] < warmup_steps), 3),
        "steady_total_s": round(dt_sum, 3),
        "mean_straggler_gap_s": round(statistics.mean(straggler_gaps), 5),
        "mean_rank_len_skew": round(statistics.mean(skews), 4),
        "max_rank_len_skew": round(max(skews), 4),
        "total_unpadded_tokens": int(unpad_sum),
        "total_padded_tokens": int(pad_sum),
        "padding_ratio_agg": round(1.0 - (unpad_sum / max(pad_sum, 1)), 5),
        "total_episodes": int(ep_sum),
        "episodes_per_s_agg": round(ep_sum / dt_sum, 4),
        "unpadded_tok_s_per_gpu_agg": round(tok_s_gpu_agg, 2),
        "unpadded_tok_s_per_gpu_median": round(statistics.median(per_step_tok_s_gpu), 2),
        "total_unpadded_tok_s_agg": round(unpad_sum / dt_sum, 2),
        "padded_tok_s_per_gpu_agg": round(pad_tok_s_gpu_agg, 2),
        "lin_mfu_pct_agg": round(100.0 * lin_sum / (world_size * dt_sum * peak_flops), 3),
        "lin_mfu_pct_median_step": round(statistics.median(per_step_lin_mfu), 3),
        "full_mfu_pct_agg": round(100.0 * full_sum / (world_size * dt_sum * peak_flops), 3),
        "full_mfu_pct_median_step": round(statistics.median(per_step_full_mfu), 3),
        "peak_alloc_gib_max": round(max(r["peak_alloc_gib_max"] for r in ss), 3),
        "peak_reserved_gib_max": round(max(r["peak_reserved_gib_max"] for r in ss), 3),
        "end_alloc_gib_min": round(min(r["end_alloc_gib_r0"] for r in ss), 3),
        "end_alloc_gib_max": round(max(r["end_alloc_gib_r0"] for r in ss), 3),
        "steady_recompiles": int(sum(r["recompiles_delta"] or 0 for r in ss)),
        "total_recompiles": step_records[-1]["recompiles_total"] if step_records else None,
        "distinct_chunk_sizes_steady": sorted({c for r in ss for c in r["chunk_sizes_seen"]}),
        "distinct_window_sizes_steady": sorted({w for r in ss for w in r["window_sizes_seen"]}),
        "n_distinct_window_sizes_steady": len({w for r in ss for w in r["window_sizes_seen"]}),
        "loss_first": round(step_records[0]["total_loss"], 6) if step_records else None,
        "loss_last": round(step_records[-1]["total_loss"], 6) if step_records else None,
    }


def summarize_episode_lengths(frame_counts, lpf: int, apf: int):
    """Exact distribution stats for frames and post-concat unpadded tokens."""
    fs = sorted(int(f) for f in frame_counts)
    toks = [2 * f * (lpf + apf) for f in fs]
    return {
        "count": len(fs),
        "lpf": lpf,
        "apf": apf,
        "tokens_per_frame_post_concat": 2 * (lpf + apf),
        "frames": {
            "min": fs[0], "p10": round(quantile(fs, 0.10), 1), "p25": round(quantile(fs, 0.25), 1),
            "p50": round(quantile(fs, 0.50), 1), "p75": round(quantile(fs, 0.75), 1),
            "p90": round(quantile(fs, 0.90), 1), "p95": round(quantile(fs, 0.95), 1),
            "max": fs[-1], "mean": round(statistics.mean(fs), 2),
        },
        "tokens_unpadded": {
            "min": toks[0], "p10": round(quantile(toks, 0.10), 1), "p25": round(quantile(toks, 0.25), 1),
            "p50": round(quantile(toks, 0.50), 1), "p75": round(quantile(toks, 0.75), 1),
            "p90": round(quantile(toks, 0.90), 1), "p95": round(quantile(toks, 0.95), 1),
            "max": toks[-1], "mean": round(statistics.mean(toks), 1),
        },
    }


class JsonlWriter:
    def __init__(self, path: str, enabled: bool):
        self.enabled = enabled
        self._f = None
        if enabled:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._f = open(path, "w", buffering=1)

    def write(self, rec: dict):
        if self._f is not None:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None
