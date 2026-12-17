# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Benchmark-only config presets for RoboTwin and LIBERO-Long B200 baseline SFT runs.
# Inherits upstream training hyperparameters verbatim; override fields with --set key=value.
from easydict import EasyDict

from benchmark import resolve_lingbot_va_root

resolve_lingbot_va_root()

from wan_va.configs import VA_CONFIGS
from wan_va.configs.va_libero_train_cfg import va_libero_train_cfg
from wan_va.configs.va_robotwin_train_cfg import va_robotwin_train_cfg

__all__ = ["va_robotwin_baseline_cfg", "va_libero_baseline_cfg", "BENCH_CONFIGS"]

_BENCHMARK_DEFAULTS = dict(
    enable_wandb=False,
    attn_mode="flex",
    # Dataset & packing
    data_source="pack",
    pack_root="/path/to/packs",
    pack_manifest="MANIFEST.jsonl",
    pack_split="train",
    bucket_filter=None,
    packing_mode="unpacked",          # 'unpacked' or 'packed' (deterministic first-fit)
    pack_seq_len=None,                # required when packing_mode='packed' (e.g. 100000)
    pack_min_packs=256,
    # Padding policy for variable-length sequences
    pad_mode="mod128",                # 'mod128' (upstream dynamic), 'fixed', or 'bucket'
    pad_to_seq_len=None,              # rounded up to 128; None with fixed -> dataset max
    pad_buckets=None,                 # e.g. [2560, 4096, 6144, 8192, 11264, 14464]
    load_worker=4,
    # Determinism & chunk/window sampling (unpinned [4..64] by default)
    seed=42,
    deterministic_inputs=True,
    chunk_window_schedule="det_v1",   # 'det_v1' (shared seeded) or 'upstream_random' (per-rank)
    force_window_size=None,
    sample_order="det_v1",            # 'det_v1' (StepSampler) or 'upstream' (DistributedSampler)
    # Benchmarking & opt-in auditing
    run_name="baseline",
    metrics_dir=None,                 # defaults to save_root
    warmup_steps_bench=5,
    num_steps=25,
    save_interval=100000,
    gc_interval=50,
    gradient_accumulation_steps=1,
    run_audit=False,                  # opt-in via --set run_audit=True
    strict_pretrained_load=True,
)

va_robotwin_baseline_cfg = EasyDict(__name__="Config: VA robotwin baseline")
va_robotwin_baseline_cfg.update(va_robotwin_train_cfg)
va_robotwin_baseline_cfg.update(_BENCHMARK_DEFAULTS)

va_libero_baseline_cfg = EasyDict(__name__="Config: VA libero baseline")
va_libero_baseline_cfg.update(va_libero_train_cfg)
va_libero_baseline_cfg.update(_BENCHMARK_DEFAULTS)

BENCH_CONFIGS = dict(VA_CONFIGS)
BENCH_CONFIGS["robotwin_baseline"] = va_robotwin_baseline_cfg
BENCH_CONFIGS["libero_baseline"] = va_libero_baseline_cfg
