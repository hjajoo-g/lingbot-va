# LingBot-VA NVIDIA B200 Baseline Training & Benchmarking Guide

Minimal, reproducible, unmodified-architecture NVIDIA B200 baseline for full-parameter supervised fine-tuning (SFT) of Wan2.2-TI2V-5B (5,088,872,670 parameters, 839 transformer keys) across 1x8 (8 GPUs) and 4x8 (32 GPUs with GPUDirect-RDMA).

## Repository Separation (Core-Only Repo + Separate Companion Directory)

This release keeps the LingBot-VA git repository strictly minimal and separates all benchmarking, auditing, data preparation, self-tests, Kubernetes manifests, and reference results into a standalone companion directory outside the repository:

1. Core-only git repository (lingbot_va_b200_baseline, branch b200-baseline, 1 commit on top of Robbyant/lingbot-va commit 7c6ffa9b, Apache-2.0; sanitized standalone release bundle commit e601c635c7bdc4dfa4005b7af12d110f02bc619a, tree SHA 8282f4496df051b18dfd61e9d63039c8a8beaf86, tree-identical to local development commit fb5a4227d12caba4150060d324d346ffc55ef8bb):
   - Modified upstream files (4 files, +178 / -53 lines):
     * wan_va/modules/model.py (+34 / -11): optional flash_attn import guard (training uses flex), per-episode clip_frame_counts seq_ids/frame_ids isolation for variable-length packing, optional target_seq_len padding (mod128 default preserved). Keeps raw upstream Python-int window_size closure and unpadded 512*E text tokens (already 128-aligned; PyTorch 2.9 Dynamo promotes both window_size and text_len to SymInt with default cache_size_limit=8).
     * wan_va/train.py (+128 / -36): lazy wandb import, skipping non-tensor keys in convert_input_format (with non_blocking=True), DataLoader pin_memory=True and persistent_workers, per-episode RoPE/timestep reset in _add_noise, cached pack wiring, minimal subclass hooks, core CLI flags, and dist.destroy_process_group() on exit. Upstream compute_loss, _train_step, save_checkpoint, _load_training_state, and train() are preserved verbatim.
     * wan_va/dataset/__init__.py (+11 / -3): lazy lerobot import guard and PackDataset export.
     * wan_va/distributed/util.py (+5 / -3): explicit NCCL device_id and 30-minute timeout for multi-node cold torch.compile.
   - New core files (3 files, +235 lines):
     * wan_va/dataset/pack_dataset.py (180 lines): cached safetensors PackDataset supporting unpacked single-episode loading and deterministic first-fit multi-episode packing (zero truncation; skips only episodes exceeding pack_seq_len — 0 skipped on RoboTwin and LIBERO-Long at 100k/159k).
     * script/run_va_posttrain_multinode.sh (41 lines): parameterized single-node and multi-node torchrun launcher with generic TRAIN_SCRIPT hook (defaulting to wan_va/train.py) and caller-preserving PYTHONPATH.
     * requirements_baseline.txt (14 lines): minimal dependencies on top of pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel.
   - Total core diff vs upstream 7c6ffa9b: 7 files, +413 / -53 lines. Zero benchmark, audit, GKE, or documentation files in the core repository.
   - Unmodified upstream files include wan_va/modules/utils.py, wan_va/distributed/fsdp.py, all of wan_va/utils/ (including scheduler.py), and all of wan_va/configs/.
   - Upstream 7c6ffa9b already provided Python-level multi-node support (RANK/LOCAL_RANK/WORLD_SIZE, env://, DistributedSampler, rank-0 logging/checkpointing — only the shell launcher was single-node), mod128 padding, unpacked batch_size=1 variable-length loading, gradient_accumulation_steps with set_requires_gradient_sync, and uniform random chunk_size [1..4] / window_size [4..64].

2. Separate companion directory (lingbot_va_b200_bench, this directory, extracted outside lingbot-va):
   - benchmark/run_benchmark.py: standalone BenchmarkTrainer subclassing core wan_va.train.Trainer for CUDA/barrier-synced full-step timing, peak HBM, Dynamo compile stats, per-step JSONL and summary JSON, --set overrides, fixed/bucket padding, and det_v1 / upstream_random schedules. Resolves the external core repo via LINGBOT_VA_ROOT, PYTHONPATH, or cwd and records the core repo git SHA in summary JSONs.
   - benchmark/audit.py: strict 839+2 pretrained checkpoint verification (strict_pretrained_load=True by default) plus opt-in integrity audits (run_audit=False by default; enable with --set run_audit=True) covering CPU weight fingerprint, cross-rank parameter sync check, 30-layer forward/backward counters, step-0 batch stats, and padded-token gradient check.
   - benchmark/metrics.py: exact unpadded Diffusion-Forcing attention pair, FLOP, and MFU calculations (B200 2.25 PF/s BF16 peak), length summaries, and JSONL writer.
   - benchmark/det.py: deterministic SHA-256 keyed schedules (det_v1_schedule), sample generators, and StepSampler.
   - benchmark/configs.py: robotwin_baseline and libero_baseline presets inheriting upstream training hyperparameters verbatim, with benchmark defaults (enable_wandb=False, gradient_accumulation_steps=1, load_worker=4, save_interval=100000).
   - scripts/prepare_cached_packs.py: offline converter producing the deduplicated cached safetensors episodes (~3x smaller on disk by storing 1 text_emb per episode), MANIFEST.jsonl, and empty_emb.safetensors consumed by core wan_va/dataset/pack_dataset.py (avoids the lerobot==0.3.3 vs PyTorch 2.9 dependency conflict).
   - scripts/test_baseline_1gpu.py: 1-GPU self-verification of raw Python-int window_size, uneven packed isolation and pad_grad==0, equal-length B=2 parity, dynamic unpacked lengths, and varying packed episode counts E under default cache_size_limit=8.
   - deploy/k8s/job_1x8_b200.yaml and deploy/k8s/jobset_4x8_b200_rdma.yaml: parameterized GKE A4 1x8 and 4x8 GPUDirect-RDMA example manifests using sibling /work/lingbot-va and /work/lingbot_va_b200_bench paths.
   - README_BASELINE.md and baseline_results.csv: this guide and the 30 verified benchmark rows (62 columns).

All upstream training defaults are intentionally preserved with zero architectural or kernel changes:
- Attention: upstream FlexAttention with unmodified kernel options (BLOCK_M/N=64/64/32)
- Parallelism: upstream PyTorch FSDP2 ZeRO-3 (BF16 compute, FP32 gradient reduction, reshard_after_forward=True)
- Memory: upstream full per-layer activation checkpointing
- Optimizer: upstream FP32 master weights, FP32 AdamW (lr=1e-5, betas=(0.9, 0.95), weight_decay=0.1, warmup=10, grad_clip=2.0)

## 1. Obtaining Core Checkout & Companion Scripts

Assume two sibling directories under /work:
- /work/lingbot-va (core-only repository on branch b200-baseline)
- /work/lingbot_va_b200_bench (this companion directory)

Release files: b200_baseline_core.patch, lingbot_va_b200_baseline.bundle, lingbot_va_b200_baseline.tar.gz, lingbot_va_b200_bench.tar.gz, README_BASELINE.md, baseline_results.csv, and SHA256SUMS. Optionally verify checksums first:

    (cd /path/to/release && sha256sum -c SHA256SUMS)

Three ways to obtain /work/lingbot-va from the release artifacts:
1. Standalone git bundle (contains only refs/heads/b200-baseline at sanitized commit e601c635c7bdc4dfa4005b7af12d110f02bc619a, tree 8282f4496df051b18dfd61e9d63039c8a8beaf86):

    git clone -b b200-baseline lingbot_va_b200_baseline.bundle /work/lingbot-va

2. Patch on top of upstream Robbyant/lingbot-va@7c6ffa9b:

    git clone https://github.com/Robbyant/lingbot-va.git /work/lingbot-va
    cd /work/lingbot-va && git checkout -b b200-baseline 7c6ffa9b
    git apply /path/to/b200_baseline_core.patch

3. Source tarball:

    mkdir -p /work/lingbot-va && tar -xzf lingbot_va_b200_baseline.tar.gz -C /work/lingbot-va

Extract the companion benchmark package alongside it (outside /work/lingbot-va):

    mkdir -p /work/lingbot_va_b200_bench && tar -xzf lingbot_va_b200_bench.tar.gz -C /work/lingbot_va_b200_bench

## 2. Software Stack

Tested with identical software on both 1x8 (8 GPUs) and 4x8 (32 GPUs):
- Container image: pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel
- PyTorch 2.9.0+cu128 (cu128 required for B200 sm_100; upstream cu126 lacks sm_100), CUDA 12.8, runtime NCCL 2.27.5, cuDNN 9.10.2, host NVIDIA driver 580.159.04
- Storage & shared memory: stage /work/packs on local NVMe SSD on every node (zero online video decoding or VAE/T5 forward pass), and mount a memory-backed /dev/shm for multi-worker DataLoader and NCCL.
- Python dependencies:

    pip install --no-cache-dir -r /work/lingbot-va/requirements_baseline.txt

- Multi-node RDMA requirement: the base pytorch/pytorch:2.9.0-cuda12.8-cudnn9-devel image does not pre-install userspace InfiniBand/RoCE libraries. On GPUDirect-RDMA (gIB) nodes, install:

    apt-get update && apt-get install -y --no-install-recommends \
      libibverbs1 ibverbs-providers librdmacm1 ibverbs-utils rdma-core libnl-3-200 libnl-route-3-200
    ldconfig

  Verify ibv_devices lists all 8 RDMA NICs (mlx5_0 .. mlx5_7), and raise locked-memory/file-descriptor limits on each node (ulimit -l unlimited; ulimit -n 65536).

## 3. Pretrained Weights & Real Cached Datasets

Download the official transformer directory from HuggingFace (robbyant/lingbot-va-base, ~10.18 GB BF16):

    huggingface-cli download robbyant/lingbot-va-base --include "transformer/*" --local-dir /work/models/lingbot-va-base

The official checkpoint contains 841 keys: all 839 WanTransformer3DModel keys (using patch_embedding_mlp.*) plus 2 unused legacy Conv3d keys (patch_embedding.weight and patch_embedding.bias). Upstream diffusers from_pretrained ignores those 2 keys automatically; benchmark/audit.py enforces strict verification allowing only that exact pair.

Both official datasets ship pre-cached Wan2.2 VAE latents and UMT5 text embeddings under latents/ (skip videos/). The shared CFG-dropout embedding empty_emb.pt (shape 512x4096, bfloat16) lives at the root of robbyant/robotwin-clean-and-aug-lerobot:
1. RoboTwin clean_50: robbyant/robotwin-clean-and-aug-lerobot (subfolder lerobot_robotwin_eef_clean_50, 50 tasks, 2,492 complete episodes out of 2,500; 8 upstream episodes are each missing 1 wrist-camera .pth file and are skipped). 272 post-concat tokens/frame; latent 5-53F (10.6x skew), 1,360-14,416 tokens (mean 3,879).
2. LIBERO-Long: robbyant/libero-long-lerobot (500 episodes, 10 tasks). 72 post-concat tokens/frame; latent 38-130F (3.42x skew), 2,736-9,360 tokens (mean 4,997).

Download empty_emb.pt and both datasets (meta/, data/, and latents/ only; set HF_TOKEN or lower max_workers if HuggingFace rate-limits):

    python3 - <<'PY'
    from huggingface_hub import hf_hub_download, snapshot_download

    hf_hub_download(
        repo_id="robbyant/robotwin-clean-and-aug-lerobot",
        filename="empty_emb.pt",
        repo_type="dataset",
        local_dir="/work/raw",
    )
    snapshot_download(
        repo_id="robbyant/robotwin-clean-and-aug-lerobot",
        repo_type="dataset",
        local_dir="/work/raw",
        allow_patterns=[
            "lerobot_robotwin_eef_clean_50/**/meta/**",
            "lerobot_robotwin_eef_clean_50/**/data/**",
            "lerobot_robotwin_eef_clean_50/**/latents/**",
        ],
        max_workers=8,
    )
    snapshot_download(
        repo_id="robbyant/libero-long-lerobot",
        repo_type="dataset",
        local_dir="/work/raw/libero_long",
        allow_patterns=["meta/**", "data/**", "latents/**"],
        max_workers=8,
    )
    PY

Convert downloaded pre-cached datasets into the deduplicated per-episode safetensors + MANIFEST.jsonl format consumed by core wan_va/dataset/pack_dataset.py:

    LINGBOT_VA_ROOT=/work/lingbot-va python3 /work/lingbot_va_b200_bench/scripts/prepare_cached_packs.py \
      --dataset robotwin \
      --raw-dir /work/raw/lerobot_robotwin_eef_clean_50 \
      --out-dir /work/packs/robotwin_clean50 \
      --empty-emb /work/raw/empty_emb.pt \
      --workers 32

    LINGBOT_VA_ROOT=/work/lingbot-va python3 /work/lingbot_va_b200_bench/scripts/prepare_cached_packs.py \
      --dataset libero \
      --raw-dir /work/raw/libero_long \
      --out-dir /work/packs/libero_long \
      --empty-emb /work/raw/empty_emb.pt \
      --workers 16

Optional — build the time-stitched long-sequence reference packs (F=224 = 60,928 tokens, 32 clips; F=587 = 159,664 tokens, 16 clips; real RoboTwin episodes concatenated along the time axis under one seq_id, not native single episodes):

    python3 - <<'PY'
    import json, os, shutil
    import numpy as np, torch
    from safetensors.torch import load_file, save_file

    src = "/work/packs/robotwin_clean50"
    dst = "/work/packs/robotwin_stitched_ref"
    os.makedirs(f"{dst}/episodes", exist_ok=True)
    shutil.copy(f"{src}/empty_emb.safetensors", f"{dst}/empty_emb.safetensors")
    rows = [json.loads(l) for l in open(f"{src}/MANIFEST.jsonl") if l.strip()]
    rng = np.random.default_rng(42)
    srows = []
    for bname, target_F, n_clips in [("stitched_F224", 224, 32), ("stitched_F587", 587, 16)]:
        for ci in range(n_clips):
            lats, acts, msks, tot_F, txt0, n_src = [], [], [], 0, None, 0
            while tot_F < target_F:
                rr = rows[int(rng.integers(0, len(rows)))]
                tt = load_file(f"{src}/{rr['files'][0]}")
                if txt0 is None:
                    txt0 = tt["text_emb"]
                lats.append(tt["latents"]); acts.append(tt["actions"]); msks.append(tt["actions_mask"])
                tot_F += int(tt["latents"].shape[1]); n_src += 1
            lat_c = torch.cat(lats, dim=1)[:, :target_F].contiguous()
            act_c = torch.cat(acts, dim=1)[:, :target_F].contiguous()
            msk_c = torch.cat(msks, dim=1)[:, :target_F].contiguous()
            rel = f"episodes/{bname}_{ci:03d}.safetensors"
            save_file({"latents": lat_c, "text_emb": txt0.contiguous(), "actions": act_c, "actions_mask": msk_c}, f"{dst}/{rel}")
            srows.append({
                "row_id": f"{bname}_{ci:03d}", "split": "train", "bucket": bname,
                "time_stitched_not_native_episode": True, "num_source_episodes_stitched": n_src,
                "latent_frames": target_F, "files": [rel],
                "latent_shape": list(lat_c.shape), "action_shape": list(act_c.shape),
                "text_shape": list(txt0.shape), "seq_len_unpadded": 2 * target_F * 136,
            })
    with open(f"{dst}/MANIFEST.jsonl", "w") as f:
        for r in srows:
            f.write(json.dumps(r) + "\n")
    print(f"Built {len(srows)} stitched clips in {dst}")
    PY

Run stitched benchmarks with --set pack_root=/work/packs/robotwin_stitched_ref --set packing_mode=unpacked --set pad_mode=mod128 --set bucket_filter=stitched_F224 (or stitched_F587).

## 4. Quick 1-GPU Self-Verification

Run from anywhere with LINGBOT_VA_ROOT (or PYTHONPATH) pointing to the core repository:

    LINGBOT_VA_ROOT=/work/lingbot-va python3 /work/lingbot_va_b200_bench/scripts/test_baseline_1gpu.py

## 5. Running Standalone Core Training (No Companion Required)

Core wan_va/train.py has zero dependency on lingbot_va_b200_bench:

    NNODES=1 NPROC_PER_NODE=8 CONFIG_NAME=robotwin_train SAVE_ROOT=/work/outputs/core_run \
    bash /work/lingbot-va/script/run_va_posttrain_multinode.sh \
      --pretrained-path /work/models/lingbot-va-base \
      --pack-root /work/packs/robotwin_clean50 \
      --packing-mode packed \
      --pack-seq-len 159000 \
      --pad-to-seq-len 159104 \
      --num-steps 1000 \
      --no-wandb

Use --pack-seq-len 100000 --pad-to-seq-len 100096 for 100k packs, omit --pad-to-seq-len to pad each pack only to the next multiple of 128, or pass --packing-mode unpacked for single-episode training. On single-node hosts with the gIB plugin installed, export NCCL_NET_PLUGIN=none NCCL_TUNER_PLUGIN=none. For multi-node standalone core training, do NOT set those two variables; source the RDMA environment in Section 7 and pass NNODES=4 NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=29500 on each node.

## 6. Running 1x8 (8-GPU) Benchmarks (External Companion)

Always pass gradient_accumulation_steps explicitly (upstream va_libero_train_cfg.py defaults to 10). Integrity audit hooks are opt-in (default run_audit=False; pass --set run_audit=True to enable).

### Unpacked (Single Real Episode per Sequence — Preserves True Skew)

    export NCCL_NET_PLUGIN=none NCCL_TUNER_PLUGIN=none
    export LINGBOT_VA_ROOT=/work/lingbot-va
    export PYTHONPATH=/work/lingbot_va_b200_bench
    NNODES=1 NPROC_PER_NODE=8 \
    TRAIN_SCRIPT=/work/lingbot_va_b200_bench/benchmark/run_benchmark.py \
    CONFIG_NAME=robotwin_baseline \
    SAVE_ROOT=/work/outputs/rt_1x8_unpacked \
    bash /work/lingbot-va/script/run_va_posttrain_multinode.sh \
      --set run_name=rt_1x8_unpacked_mod128_detv1 \
      --set wan22_pretrained_model_name_or_path=/work/models/lingbot-va-base \
      --set pack_root=/work/packs/robotwin_clean50 \
      --set packing_mode=unpacked \
      --set pad_mode=mod128 \
      --set chunk_window_schedule=det_v1 \
      --set seed=42 \
      --set gradient_accumulation_steps=1 \
      --set num_steps=60 \
      --set warmup_steps_bench=5 \
      --set run_audit=True

Replace --set pad_mode=mod128 with --set pad_mode=fixed for fixed-cap padding (pads to dataset max: 14,464 RoboTwin, 9,472 LIBERO-Long), or --set pad_mode=bucket --set 'pad_buckets=[2560,4096,6144,8192,11264,14464]' for bucketed padding.

### Packed (Multi-Episode Sequence Packing with Exact seq_ids Isolation)

Every packed episode contributes 512 text tokens (a multiple of 128), so no text padding is required; Dynamo promotes text_len=512*E and Python-int window_size to SymInt during warmup with zero steady-state recompiles under default cache_size_limit=8:

    export NCCL_NET_PLUGIN=none NCCL_TUNER_PLUGIN=none
    export LINGBOT_VA_ROOT=/work/lingbot-va
    export PYTHONPATH=/work/lingbot_va_b200_bench
    NNODES=1 NPROC_PER_NODE=8 \
    TRAIN_SCRIPT=/work/lingbot_va_b200_bench/benchmark/run_benchmark.py \
    CONFIG_NAME=robotwin_baseline \
    SAVE_ROOT=/work/outputs/rt_1x8_packed100k \
    bash /work/lingbot-va/script/run_va_posttrain_multinode.sh \
      --set run_name=rt_1x8_packed100k_detv1 \
      --set wan22_pretrained_model_name_or_path=/work/models/lingbot-va-base \
      --set pack_root=/work/packs/robotwin_clean50 \
      --set packing_mode=packed \
      --set pack_seq_len=100000 \
      --set pad_mode=fixed \
      --set pad_to_seq_len=100096 \
      --set chunk_window_schedule=det_v1 \
      --set seed=42 \
      --set gradient_accumulation_steps=1 \
      --set num_steps=18 \
      --set warmup_steps_bench=3 \
      --set run_audit=True

For packed 159k, set --set pack_seq_len=159000 --set pad_mode=fixed --set pad_to_seq_len=159104 (pack_min_packs=256 is the default; use --set pad_mode=mod128 instead of fixed to pad each pack only to the next multiple of 128). For LIBERO-Long, use CONFIG_NAME=libero_baseline and --set pack_root=/work/packs/libero_long (keeping --set gradient_accumulation_steps=1 explicit).

### Chunk & Window Sampling Options
Default force_window_size=None (unpinned uniform chunk_size in 1..4 and window_size in 4..64):
- --set chunk_window_schedule=det_v1: deterministic shared-step seeded sampling via SHA-256 keyed generator (benchmark/det.py); all ranks share the same (chunk_size, window_size) each step.
- --set chunk_window_schedule=upstream_random: independent per-rank, per-microbatch random sampling (reproduces upstream FSDP2 cross-rank window stragglers).
- --set force_window_size=64: optional pinned-window reference anchor.
- --set sample_order=upstream: optional switch from deterministic StepSampler (default det_v1) to PyTorch DistributedSampler.

Published step/warmup counts in baseline_results.csv (num_steps/warmup_steps_bench): unpacked 25/5 (60/5 for 1x8 RT mod128; 20/5 for GA=2 and 4x8 upstream_random; 15/5 for 1x8 intwin; 8/2 for seed=99); packed 100k 18/3 (1x8 RT), 16/3 (4x8 RT), 15/3 (1x8 LB), 14/3 (4x8 LB, 1x8 upstream_random), 13/3 (4x8 upstream_random), 10/3 (GA=2, win64); packed 159k 11/3 (1x8 RT), 10/3 (4x8 RT); stitched F=224 15/3 (1x8), 14/3 (4x8), 12/3 (upstream_random); stitched F=587 9/2 (1x8).

## 7. Running 4x8 (32-GPU) Multi-Node Benchmarks with GPUDirect-RDMA

Important: never set NCCL_NET_PLUGIN=none or NCCL_TUNER_PLUGIN=none on multi-node runs.

1. See deploy/k8s/jobset_4x8_b200_rdma.yaml for a complete GKE A4 DRA + gIB v1.1.2 example.
2. On each node, source /usr/local/gib/scripts/set_nccl_env.sh and export:

    export LD_LIBRARY_PATH=/usr/local/gib/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH}
    export NCCL_CONF_FILE=/usr/local/gib/configs/nccl.a4.conf
    export NCCL_TUNER_CONFIG_PATH=/usr/local/gib/configs/tuner_config_a4.txtpb
    export NCCL_SOCKET_IFNAME=eth0,eth1
    export GLOO_SOCKET_IFNAME=eth0

3. Launch across 4 nodes (GBS=32 with gradient_accumulation_steps=1, or GBS=64 with gradient_accumulation_steps=2):

    export LINGBOT_VA_ROOT=/work/lingbot-va
    export PYTHONPATH=/work/lingbot_va_b200_bench
    NNODES=4 NPROC_PER_NODE=8 NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=29500 \
    TRAIN_SCRIPT=/work/lingbot_va_b200_bench/benchmark/run_benchmark.py \
    CONFIG_NAME=robotwin_baseline \
    SAVE_ROOT=/work/outputs/rt_4x8_packed100k_gbs64 \
    bash /work/lingbot-va/script/run_va_posttrain_multinode.sh \
      --set run_name=rt_4x8_packed100k_detv1_gbs64 \
      --set wan22_pretrained_model_name_or_path=/work/models/lingbot-va-base \
      --set pack_root=/work/packs/robotwin_clean50 \
      --set packing_mode=packed \
      --set pack_seq_len=100000 \
      --set pad_mode=fixed \
      --set pad_to_seq_len=100096 \
      --set chunk_window_schedule=det_v1 \
      --set seed=42 \
      --set gradient_accumulation_steps=2 \
      --set num_steps=10 \
      --set warmup_steps_bench=3 \
      --set run_audit=True

   For 4x8 packed 159k (GBS=32), replace with --set run_name=rt_4x8_packed159k_detv1_gbs32 --set pack_seq_len=159000 --set pad_to_seq_len=159104 --set gradient_accumulation_steps=1 --set num_steps=10 --set warmup_steps_bench=3.

4. Verify real RDMA transport with NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET (confirm Using network gIB and NET/gIB/.../GDRDMA with zero NET/Socket fallback).

## 8. Metrics, MFU Accounting & Provenance

Each run writes <run_name>_steps.jsonl and <run_name>_summary.json (with git_sha populated from the core lingbot-va repository). MFU is computed strictly over real unpadded tokens (excluding padding and activation-checkpoint recompute) against NVIDIA B200 dense BF16 peak of 2.25 PFLOP/s per GPU:
- Linear FLOPs = 6 * 5,088,872,670 * sum(unpadded_L)
- Attention FLOPs = 12 * 30 * 24 * 128 * sum(M_sa + M_xa), where M_sa is the exact unmasked Diffusion-Forcing self-attention pair count per episode and M_xa = unpadded_L * 512.
- Effective Cluster MFU = Global FLOPs / (step_s_max * world_size * 2.25e15).

Provenance note: all 30 verified benchmark rows in baseline_results.csv were executed at the original pre-split baseline commit 1634353 (git_commit=1634353 preserved verbatim in baseline_results.csv) and were not re-run after the refactor. The refactored core-only commit (local fb5a4227d12caba4150060d324d346ffc55ef8bb / sanitized release bundle e601c635c7bdc4dfa4005b7af12d110f02bc619a, identical tree 8282f4496df051b18dfd61e9d63039c8a8beaf86) and external companion package were verified with bitwise 0.00e+00 loss and grad_norm parity against 1634353 on 8x B200 for both unpacked mod128 (6 steps) and packed-100k (10 steps across 15 distinct episode counts E=4..34 with no text padding, raw Python-int window_size, default cache_size_limit=8, and 0 steady-state recompiles), bit-identical PackDataset 159k bin construction on CPU (309 packs, max 51 clips on 2,492-episode RoboTwin), plus standalone core wan_va/train.py and external two-directory launch checks. Packed-159k and 4x8 runs were not re-executed on GPU after the refactor.
