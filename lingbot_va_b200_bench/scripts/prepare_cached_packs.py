#!/usr/bin/env python3
# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Convert upstream pre-cached LeRobot v2.1 latent datasets (RoboTwin and LIBERO-Long)
into deduplicated per-episode safetensors packs + MANIFEST.jsonl + empty_emb.safetensors.

Downloads ONLY latents/, data/, and meta/ (skips raw videos/ since pre-cached Wan2.2 VAE
latents and UMT5 text embeddings are already provided in both official HuggingFace repos).
Reuses the exact _cat_video_latents and _action_post_process math from
wan_va/dataset/lerobot_latent_dataset.py without requiring the lerobot package.
"""
import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from einops import rearrange
from safetensors.torch import save_file
from scipy.spatial.transform import Rotation as R

BENCH_ROOT = str(Path(__file__).resolve().parent.parent)
if BENCH_ROOT not in sys.path:
    sys.path.insert(0, BENCH_ROOT)
from benchmark import resolve_lingbot_va_root
from benchmark.metrics import summarize_episode_lengths

resolve_lingbot_va_root()
from configs import VA_CONFIGS


def get_relative_pose(pose: np.ndarray) -> np.ndarray:
    """Exact match to lerobot_latent_dataset.get_relative_pose."""
    rot = R.from_quat(pose[:, 3:7])
    first_rot = R.from_quat(np.tile(pose[:1, 3:7], (pose.shape[0], 1)))
    relative_trans = pose[:, :3] - pose[0:1, :3]
    relative_quat = (first_rot.inv() * rot).as_quat()
    return np.concatenate([relative_trans, relative_quat], axis=1)


def action_post_process(cfg, local_start: int, latent_frame_ids, action: np.ndarray):
    """Exact match to LatentLeRobotDataset._action_post_process."""
    if torch.is_tensor(latent_frame_ids):
        latent_frame_ids = latent_frame_ids.tolist()
    act_shift = int(latent_frame_ids[0] - local_start)
    frame_stride = int(latent_frame_ids[1] - latent_frame_ids[0]) if len(latent_frame_ids) > 1 else 1
    action = np.asarray(action[act_shift:], dtype=np.float64)
    if cfg.env_type == "robotwin_tshape":
        left_a = get_relative_pose(action[:, :7])
        right_a = get_relative_pose(action[:, 8:15])
        action = np.concatenate([left_a, action[:, 7:8], right_a, action[:, 15:16]], axis=1)
    action = np.pad(action, pad_width=((frame_stride * 4, 0), (0, 0)), mode="constant", constant_values=0)

    latent_frame_num = (len(latent_frame_ids) - 1) // 4 + 1
    required_action_num = latent_frame_num * frame_stride * 4
    if action.shape[0] < required_action_num:
        return None, None, f"action_len {action.shape[0]} < required {required_action_num}"
    action = action[:required_action_num]
    action_mask = np.ones_like(action, dtype=bool)

    action_pad = np.pad(action, ((0, 0), (0, 1)), mode="constant", constant_values=0)
    mask_pad = np.pad(action_mask, ((0, 0), (0, 1)), mode="constant", constant_values=0)
    inv_ids = cfg.inverse_used_action_channel_ids
    action_aligned = action_pad[:, inv_ids]
    mask_aligned = mask_pad[:, inv_ids]

    q01 = np.array(cfg.norm_stat["q01"], dtype=np.float64)[None]
    q99 = np.array(cfg.norm_stat["q99"], dtype=np.float64)[None]
    action_aligned = (action_aligned - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    action_aligned = np.clip(action_aligned, -1.5, 1.5)
    action_aligned = rearrange(action_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
    mask_aligned = rearrange(mask_aligned, "(f n) c -> c f n 1", f=latent_frame_num)
    action_aligned *= mask_aligned
    return (
        torch.from_numpy(action_aligned.astype(np.float32)),
        torch.from_numpy(mask_aligned.astype(np.uint8)),
        None,
    )


def cat_video_latents(cfg, cam_dicts: dict):
    """Exact match to LatentLeRobotDataset._cat_video_latents (returns [C, F, H, W] & [512, D])."""
    lat_lst = []
    for key in cfg.obs_cam_keys:
        d = cam_dicts[key]
        lat = d["latent"]
        f = int(d["latent_num_frames"])
        h = int(d["latent_height"])
        w = int(d["latent_width"])
        if lat.ndim == 2:
            lat = rearrange(lat, "(f h w) c -> f h w c", f=f, h=h, w=w)
        lat_lst.append(lat)
    if cfg.env_type == "robotwin_tshape":
        wrist = torch.cat(lat_lst[1:], dim=2)
        cat_lat = torch.cat([wrist, lat_lst[0]], dim=1)
    else:
        cat_lat = torch.cat(lat_lst, dim=2)
    # Permute [F, H, W, C] -> [C, F, H, W] (matches LatentLeRobotDataset.__getitem__)
    cat_lat = cat_lat.permute(3, 0, 1, 2).contiguous()
    first = cam_dicts[cfg.obs_cam_keys[0]]
    text_emb = first["text_emb"]
    if text_emb.ndim == 3 and text_emb.shape[0] == 1:
        text_emb = text_emb.squeeze(0)
    return cat_lat.to(torch.bfloat16), text_emb.to(torch.bfloat16).contiguous(), first["frame_ids"]


def _discover_episodes_from_latents(task_dir: Path, cam0_key: str):
    """Discover (chunk, ep_idx, sf, ef) directly from latents/chunk-*/<cam0>/episode_*.pth."""
    import re
    pat = re.compile(r"^episode_(\d+)_(\d+)_(\d+)\.pth$")
    by_ep = {}
    for chunk_dir in sorted((task_dir / "latents").glob("chunk-*")):
        cam_dir = chunk_dir / cam0_key
        if not cam_dir.is_dir():
            continue
        chunk = int(chunk_dir.name.split("-")[1])
        for p in sorted(cam_dir.glob("episode_*.pth")):
            m = pat.match(p.name)
            if not m:
                continue
            ep_idx, sf, ef = int(m.group(1)), int(m.group(2)), int(m.group(3))
            by_ep.setdefault((chunk, ep_idx), []).append({"start_frame": sf, "end_frame": ef})
    return sorted(by_ep.items())


def convert_task_dir(task_dir: Path, task_name: str, cfg, out_dir: Path, max_eps: int = 0, compute_sha: bool = True):
    """Convert one LeRobot v2.1 sub-dataset directory containing data/, latents/ (and optionally meta/)."""
    info_path = task_dir / "meta" / "info.json"
    ep_jsonl = task_dir / "meta" / "episodes.jsonl"
    ep_entries = []
    if info_path.is_file() and ep_jsonl.is_file():
        info = json.loads(info_path.read_text())
        chunks_size = int(info.get("chunks_size", 1000))
        for ln in ep_jsonl.read_text().splitlines():
            if not ln.strip():
                continue
            ep = json.loads(ln)
            ep_idx = int(ep["episode_index"])
            chunk = ep_idx // chunks_size
            acfgs = ep.get("action_config") or [{"start_frame": 0, "end_frame": int(ep["length"])}]
            ep_entries.append(((chunk, ep_idx), acfgs))
    elif (task_dir / "latents").is_dir() and (task_dir / "data").is_dir():
        ep_entries = _discover_episodes_from_latents(task_dir, cfg.obs_cam_keys[0])
    else:
        return [], 0

    rows = []
    skipped = 0
    if max_eps > 0:
        ep_entries = ep_entries[:max_eps]

    ep_out_dir = out_dir / "episodes" / task_name
    ep_out_dir.mkdir(parents=True, exist_ok=True)

    for (chunk, ep_idx), acfgs in ep_entries:
        pq_path = task_dir / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        if not pq_path.is_file():
            skipped += 1
            continue
        act_col = None
        for ac in acfgs:
            sf, ef = int(ac["start_frame"]), int(ac["end_frame"])
            cam_files = {
                k: task_dir / "latents" / f"chunk-{chunk:03d}" / k / f"episode_{ep_idx:06d}_{sf}_{ef}.pth"
                for k in cfg.obs_cam_keys
            }
            if not all(p.is_file() for p in cam_files.values()):
                skipped += 1
                continue
            if act_col is None:
                tbl = pq.read_table(pq_path, columns=["action"])
                act_col = np.stack(tbl["action"].to_numpy(zero_copy_only=False), axis=0)
            cam_dicts = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in cam_files.items()}
            lat, text_emb, frame_ids = cat_video_latents(cfg, cam_dicts)
            act, msk, err = action_post_process(cfg, sf, frame_ids, act_col[sf:ef])
            if err is not None or act.shape[1] != lat.shape[1]:
                skipped += 1
                continue
            rel_out = f"episodes/{task_name}/ep_{ep_idx:06d}_{sf}_{ef}.safetensors"
            dst = out_dir / rel_out
            save_file(
                {"latents": lat, "text_emb": text_emb, "actions": act, "actions_mask": msk},
                str(dst),
            )
            sha = None
            if compute_sha:
                h = hashlib.sha256()
                with open(dst, "rb") as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
                sha = h.hexdigest()
            C, F_l, H, W = lat.shape
            _, _, N_a, _ = act.shape
            lpf = (H // cfg.patch_size[1]) * (W // cfg.patch_size[2])
            seq_unpad = 2 * F_l * (lpf + N_a)
            rows.append({
                "row_id": f"{task_name}/ep_{ep_idx:06d}_{sf}_{ef}",
                "split": "train",
                "task": task_name,
                "episode_index": ep_idx,
                "raw_frames": ef - sf,
                "latent_frames": int(F_l),
                "files": [rel_out],
                "latent_shape": [int(x) for x in lat.shape],
                "action_shape": [int(x) for x in act.shape],
                "text_shape": [int(x) for x in text_emb.shape],
                "seq_len_unpadded": int(seq_unpad),
                "sha256": [sha] if sha else None,
            })
    return rows, skipped


def main():
    ap = argparse.ArgumentParser(description="Convert pre-cached LeRobot v2.1 latents to safetensors PackDataset")
    ap.add_argument("--dataset", required=True, choices=["robotwin", "libero"])
    ap.add_argument("--raw-dir", required=True, help="Root directory containing one or more LeRobot task dirs")
    ap.add_argument("--out-dir", required=True, help="Output PackDataset directory")
    ap.add_argument("--empty-emb", required=True, help="Path to empty_emb.pt or empty_emb.safetensors")
    ap.add_argument("--max-eps-per-task", type=int, default=0, help="0 = convert all available episodes")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-sha256", action="store_true")
    args = ap.parse_args()

    cfg = VA_CONFIGS["robotwin_train" if args.dataset == "robotwin" else "libero_train"]
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save empty_emb.safetensors
    if args.empty_emb.endswith(".safetensors"):
        from safetensors.torch import load_file
        ee = load_file(args.empty_emb)["text_emb"]
    else:
        ee = torch.load(args.empty_emb, map_location="cpu", weights_only=False)
        if isinstance(ee, dict):
            ee = ee["text_emb"]
    if ee.ndim == 3 and ee.shape[0] == 1:
        ee = ee.squeeze(0)
    save_file({"text_emb": ee.to(torch.bfloat16).contiguous()}, str(out_dir / "empty_emb.safetensors"))
    print(f"Saved empty_emb.safetensors: shape={tuple(ee.shape)} dtype={ee.dtype}", flush=True)

    # Discover all LeRobot task dirs (containing meta/info.json, or fallback to latents/+data/)
    task_dirs = sorted(p.parent.parent for p in raw_dir.rglob("meta/info.json"))
    if not task_dirs:
        task_dirs = sorted(
            p.parent for p in raw_dir.rglob("latents")
            if p.is_dir() and (p.parent / "data").is_dir()
        )
    print(f"Discovered {len(task_dirs)} task dir(s) under {raw_dir}", flush=True)

    all_rows = []
    tot_skip = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for td in task_dirs:
            tname = td.name if td != raw_dir else args.dataset
            futs[ex.submit(convert_task_dir, td, tname, cfg, out_dir, args.max_eps_per_task, not args.no_sha256)] = tname
        for fut in as_completed(futs):
            tname = futs[fut]
            rows, sk = fut.result()
            all_rows.extend(rows)
            tot_skip += sk
            if rows:
                print(f"  [{tname}] converted={len(rows)} skipped={sk}", flush=True)

    all_rows.sort(key=lambda r: r["row_id"])
    assert all_rows, f"No episodes converted from {raw_dir}!"
    mpath = out_dir / "MANIFEST.jsonl"
    with open(mpath, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    ls0 = all_rows[0]["latent_shape"]
    as0 = all_rows[0]["action_shape"]
    lpf = (ls0[2] // cfg.patch_size[1]) * (ls0[3] // cfg.patch_size[2])
    apf = as0[2] * as0[3]
    dist_stats = summarize_episode_lengths([r["latent_frames"] for r in all_rows], lpf, apf)
    raw_fs = sorted(r["raw_frames"] for r in all_rows)
    stats = {
        "dataset": args.dataset,
        "num_tasks": len({r["task"] for r in all_rows}),
        "num_episodes": len(all_rows),
        "skipped": tot_skip,
        "sample_latent_shape": ls0,
        "sample_action_shape": as0,
        "sample_text_shape": all_rows[0]["text_shape"],
        "raw_frames_min": raw_fs[0],
        "raw_frames_p50": raw_fs[len(raw_fs) // 2],
        "raw_frames_max": raw_fs[-1],
        "distribution": dist_stats,
        "unique_latent_frame_counts": len({r["latent_frames"] for r in all_rows}),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"\nDONE {args.dataset}: {len(all_rows)} episodes ({stats['num_tasks']} tasks, skipped={tot_skip}) -> {mpath}", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
