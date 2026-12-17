# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Cached-latent safetensors dataset supporting unpacked single-episode loading and
# deterministic first-fit multi-episode packing up to pack_seq_len (zero truncation,
# exact per-episode clip_frame_counts for seq_ids isolation).
import hashlib
import json
import os
import statistics

import torch
from safetensors.torch import load_file

PACK_KEYS = ("latents", "text_emb", "actions", "actions_mask")


def _pack_generator(seed: int, epoch: int) -> torch.Generator:
    digest = hashlib.sha256(f"lbva-pack|{seed}|{epoch}".encode()).digest()
    s = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    return torch.Generator(device="cpu").manual_seed(s)


def read_manifest(root: str, manifest: str = "MANIFEST.jsonl"):
    path = manifest if os.path.isabs(manifest) else os.path.join(root, manifest)
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_empty_emb(root: str) -> torch.Tensor:
    st_path = os.path.join(root, "empty_emb.safetensors")
    if os.path.isfile(st_path):
        emb = load_file(st_path)["text_emb"]
    else:
        emb = torch.load(os.path.join(root, "empty_emb.pt"), map_location="cpu", weights_only=False)
        if isinstance(emb, dict):
            emb = emb["text_emb"]
    return emb.squeeze(0) if (emb.ndim == 3 and emb.shape[0] == 1) else emb


def _build_first_fit_packs(episodes, pack_seq_len: int, seed: int, min_packs: int = 128):
    """Deterministically pack variable-length episodes into bins <= pack_seq_len (first-fit)."""
    eligible = [e for e in episodes if e["tokens"] <= pack_seq_len]
    skipped = len(episodes) - len(eligible)
    if not eligible:
        raise ValueError(f"No episodes fit within pack_seq_len={pack_seq_len}")

    packs, epoch = [], 0
    while len(packs) < min_packs and epoch < 64:
        order = torch.randperm(len(eligible), generator=_pack_generator(seed, epoch)).tolist()
        bins, bin_toks = [], []
        for idx in order:
            ep = eligible[idx]
            t = ep["tokens"]
            for bi in range(len(bins)):
                if bin_toks[bi] + t <= pack_seq_len:
                    bins[bi].append(ep)
                    bin_toks[bi] += t
                    break
            else:
                bins.append([ep])
                bin_toks.append(t)
        packs.extend(bins)
        epoch += 1

    lens = [sum(e["tokens"] for e in p) for p in packs]
    clips = [len(p) for p in packs]
    stats = {
        "strategy": "first_fit",
        "pack_seq_len": int(pack_seq_len),
        "source_episodes": len(episodes),
        "skipped_over_cap": skipped,
        "epochs_packed": epoch,
        "num_packs": len(packs),
        "max_clips_in_any_pack": max(clips),
        "mean_clips_per_pack": round(statistics.mean(clips), 2),
        "min_pack_tokens": min(lens),
        "mean_pack_tokens": round(statistics.mean(lens), 1),
        "max_pack_tokens": max(lens),
        "mean_fill_ratio": round(statistics.mean(lens) / pack_seq_len, 4),
    }
    return packs, stats


class PackDataset(torch.utils.data.Dataset):
    """Dataset of pre-cached safetensors episodes supporting unpacked and packed modes."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        manifest: str = "MANIFEST.jsonl",
        packing_mode: str = "unpacked",
        pack_seq_len: int = None,
        pack_seed: int = 42,
        pack_min_packs: int = 256,
        patch_size=(1, 2, 2),
        bucket_filter: str = None,
    ):
        self.root = root
        self.packing_mode = packing_mode
        self.patch_size = tuple(patch_size)

        raw_rows = read_manifest(root, manifest)
        if split is not None:
            raw_rows = [r for r in raw_rows if r.get("split", "train") == split]
        if bucket_filter is not None:
            raw_rows = [r for r in raw_rows if r.get("bucket") == bucket_filter]
        if not raw_rows:
            raise ValueError(f"No rows matching split={split!r}, bucket={bucket_filter!r} in {root}/{manifest}")

        episodes = []
        for r in raw_rows:
            ls, acs = r["latent_shape"], r["action_shape"]
            self.lpf = (int(ls[2]) // self.patch_size[1]) * (int(ls[3]) // self.patch_size[2])
            self.apf = int(acs[2]) * int(acs[3])
            file_frames = r.get("file_frames") or [int(ls[1])] * len(r["files"])
            for fi, (rel, ff) in enumerate(zip(r["files"], file_frames)):
                rid = r["row_id"] if len(r["files"]) == 1 else f"{r['row_id']}#{fi}"
                episodes.append({
                    "row_id": str(rid),
                    "file": rel,
                    "F_len": int(ff),
                    "tokens": 2 * int(ff) * (self.lpf + self.apf),
                })

        self.episode_frame_counts = [e["F_len"] for e in episodes]
        self.pack_stats = None
        if packing_mode == "unpacked":
            self.items = [[e] for e in episodes]
        elif packing_mode == "packed":
            assert pack_seq_len is not None and int(pack_seq_len) > 0, "packed mode requires pack_seq_len > 0"
            self.items, self.pack_stats = _build_first_fit_packs(
                episodes, pack_seq_len=int(pack_seq_len), seed=int(pack_seed), min_packs=int(pack_min_packs),
            )
        else:
            raise ValueError(f"Unknown packing_mode: {packing_mode!r} (expected 'unpacked' or 'packed')")

    @property
    def max_item_tokens(self) -> int:
        return max(sum(e["tokens"] for e in grp) for grp in self.items)

    @property
    def max_item_clips(self) -> int:
        return max(len(grp) for grp in self.items)

    def __len__(self) -> int:
        return len(self.items)

    def _load_clip(self, rel: str):
        path = os.path.join(self.root, rel)
        t = load_file(path) if path.endswith(".safetensors") else torch.load(path, map_location="cpu", weights_only=False)
        txt = t["text_emb"]
        if txt.ndim == 3 and txt.shape[0] == 1:
            txt = txt.squeeze(0)
        return {"latents": t["latents"], "actions": t["actions"], "actions_mask": t["actions_mask"].bool(), "text_emb": txt}

    def __getitem__(self, idx: int) -> dict:
        grp = self.items[idx]
        clips = [self._load_clip(e["file"]) for e in grp]
        return {
            "latents": torch.cat([c["latents"] for c in clips], dim=1).unsqueeze(0),
            "actions": torch.cat([c["actions"] for c in clips], dim=1).unsqueeze(0),
            "actions_mask": torch.cat([c["actions_mask"] for c in clips], dim=1).unsqueeze(0),
            "text_emb": torch.stack([c["text_emb"] for c in clips], dim=0),
            "clip_frame_counts": [int(c["latents"].shape[1]) for c in clips],
            "row_ids": [e["row_id"] for e in grp],
        }


def pack_collate(items):
    """Collate pack items along the frame dimension (B=1)."""
    if len(items) == 1:
        return items[0]
    return {
        "latents": torch.cat([it["latents"] for it in items], dim=2),
        "actions": torch.cat([it["actions"] for it in items], dim=2),
        "actions_mask": torch.cat([it["actions_mask"] for it in items], dim=2),
        "text_emb": torch.cat([it["text_emb"] for it in items], dim=0),
        "clip_frame_counts": [f for it in items for f in it["clip_frame_counts"]],
        "row_ids": [r for it in items for r in it["row_ids"]],
    }
