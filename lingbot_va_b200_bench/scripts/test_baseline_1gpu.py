#!/usr/bin/env python3
# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Fast 1-GPU self-verification for the refactored LingBot-VA B200 baseline:
1. Raw upstream Python-int window_size across 12 distinct random windows with default
   Dynamo cache_size_limit=8 (verifies SymInt promotion, 0 steady recompiles, no eager fallback).
2. Variable-length 3-episode packed isolation (F=[3, 5, 2], nonzero biases, padded tail;
   each episode has 512 text tokens = 4*128 so zero text padding is needed, and upstream
   _get_cross_mask_mod checks >= 0 on both seq_ids and text_seq_ids):
   - Perturbing episode 1 (latents, actions, text_emb, timesteps) -> exact 0.0 delta on
     episode 0 & 2 forward outputs and input gradients, and exact 0.0 grad on ep1.
   - Exact 0.0 gradient on padded tail tokens.
   - Parity vs running each episode individually.
3. Exact equality of clip_frame_counts=[4, 4] vs upstream B=2 equal-length forward_train.
4. Dynamic unpacked sequence lengths (pad_mode=mod128) with default cache_size_limit=8.
5. Packed sequences with varying episode counts E (varying text_len=512*E, fixed seq_len)
   under default cache_size_limit=8 (verifies SymInt promotion & 0 steady recompiles).
6. det_v1 schedule verification (reproducible, distinct across seeds, unpinned [4..64]).
"""
import os
import sys
import time

import torch

BENCH_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_ROOT not in sys.path:
    sys.path.insert(0, BENCH_ROOT)

from benchmark import metrics as bm
from benchmark import resolve_lingbot_va_root
from benchmark.det import det_v1_schedule

resolve_lingbot_va_root()
from modules.model import FlexAttnFunc, WanTransformer3DModel
from utils import get_mesh_id


def make_tiny_model(dev, num_layers=2, seed=0):
    torch.manual_seed(seed)
    m = WanTransformer3DModel(
        patch_size=[1, 2, 2], num_attention_heads=24, attention_head_dim=128,
        in_channels=48, out_channels=48, action_dim=30, text_dim=4096,
        freq_dim=256, ffn_dim=14336, num_layers=num_layers, cross_attn_norm=True,
        eps=1e-6, rope_max_seq_len=1024, pos_embed_seq_len=None, attn_mode="flex",
    ).to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "bias" in n:
                p.normal_(0, 0.05)
    m.train()
    return m


def make_ep(F_len, H, W, AH, AW, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ln = (torch.randn(1, 48, F_len, H, W, generator=g, dtype=torch.bfloat16) * 0.5).to(dev)
    lc = (torch.randn(1, 48, F_len, H, W, generator=g, dtype=torch.bfloat16) * 0.5).to(dev)
    an = (torch.randn(1, 30, F_len, AH, AW, generator=g, dtype=torch.bfloat16) * 0.3).to(dev)
    ac = (torch.randn(1, 30, F_len, AH, AW, generator=g, dtype=torch.bfloat16) * 0.3).to(dev)
    ts_l = torch.randint(10, 990, (1, F_len), generator=g).float().to(dev)
    cs_l = torch.randint(500, 990, (1, F_len), generator=g).float().to(dev)
    ts_a = torch.randint(10, 990, (1, F_len), generator=g).float().to(dev)
    cs_a = torch.zeros((1, F_len), device=dev, dtype=torch.float32)
    lg = get_mesh_id(F_len, H // 2, W // 2, t=0, f_w=1, f_shift=0, action=False).to(dev)[None]
    ag = get_mesh_id(F_len, AH, AW, t=1, f_w=1, f_shift=0, action=True).to(dev)[None]
    txt = (torch.randn(1, 512, 4096, generator=g, dtype=torch.bfloat16) * 0.2).to(dev)
    return dict(F=F_len, ln=ln, lc=lc, an=an, ac=ac, ts_l=ts_l, cs_l=cs_l, ts_a=ts_a, cs_a=cs_a, lg=lg, ag=ag, txt=txt)


def pack_eps(eps, cs=2, ws=8, target_seq_len=None, req_grad=False):
    ln = torch.cat([e["ln"] for e in eps], dim=2).detach().clone().requires_grad_(req_grad)
    lc = torch.cat([e["lc"] for e in eps], dim=2).detach().clone().requires_grad_(req_grad)
    an = torch.cat([e["an"] for e in eps], dim=2).detach().clone().requires_grad_(req_grad)
    ac = torch.cat([e["ac"] for e in eps], dim=2).detach().clone().requires_grad_(req_grad)
    txt = torch.cat([e["txt"] for e in eps], dim=0).detach().clone().requires_grad_(req_grad)
    inp = {
        "latent_dict": {
            "noisy_latents": ln, "latent": lc,
            "timesteps": torch.cat([e["ts_l"] for e in eps], dim=1),
            "cond_timesteps": torch.cat([e["cs_l"] for e in eps], dim=1),
            "grid_id": torch.cat([e["lg"] for e in eps], dim=2),
            "text_emb": txt,
        },
        "action_dict": {
            "noisy_latents": an, "latent": ac,
            "timesteps": torch.cat([e["ts_a"] for e in eps], dim=1),
            "cond_timesteps": torch.cat([e["cs_a"] for e in eps], dim=1),
            "grid_id": torch.cat([e["ag"] for e in eps], dim=2),
            "text_emb": txt,
        },
        "chunk_size": cs, "window_size": ws,
        "clip_frame_counts": [e["F"] for e in eps],
        "target_seq_len": target_seq_len,
    }
    return inp, (ln, lc, an, ac, txt)


def main():
    dev = torch.device("cuda:0")
    bm.raise_compile_metrics_limit()
    m = make_tiny_model(dev, num_layers=2)
    H, W, AH, AW, lpf, apf = 8, 16, 4, 1, 32, 4
    default_limit = torch._dynamo.config.cache_size_limit
    print(f"Default torch._dynamo.config.cache_size_limit={default_limit}", flush=True)

    print("\n=== 1. Raw upstream Python-int window_size (default cache_size_limit=8) ===", flush=True)
    torch._dynamo.reset()
    ep = make_ep(10, H, W, AH, AW, dev, seed=1)
    r0, _ = bm.compile_stats()
    r_after_wu = None
    dts = []
    wins = [det_v1_schedule(42, s)[1] for s in range(12)]
    for s, w in enumerate(wins):
        cs = det_v1_schedule(42, s)[0]
        inp, _ = pack_eps([ep], cs=cs, ws=w)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lo, ao = m(inp, train_mode=True)
        (lo.float().mean() + ao.float().mean()).backward()
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dts.append(round((time.perf_counter() - t0) * 1000, 1))
        if s == 2:
            r_after_wu, _ = bm.compile_stats()
    r1, gb = bm.compile_stats()
    ss_rc = (r1 or 0) - (r_after_wu or 0)
    print(f"  wins={wins} | total_rc={(r1 or 0)-(r0 or 0)} steady_rc={ss_rc} gb={gb} | dts_ms={dts}", flush=True)
    assert ss_rc == 0, f"Unexpected steady recompiles: {ss_rc}"

    print("\n=== 2. Variable-length 3-episode packed isolation + pad_grad==0 ===", flush=True)
    # Also confirm upstream _get_cross_mask_mod isolates -1 on both Q and KV
    _cm = FlexAttnFunc._get_cross_mask_mod(torch.tensor([0, 1, -1]), torch.tensor([0, 1, -1]))
    assert not bool(_cm(0, 0, 2, 2)) and not bool(_cm(0, 0, 0, 2)) and not bool(_cm(0, 0, 2, 0))
    fcs = [3, 5, 2]
    e0 = make_ep(3, H, W, AH, AW, dev, 10)
    e1 = make_ep(5, H, W, AH, AW, dev, 20)
    e2 = make_ep(2, H, W, AH, AW, dev, 30)
    e1_p = dict(
        e1,
        ln=torch.randn_like(e1["ln"]) * 50.0,
        lc=torch.randn_like(e1["lc"]) * 50.0,
        an=torch.randn_like(e1["an"]) * 50.0,
        ac=torch.randn_like(e1["ac"]) * 50.0,
        txt=torch.randn_like(e1["txt"]) * 50.0,
        ts_l=torch.full_like(e1["ts_l"], 999.0),
    )
    unpad_L = 2 * sum(fcs) * (lpf + apf)
    runs = []
    for eps in ([e0, e1, e2], [e0, e1_p, e2]):
        m.zero_grad(set_to_none=True)
        inp, tens = pack_eps(eps, cs=2, ws=4, target_seq_len=1024, req_grad=True)
        box = {}
        def _pre(mod, args):
            hs = args[0]; hs.retain_grad(); box["hs"] = hs; return args
        hk = m.blocks[0].register_forward_pre_hook(_pre)
        lo, ao = m(inp, train_mode=True)
        hk.remove()
        l_s0, l_s1 = 3 * lpf * 4, 5 * lpf * 4
        a_s0, a_s1 = 3 * apf, 5 * apf
        loss = (
            lo[:, :l_s0].float().pow(2).mean() + lo[:, l_s0 + l_s1:].float().pow(2).mean()
            + ao[:, :a_s0].float().pow(2).mean() + ao[:, a_s0 + a_s1:].float().pow(2).mean()
        )
        loss.backward()
        pad_g = float(box["hs"].grad[:, unpad_L:, :].abs().max().item())
        ep1_g = max(
            float(tens[0].grad[:, :, 3:8].abs().max().item()),
            float(tens[1].grad[:, :, 3:8].abs().max().item()),
            float(tens[2].grad[:, :, 3:8].abs().max().item()),
            float(tens[3].grad[:, :, 3:8].abs().max().item()),
            float(tens[4].grad[1].abs().max().item()),
        )
        runs.append((
            lo[:, :l_s0].detach().clone(), lo[:, l_s0 + l_s1:].detach().clone(),
            ao[:, :a_s0].detach().clone(), ao[:, a_s0 + a_s1:].detach().clone(),
            tens[0].grad[:, :, :3].clone(), tens[0].grad[:, :, 8:].clone(),
            tens[4].grad[0].clone(), tens[4].grad[2].clone(),
            pad_g, ep1_g,
        ))
    fwd_diff = max((runs[0][i] - runs[1][i]).abs().max().item() for i in range(4))
    bwd_diff = max((runs[0][i] - runs[1][i]).abs().max().item() for i in range(4, 8))
    print(f"  3-ep [3,5,2] pert ep1 (50x): fwd={fwd_diff:.1e} bwd={bwd_diff:.1e} ep1_g={runs[0][9]:.1e} pad_g={runs[0][8]:.1e}", flush=True)
    assert fwd_diff == 0.0 and bwd_diff == 0.0 and runs[0][8] == 0.0 and runs[0][9] == 0.0

    with torch.no_grad():
        lo_0, _ = m(pack_eps([e0], cs=2, ws=4)[0], train_mode=True)
        lo_2, _ = m(pack_eps([e2], cs=2, ws=4)[0], train_mode=True)
        rel0 = (runs[0][0].float() - lo_0.float()).norm().item() / lo_0.float().norm().item()
        rel2 = (runs[0][1].float() - lo_2.float()).norm().item() / lo_2.float().norm().item()
    print(f"  packed vs solo rel_L2: ep0={rel0:.2e} ep2={rel2:.2e}", flush=True)
    assert rel0 < 1e-2 and rel2 < 1e-2

    print("\n=== 3. Equal-length clip_frame_counts=[4,4] vs upstream B=2 ===", flush=True)
    ea, eb = make_ep(4, H, W, AH, AW, dev, 101), make_ep(4, H, W, AH, AW, dev, 102)
    inp_pk, _ = pack_eps([ea, eb], cs=2, ws=6)
    inp_up = {
        "latent_dict": {
            "noisy_latents": torch.cat([ea["ln"], eb["ln"]], dim=0),
            "latent": torch.cat([ea["lc"], eb["lc"]], dim=0),
            "timesteps": torch.cat([ea["ts_l"], eb["ts_l"]], dim=0),
            "cond_timesteps": torch.cat([ea["cs_l"], eb["cs_l"]], dim=0),
            "grid_id": torch.cat([ea["lg"], eb["lg"]], dim=0),
            "text_emb": torch.cat([ea["txt"], eb["txt"]], dim=0),
        },
        "action_dict": {
            "noisy_latents": torch.cat([ea["an"], eb["an"]], dim=0),
            "latent": torch.cat([ea["ac"], eb["ac"]], dim=0),
            "timesteps": torch.cat([ea["ts_a"], eb["ts_a"]], dim=0),
            "cond_timesteps": torch.cat([ea["cs_a"], eb["cs_a"]], dim=0),
            "grid_id": torch.cat([ea["ag"], eb["ag"]], dim=0),
            "text_emb": torch.cat([ea["txt"], eb["txt"]], dim=0),
        },
        "chunk_size": 2, "window_size": 6,
    }
    with torch.no_grad():
        lo_p, ao_p = m(inp_pk, train_mode=True)
        lo_u, ao_u = m(inp_up, train_mode=True)
        d_l = (lo_p.reshape_as(lo_u) - lo_u).abs().max().item()
        d_a = (ao_p.reshape_as(ao_u) - ao_u).abs().max().item()
    print(f"  [4,4] vs B=2 maxabs: lat={d_l:.1e} act={d_a:.1e}", flush=True)
    assert d_l == 0.0 and d_a == 0.0

    print("\n=== 4. Dynamic unpacked lengths (mod128, default cache_size_limit=8) ===", flush=True)
    torch._dynamo.reset()
    r0, _ = bm.compile_stats()
    r_wu = None
    dts = []
    for s, fl in enumerate([5, 12, 8, 19, 11, 25, 7, 16, 22, 14, 9, 21]):
        ep = make_ep(fl, H, W, AH, AW, dev, seed=200 + s)
        cs, ws = det_v1_schedule(42, s)
        inp, _ = pack_eps([ep], cs=cs, ws=ws)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        lo, ao = m(inp, train_mode=True)
        (lo.float().mean() + ao.float().mean()).backward()
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dts.append(round((time.perf_counter() - t0) * 1000, 1))
        if s == 2:
            r_wu, _ = bm.compile_stats()
    r1, gb = bm.compile_stats()
    ss_rc = (r1 or 0) - (r_wu or 0)
    print(f"  12 distinct lengths: total_rc={(r1 or 0)-(r0 or 0)} steady_rc={ss_rc} gb={gb} dts_ms={dts}", flush=True)
    assert ss_rc == 0, f"Unexpected steady recompiles on mod128: {ss_rc}"

    print("\n=== 5. Packed varying episode counts E (text_len=512*E, default cache_size_limit=8) ===", flush=True)
    torch._dynamo.reset()
    r0, _ = bm.compile_stats()
    r_wu = None
    dts = []
    for s, n_ep in enumerate([2, 5, 3, 7, 4, 6, 8, 2, 9, 3, 10, 5]):
        eps = [make_ep(1, H, W, AH, AW, dev, seed=400 + s * 20 + j) for j in range(n_ep)]
        cs, ws = det_v1_schedule(42, s)
        inp, _ = pack_eps(eps, cs=cs, ws=ws, target_seq_len=1024)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        lo, ao = m(inp, train_mode=True)
        (lo.float().mean() + ao.float().mean()).backward()
        m.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dts.append(round((time.perf_counter() - t0) * 1000, 1))
        if s == 2:
            r_wu, _ = bm.compile_stats()
    r1, gb = bm.compile_stats()
    ss_rc = (r1 or 0) - (r_wu or 0)
    print(f"  12 varying E (text_len=512*E): total_rc={(r1 or 0)-(r0 or 0)} steady_rc={ss_rc} gb={gb} dts_ms={dts}", flush=True)
    assert ss_rc == 0, f"Unexpected steady recompiles on varying E: {ss_rc}"

    print("\n=== 6. det_v1 schedule sanity ===", flush=True)
    s42a = [det_v1_schedule(42, i) for i in range(25)]
    s42b = [det_v1_schedule(42, i) for i in range(25)]
    s99 = [det_v1_schedule(99, i) for i in range(25)]
    assert s42a == s42b and s42a != s99
    assert len({w for _, w in s42a}) > 10 and len({c for c, _ in s42a}) == 4
    print(f"  det_v1 seed=42 first 10: {s42a[:10]} | distinct_w={len({w for _, w in s42a})} | PASS", flush=True)
    print("\nALL 1-GPU BASELINE SELF-CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
