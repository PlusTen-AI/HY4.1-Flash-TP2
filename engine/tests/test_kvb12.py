#!/usr/bin/env python3
"""test_kvb12.py — P2023 attn_kvb12 (W_UK) and P2060 attn_uv12 (W_UV): the 12-bit kv_b copies built from the
checkpoint's BF16 kv_b_proj (rank 0 of TP2: SWA layers' heads 0–31 of 64, DSA layers' 32 heads, W_UV heads 0–15) against
the bf16 base kernels — attn_q_absorb (32 heads), attn_out (SWA, 32 heads), attn_out_merge (DSA, 16 heads, M ≤ 16):
every output bitwise, and each kernel's µs a call inside a CUDA graph (8 layers back to back, distinct weights: L2-cold),
base / 12-bit interleaved. P380 (dec_pdl) on as served.

  python3 engine/tests/test_kvb12.py [--model /models] [--rows 1,6,16,28]      (dev container, one GPU)"""
import argparse
import json
import os
import statistics
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/models")
ap.add_argument("--rows", default="1,6,16,28")
ap.add_argument("--reps", type=int, default=21)
ap.add_argument("--log", default="/tmp/build-kvb12.log")
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
m = ext.load("kvb12", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log, ldflags=["-lcuda"])
print(f"[kvb12] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
dev, BF = "cuda", torch.bfloat16
SLAB = 16 * 512 + 32
g = torch.Generator(device=dev).manual_seed(20261229)
m.dec_step(True)
idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def tensor(name):
    with open(os.path.join(a.model, idx[name]), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))[name]
        assert h["dtype"] == "BF16"
        b0, b1 = h["data_offsets"]
        fh.seek(8 + n + b0)
        return np.frombuffer(fh.read(b1 - b0), dtype=np.uint16).reshape(h["shape"])


def layer(L, uvn):  # rank 0's 32 heads of layer L → (handle, keep-alive tensors)
    t = tensor(f"model.layers.{L}.self_attn.kv_b_proj.weight")
    kv = np.ascontiguousarray(t[:32 * 448])  # SWA: rank 0's slice (heads 0–31 of 64); DSA: all 32
    h = torch.from_numpy(kv.view(np.int16).copy())
    kvb = h.view(torch.bfloat16).view(32, 448, 512).to(dev)
    uk = kvb[:, :192, :].transpose(1, 2).contiguous()  # [32][512][192]
    uv = kvb[:, 192:, :].contiguous()                  # [32][256][512]
    hd = m.pack(h.contiguous(), uk.data_ptr(), uv.data_ptr(), 0, uvn)
    assert hd >= 0, f"layer {L}: over the exception limit"
    return hd, (uk, uv)


def rn(*s, sc=1.0):
    return (torch.randn(*s, device=dev, generator=g) * sc).to(BF)


def graph(fn):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr


def time_graphs(grs):
    for gr in grs:
        gr.replay()
    torch.cuda.synchronize()
    ts = [[] for _ in grs]
    for rd in range(a.reps):
        for j in range(len(grs)):
            k = (j + rd) % len(grs)
            s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record()
            grs[k].replay()
            e0.record()
            e0.synchronize()
            ts[k].append(s0.elapsed_time(e0) * 1e3)
    return [statistics.median(x) for x in ts]


SWA = [2, 3, 4, 6, 7, 8, 10, 11]
DSA = [1, 5, 9, 13, 17, 21, 25, 29]
sw = [layer(L, 32) for L in SWA]
ds = [layer(L, 16) for L in DSA]
print(f"[kvb12] packed {len(sw)} SWA + {len(ds)} DSA layers", flush=True)
nl = len(SWA)
bad = []
for M in (int(x) for x in a.rows.split(",")):
    rows = torch.tensor([[8192 + j, 0, 0, 8192, 8192 + M - 1] for j in range(M)], dtype=torch.int32, device=dev)
    q = rn(M, 32 * 256, sc=0.5)
    o = rn(M, 32 * 512, sc=0.3)
    gate = rn(M, 32 * 256)
    pa = torch.randn(M, SLAB, device=dev, generator=g)
    pb = torch.randn(M, SLAB, device=dev, generator=g)
    for p in (pa, pb):
        p[:, 16 * 512 + 16:] = p[:, 16 * 512 + 16:].abs() * 50 + 1
    sink = torch.randn(32, device=dev, generator=g)
    q576 = [torch.empty(M, 32, 576, dtype=BF, device=dev) for _ in range(nl)]
    y32 = [torch.empty(M, 32 * 256, dtype=BF, device=dev) for _ in range(nl)]
    y16 = [torch.empty(M, 16 * 256, dtype=BF, device=dev) for _ in range(nl)]
    chains = {
        "absorb": lambda: [m.absorb(h, q.data_ptr(), rows.data_ptr(), M, 1e4, q576[i].data_ptr()) for i, (h, _) in enumerate(sw)],
        "out": lambda: [m.out(h, 32, o.data_ptr(), gate.data_ptr(), M, y32[i].data_ptr()) for i, (h, _) in enumerate(sw)],
    }
    if M <= 16:
        chains["merge"] = lambda: [m.out_merge(h, pa.data_ptr(), pb.data_ptr(), sink.data_ptr(), gate.data_ptr(), M,
                                               y16[i].data_ptr()) for i, (h, _) in enumerate(ds)]
    outs = {"absorb": q576, "out": y32, "merge": y16}
    res, grs = {}, []
    for arm in (False, True):
        m.patch("attn_kvb12", arm), m.patch("attn_uv12", arm)
        for k, f in chains.items():
            gr = graph(f)
            gr.replay()
            torch.cuda.synchronize()
            res[(k, arm)] = [t.clone() for t in outs[k]]
            grs.append((k, arm, gr))
    t = time_graphs([x[2] for x in grs])
    tm = {(k, arm): v / nl for (k, arm, _), v in zip(grs, t)}
    parts = []
    for k in chains:
        same = all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(res[(k, False)], res[(k, True)]))
        if not same:
            bad.append(f"{k} M {M}")
        parts.append(f"{k} {'same' if same else 'DIFF'} {tm[(k, False)]:.1f} → {tm[(k, True)]:.1f}")
    print(f"[kvb12] M {M}: " + " · ".join(parts) + " µs a call (base → 12-bit)", flush=True)
m.patch("attn_kvb12", False), m.patch("attn_uv12", False)
print(f"[kvb12] {'all same' if not bad else 'DIFF: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
