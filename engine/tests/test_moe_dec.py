#!/usr/bin/env python3
"""test_moe_dec.py — the decode MoE block (layer.cc moe ops at ≤ 32 rows) on a few layers' checkpoint tensors (rank 0
of TP2: router, latent down / up, the shared expert's 768; the routed experts synthetic — their bytes, not values, set
the time), one GPU:
1. bits: each form against the base (P4896, P791, P790 off) at T = 1 / 5 / 8 / 32 on every layer — P4896 moe_topk_pdl,
   P791 lin_dec_w2 (the router on P114's kernel, two-warp CTAs) (logits, ids, w), P790 lin12_glu_dec (the shared
   expert's SiLU product a1 and its down output zs), all three together (every output); --set u1: the candidate forms
   (the router on P114's kernel at 1 / 2 warps, P790 at 4 / 2 warps).
2. µs (--time): the layers' block as one CUDA graph (L2 flushed before each replay; medians, arms interleaved over
   rounds): the full block with layer.cc's side streams (P755 / P757), the route / the shared expert knocked out
   (timing only: the experts on a precomputed routing / no shared partial), each alone, and each form in the block.

  python3 engine/tests/test_moe_dec.py [--model /models] [--layers 5,6,7,8] [--time]      (dev container on A)"""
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
ap.add_argument("--layers", default="5,6,7,8")
ap.add_argument("--rows", default="1,5,8,32")
ap.add_argument("--time", action="store_true")
ap.add_argument("--set", default="final", help="u1: knock-outs and the candidate forms; final: the new defaults")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--log", default="/tmp/build-moedec.log")
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
m = ext.load("moedec", ["src/kernels/moe/moe.cu", "src/kernels/linear/linear.cu", "src/kernels/misc/misc.cu",
                        "src/kernels/glue/glue.cu", "src/core/weights.cc", "src/model/patches.cc"], log=a.log)
print(f"[moedec] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
dev = torch.device("cuda")
E, H, LAT, IR = 512, 3072, 1536, 768
LAYERS = [int(x) for x in a.layers.split(",")]
ROWS = [int(x) for x in a.rows.split(",")]
BAD = []


def ok(name, cond, detail=""):
    print(f"[moedec] {name}: {'ok' if cond else 'FAIL'}{' · ' + detail if detail else ''}", flush=True)
    if not cond:
        BAD.append(name)


idx = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]


def tensor(name):
    with open(os.path.join(a.model, idx[name]), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))[name]
        b0, b1 = h["data_offsets"]
        fh.seek(8 + n + b0)
        raw = fh.read(b1 - b0)
    if h["dtype"] == "BF16":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.int16).reshape(h["shape"]).copy()).view(torch.bfloat16)
    assert h["dtype"] == "F32"
    return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(h["shape"]).copy())


g = torch.Generator(device=dev).manual_seed(20261230)
m.init(len(LAYERS))
bytes_ = {}
for L in LAYERS:
    p = f"model.layers.{L}.mlp."
    router = tensor(p + "gate.weight").contiguous()
    bias = tensor(p + "gate.e_score_correction_bias").to(dev).contiguous()
    ldown = tensor(p + "routed_expert_down_proj.weight").contiguous()
    lup = tensor(p + "routed_expert_up_proj.weight").contiguous()
    gate = tensor(p + "shared_experts.gate_proj.weight")[:IR].contiguous()  # rank 0's 768
    up = tensor(p + "shared_experts.up_proj.weight")[:IR].contiguous()
    down = tensor(p + "shared_experts.down_proj.weight")[:, :IR].contiguous()
    # synthetic experts in the checkpoint's packed form (rank slices): random codes, scales 2^-7
    sc = torch.tensor([0.0078125], dtype=torch.bfloat16).view(torch.int16).item()
    guw = torch.randint(0, 256, (E, 1536, 768), generator=g, device=dev, dtype=torch.uint8)
    dnw = torch.randint(0, 256, (E, 1536, 384), generator=g, device=dev, dtype=torch.uint8)
    gus = torch.full((E, 1536, 12), sc, dtype=torch.int16, device=dev)
    dns = torch.full((E, 1536, 6), sc, dtype=torch.int16, device=dev)
    ex = m.pack(guw, gus, dnw, dns)
    del guw, dnw, gus, dns
    li = m.add_layer(router, bias, ex, ldown, lup, gate, up, down)
    cp = m.copies(li)
    shp = [(E, H), (LAT, H), (H, LAT), (IR, H), (IR, H), (H, IR)]
    bytes_[L] = [n * k * (1.5 if c else 2.0) for (n, k), c in zip(shp, cp)]
    print(f"[moedec] layer {L}: 12-bit copies (router, ldown, lup, gate, up, down) {cp}", flush=True)
torch.cuda.synchronize()

X = (torch.randn(32, H, generator=g, device=dev)).to(torch.bfloat16).contiguous()


def outs(T):
    m.set_x(X[:T].contiguous())
    return [[t.clone() for t in m.run_layer(i, T)] for i in range(len(LAYERS))]


def same(x, y):
    return x.dtype == y.dtype and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


# ---- 1. bits ---------------------------------------------------------------------------------------------------------
NAMES = ("logits", "ids", "w", "a1", "zs", "xl")
NEW = ("moe_topk_pdl", "lin_dec_w2", "lin12_glu_dec")  # P4896, P791, P790: the base is all three off


def pset(**on):
    for n in NEW:
        m.set_patch(n, bool(on.get(n, False)))


FORMS = {  # name → (setup, reset, outputs compared); reset = the base (all three off)
    "P4896 moe_topk_pdl": (lambda: pset(moe_topk_pdl=1), pset, (0, 1, 2)),
    "P791 lin_dec_w2 (router)": (lambda: pset(lin_dec_w2=1), pset, (0, 1, 2)),
    "P790 lin12_glu_dec": (lambda: pset(lin12_glu_dec=1), pset, (3, 4)),
    "all three (P4896 + P791 + P790)": (lambda: pset(moe_topk_pdl=1, lin_dec_w2=1, lin12_glu_dec=1), pset,
                                        (0, 1, 2, 3, 4, 5)),
}
if a.set == "u1":
    FORMS = {
        "P4896 moe_topk_pdl": (lambda: pset(moe_topk_pdl=1), pset, (0, 1, 2)),
        "router P114 1 warp": (lambda: m.router_warps(1), lambda: m.router_warps(0), (0, 1, 2)),
        "router P114 2 warps": (lambda: m.router_warps(2), lambda: m.router_warps(0), (0, 1, 2)),
        "P790 lin12_glu_dec 4 warps": (lambda: (pset(lin12_glu_dec=1), m.glu_warps(4)),
                                       lambda: (pset(), m.glu_warps(0)), (3, 4)),
        "P790 lin12_glu_dec 2 warps": (lambda: (pset(lin12_glu_dec=1), m.glu_warps(2)),
                                       lambda: (pset(), m.glu_warps(0)), (3, 4)),
    }
pset()
for T in ROWS:
    base = outs(T)
    for name, (on, off, cmp) in FORMS.items():
        on()
        r = outs(T)
        off()
        bad = [f"L{LAYERS[i]}.{NAMES[j]}" for i in range(len(LAYERS)) for j in cmp if not same(base[i][j], r[i][j])]
        ok(f"1. {name} T={T} == base ({', '.join(NAMES[j] for j in cmp)}, {len(LAYERS)} layers)", not bad,
           ", ".join(bad))
    if T == ROWS[0]:
        ids = base[0][1]
        ok("1. ids sane", bool(((ids >= 0) & (ids < E)).all()) and all(len(set(r_)) == 16 for r_ in ids.tolist()))
    # the precomputed routing for the route knock-out arms (the defaults' ids / w at this T)
    if a.time:
        for i in range(len(LAYERS)):
            m.set_routing(i, base[i][1], base[i][2])
        base_T = base
    if a.time:
        # ---- 2. µs (graph, L2 flushed) at this T -----------------------------------------------------------------
        FULL, R, S, D, EX, U, SIDE = 63, 1, 2, 4, 8, 16, 32
        if a.set == "u1":
            arms = {
                "block": (FULL, None),
                "block −route": (FULL & ~R, None),
                "block −shared": (FULL & ~S, None),
                "block −route −shared": (FULL & ~(R | S), None),
                "route alone": (R, None),
                "shared alone": (S, None),
                "ldown alone": (D, None),
                "block P4896": (FULL, "P4896 moe_topk_pdl"),
                "block router 1w": (FULL, "router P114 1 warp"),
                "block router 2w": (FULL, "router P114 2 warps"),
                "block P790 4w": (FULL, "P790 lin12_glu_dec 4 warps"),
                "block P790 2w": (FULL, "P790 lin12_glu_dec 2 warps"),
                "route alone P4896": (R, "P4896 moe_topk_pdl"),
                "route alone 1w": (R, "router P114 1 warp"),
                "route alone 2w": (R, "router P114 2 warps"),
                "shared alone P790 4w": (S, "P790 lin12_glu_dec 4 warps"),
                "shared alone P790 2w": (S, "P790 lin12_glu_dec 2 warps"),
            }
        else:  # final: the three new defaults together against the base (each form's own µs: u1)
            arms = {
                "block base": (FULL, None),
                "block all three": (FULL, "all three (P4896 + P791 + P790)"),
                "route alone base": (R, None),
                "route alone all three": (R, "all three (P4896 + P791 + P790)"),
                "shared alone base": (S, None),
                "shared alone all three": (S, "all three (P4896 + P791 + P790)"),
            }
        res = {k: [] for k in arms}
        torch.cuda.synchronize()
        for _ in range(a.rounds):
            for k, (fl, form) in arms.items():
                if form:
                    FORMS[form][0]()
                res[k].append(m.region_us(T, fl, a.reps))
                if form:
                    FORMS[form][1]()
        nl = len(LAYERS)
        fl_r = statistics.mean(b[0] for b in bytes_.values()) / 237e3   # µs a layer at 237 GB/s
        fl_s = statistics.mean(sum(b[3:6]) for b in bytes_.values()) / 237e3
        fl_d = statistics.mean(b[1] for b in bytes_.values()) / 237e3
        print(f"[moedec] t T={T} (µs a layer, {nl} layers a graph, median of {a.rounds} rounds × {a.reps}; byte floors "
              f"route {fl_r:.1f} · shared {fl_s:.1f} · ldown {fl_d:.1f}):", flush=True)
        for k, v in res.items():
            print(f"[moedec]   {k:24s} {statistics.median(v) / nl:8.2f}   (rounds {' '.join(f'{x / nl:.2f}' for x in v)})",
                  flush=True)

print(f"[moedec] {'ALL OK' if not BAD else 'FAILED: ' + ', '.join(BAD)}", flush=True)
sys.exit(1 if BAD else 0)
