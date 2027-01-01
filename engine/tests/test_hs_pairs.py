#!/usr/bin/env python3
"""test_hs_pairs.py — P4898 hs_pairs (P4803 fixed-position groups): attn_core_hs over item-table pairs of positions
2j, 2j + 1 (one sequence), one GPU, rank 0's 16 heads, 8,192-row calls @0 and @122,880 (kv rows random, lists
IndexPool-shaped: groups of 4 + the open group; keep: the share of the previous row's groups kept — 0.9, and 0.5: the
neighbour overlap of real text at 120K, work-hy41-short §9).
  bits: pieces of 1 / 17 / 64 / 65 / 300 rows from even positions read alone (their own pair table) = the same rows of
        one call over [0, piece end) — the prompt read cold — bitwise (pairs by position: even cuts split none)
  ms:   the pair form vs today's three-row union and the per-row form (median, interleaved) — decides P4898's speed
  HY41_NODE=B tools/agent.sh hsp --gpu python3 engine/tests/test_hs_pairs.py"""
import argparse
import os
import statistics
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--log", default="/tmp/build-hsgrp.log")
a = ap.parse_args()
m = ext.load("hsgrp", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log)
print(f"[hsp] built (log {a.log})", flush=True)
dev, BF = "cuda", torch.bfloat16
KR, LD, NR = 576, 2048, 8192
g = torch.Generator(device=dev).manual_seed(20270101)
rng = np.random.default_rng(20270101)
bad = []


def P(t):
    return t.data_ptr() if t is not None else 0


def lists(p0, n, keep):
    out = np.full((n, LD), -1, dtype=np.int32)
    prev = None
    for i in range(n):
        p = p0 + i
        if p < 2048:
            out[i, :p + 1] = np.arange(p + 1)
            continue
        U = p // 4
        if prev is not None:
            kp = prev[(rng.random(len(prev)) < keep) & (prev < U)]
            need = 511 - len(kp)
            new = np.setdiff1d(rng.choice(U, need + 64, replace=False), kp)[:need]
            while len(new) < need:
                new = np.setdiff1d(np.union1d(new, rng.choice(U, need, replace=False)), kp)[:need]
            gs = np.sort(np.concatenate([kp, new]))
        else:
            gs = np.sort(rng.choice(U, 511, replace=False))
        prev = gs
        idx = np.concatenate([(gs[:, None] * 4 + np.arange(4)).ravel(), np.arange(4 * U, p + 1)])
        out[i, :len(idx)] = idx
    return torch.from_numpy(out).to(dev)


def rows_of(p0, n):
    pos = torch.arange(p0, p0 + n, dtype=torch.int32)
    return torch.stack([pos, torch.zeros_like(pos), torch.zeros_like(pos), torch.full_like(pos, p0),
                        torch.full_like(pos, p0 + n - 1)], 1).contiguous().to(dev)


PT = {}


def pairs(p0, n):  # (cached: built once a call shape)
    if (p0, n) not in PT:
        PT[(p0, n)] = pairs_(p0, n)
    return PT[(p0, n)]


def pairs_(p0, n):  # the engine's table: rows of positions 2j, 2j + 1 both in the call, else alone
    it, i = [], 0
    while i < n:
        if (p0 + i) % 2 == 0 and i + 1 < n:
            it.append((i, i + 1))
            i += 2
        else:
            it.append((i, -1))
            i += 1
    return torch.tensor(it, dtype=torch.int32, device=dev).contiguous(), len(it)


ws = torch.zeros(m.hs_ws(3 * NR) // 4 + 1, dtype=torch.int32, device=dev)
for p0 in (0, 122880):
    for keep in (0.9, 0.5):
        tag = f"@{p0 // 1024}K keep {keep}" if p0 else f"@0 keep {keep}"
        ctx = p0 + NR
        q = (torch.randn(NR, 32, KR, device=dev, generator=g) * 0.15).to(BF)
        q[::7] *= 12
        kvf = (torch.randn(ctx, KR, device=dev, generator=g) * 0.7).to(BF)
        t = torch.arange(ctx, device=dev)
        crows = (ctx + 511) // 512 * 256
        caches = []
        for rk in (0, 1):
            c = torch.zeros(crows, KR, dtype=BF, device=dev)
            sel = ((t >> 8) & 1) == rk
            c[((t[sel] >> 9) << 8) + (t[sel] & 255)] = kvf[sel]
            caches.append(c)
        lst = lists(p0, NR, keep)
        sink = torch.randn(32, device=dev, generator=g)

        def call(a0, n, out, form):  # form: pairs / union (three rows) / rows (P4968)
            m.patch("hs_rows", form == "rows")
            tb, ni = pairs(p0 + a0, n) if form == "pairs" else (None, 0)
            m.core_hs(P(q[a0:]), P(sink), P(lst[a0:]), LD, P(kvf[p0 + a0:]), p0 + a0, P(caches[1]),
                      P(RW[(a0, n)] if (a0, n) in RW else RW.setdefault((a0, n), rows_of(p0 + a0, n))), n, P(caches[0]), crows, 0, P(out), P(ws), P(tb), ni)

        RW = {}
        full = {f: torch.empty(NR, 16, 512, dtype=BF, device=dev) for f in ("pairs", "union", "rows")}
        for f in full:
            call(0, NR, full[f], f)
        torch.cuda.synchronize()
        for a0, n in ((4096, 1), (5000, 17), (6000, 64), (7000, 65), (3000, 300)):
            # the same prompt ending at a0 + n read cold (one call over [0, a0 + n)) and warm (the piece alone): its
            # last pair cut by the prompt's end in both (every other cut even: CKPT_ALIGN 2)
            ref = torch.empty(a0 + n, 16, 512, dtype=BF, device=dev)
            call(0, a0 + n, ref, "pairs")
            o = torch.empty(n, 16, 512, dtype=BF, device=dev)
            o.view(torch.uint8).fill_(0xA5)
            call(a0, n, o, "pairs")
            torch.cuda.synchronize()
            same = torch.equal(o.view(torch.int16), ref[a0:a0 + n].view(torch.int16))
            print(f"[hsp] pairs {tag} piece {n:>3} rows @+{a0}: {'same as the cold read' if same else 'DIFFERENT'}",
                  flush=True)
            if not same:
                bad.append(f"{tag} {n}")
        d = (full["pairs"].float() - full["union"].float()).abs().max() / full["union"].float().abs().max()
        if torch.isnan(full["pairs"].float()).any().item():
            bad.append(f"{tag} NaN")
        tb, ni = pairs(p0, NR)
        rw = rows_of(p0, NR)
        arms = {f: (lambda f=f: call(0, NR, full[f], f)) for f in ("pairs", "union", "rows")}
        tm = {k: [] for k in arms}
        for f in arms.values():
            f(), f()
        torch.cuda.synchronize()
        for _ in range(a.reps):
            for k, f in arms.items():
                s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s0.record()
                f()
                e0.record()
                e0.synchronize()
                tm[k].append(s0.elapsed_time(e0))
        md = {k: statistics.median(v) for k, v in tm.items()}
        print(f"[hsp] {tag} ms (8192 rows, median of {a.reps}; tables built before): pairs "
              f"{md['pairs']:.3f} · three-row union {md['union']:.3f} · per-row {md['rows']:.3f} · pairs vs union max "
              f"|Δ| / max |o| {d:.2e}", flush=True)
        m.patch("hs_rows", False)
        del q, kvf, caches, lst, full
        torch.cuda.empty_cache()
print(f"[hsp] {'ok' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
