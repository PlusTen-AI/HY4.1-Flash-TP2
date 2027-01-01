#!/usr/bin/env python3
"""test_attn_pf.py — the prefill attention core (attn_core, M ≥ 65 outside a decode step: P2025's prefill rule) at the
engine's 8K-chunk shapes, rank-0 view of TP2 on one GPU, synthetic tensors (no checkpoint): SWA final (32 heads, ring
520 + the chunk's rows) and DSA partial (32 heads, position split rank 0 / 1, IndexPool-shaped lists of 2048 global
positions, at 128K 90 % of a row's groups kept from the previous row), 8192 rows from position 0 and from 131072, and
attn_merge2 of 8192 rows. Builds the common tests/bind/latent.cpp against this tree (attn.cu).

  --patch <variants>  every case with the defaults, then each variant (';' between variants, ',' between the patches
                   of one; "-name" turns that patch off — write --patch=-name…), in one module: each variant's outputs bitwise against off (`same` / `DIFF`) and the
                   ms of every arm, the arms interleaved call by call (median of --reps rounds after 2)
  --diag           no patch: the current path's ms per case, plus DSA rows with 16 / 128 own keys (the per-row cost)
  python3 engine/tests/test_attn_pf.py --patch <name>      (dev container, one GPU)"""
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
ap.add_argument("--patch", default="", help="variants: ';' between them, ',' between the patches of one")
ap.add_argument("--diag", action="store_true")
ap.add_argument("--hs", action="store_true", help="P4803 dsa_hsplit: attn_core_hs (each rank its 16 heads over every "
                "listed key) against the position split (two ranks' partials + merge2) and an fp32 reference on sampled "
                "rows, @0 and @8K; ms of each rank's form; with --patch: each variant's hs outputs (both ranks) bitwise "
                "against the defaults' and the ms of rank 0's hs core per arm (interleaved) instead")
ap.add_argument("--hs-rows", action="store_true", help="P4968 hs_rows: attn_core_hs per row (each row its own key "
                "stream) vs the union form at @0 and @120K (8192 rows): pieces of 1 / 17 / 64 / 65 / 300 rows read alone "
                "(their own start as kp0, and kp0 −1) bitwise = the same rows of the whole call; rank 0's ms of the "
                "per-row form, the union form and the position split (core + merge2)")
ap.add_argument("--at", default="0,131072", help="the cases' first positions (SWA / DSA part; --hs: always 0, 8192)")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--log", default="/tmp/build-attn-pf.log")
ap.add_argument("--only", default="", help="comma list of case-name substrings")
ap.add_argument("--build", action="store_true", help="compile only")
a = ap.parse_args()
ext.FLAGS.append("-Xptxas=-v")  # register / spill counts in the build log
m = ext.load("latent", ["src/kernels/attn/attn.cu", "src/model/patches.cc"], log=a.log)
print(f"[attn_pf] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
dev = "cuda"
BF = torch.bfloat16
KR, LD, SLAB, RING, NR = 576, 2048, 16 * 512 + 32, 520, 8192
g = torch.Generator(device=dev).manual_seed(20261226)
rng = np.random.default_rng(20261226)
bad = []


def P(t):
    return t.data_ptr() if t is not None else 0


def randn(*s, sc=1.0):
    return (torch.randn(*s, device=dev, generator=g) * sc).to(BF)


def rows_of(p0, n):  # AttnRow (pos, slot, r0, p0, pend): one sequence, the chunk's rows from p0
    pos = torch.arange(p0, p0 + n, dtype=torch.int32)
    t = torch.stack([pos, torch.zeros_like(pos), torch.zeros_like(pos), torch.full_like(pos, p0),
                     torch.full_like(pos, p0 + n - 1)], 1)
    return t.contiguous().to(dev)


def dsa_lists(p0, n, keep):
    """IndexPool-shaped lists: position p < 2048 every position ≤ p; else 511 groups of 4 (sorted) + the open group;
    keep: that fraction of the previous row's groups kept (neighbour-correlated selections)"""
    out = np.full((n, LD), -1, dtype=np.int32)
    prev = None
    for i in range(n):
        p = p0 + i
        if p < 2048:
            out[i, :p + 1] = np.arange(p + 1)
            continue
        U = p // 4
        if prev is not None and keep > 0:
            kp = prev[(rng.random(len(prev)) < keep) & (prev < U)]
            need = 511 - len(kp)
            new = np.setdiff1d(rng.choice(U, need + 64, replace=False), kp)[:need]
            while len(new) < need:
                new = np.setdiff1d(np.union1d(new, rng.choice(U, need, replace=False)), kp)[:need]
            gsel = np.sort(np.concatenate([kp, new]))
        else:
            gsel = np.sort(rng.choice(U, 511, replace=False))
        prev = gsel
        idx = np.concatenate([(gsel[:, None] * 4 + np.arange(4)).ravel(), np.arange(4 * U, p + 1)])
        out[i, :len(idx)] = idx
    return torch.from_numpy(out).to(dev)


def own_lists(n, k, ctx, rank=0):
    """k entries of rank `rank`'s positions a row (diag: the per-row cost), the rest −1"""
    t = torch.arange(ctx, dtype=torch.int32)
    own = t[((t >> 8) & 1) == rank]
    out = torch.full((n, LD), -1, dtype=torch.int32)
    for i in range(n):
        out[i, :k] = own[torch.randint(0, len(own), (k,))].sort().values
    return out.to(dev)


def ms(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def case(name, outs, call):
    if a.only and not any(x in name for x in a.only.split(",")):
        return
    if a.diag:
        call()
        torch.cuda.synchronize()
        print(f"[attn_pf] {name:<40} current {ms(call):.3f} ms", flush=True)
        return
    def setp(names, on):  # "-name": that patch off in the variant (back on after)
        for n in names:
            if n.startswith("-"):
                m.patch(n[1:], not on)
            else:
                m.patch(n, on)

    def run(names):
        setp(names, True)
        for t in outs:
            t.view(torch.uint8).fill_(0xA5)
        call()
        torch.cuda.synchronize()
        setp(names, False)
        return [t.clone() for t in outs]

    ref = run([])
    marks = []
    for v in VARIANTS:
        got = run(v)
        same = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(ref, got))
        nan = any(torch.isnan(x.float()).any().item() for x in got)
        marks.append(("same" if same else "DIFF") + (" (NaN)" if nan else ""))
        if not same:
            bad.append(f"{name} {'+'.join(v)}")
        del got
    del ref
    # ms: the arms (off + the variants) interleaved call by call, the order rotated a round (one run on a shared node:
    # the arms see the same drift); median a arm
    arms = [[]] + VARIANTS
    ts = [[] for _ in arms]
    for _ in range(2):
        for v in arms:
            setp(v, True), call(), setp(v, False)
    torch.cuda.synchronize()
    for rd in range(a.reps):
        for j in range(len(arms)):
            k = (j + rd) % len(arms)
            setp(arms[k], True)
            s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s0.record()
            call()
            e0.record()
            e0.synchronize()
            setp(arms[k], False)
            ts[k].append(s0.elapsed_time(e0))
    med = [statistics.median(x) for x in ts]
    print(f"[attn_pf] {name:<26} off {med[0]:.3f} ms · " + " · ".join(
        f"[{'+'.join(v)}] {mk} {t:.3f} ms ({(t / med[0] - 1) * 100:+.1f} %)" for v, mk, t in zip(VARIANTS, marks, med[1:])),
        flush=True)


VARIANTS = [v.split(",") for v in a.patch.split(";") if v]
m.dec_step(False)


def setp_v(names, on):  # (case's setp, for the hs variants)
    for n in names:
        if n.startswith("-"):
            m.patch(n[1:], not on)
        else:
            m.patch(n, on)


def hs_test():
    """P4803: rank r's heads 16r … 16r + 15 by attn_core_hs vs merge2(rank 0's, rank 1's partials) of the position split;
    both vs fp32 (torch) on 96 sampled rows: max |Δ| over max |o| — the gate judges the model; this shows the forms agree
    to the bf16-P level and neither is the farther one"""
    ws2 = torch.zeros(m.ws_bytes(NR, 32, 2304) // 4 + 1, device=dev)
    for p0 in (0, 8192):
        tag = f"@{p0 // 1024}K" if p0 else "@0"
        ctx = p0 + NR
        q = randn(NR, 32, KR, sc=0.15)
        q[::7] *= 12
        kvf = randn(ctx, KR, sc=0.7)  # every position's key row
        t = torch.arange(ctx, device=dev)
        crows = (ctx + 511) // 512 * 256
        caches = []
        for rk in (0, 1):  # split 2: position t on rank (t >> 8) & 1 at local row (t >> 9)·256 + (t & 255)
            c = torch.zeros(crows, KR, dtype=BF, device=dev)
            sel = ((t >> 8) & 1) == rk
            c[((t[sel] >> 9) << 8) + (t[sel] & 255)] = kvf[sel]
            caches.append(c)
        krow = kvf[p0:].contiguous()
        lst = dsa_lists(p0, NR, 0.9)
        rows = rows_of(p0, NR)
        sink = torch.randn(32, device=dev, generator=g)
        part = [torch.empty(2, NR, SLAB, device=dev) for _ in (0, 1)]
        call_p = [lambda rk=rk: m.core(P(q), 32, 0, 32, P(sink), P(lst), LD, 0, P(rows), NR, P(caches[rk]), crows, 0, 2,
                                       rk, 0, 0, P(part[rk]), P(ws2), False) for rk in (0, 1)]
        for f in call_p:
            f()
        oref = [torch.empty(NR, 16, 512, dtype=BF, device=dev) for _ in (0, 1)]
        call_m = [lambda h=h: m.merge2(P(part[0][h]), P(part[1][h]), P(sink[16 * h:]), NR, P(oref[h]), 0) for h in (0, 1)]
        for f in call_m:
            f()
        cnt = torch.zeros(m.hs_ws(NR) // 4, dtype=torch.int32, device=dev)  # (attn_core_hs's union records)
        ohs = [torch.empty(NR, 16, 512, dtype=BF, device=dev) for _ in (0, 1)]
        call_h = [lambda rk=rk: m.core_hs(P(q), 32, 16 * rk, P(sink[16 * rk:]), P(lst), LD, P(krow), p0,
                                          P(caches[1 - rk]), P(rows), NR, P(caches[rk]), crows, rk, P(ohs[rk]), P(cnt),
                                          False) for rk in (0, 1)]
        for f in call_h:
            f()
        torch.cuda.synchronize()
        if VARIANTS:  # each variant's hs outputs (both ranks) bitwise vs the defaults', rank 0's hs core ms per arm
            case(f"DSA hs rank 0 {tag}", [ohs[0]], call_h[0])
            hr1 = ohs[1].clone()
            for v in VARIANTS:
                setp_v(v, True)
                ohs[1].view(torch.uint8).fill_(0xA5)
                call_h[1]()
                torch.cuda.synchronize()
                setp_v(v, False)
                same = torch.equal(ohs[1].view(torch.uint8), hr1.view(torch.uint8))
                print(f"[attn_pf] DSA hs rank 1 {tag} [{'+'.join(v)}] {'same' if same else 'DIFF'}", flush=True)
                if not same:
                    bad.append(f"hs rank 1 {tag} {'+'.join(v)}")
            del q, kvf, caches, krow, lst, part, oref, ohs, hr1
            torch.cuda.empty_cache()
            continue
        # fp32 reference rows (keys: the list's valid entries; scores · 1/16, the sink in the denominator)
        smp = torch.linspace(0, NR - 1, 96).long().tolist()
        e_hs, e_ps, e_x = 0.0, 0.0, 0.0
        for i in smp:
            li = lst[i]
            li = li[li >= 0].long()
            k = kvf[li].float()
            sc = (q[i].float() @ k.T) * 0.0625
            mx = torch.maximum(sc.max(1).values, sink)
            e = torch.exp(sc - mx[:, None])
            den = e.sum(1) + torch.exp(sink - mx)
            o = (e @ k[:, :512]) / den[:, None]  # [32][512]
            for rk in (0, 1):
                ref = o[16 * rk:16 * rk + 16]
                sc_ = ref.abs().max().item()
                e_hs = max(e_hs, (ohs[rk][i].float() - ref).abs().max().item() / sc_)
                e_ps = max(e_ps, (oref[rk][i].float() - ref).abs().max().item() / sc_)
        for rk in (0, 1):
            d = (ohs[rk].float() - oref[rk].float()).abs()
            e_x = max(e_x, (d.max() / oref[rk].float().abs().max()).item())
            if torch.isnan(ohs[rk].float()).any().item():
                bad.append(f"hs {tag} rank {rk} NaN")
        print(f"[attn_pf] hs {tag}: max |Δ| / max |o| — hs vs split {e_x:.2e} · vs fp32 (96 rows): hs {e_hs:.2e}, "
              f"split {e_ps:.2e}", flush=True)
        if e_hs > 4 * max(e_ps, 1e-3):
            bad.append(f"hs {tag}: farther from fp32 than the split ({e_hs:.2e} vs {e_ps:.2e})")
        # ms (interleaved rounds, median): a rank's position-split work (its core + one merge2) vs its head-split core
        tp, th = [], []
        for _ in range(2):
            call_p[0](), call_m[0](), call_h[0]()
        torch.cuda.synchronize()
        for _ in range(a.reps):
            for arm, out in ((lambda: (call_p[0](), call_m[0]()), tp), (call_h[0], th)):
                s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s0.record()
                arm()
                e0.record()
                e0.synchronize()
                out.append(s0.elapsed_time(e0))
        mp, mh = statistics.median(tp), statistics.median(th)
        print(f"[attn_pf] hs {tag} rank 0 ms: split core + merge2 {mp:.3f} · hs core {mh:.3f} ({(mh / mp - 1) * 100:+.1f} %)",
              flush=True)
        del q, kvf, caches, krow, lst, part, oref, ohs
        torch.cuda.empty_cache()
    print(f"[attn_pf] hs {'ok' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
    sys.exit(1 if bad else 0)


def hs_rows_test():
    ws2 = torch.zeros(m.ws_bytes(NR, 32, 2304) // 4 + 1, device=dev)
    PIECES = [(4097, 1), (5000, 17), (6001, 64), (7000, 65), (3001, 300)]
    for p0 in (0, 122880):
        tag = f"@{p0 // 1024}K" if p0 else "@0"
        ctx = p0 + NR
        q = randn(NR, 32, KR, sc=0.15)
        q[::7] *= 12
        kvf = randn(ctx, KR, sc=0.7)
        t = torch.arange(ctx, device=dev)
        crows = (ctx + 511) // 512 * 256
        caches = []
        for rk in (0, 1):
            c = torch.zeros(crows, KR, dtype=BF, device=dev)
            sel = ((t >> 8) & 1) == rk
            c[((t[sel] >> 9) << 8) + (t[sel] & 255)] = kvf[sel]
            caches.append(c)
        lst = dsa_lists(p0, NR, 0.9)
        rows = rows_of(p0, NR)
        sink = torch.randn(32, device=dev, generator=g)
        cnt = torch.zeros(m.hs_ws(NR) // 4, dtype=torch.int32, device=dev)

        def hs(a0, n, kp0, out, pr):
            m.patch("hs_rows", pr)
            rw = rows_of(p0 + a0, n) if a0 else rows
            m.core_hs(P(q[a0:]), 32, 0, P(sink), P(lst[a0:]), LD, P(kvf[p0 + a0:]), kp0, P(caches[1]), P(rw), n,
                      P(caches[0]), crows, 0, P(out), P(cnt), False)

        full = {pr: torch.empty(NR, 16, 512, dtype=BF, device=dev) for pr in (True, False)}
        for pr in (True, False):
            hs(0, NR, p0, full[pr], pr)
        torch.cuda.synchronize()
        for pr in (True, False):
            for a0, n in PIECES:
                for kp in ((p0 + a0), -1) if pr else ((p0 + a0),):
                    o = torch.empty(n, 16, 512, dtype=BF, device=dev)
                    o.view(torch.uint8).fill_(0xA5)
                    hs(a0, n, kp, o, pr)
                    torch.cuda.synchronize()
                    same = torch.equal(o.view(torch.int16), full[pr][a0:a0 + n].view(torch.int16))
                    nm = f"hs {'per-row' if pr else 'union'} {tag} piece {n:>3} rows @+{a0} kp0 {kp}"
                    print(f"[attn_pf] {nm}: {'same as the whole call' if same else 'DIFFERENT'}", flush=True)
                    if pr and not same:
                        bad.append(nm)
        if torch.isnan(full[True].float()).any().item():
            bad.append(f"per-row {tag} NaN")
        d = (full[True].float() - full[False].float()).abs().max() / full[False].float().abs().max()
        part = torch.empty(2, NR, SLAB, device=dev)
        oref = torch.empty(NR, 16, 512, dtype=BF, device=dev)
        arms = {"per-row": lambda: hs(0, NR, p0, full[True], True), "union": lambda: hs(0, NR, p0, full[False], False),
                "split core + merge2": lambda: (m.core(P(q), 32, 0, 32, P(sink), P(lst), LD, 0, P(rows), NR, P(caches[0]),
                                                       crows, 0, 2, 0, 0, 0, P(part), P(ws2), False),
                                                m.merge2(P(part[0]), P(part[0]), P(sink), NR, P(oref), 0))}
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
        print(f"[attn_pf] hs-rows {tag} rank 0 ms (8192 rows, median of {a.reps}): " +
              " · ".join(f"{k} {v:.3f}" for k, v in md.items()) + f" · per-row vs union max |Δ| / max |o| {d:.2e}",
              flush=True)
        m.patch("hs_rows", True)
        del q, kvf, caches, lst, part, oref, full
        torch.cuda.empty_cache()
    print(f"[attn_pf] hs-rows {'ok' if not bad else 'FAIL: ' + ', '.join(bad)}", flush=True)
    sys.exit(1 if bad else 0)


if a.hs_rows:
    hs_rows_test()
if a.hs:
    hs_test()
ws = torch.zeros(m.ws_bytes(NR, 32, 2304) // 4 + 1, device=dev)
for p0 in [int(x) for x in a.at.split(",")]:
    tag = f"@{p0 // 1024}K" if p0 else "@0"
    q = randn(NR, 32, KR, sc=0.15)
    q[::7] *= 12  # spiky rows: tile maxima far apart (the ref = mn branch)
    # SWA: final with the sink; keys of positions ≥ p0 from the chunk's rows, older ones from the ring
    krow = randn(NR, KR, sc=0.7)
    ring = randn(RING, KR, sc=0.7)
    sink = torch.randn(32, device=dev, generator=g)
    rows = rows_of(p0, NR)
    o = torch.empty(NR, 32, 512, dtype=BF, device=dev)
    case(f"SWA final {tag}", [o], lambda: m.core(P(q), 32, 0, 32, P(sink), 0, 0, P(krow), P(rows), NR, P(ring), RING,
                                                 RING, 1, 0, P(o), 0, 0, P(ws), False))
    if not a.diag:
        o32 = torch.empty(NR, 32, 512, device=dev)
        case(f"SWA final exact_p {tag}", [o, o32], lambda: m.core(P(q), 32, 0, 32, P(sink), 0, 0, P(krow), P(rows), NR,
                                                                  P(ring), RING, RING, 1, 0, P(o), P(o32), 0, P(ws), True))
        del o32
    del krow, ring
    # DSA: partials of this rank's positions (all 32 heads); cache rows of the split (256-position pages alternate)
    ctx = p0 + NR
    crows = (ctx + 511) // 512 * 256
    kv = randn(crows, KR, sc=0.7)
    lst = dsa_lists(p0, NR, 0.9 if p0 else 0.0)
    part = torch.empty(2, NR, SLAB, device=dev)
    for rk in ((0, 1) if not a.diag else (0,)):
        case(f"DSA part rank {rk} {tag}", [part], lambda: m.core(P(q), 32, 0, 32, P(sink), P(lst), LD, 0, P(rows), NR,
                                                                  P(kv), crows, 0, 2, rk, 0, 0, P(part), P(ws), False))
    if a.diag and p0:
        for k in (16, 128):
            ol = own_lists(NR, k, ctx)
            case(f"DSA part {k} own keys/row {tag}", [part], lambda: m.core(P(q), 32, 0, 32, P(sink), P(ol), LD, 0,
                                                                             P(rows), NR, P(kv), crows, 0, 2, 0, 0, 0,
                                                                             P(part), P(ws), False))
            del ol
    del kv, lst, part, q
    torch.cuda.empty_cache()

if not a.diag:  # SWA rows of two sequences (slots 0 / 1, from 0 and from 700) and a row count off the 48-row blocks
    M2, R1 = NR - 5, 4000
    pos = torch.cat([torch.arange(R1), 700 + torch.arange(M2 - R1)]).to(torch.int32)
    seq = torch.cat([torch.zeros(R1), torch.ones(M2 - R1)]).to(torch.int32)
    rows2 = torch.stack([pos, seq, seq * R1, seq * 700, torch.where(seq == 0, R1 - 1, 700 + M2 - R1 - 1).to(torch.int32)],
                        1).contiguous().to(dev)
    q = randn(M2, 32, KR, sc=0.15)
    q[::7] *= 12
    krow, ring = randn(M2, KR, sc=0.7), randn(2 * RING, KR, sc=0.7)
    sink = torch.randn(32, device=dev, generator=g)
    o = torch.empty(M2, 32, 512, dtype=BF, device=dev)
    case("SWA final 2 seqs + tail", [o], lambda: m.core(P(q), 32, 0, 32, P(sink), 0, 0, P(krow), P(rows2), M2, P(ring),
                                                        RING, RING, 1, 0, P(o), 0, 0, P(ws), False))
    del q, krow, ring, o

pa, pb = torch.randn(NR, SLAB, device=dev, generator=g), torch.randn(NR, SLAB, device=dev, generator=g)
for x in (pa, pb):
    x[:, 16 * 512:16 * 512 + 16] *= 4
    x[:, 16 * 512 + 16:] = x[:, 16 * 512 + 16:].abs() * 50 + 1
sink = torch.randn(16, device=dev, generator=g)
o = torch.empty(NR, 16, 512, dtype=BF, device=dev)
case("merge2 8192 rows", [o], lambda: m.merge2(P(pa), P(pb), P(sink), NR, P(o), 0))
if not a.diag:
    print(f"[attn_pf] {'all same' if not bad else 'DIFF: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
