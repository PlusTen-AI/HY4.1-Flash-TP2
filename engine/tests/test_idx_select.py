#!/usr/bin/env python3
"""test_idx_select.py — the IndexPool selection of a prefill chunk (idx_select: this rank's candidate lists), rank-0 /
rank-1 view of TP2 on one GPU, synthetic keys (no checkpoint): 8192 rows of one sequence from position 0 and from
131072, the engine's workspace (model.cc iws_bytes_ at a 1M position cap). Keys / queries: e4m3 of normal values, the
group scales powers of two, head weights normal.

  --diag           the defaults' ms: idx_select, the score kernel alone, and P2114's stages (sample score, T0, main
                   score, select; the main score keeping nothing) where it runs
  --patch <variants>  ';' between variants, ',' between the patches of one: each variant's lists (both ranks) bitwise
                   against the defaults, and the ms of every arm (rank 0) interleaved call by call; a variant entry
                   force:<r>:<room> sets P2126's sample rank and candidate room (rows down its fallback)
  --eng <shapes>   the engine's call shapes (model.cc's workspace at a position cap, the chunk as lane calls)
  --two            two sequences in the chunk (slots 0 / 1, different positions)
  python3 engine/tests/test_idx_select.py --patch <name>      (dev container, one GPU)"""
import argparse
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--patch", default="")
ap.add_argument("--diag", action="store_true")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--p0", default="0,131072")
ap.add_argument("--log", default="/tmp/build-idx.log")
ap.add_argument("--build", action="store_true")
ap.add_argument("--ws-mb", type=int, default=0, help="workspace MiB instead of the engine's")
ap.add_argument("--st", type=int, default=0, help="P2114's sample stride for every arm (0: by context): any gives the same lists")
ap.add_argument("--rows", default="", help="(P2114 rows a pass) comma list: each value's stage profile of the variants")
ap.add_argument("--two", action="store_true", help="two sequences in the chunk (slots 0 / 1, different positions)")
ap.add_argument("--eng", default="", help="engine call shapes (defaults only, rank 0): ';' between shapes 'cap:<positions>,"
                "lanes:<n>' — the workspace model.cc sizes at that position cap, the chunk as n lane calls (P260)")
a = ap.parse_args()
m = ext.load("indexpool", ["src/kernels/indexpool/indexpool.cu", "src/model/patches.cc"], log=a.log)
print(f"[idx] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
dev = "cuda"
M, CAP = 8192, 1048575
g = torch.Generator(device=dev).manual_seed(20261226)
VARIANTS = [v.split(",") for v in a.patch.split(";") if v]
bad = []


def lg(U, rank, nrank=2):  # idx_local_groups
    P, rem = U >> 6, U & 63
    return 64 * ((P - rank + nrank - 1) // nrank if P > rank else 0) + (rem if P % nrank == rank else 0)


def e4m3(*s, sc=100.0):
    x = (torch.randn(*s, device=dev, generator=g) * sc).clamp(-448, 448)
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def cache(U, rank, slots=1):
    pages = (lg(U, rank) + 63) // 64 + 1
    pool = torch.zeros(slots, pages, 64 * 132, dtype=torch.uint8, device=dev)
    for sl in range(slots):
        pool[sl, :, :8192] = e4m3(pages, 8192)
        sc = torch.exp2(torch.randint(-12, -6, (pages, 64), device=dev, generator=g).float())
        pool[sl, :, 8192:] = sc.view(torch.uint8).view(pages, 256)
    return pool, torch.zeros(slots, 16, 128, dtype=torch.bfloat16, device=dev)


def timeit(fn):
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


def setp(names, on):
    for n in names:
        if n.startswith("force:"):  # P2126's fallback forced: force:<r>:<room> (T0 at the sample's r-th, the room)
            _, r, c = n.split(":")
            m.p2126_force(int(r) if on else 0, int(c) if on else 0)
        else:
            m.set_patch(n, on)


def ws_old(cap):  # model.cc's workspace before P2126 (the base plan's rows only)
    def per_row(mp, rk):
        n = max(1, lg(mp // 4, rk))
        ldl = (n + 127) // 128 * 128
        nch = (n + 8191) // 8192
        return ldl * 4 + (nch + ((nch + 7) // 8 if nch > 1 else 0)) * 512 * 8
    pr = max(per_row(cap, 0), per_row(cap, 1))
    return max(pr, min(pr * 256, 512 << 20))


if a.st:
    m.p330_st(a.st, 0, 0)
wsb = max(m.ws_bytes(1, CAP, 2), min(m.ws_bytes(256, CAP, 2), 512 << 20)) if not a.ws_mb else a.ws_mb << 20
if a.eng:  # room for the largest shape's workspace
    wsb = max([wsb] + [max(m.ws_bytes(1, int(dict(x.split(":") for x in s.split(",")).get("cap", CAP)), 2),
                           min(m.ws_bytes(256, int(dict(x.split(":") for x in s.split(",")).get("cap", CAP)), 2), 512 << 20))
                       for s in a.eng.split(";")])
    wsb = max([wsb] + [ws_old(int(dict(x.split(":") for x in s.split(",")).get("cap", CAP))) for s in a.eng.split(";")])
print(f"[idx] workspace {wsb / 2**20:.0f} MiB", flush=True)
ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
for p0 in (int(x) for x in a.p0.split(",")):
    tag = f"@{p0 // 1024}K" if p0 else "@0"
    p_last = p0 + M - 1
    U = p_last // 4 + 1
    seqs = torch.tensor([[0, p0, 0, M]], dtype=torch.int32, device=dev)
    if a.two:  # two sequences (slots 0 / 1): rows 0 … M/2 − 1 at p0 + M/2 …, rows M/2 … at p0 / 2 …
        seqs = torch.tensor([[0, p0 + M // 2, 0, M // 2], [1, p0 // 2, M // 2, M // 2]], dtype=torch.int32, device=dev)
    q8 = e4m3(M, 16, 128)
    wq = torch.randn(M, 16, device=dev, generator=g) * 0.01
    caches = [cache(U, rk, 2 if a.two else 1) for rk in range(2)]
    ul = lg(p_last // 4, 0)
    flops = sum(lg((p0 + i) // 4, 0) for i in range(0, M, 64)) * 64 * 16 * 128 * 2
    cand = torch.empty(M, 512, 2, dtype=torch.int32, device=dev)

    def sel(rk, out=cand):
        m.select(q8, wq, seqs, p_last, caches[rk][0], caches[rk][1], rk, 2, out, ws)

    if a.eng:
        ref = torch.full_like(cand, -7)
        sel(0, ref)
        for shp in a.eng.split(";"):
            kv = dict(x.split(":") for x in shp.split(","))
            cap, nl = int(kv.get("cap", CAP)), int(kv.get("lanes", 1))
            pv = [x for x in kv.get("patch", "").split("+") if x]
            if p_last >= cap:
                continue
            wb = ws_old(cap) if kv.get("ws") == "old" else max(m.ws_bytes(1, cap, 2),
                                                               min(m.ws_bytes(256, cap, 2), 512 << 20))
            wse = ws[:wb]
            lr = M // nl
            lseqs = [torch.tensor([[0, p0 + k * lr, 0, lr]], dtype=torch.int32, device=dev) for k in range(nl)]
            got = torch.full_like(cand, -7)

            def run(out):
                for k in range(nl):
                    m.select(q8[k * lr:(k + 1) * lr], wq[k * lr:(k + 1) * lr], lseqs[k], p_last, caches[0][0],
                             caches[0][1], 0, 2, out[k * lr:(k + 1) * lr], wse)
            setp(pv, True)
            run(got)
            t = timeit(lambda: run(cand))
            setp(pv, False)
            print(f"[idx] {tag} engine shape cap {cap} (workspace {kv.get('ws', 'new')} {wb / 2**20:.1f} MiB), {nl} lane "
                  f"call(s) of {lr} rows [{'+'.join(pv) or 'defaults'}]: idx_select {t:.3f} ms · lists "
                  f"{'same' if torch.equal(ref, got) else 'DIFF'}", flush=True)
            if not torch.equal(ref, got):
                bad.append(f"{tag} eng {shp}")
        del caches, q8, wq
        torch.cuda.empty_cache()
        continue
    if a.diag:
        t_sel = timeit(lambda: sel(0))
        L = torch.empty(M, m.score_ld(p_last, 0, 2), device=dev)
        t_sc = timeit(lambda: m.score2_into(q8, wq, seqs, 0, M, p_last, caches[0][0], caches[0][1], 0, 2, L))
        print(f"[idx] {tag}: rank 0 local groups ≤ {ul}, scores {flops / 1e9:.0f} GFLOP (FP8 floor {flops / 206e9:.2f} ms): "
              f"idx_select {t_sel:.3f} ms · the score kernel alone {t_sc:.3f} ms ({flops / t_sc / 1e9:.0f} TFLOPS)", flush=True)
        if ul >= 12288:
            pr = [m.p330_prof(q8, wq, seqs, p_last, caches[0][0], caches[0][1], 0, 2, cand, ws) for _ in range(5)]
            pr = [statistics.median(v[i] for v in pr) for i in range(5)]
            print(f"[idx] {tag}: P2114 stages sample score {pr[0]:.3f} · T0 {pr[1]:.3f} · main score {pr[2]:.3f} · select "
                  f"{pr[3]:.3f} (sum {sum(pr[:4]):.3f}) · main score keeping nothing {pr[4]:.3f} ms", flush=True)
        del L
    else:
        marks = []
        for rk in range(2):
            ref = torch.full_like(cand, -7)
            sel(rk, ref)
            for v in VARIANTS:
                setp(v, True)
                got = torch.full_like(cand, -7)
                sel(rk, got)
                setp(v, False)
                same = torch.equal(ref, got)
                if rk == 0:
                    marks.append(same)
                else:
                    marks[VARIANTS.index(v)] &= same
                if not same:
                    bad.append(f"{tag} rank {rk} {'+'.join(v)}")
        arms = [[]] + VARIANTS
        ts = [[] for _ in arms]
        for _ in range(2):
            for v in arms:
                setp(v, True), sel(0), setp(v, False)
        torch.cuda.synchronize()
        for rd in range(a.reps):
            for j in range(len(arms)):
                k = (j + rd) % len(arms)
                setp(arms[k], True)
                s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s0.record()
                sel(0)
                e0.record()
                e0.synchronize()
                setp(arms[k], False)
                ts[k].append(s0.elapsed_time(e0))
        med = [statistics.median(x) for x in ts]
        print(f"[idx] {tag} idx_select rank 0: off {med[0]:.3f} ms · " + " · ".join(
            f"[{'+'.join(v)}] {'same' if mk else 'DIFF'} {t:.3f} ms ({(t / med[0] - 1) * 100:+.1f} %)"
            for v, mk, t in zip(VARIANTS, marks, med[1:])) + " (lists: ranks 0 and 1)", flush=True)
        for rp in ([int(x) for x in a.rows.split(",") if x] if ul >= 12288 else []):  # rows a pass (P2114 g_rows)
            m.p330_st(0, rp, 0)
            for v in VARIANTS:
                setp(v, True)
                t = timeit(lambda: sel(0))
                pr = [m.p330_prof(q8, wq, seqs, p_last, caches[0][0], caches[0][1], 0, 2, cand, ws) for _ in range(5)]
                setp(v, False)
                pr = [statistics.median(x[i] for x in pr) for i in range(5)]
                print(f"[idx] {tag} rows a pass ≤ {rp or 'ws'} [{'+'.join(v)}]: idx_select {t:.3f} ms · sample score {pr[0]:.3f} · "
                      f"T0 {pr[1]:.3f} · main score {pr[2]:.3f} · select {pr[3]:.3f}", flush=True)
            m.p330_st(a.st, 0, 0)
        if ul >= 12288 and not a.rows:  # P2114's stages a arm (rank 0)
            for v in arms:
                setp(v, True)
                pr = [m.p330_prof(q8, wq, seqs, p_last, caches[0][0], caches[0][1], 0, 2, cand, ws) for _ in range(5)]
                setp(v, False)
                pr = [statistics.median(x[i] for x in pr) for i in range(5)]
                # the last pass's candidate counts (ws: T0 [P] u64, cnt [P] i32, …; P2114's plan, rank 0)
                nmax = lg(p_last // 4, 0)
                pages = (nmax + 63) >> 6
                stv = 16 if nmax > 34816 else 4
                while (pages + stv - 1) // stv > 132:
                    stv <<= 1
                stv = a.st or stv
                fp, rem = nmax >> 6, nmax & 63
                nsamp = 64 * ((fp + stv - 1) // stv) + (rem if fp % stv == 0 else 0)
                per_row = ((nsamp + 3) // 4 * 4) * 4 + ((nmax + 3) // 4 * 4) * 8 + 16
                if "idx_tight" in v:
                    per_row = ((nsamp + 3) // 4 * 4) * 4 + 3072 * 8 + 20
                P = min(M, (wsb - (32 if "idx_tight" in v else 0)) // per_row)
                if "idx_tight" in v:
                    P = min(P, 1024)  # (p2126::kTightRows)
                last = M - (M - 1) // P * P
                cn = ws[P * 8:P * 12].view(torch.int32)[:last].float()
                print(f"[idx] {tag} [{'+'.join(v) or 'off'}] rows a pass {P}, stride {stv}, candidates a row (last pass, "
                      f"{last} rows) mean {cn.mean():.0f} max {cn.max():.0f}", flush=True)
                print(f"[idx] {tag} stages [{'+'.join(v) or 'off'}]: sample score {pr[0]:.3f} · T0 {pr[1]:.3f} · main score "
                      f"{pr[2]:.3f} · select {pr[3]:.3f} (sum {sum(pr[:4]):.3f}) · main score keeping nothing {pr[4]:.3f} ms",
                      flush=True)
    del caches, q8, wq
    torch.cuda.empty_cache()
if not a.diag:
    print(f"[idx] {'all same' if not bad else 'DIFF: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
