#!/usr/bin/env python3
"""test_attn_dec.py — the decode / verify attention + IndexPool path (rank 0 of TP2, one GPU, synthetic tensors at the
engine's shapes; 8K context): per kernel its µs inside a CUDA graph (calls back to back as in the step graph, each call
on its own layer's buffers: L2-cold weights / caches), and each layer kind's chain as one graph — SWA: prep · core ·
ring store · out (W_UV · gate); DSA: prep · idx proj epi · idx pool · idx query · idx select · idx merge · core (part)
· merge2 · out. Rows 1 (B 1), 8 (B 1 × 8), 32 (B 4 × 8); --rows also takes BxR (B sequences of R rows).

  --patch <variants>  ';' between variants, ',' between the patches of one: every output of both chains bitwise
                   against the defaults and the chains' µs of every arm (interleaved)
  --managed        the DSA caches and IndexPool pages in managed memory with the engine's advice (model.cc mmalloc)
                   instead of plain device buffers
  python3 engine/tests/test_attn_dec.py [--patch …]      (dev container, one GPU)"""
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
ap.add_argument("--patch", default="")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--layers", type=int, default=12, help="layers a graph (distinct buffers each)")
ap.add_argument("--rows", default="1,8,32")
ap.add_argument("--log", default="/tmp/build-attnd.log")
ap.add_argument("--build", action="store_true")
ap.add_argument("--managed", action="store_true",
                help="DSA caches and IndexPool pages in managed memory with the engine's advice (model.cc mmalloc)")
a = ap.parse_args()
m = ext.load("attnd", ["src/kernels/attn/attn.cu", "src/kernels/indexpool/indexpool.cu", "src/model/patches.cc"],
             log=a.log, ldflags=["-lcuda"])
print(f"[attnd] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
dev = "cuda"
BF = torch.bfloat16
KR, SLAB, RING, S, P0, LD = 576, 16 * 512 + 32, 576, 4, 8192, 2048
g = torch.Generator(device=dev).manual_seed(20261226)
rng = np.random.default_rng(20261226)
VARIANTS = [v.split(",") for v in a.patch.split(";") if v]
bad = []
m.dec_step(True)


def P(t):
    return t.data_ptr() if t is not None else 0


def rn(*s, sc=1.0, dt=BF):
    return (torch.randn(*s, device=dev, generator=g) * sc).to(dt)


def e4m3(*s, sc=100.0):
    return (torch.randn(*s, device=dev, generator=g) * sc).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


MANAGED = []  # (pointer, owner) of --managed buffers, freed at the end of a shape


class _CAI:  # a device buffer as a torch tensor (no copy): the __cuda_array_interface__ of `ptr`
    def __init__(self, ptr, shape, typestr):
        self.__cuda_array_interface__ = {"shape": tuple(shape), "typestr": typestr, "data": (ptr, False), "version": 3}


def mbuf(shape, dt):  # zeros of shape / dtype: a torch tensor, or with --managed engine-style managed memory
    if not a.managed:
        return torch.zeros(*shape, dtype=dt, device=dev)
    n = int(np.prod(shape))
    code, sz = {torch.bfloat16: ("<u2", 2), torch.uint8: ("|u1", 1)}[dt]
    p = m.managed(n * sz)
    o = _CAI(p, shape, code)
    t = torch.as_tensor(o, device=dev)
    if dt == torch.bfloat16:
        t = t.view(torch.bfloat16)
    t.zero_()
    MANAGED.append((p, o))
    return t


def mcopy(t):  # t, or with --managed its copy in managed memory (the random draws in the same order either way)
    if not a.managed:
        return t
    b = mbuf(tuple(t.shape), t.dtype)
    b.copy_(t)
    return b


def lg(U, rank, nrank=2):
    Pg, rem = U >> 6, U & 63
    return 64 * ((Pg - rank + nrank - 1) // nrank if Pg > rank else 0) + (rem if Pg % nrank == rank else 0)


def dsa_list(p, prev=None, keep=0.9):  # 511 complete groups + the open group, positions ascending (IndexPool's
    U = p // 4                         # list shape); keep: that share of the previous row's groups (a verify block)
    if prev is None:
        gs = np.sort(rng.choice(U, min(511, U), replace=False))
    else:
        kp = prev[(rng.random(len(prev)) < keep) & (prev < U)]
        new = np.setdiff1d(rng.choice(U, 600, replace=False), kp)[:511 - len(kp)]
        gs = np.sort(np.concatenate([kp, new]))
    dsa_list.last = gs
    idx = np.concatenate([(gs[:, None] * 4 + np.arange(4)).ravel(), np.arange(4 * U, p + 1)])
    out = np.full(LD, -1, dtype=np.int32)
    out[:len(idx)] = idx
    return out


def make(B, R):
    M = B * R
    rows = []
    seqs = []
    for b in range(B):
        for j in range(R):
            rows.append([P0 + j, b, b * R, P0, P0 + R - 1])
        seqs.append([b, P0, b * R, R])
    rows = torch.tensor(rows, dtype=torch.int32, device=dev)
    seqs = torch.tensor(seqs, dtype=torch.int32, device=dev)
    ls = []
    for b in range(B):
        for j in range(R):
            ls.append(dsa_list(P0 + j, None if j == 0 else dsa_list.last))
    lst = torch.from_numpy(np.stack(ls)).to(dev)
    ctx = P0 + R
    crows = ((ctx >> 9) + 1) * 256
    U = (P0 + R) // 4 + 1
    pages = (lg(U, 0) + 63) // 64 + 1
    L = []
    for _ in range(a.layers):  # one layer's buffers (distinct: the step's layers do not share weights or caches)
        d = dict(
            qkv=rn(M, 1600, sc=0.5), cq=torch.empty(M, 1024, dtype=BF, device=dev), krow=torch.empty(M, KR, dtype=BF, device=dev),
            ring=rn(S, RING, KR, sc=0.7), dkv=mcopy(rn(S, crows, KR, sc=0.7)), q576=rn(M, 32, KR, sc=0.15),
            o32=torch.empty(M, 32, 512, dtype=BF, device=dev), o16=torch.empty(M, 16, 512, dtype=BF, device=dev),
            part=torch.empty(2, M, SLAB, device=dev), recv=torch.randn(2, M, SLAB, device=dev, generator=g),
            uv32=rn(32, 256, 512, sc=0.02), uv16=rn(16, 256, 512, sc=0.02), g32=rn(M, 32 * 256), g16=rn(M, 16 * 256),
            y32=torch.empty(M, 32 * 256, dtype=BF, device=dev), y16=torch.empty(M, 16 * 256, dtype=BF, device=dev),
            yp=torch.randn(M, 144, device=dev, generator=g) * 0.5, kt=torch.empty(M, 128, dtype=BF, device=dev),
            hw=torch.empty(M, 16, dtype=BF, device=dev), qi=rn(M, 16, 128, sc=0.5),
            q8=torch.empty(M, 16, 128, dtype=torch.uint8, device=dev), wq=torch.empty(M, 16, device=dev),
            cpool=mbuf((S, pages, 64 * 132), torch.uint8),
            tail=rn(S, 16, 128, sc=0.5), cand=torch.empty(M, 512, 2, dtype=torch.int32, device=dev),
            idx=torch.empty(M, LD, dtype=torch.int32, device=dev))
        d["recv"][:, :, 16 * 512 + 16:] = d["recv"][:, :, 16 * 512 + 16:].abs() * 50 + 1
        d["cpool"][:, :, :8192] = e4m3(S, pages, 8192)
        d["cpool"][:, :, 8192:] = torch.exp2(torch.randint(-12, -6, (S, pages, 64), device=dev, generator=g).float()) \
            .view(torch.uint8).view(S, pages, 256)
        L.append(d)
    W = dict(wq=torch.ones(1024, dtype=BF, device=dev), wkv=torch.ones(512, dtype=BF, device=dev),
             sink=torch.randn(32, device=dev, generator=g), tkn=torch.ones(128, dtype=BF, device=dev),
             pool=torch.randn(128, 32, 8, device=dev, generator=g) * 0.05,
             ape=torch.randn(4, 128, device=dev, generator=g) * 0.1, kn=torch.ones(128, device=dev),
             inv=torch.empty(32, device=dev))
    m.rope_inv(P(W["inv"]))
    # the peer's candidates (rank 1's lists): one select on a rank-1 cache, the same queries
    pages1 = (lg(U, 1) + 63) // 64 + 1
    c1 = torch.zeros(S, pages1, 64 * 132, dtype=torch.uint8, device=dev)
    c1[:, :, :8192] = e4m3(S, pages1, 8192)
    c1[:, :, 8192:] = torch.exp2(torch.randint(-12, -6, (S, pages1, 64), device=dev, generator=g).float()) \
        .view(torch.uint8).view(S, pages1, 256)
    iws = torch.zeros(m.idx_ws(M, ctx), dtype=torch.uint8, device=dev)
    aws = torch.zeros(m.ws_bytes(M, 32, 2304) // 4 + 1, device=dev)
    cand2 = torch.empty(2, M, 512, 2, dtype=torch.int32, device=dev)
    Wa = (P(W["tkn"]), P(W["pool"]), P(W["ape"]), P(W["kn"]), P(W["inv"]))
    d0 = L[0]
    m.query(P(d0["qi"]), P(d0["hw"]), P(seqs), B, M, *Wa, P(d0["q8"]), P(d0["wq"]))
    m.select(P(d0["q8"]), P(d0["wq"]), P(seqs), B, M, ctx, P(c1), P(d0["tail"]), pages1, 1, P(cand2[1]), P(iws),
             iws.numel())
    return dict(M=M, B=B, rows=rows, seqs=seqs, lst=lst, crows=crows, pages=pages, ctx=ctx, L=L, W=W, Wa=Wa, iws=iws,
                aws=aws, cand2=cand2)


# the kernels of a layer kind, each a call on layer d's buffers
def pring(M):  # layer.cc's P2039 rule
    return m.patch_on("attn_prep_ring") and M <= RING - 512


def outmg(M):  # layer.cc's P2041 rule
    return m.patch_on("attn_out_mg") and M <= 16


def k_swa(E):
    M, rows, W = E["M"], E["rows"], E["W"]
    return [
        ("swa prep", lambda d: m.prep(P(d["qkv"]), 1600, P(W["wq"]), P(d["cq"]), P(W["wkv"]), P(rows), M, 1e4,
                                      P(d["ring"]), RING, RING, 1, 0, P(d["krow"]), int(pring(M)))),
        ("swa core", lambda d: m.core(P(d["q576"]), P(W["sink"]), 0, 0, P(d["krow"]), P(rows), M, P(d["ring"]), RING,
                                      RING, 1, 0, P(d["o32"]), 0, P(E["aws"]))),
        ("swa ring", lambda d: None if pring(M) else m.ring(P(d["krow"]), P(rows), M, P(d["ring"]), RING, RING)),
        ("swa out", lambda d: m.out(P(d["o32"]), P(d["uv32"]), 32, P(d["g32"]), M, P(d["y32"]))),
    ]


def k_dsa(E):
    M, B, rows, seqs, W, Wa = E["M"], E["B"], E["rows"], E["seqs"], E["W"], E["Wa"]
    cr = E["crows"]
    return [
        ("dsa prep", lambda d: m.prep(P(d["qkv"]), 1600, P(W["wq"]), P(d["cq"]), P(W["wkv"]), P(rows), M, 1e7,
                                      P(d["dkv"]), cr, 0, 2, 0, P(d["krow"]), 0)),
        ("idx proj epi", lambda d: m.proj_epi(P(d["yp"]), M, *Wa, P(d["kt"]), P(d["hw"]))),
        ("idx pool", lambda d: m.pool(P(d["kt"]), P(seqs), B, M, *Wa, P(d["cpool"]), P(d["tail"]), E["pages"], 0)),
        ("idx query", lambda d: m.query(P(d["qi"]), P(d["hw"]), P(seqs), B, M, *Wa, P(d["q8"]), P(d["wq"]))),
        ("idx select", lambda d: m.select(P(d["q8"]), P(d["wq"]), P(seqs), B, M, E["ctx"], P(d["cpool"]), P(d["tail"]),
                                          E["pages"], 0, P(E["cand2"][0]), P(E["iws"]), E["iws"].numel())),
        ("idx merge", lambda d: m.merge(P(E["cand2"]), P(seqs), B, M, P(d["idx"]))),
        ("dsa core", lambda d: m.core(P(d["q576"]), P(W["sink"]), P(E["lst"]), LD, 0, P(rows), M, P(d["dkv"]), cr, 0, 2,
                                      0, 0, P(d["part"]), P(E["aws"]))),
        ("dsa merge2", lambda d: None if outmg(M) else m.merge2(P(d["part"][0]), P(d["recv"][1]), P(W["sink"]), M,
                                                                P(d["o16"]))),
        ("dsa out", lambda d: m.out_merge(P(d["part"][0]), P(d["recv"][1]), P(W["sink"]), P(d["uv16"]), P(d["g16"]), M,
                                          P(d["y16"])) if outmg(M) else
         m.out(P(d["o16"]), P(d["uv16"]), 16, P(d["g16"]), M, P(d["y16"]))),
    ]


def graph(fn):  # one graph of fn(); fn issues work on the current stream
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn()  # (the first calls set the kernels' shared-memory attributes: not inside a capture)
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    return gr


def time_graphs(grs):  # µs per replay of each graph, the graphs interleaved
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


def outputs(E):  # what the chains write (compared bitwise between arms)
    keys = ("cq", "krow", "ring", "dkv", "o32", "part", "y32", "y16", "kt", "hw", "cpool", "tail", "q8", "wq", "idx")
    return [E["L"][i][k].clone() for i in range(len(E["L"])) for k in keys] + [E["cand2"][0].clone()]


def setp(names, on):  # "-name": that patch off in the variant (back on after)
    for n in names:
        if n.startswith("-"):
            m.patch(n[1:], not on)
        else:
            m.patch(n, on)


for spec in a.rows.split(","):
    if "x" in spec:  # B x R: B sequences of R rows each
        B, R1 = (int(v) for v in spec.split("x"))
    else:
        R = int(spec)
        B = 4 if R == 32 else 1
        R1 = 8 if R == 32 else R
    E = make(B, R1)
    nl = len(E["L"])
    sw, ds = k_swa(E), k_dsa(E)
    if not VARIANTS:
        per = []
        for name, f in sw + ds:  # each kernel: nl calls back to back, layer by layer
            per.append((name, graph(lambda f=f: [f(d) for d in E["L"]])))
        tl = time_graphs([gr for _, gr in per])
        chains = [graph(lambda: [f(d) for d in E["L"] for _, f in sw]), graph(lambda: [f(d) for d in E["L"] for _, f in ds])]
        tc = time_graphs(chains)
        print(f"[attnd] {E['M']} row(s): " + " · ".join(f"{n} {t / nl:.1f}" for (n, _), t in zip(per, tl)) +
              f" µs a call | chain a layer: SWA {tc[0] / nl:.1f} (sum {sum(t for (n, _), t in zip(per, tl) if n.startswith('swa')) / nl:.1f})"
              f" · DSA {tc[1] / nl:.1f} (sum {sum(t for (n, _), t in zip(per, tl) if not n.startswith('swa')) / nl:.1f}) µs", flush=True)
        continue
    arms = [[]] + VARIANTS
    res, grs = [], []
    for v in arms:
        setp(v, True)
        torch.manual_seed(0)
        E2 = E  # the same buffers: each arm overwrites them from the same inputs
        for d in E2["L"]:
            pass
        gr_s = graph(lambda: [f(d) for d in E["L"] for _, f in sw])
        gr_d = graph(lambda: [f(d) for d in E["L"] for _, f in ds])
        gr_s.replay(), gr_d.replay()
        torch.cuda.synchronize()
        res.append(outputs(E))
        grs.append((gr_s, gr_d))
        setp(v, False)
    marks = [all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(res[0], r)) for r in res[1:]]
    for v, mk in zip(VARIANTS, marks):
        if not mk:
            bad.append(f"{E['M']} rows {'+'.join(v)}")
    t = time_graphs([x for pair in grs for x in pair])
    print(f"[attnd] {E['M']} row(s) (B {E['B']}) chain a layer SWA / DSA: off {t[0] / nl:.1f} / {t[1] / nl:.1f} µs · " + " · ".join(
        f"[{'+'.join(v)}] {'same' if mk else 'DIFF'} {t[2 + 2 * i] / nl:.1f} / {t[3 + 2 * i] / nl:.1f}"
        for i, (v, mk) in enumerate(zip(VARIANTS, marks))), flush=True)
    del E
    torch.cuda.synchronize()
    for p_, _ in MANAGED:
        m.mfree(p_)
    MANAGED.clear()
    torch.cuda.empty_cache()
if VARIANTS:
    print(f"[attnd] {'all same' if not bad else 'DIFF: ' + ', '.join(bad)}", flush=True)
sys.exit(1 if bad else 0)
