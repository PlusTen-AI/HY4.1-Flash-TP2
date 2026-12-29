#!/usr/bin/env python3
"""test_dfly_dhead.py — kernels/dhead (DFly2.1 drafting kernels, dhead.h) against the torch form of the official arithmetic
(vLLM c5b74da hy_v4/nvidia/dfly.py), bitwise, one GPU, no checkpoint (random / planted data):
  lists   the block key lists (B 3 × Q 7, the source selection with −1 entries and entries ≥ the anchor) == torch
  scale   bf16(low · slot_scale[s]) == torch bf16 `low * slot_scale[s]`
  lcadd   fp32(bf16(L + D)) (the corrected draft logits) == torch bf16 `logits + delta`, padded ldo untouched
  conf    the confidence head on [H_s ; low_s] (exact data: every product and partial sum exact in fp32) == torch
          F.linear(bf16 x, bf16 w, bf16 b) (the official nn.Linear), rows through hrow
  qrows   drawn drafts' q rows into the slots' rows == torch copy
  rtn     the load-time RTN INT4 g128 (host) of FP8-block and BF16 linears == the rule in torch (codes and scales bitwise),
          planted groups: zero, exact halves (ties to even), ±amax (the clamp)
  dlin    wiring of the INT4 linear wrappers (RTN codes → dlin_make / dlin_act / dlin_gemm; the common gemm_i4 kernels are
          stage 2's, test_int4lib) — vs the dequantized matmul with torch's per-token e4m3 activations: rel. error ≤ 1e-2
  fuse    P3211 / P3212: rmsnorm_q8, dhead_silu_q8, dhead_scale_q8, dlin_act's PDL copy == the producer (rmsnorm,
          kernels/misc silu_mul, dhead_scale) then dlin_act, bitwise (values, codes, token scales) at the drafter's
          rows / widths, a zero row planted
  prep    P3214: attn_prep_q8 == attn_prep then dlin_act of its normed c_q, bitwise (M 7 / 28)
  fuse2   P3216: rmsnorm_pair_q8, rmsnorm2_q8, dhead_lists_all, dhead_gate_add3 == the launches each replaces, bitwise
  lco     P3217: dhead_lco == the base tail as the two ranks run it (dhead_scale_q8, the out_proj GEMM on each half,
          dhead_lcadd into that half, dhead_qrows), bitwise (the fp32 rows, low, the drawn rows' q rows), B 1 / 4 / 13,
          greedy / drawn, plain / PDL; with --time lco: ms (L2-cold and L2-warm) beside one rank's base launches
  headq   P3218: rmsnorm_head_q8 == rmsnorm + gather_rows + rmsnorm + dlin_act, bitwise (H, zh, codes, scales), M 7 / 28
  chain   one layer's INT4 linears as dfly.cc runs them (act → q_b, input norm → gate, act → o, post norm → MLP gate +
          up, SiLU → down; M 7 / 28): every mode (P3210 dec2, P3211 fused, P3212 PDL) == the decode kind's chain,
          bitwise
  dec2    P3210: gemm_i4's small-M schedule (gemm_dec2: every split S 1 / 2 / 4 / 8 it takes, depth 2 / 4, its rule, the
          two-matrix launch) == the decode kind, bitwise, at the drafter's TP2 rank shapes (q_b, gate, o, MLP gate + up,
          down, the head at 7·B rows; eh, the correction's gate + up, down, out at B rows; B 1 and 4) on random codes /
          checkpoint-like scales, and at 13 / 40 rows (two token tiles under splits; two row passes)
  split   P3243 / P3244: q_a ‖ kv_a's row halves (own Lins, the whole's K split) == the whole's columns; q_b + W_UK
          absorb of each 16 heads == the 32 heads' q576 (M 7 / 28)
  mlp     P3246: dhead_mlppk == rmsnorm2_q8 + dlin_gemm2 + dhead_silu_q8 + dlin_gemm (M 7 / 28, eager and graph);
          with lcloop also both forms' ms (graph, L2 flushed)
  lcmid   P3240: dhead_silu_down == dhead_silu_q8 + dlin_gemm (B 1 / 4 / 13, a zero row)
  lcfront P3241: dhead_pair_gu == rmsnorm_pair_q8 + dlin_gemm2 (B 1 / 2 / 4, zero rows)
  lcloop  (--only lcloop) the correction loop's 7 steps as dfly.cc's P3217 path runs them (one GPU: no all-reduce, the
          logit rows whole): each form == base bitwise and its graph ms (L2 flushed before each); --time lcsplit also
          the base loop with each launch kind left out and eager per launch
  python3 engine/tests/test_dfly_dhead.py [--build] [--only lco,headq,lcloop] [--time [all|dec3|chain|graph|lco]]
--build: compile only. --time: the dec2 shapes' ms beside the decode kind's (each call after an L2 flush by a read; the
correction's also L2-warm, as its 7 steps run back to back) and the byte floor (÷ 237.6 GB/s), summed per drafting."""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--build", action="store_true")
ap.add_argument("--only", default="", help="comma list: run only these sections (lco, headq), then stop")
ap.add_argument("--g2x", type=int, default=0, help="DEBUG: only the q_b + gate launch repeat check, this many reps")
ap.add_argument("--time", nargs="?", const="all", default="",
                help="all | dec3 (dec3's schedules) | chain (one layer's INT4 linears as dfly.cc runs them, per "
                "P3210–P3215 mode, eager) | graph (the same chain captured and replayed) | lco (P3217's tail)")
a = ap.parse_args()
m = ext.load("dfly_dhead", ["src/kernels/dhead/dhead.cu", "src/kernels/ihc/norm.cu", "src/kernels/misc/misc.cu",
                            "src/kernels/attn/attn.cu", "src/kernels/sample/sample.cu", "src/kernels/linear/linear.cu",
                            "src/core/weights.cc", "src/model/patches.cc"],
           log="/tmp/build-dfly_dhead.log")
if a.build:
    print("[dh] built")
    sys.exit(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
if a.g2x:  # DEBUG 12-26: q_b (8192 × 1024) + gate (4096 × 3072) in one launch vs separate, repeated
    gg = torch.Generator(device="cpu").manual_seed(5)
    def mk(n, k):
        return (torch.randint(0, 256, (n, k // 2), generator=gg, dtype=torch.uint8).to(dev),
                (torch.rand(n, k // 128, generator=gg) * 0.01 + 0.001).bfloat16().view(torch.int16).to(dev))
    (ca, sa), (cb, sb) = mk(8192, 1024), mk(4096, 3072)
    for M in (7, 28):
        xa = torch.randn(M, 1024, generator=gg).bfloat16().to(dev)
        xb = torch.randn(M, 3072, generator=gg).bfloat16().to(dev)
        for pdl in (False, True):
            nb = m.g2x_rep(ca, sa, cb, sb, xa, xb, a.g2x, pdl)
            print(f"[dh] g2x M {M} pdl {pdl}: {nb} of {a.g2x} launches differ from the separate calls", flush=True)
    sys.exit(0)
g = torch.Generator(device="cpu").manual_seed(20261225)
BAD = []


def ok(name, cond, detail=""):
    print(f"[dh] {name}: {'ok' if cond else 'FAIL'}{' · ' + detail if detail else ''}", flush=True)
    if not cond:
        BAD.append(name)


def b16(t):
    return t.contiguous().view(torch.int16)


def rint(lo, hi, shape):
    return torch.randint(lo, hi, shape, generator=g)


def randn(*shape):
    return torch.randn(*shape, generator=g)


def same_bytes(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


ONLY = set(x for x in a.only.split(",") if x)
# ---- lco (P3217) -----------------------------------------------------------------------------------------------------
if not ONLY or "lco" in ONLY:
    VL, NDL, NSL = 120832, 7, 4
    cl = torch.randint(0, 256, (VL, 64), generator=g, dtype=torch.uint8).to(dev)
    sl_ = b16((torch.rand(VL, 1, generator=g) * 0.02 + 0.002).bfloat16()).to(dev)
    good, info = True, []
    for B in (1, 4, 13):
        lp = (randn(B, 128) * 2).bfloat16()
        if B > 1:
            lp[1] = 0  # (a zero row: amax 0)
        lp, scs = lp.to(dev), (torch.rand(1, generator=g) * 2 + 0.25).bfloat16().to(dev)
        Lb = (randn(B, VL) * 4).bfloat16().to(dev)
        slt = torch.randperm(max(B, NSL), generator=g)[:B].int().to(dev)
        nsl = max(B, NSL)
        for drawn in (False, True):
            qs0 = torch.full((nsl * NDL, VL), 7.0, device=dev)
            r0 = m.lco(cl, sl_, lp, scs, Lb, slt, 3, NDL, qs0, 0, drawn, 1, False)
            for mode in (2, 3):
                qs1 = torch.full((nsl * NDL, VL), 7.0, device=dev)
                r1 = m.lco(cl, sl_, lp, scs, Lb, slt, 3, NDL, qs1, mode, drawn, 1, False)
                e = same_bytes(r0[0], r1[0]) and same_bytes(r0[1], r1[1]) and same_bytes(qs0, qs1)
                good &= e
                if not e:
                    info.append(f"B {B} drawn {drawn} mode {mode}: rows {int((r0[0] != r1[0]).sum())} differ, low "
                                f"{same_bytes(r0[1], r1[1])}, qs {same_bytes(qs0, qs1)}")
    ok("lco dhead_lco == scale_q8 + out_proj halves + lcadd + qrows (B 1 / 4 / 13, greedy / drawn, plain / PDL)", good,
       "; ".join(info))
    if a.time == "lco":
        flo = VL // 32 * 2112 / 237.6e9 * 1e3
        for B in (1, 4):
            lp = (randn(B, 128) * 2).bfloat16().to(dev)
            scs = (torch.rand(1, generator=g) * 2 + 0.25).bfloat16().to(dev)
            Lb = (randn(B, VL) * 4).bfloat16().to(dev)
            slt = torch.arange(B, dtype=torch.int32, device=dev)
            qsx = torch.zeros((NSL * NDL, VL), device=dev)
            row = []
            for mode, nm in ((1, "base (one rank: scale_q8 + half GEMM + lcadd half + qrows)"), (2, "dhead_lco"),
                             (3, "dhead_lco PDL")):
                cold = float(m.lco(cl, sl_, lp, scs, Lb, slt, 3, NDL, qsx, mode, True, 20, True)[2])
                warm = float(m.lco(cl, sl_, lp, scs, Lb, slt, 3, NDL, qsx, mode, True, 50, False)[2])
                row.append(f"{nm} {cold:.4f} / {warm:.4f}")
            print(f"[dh] tl lco B {B} drawn, ms L2-cold / warm: " + " · ".join(row) +
                  f" (whole out_proj byte floor {flo:.4f}, half {flo / 2:.4f})", flush=True)
# ---- headq (P3218) ---------------------------------------------------------------------------------------------------
if not ONLY or "headq" in ONLY:
    good = True
    for M in (7, 28):
        a0, b0 = (randn(M, 3072) * 3).bfloat16().to(dev), randn(M, 3072).bfloat16().to(dev)
        w1, w2 = (randn(3072) * 0.3 + 1).bfloat16().to(dev), (randn(3072) * 0.3 + 1).bfloat16().to(dev)
        B = M // 7
        hr = torch.tensor([7 * b + s for s in range(7) for b in range(B)], dtype=torch.int32, device=dev)
        r0, r1 = m.headq(a0, b0, w1, hr, w2, False), m.headq(a0, b0, w1, hr, w2, True)
        good &= all(same_bytes(u, v) for u, v in zip(r0, r1))
    ok("headq rmsnorm_head_q8 == rmsnorm + gather_rows + rmsnorm + dlin_act (M 7 / 28)", good)
# ---- lcloop: the correction loop as dfly.cc's P3217 path runs it (one GPU: no all-reduce, Lf whole) -------------------
LCW = None


def lc_inputs(B, seed):
    global LCW
    gw_ = torch.Generator(device="cpu").manual_seed(4242)  # (the weights: their own generator — every call's inputs alike)
    gl = torch.Generator(device="cpu").manual_seed(seed)

    def mt(n, k):
        c = torch.randint(0, 256, (n, k // 2), generator=gw_, dtype=torch.uint8)
        sc = (torch.rand(n, k // 128, generator=gw_) * 0.01 + 0.001).bfloat16()
        return [c.to(dev), b16(sc).to(dev)]
    if LCW is None:  # (lcg / lcu rows 1536 × 6144, lcd 128 × 1536, out_proj whole 120832 × 128)
        LCW = mt(1536, 6144) + mt(1536, 6144) + mt(128, 1536) + mt(120832, 128)
        LCW.append((torch.randn(120832, 3072, generator=gw_) * 0.05).bfloat16().to(dev))  # (the embedding table)
    zh = (torch.randn(7 * B, 3072, generator=gl)).bfloat16().to(dev)
    lce = (torch.randn(3072, generator=gl) * 0.3 + 1).bfloat16().to(dev)
    Lf = (torch.randn(7 * B, 120832, generator=gl) * 3).bfloat16().to(dev)
    ssc = (torch.rand(7, generator=gl) + 0.5).bfloat16().to(dev)
    bon = torch.randint(0, 120832, (B,), generator=gl).int().to(dev)
    slt = torch.arange(B, dtype=torch.int32, device=dev)
    sd = torch.randint(0, 2 ** 62, (B,), generator=gl, dtype=torch.int64).to(dev)
    ct = torch.randint(0, 2 ** 62, (7 * B,), generator=gl, dtype=torch.int64).to(dev)
    return zh, lce, Lf, ssc, bon, slt, sd, ct


def lc_run(B, drawn, skip=0, iters=1, flush=False, graph=False, ev=False, seed=77, form=0):
    zh, lce, Lf, ssc, bon, slt, sd, ct = lc_inputs(B, seed)
    tp = torch.full((B,), 0.9 if drawn else 0.0, device=dev)
    qsx = torch.zeros((max(B, 4) * 7, 120832), device=dev)
    r = m.lcloop(LCW[:8], zh, LCW[8], lce, Lf, ssc, bon, slt, tp, sd, ct, qsx, skip, iters, flush, graph, ev, form)
    return r + [qsx]


# ---- split (P3243 / P3244) ------------------------------------------------------------------------------------------
if not ONLY or "split" in ONLY:
    wq = (torch.randn(1600, 3072, generator=g) * 0.02).bfloat16()
    for M in (7, 28):
        xx = randn(M, 3072).bfloat16().to(dev)
        yf, y0, y1 = m.lsplit(wq.view(torch.int16), xx)
        ok(f"split P3243 q_a ‖ kv_a halves == the whole's columns (M {M})",
           same_bytes(yf[:, :800], y0) and same_bytes(yf[:, 800:], y1))
    cq_, sq_ = torch.randint(0, 256, (8192, 512), generator=g, dtype=torch.uint8).to(dev), \
        b16((torch.rand(8192, 8, generator=g) * 0.01 + 0.001).bfloat16()).to(dev)
    ukw = (randn(32, 512, 192) * 0.05).bfloat16().to(dev)
    for M in (7, 28):
        q8_, qs_ = m.act(randn(M, 1024).bfloat16().to(dev))
        qf, q0, q1 = m.qsplit(cq_, sq_, q8_, qs_, ukw)
        ok(f"split P3244 q_b + absorb of each 16 heads == the 32 heads' (M {M})",
           same_bytes(qf[:, :16], q0) and same_bytes(qf[:, 16:], q1))

# ---- mlp (P3246) ----------------------------------------------------------------------------------------------------
def mlp_w():
    gm = torch.Generator(device="cpu").manual_seed(31)
    out = []
    for n, k in ((4608, 3072), (4608, 3072), (3072, 4608)):
        c = torch.randint(0, 256, (n, k // 2), generator=gm, dtype=torch.uint8)
        sc = (torch.rand(n, k // 128, generator=gm) * 0.01 + 0.001).bfloat16()
        out.append((c.to(dev), b16(sc).to(dev)))
    return out


if not ONLY or "mlp" in ONLY:
    MW = mlp_w()
    for M in (7, 28):
        a0, b0 = (randn(M, 3072) * 3).bfloat16().to(dev), randn(M, 3072).bfloat16().to(dev)
        w1, w2 = (randn(3072) * 0.3 + 1).bfloat16().to(dev), (randn(3072) * 0.3 + 1).bfloat16().to(dev)
        args = ([c for c, _ in MW], [x for _, x in MW], a0, b0, w1, w2)
        r0 = m.mlp(*args, 0, 1, False, False)
        r1 = m.mlp(*args, 1, 1, False, False)
        r1g = m.mlp(*args, 1, 1, False, True)
        ok(f"mlp P3246 dhead_mlppk == rmsnorm2_q8 + gate / up + silu_q8 + down (M {M}, eager and graph)",
           all(same_bytes(x, y) for x, y in zip(r0[:5], r1[:5])) and all(same_bytes(x, y) for x, y in zip(r0[:5], r1g[:5])))
        if "lcloop" in ONLY:  # (the timed round)
            t0 = float(m.mlp(*args, 0, 30, True, True)[5])
            t1 = float(m.mlp(*args, 1, 30, True, True)[5])
            print(f"[dh] tmlp M {M} (graph, L2 flushed before each): base {t0:.4f} · P3246 {t1:.4f} ms", flush=True)

# ---- lcmid (P3240) ---------------------------------------------------------------------------------------------------
if not ONLY or "lcmid" in ONLY:
    good = True
    cd_ = torch.randint(0, 256, (128, 768), generator=g, dtype=torch.uint8).to(dev)
    sd_ = b16((torch.rand(128, 12, generator=g) * 0.01 + 0.001).bfloat16()).to(dev)
    for B in (1, 4, 13):
        gg, uu = (randn(B, 1536) * 4).bfloat16(), (randn(B, 1536) * 2).bfloat16()
        if B > 1:
            gg[1], uu[1] = 0, 0  # (a zero row: amax 0)
        gg, uu = gg.to(dev), uu.to(dev)
        r0 = m.sdn(gg, uu, cd_, sd_, False, False)
        good &= all(same_bytes(r0, m.sdn(gg, uu, cd_, sd_, True, pd)) for pd in (False, True))
    ok("lcmid dhead_silu_down == dhead_silu_q8 + dlin_gemm (B 1 / 4 / 13, plain / PDL)", good)

# ---- lcfront (P3241) -------------------------------------------------------------------------------------------------
if not ONLY or "lcfront" in ONLY:
    good = True
    ca_, cb_ = (torch.randint(0, 256, (1536, 3072), generator=g, dtype=torch.uint8).to(dev) for _ in range(2))
    sa_, sb_ = (b16((torch.rand(1536, 48, generator=g) * 0.01 + 0.001).bfloat16()).to(dev) for _ in range(2))
    tabR = (randn(64, 3072) * 0.05).bfloat16()
    tabR[5] = 0  # (a zero embedding row)
    tabR = tabR.to(dev)
    rwv = (randn(3072) * 0.3 + 1).bfloat16().to(dev)
    for B in (1, 2, 4):
        Lr = (randn(B, 3072) * 2).bfloat16()
        if B > 1:
            Lr[1] = 0  # (a zero left half)
        Lr = Lr.to(dev)
        rr_ = torch.tensor([5, 9, 33, 63][:B], dtype=torch.int32, device=dev)
        r0 = m.pgu(Lr, tabR, rr_, rwv, ca_, sa_, cb_, sb_, False, False)
        for pd in (False, True):
            r1 = m.pgu(Lr, tabR, rr_, rwv, ca_, sa_, cb_, sb_, True, pd)
            good &= same_bytes(r0[0], r1[0]) and same_bytes(r0[1], r1[1])
    ok("lcfront dhead_pair_gu == rmsnorm_pair_q8 + dlin_gemm2 (B 1 / 2 / 4, plain / PDL)", good)

# (12-29 U2: P3240 / P3240+P3241 / P3240–P3242 measured — u2-lcforms.log — not again)
FORMS = ((0, "base"), (4, "P3242"), (6, "P3241+P3242"), (8, "P3247"), (10, "P3241+P3247"))
if "lcloop" in ONLY:
    for B in (1, 4):  # every form's loop == the base loop, bitwise (drafts, draft logits, low, q rows)
        for drawn in (False, True):
            r0 = lc_run(B, drawn, graph=True)
            for fm, nm in FORMS[1:]:
                r1 = lc_run(B, drawn, graph=True, form=fm)
                ok(f"lcloop B {B} {'drawn' if drawn else 'greedy'} {nm} == base (graph)",
                   all(same_bytes(x, y) for x, y in zip(r0[:3] + r0[5:], r1[:3] + r1[5:])))
    LCK = ("pair_q8", "gate+up", "silu_q8", "down", "lco", "sample")
    for B in (1, 4):
        for drawn in (False, True):
            fm = {nm: float(lc_run(B, drawn, 0, 30, True, True, form=f)[3]) for f, nm in FORMS
                  if f or a.time == "lcsplit"}  # (the base loop's ms: U1 / U2 have it — the defaults' forms are here)
            full = fm.get("base", 0.0)
            print(f"[dh] tlf B {B} {'drawn' if drawn else 'greedy'} forms (graph loop ms): " +
                  " · ".join(f"{k} {v:.4f}" for k, v in fm.items()), flush=True)
            if a.time != "lcsplit":  # (the split: once, 12-29 U1 — results/runs/2026-12-29-hy41-spd/dfl/u1-lcsplit.log)
                continue
            ko = [float(lc_run(B, drawn, 1 << i, 30, True, True)[3]) for i in range(6)]
            evm = lc_run(B, drawn, 0, 10, True, False, True)
            print(f"[dh] tlc B {B} {'drawn' if drawn else 'greedy'}: graph loop (7 steps, L2 flushed before) {full:.4f} ms"
                  f" · without each launch: " + " · ".join(f"{n} −{full - k:.4f}" for n, k in zip(LCK, ko)) +
                  f" · eager per launch (7 steps, ms): " + " · ".join(f"{n} {float(v):.4f}" for n, v in
                                                                      zip(LCK, evm[4])) +
                  f" (eager loop {float(evm[3]):.4f})", flush=True)

if ONLY:
    print(f"[dh] {'all ok' if not BAD else 'FAILED: ' + ', '.join(BAD)}")
    sys.exit(1 if BAD else 0)


# ---- lists -----------------------------------------------------------------------------------------------------------
S, NSEL, KSEL, Q, LD = 4, 5, 2048, 7, 2176
sel = rint(0, 5000, (S, NSEL, KSEL)).int()
sel[:, :, -300:] = -1                     # fewer positions than 2048
slot = torch.tensor([2, 0, 3], dtype=torch.int32)
anchor = torch.tensor([4100, 2500, 5000], dtype=torch.int32)
sel[2, 1, :50] = 4100 + torch.arange(50)  # planted entries ≥ the anchor (vLLM keeps i < anchor)
for layer in (1, 4):
    got = m.lists(sel.to(dev), NSEL, layer, slot.to(dev), anchor.to(dev), Q, LD).cpu()
    ref = torch.full((3 * Q, LD), -1, dtype=torch.int32)
    for b in range(3):
        s0 = sel[slot[b], layer].clone()
        s0[s0 >= anchor[b]] = -1
        for j in range(Q):
            ref[b * Q + j, :KSEL] = s0
            ref[b * Q + j, KSEL:KSEL + j + 1] = anchor[b] + torch.arange(j + 1)
    ok(f"lists layer {layer}", torch.equal(got, ref), f"{int((got != ref).sum())} of {ref.numel()} differ")

# ---- scale -----------------------------------------------------------------------------------------------------------
low = (randn(5, 128) * 3).bfloat16()
low[0, :4] = torch.tensor([0.0, -0.0, 1e-38, 3e38]).bfloat16()
ss = (randn(7).abs() + 0.5).bfloat16()
for s in (0, 6):
    got = m.scale(low.to(dev), ss[s:s + 1].to(dev)).cpu()
    ref = low * ss[s]
    ok(f"scale slot {s}", torch.equal(b16(got), b16(ref)))

# ---- lcadd -----------------------------------------------------------------------------------------------------------
V = 60416
L = (randn(3, V) * 4).bfloat16()
D = (randn(3, V) * 0.5).bfloat16()
L[0, :3], D[0, :3] = torch.tensor([1.0, -2.0, 3e38]).bfloat16(), torch.tensor([-1.0, 2.0, 3e38]).bfloat16()
for ldo in (V, V + 4):
    got = m.lcadd(L.to(dev), D.to(dev), ldo).cpu()
    ref = (L + D).float()
    same = torch.equal(got[:, :V].view(torch.int32), ref.view(torch.int32))
    pad = bool(torch.isnan(got[:, V:]).all()) if ldo > V else True
    ok(f"lcadd ldo {ldo}", same and pad, f"{int((got[:, :V].view(torch.int32) != ref.view(torch.int32)).sum())} differ"
       f"{'' if pad else ', pad written'}")

# ---- conf ------------------------------------------------------------------------------------------------------------
R, HR = 28, 40
H = rint(-3, 4, (HR, 3072)).float().bfloat16()
lowc = rint(-3, 4, (R, 128)).float().bfloat16()
w = (rint(-255, 256, (3200,)).float() / 256).bfloat16()
bias = (rint(-255, 256, (1,)).float() / 256).bfloat16()
hrow = rint(0, HR, (R,)).int()
got = m.conf(H.to(dev), hrow.to(dev), lowc.to(dev), w.to(dev), bias.to(dev)).cpu()
x = torch.cat([H[hrow.long()], lowc], 1)
ref = F.linear(x.to(dev), w.view(1, -1).to(dev), bias.to(dev)).squeeze(-1).float().cpu()
exact = ((x.double() @ w.double()) + bias.double()).float().bfloat16().float()
ok("conf (exact data) vs F.linear bf16", torch.equal(got.view(torch.int32), ref.view(torch.int32)),
   f"{int((got != ref).sum())} of {R} differ; vs exact sum + one rounding: {int((got != exact).sum())} differ")

# ---- qrows -----------------------------------------------------------------------------------------------------------
VQ, ND = 120832, 7
lg = randn(3, VQ)
qs = torch.zeros(S, ND, VQ)
qs_d = qs.to(dev)
m.qrows(lg.to(dev), slot.to(dev), 5, ND, qs_d)
ref = qs.clone()
for b in range(3):
    ref[slot[b], 5] = lg[b]
ok("qrows", torch.equal(qs_d.cpu(), ref))


# ---- rtn -------------------------------------------------------------------------------------------------------------
def rtn_ref(wf):  # fp32 [n, k] → codes uint8 [n, k/2], scales bf16 bits [n, k/128] (dhead.h's rule)
    n, k = wf.shape
    gr = wf.view(n, k // 128, 128)
    s = (gr.abs().amax(-1) / 7.5).bfloat16()
    sf = s.float()[..., None]
    q = torch.where(sf > 0, torch.round(gr / torch.where(sf > 0, sf, torch.ones_like(sf))).clamp(-8, 7),
                    torch.zeros_like(gr))
    c = (q + 8).to(torch.uint8).view(n, k)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous(), b16(s)


n, k = 300, 384  # a partial 128-row block
w8 = (randn(n, k) * 50).clamp(-440, 440).to(torch.float8_e4m3fn)
bs = (randn((n + 127) // 128, k // 128).abs() * 1e-3 + 1e-5).bfloat16()
w8[5, 128:256] = 0                                    # a zero group
wf = w8.float() * bs.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
gc, gs = m.rtn_fp8(w8.view(torch.uint8).contiguous(), b16(bs))
rc, rs = rtn_ref(wf)
ok("rtn fp8-block", torch.equal(gc, rc) and torch.equal(gs, rs),
   f"codes {int((gc != rc).sum())} of {rc.numel()}, scales {int((gs != rs).sum())} of {rs.numel()} differ")
wb = (randn(n, k) * 0.02).bfloat16()
wb[7, :128] = 0
wb[9, :8] = torch.tensor([7.5, -7.5, 2.5, -2.5, 3.5, -0.5, 0.5, 1.5])  # amax 7.5 → s 1: ties to even, the clamp
wb[9, 8:128] = 0.25
gc, gs = m.rtn_bf16(b16(wb))
rc, rs = rtn_ref(wb.float())
ok("rtn bf16", torch.equal(gc, rc) and torch.equal(gs, rs),
   f"codes {int((gc != rc).sum())} of {rc.numel()}, scales {int((gs != rs).sum())} of {rs.numel()} differ")
planted = [int(c) for c in rc[9, :4]]
print(f"[dh] rtn planted row codes {planted} (expect lo|hi<<4 of q+8: 7.5→7, −7.5→−8, 2.5→2, −2.5→−2, 3.5→4, −0.5→0)")

# ---- dlin (wiring) ---------------------------------------------------------------------------------------------------
n, k, M = 256, 384, 5
wb = (randn(n, k) * 0.05).bfloat16()
codes, scl = m.rtn_bf16(b16(wb))
q4 = torch.stack([(codes & 15).short() - 8, (codes >> 4).short() - 8], -1).view(n, k).double()
W = q4 * scl.view(torch.bfloat16).double().repeat_interleave(128, 1)
xb = randn(M, k).bfloat16()
y = m.dlin(codes.to(dev), scl.to(dev), xb.to(dev)).cpu()
amax = xb.float().abs().amax(1, keepdim=True)
st = torch.clamp(amax * torch.tensor(1 / 448, dtype=torch.float32), min=1e-30)
xq = (xb.float() / st).to(torch.float8_e4m3fn).double() * st.double()
yr = xq @ W.T
rel = float((y.double() - yr).norm() / yr.norm())
ok("dlin wiring (RTN codes → make / act / gemm)", rel <= 1e-2, f"rel. error {rel:.2e}")

# ---- fuse (P3211 / P3212) --------------------------------------------------------------------------------------------
def eqt(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


good = True
for T in (7, 28, 1):
    xa = (randn(T, 3072) * 3).bfloat16()
    xa[0] = 0 if T > 1 else xa[0]  # (a zero row: amax 0)
    xb = randn(T, 3072).bfloat16()
    w = (randn(3072) * 0.3 + 1).bfloat16()
    for bb in (torch.empty(0, dtype=torch.bfloat16), xb):
        r0 = m.rms(xa.to(dev), bb.to(dev), w.to(dev), False)
        r1 = m.rms(xa.to(dev), bb.to(dev), w.to(dev), True)
        good &= all(eqt(u, v) for u, v in zip(r0[:1] + r0[2:], r1[:1] + r1[2:]))
        good &= not bb.numel() or eqt(r0[1], r1[1])
ok("fuse rmsnorm_q8 == rmsnorm + dlin_act (T 7 / 28 / 1, with / without the sum)", good)
good = True
for M, n in ((7, 4608), (28, 4608), (1, 1536), (4, 1536)):
    gg, uu = (randn(M, n) * 4).bfloat16(), (randn(M, n) * 2).bfloat16()
    if M > 1:
        gg[1], uu[1] = 0, 0
    good &= all(eqt(u, v) for u, v in zip(m.silu(gg.to(dev), uu.to(dev), False), m.silu(gg.to(dev), uu.to(dev), True)))
ok("fuse dhead_silu_q8 == silu_mul + dlin_act (7 / 28 × 4608, 1 / 4 × 1536)", good)
good = True
for B in (1, 4):
    xx, sc = randn(B, 128).bfloat16(), (torch.rand(1, generator=g) * 3).bfloat16()
    good &= all(eqt(u, v) for u, v in zip(m.scl(xx.to(dev), sc.to(dev), False), m.scl(xx.to(dev), sc.to(dev), True)))
ok("fuse dhead_scale_q8 == dhead_scale + dlin_act (1 / 4 × 128)", good)
good = True
for M, k in ((7, 1024), (28, 4096), (4, 6144)):
    xx = randn(M, k).bfloat16().to(dev)
    good &= all(eqt(u, v) for u, v in zip(m.actp(xx, False), m.actp(xx, True)))
ok("fuse dlin_act PDL copy == dlin_act (7 × 1024, 28 × 4096, 4 × 6144)", good)
good = True
for M in (7, 28):
    qkv = (randn(M, 1600) * 2).bfloat16()
    qkv[0, :1024] = 0  # (a zero c_q row)
    wq, wkv = (randn(1024) * 0.3 + 1).bfloat16(), (randn(512) * 0.3 + 1).bfloat16()
    r0 = m.prep(qkv.to(dev), wq.to(dev), wkv.to(dev), False)
    r1 = m.prep(qkv.to(dev), wq.to(dev), wkv.to(dev), True)
    good &= all(eqt(u, v) for u, v in zip(r0, r1))
ok("prep attn_prep_q8 == attn_prep + dlin_act of c_q (M 7 / 28, a zero row)", good)

# ---- fuse2 (P3216) ----------------------------------------------------------------------------------------------
good = True
H = 3072
tab = (randn(9, H) * 2).bfloat16().to(dev)          # (source rows / H_s rows)
emb = (randn(64, H) * 0.05).bfloat16().to(dev)      # (embedding rows)
wa, wb = (randn(H) * 0.3 + 1).bfloat16().to(dev), (randn(H) * 0.3 + 1).bfloat16().to(dev)
none = torch.empty(0, dtype=torch.bfloat16, device=dev)
for T in (1, 4):
    lrow = torch.randint(0, 9, (T,), generator=g).int().to(dev)
    rrow = torch.randint(0, 64, (T,), generator=g).int().to(dev)
    for lw in (wa, none):  # (the fusion's input: both halves normed; a correction's: the left half as stored)
        r0 = m.pair(tab, lrow, lw, emb, rrow, wb, False)
        r1 = m.pair(tab, lrow, lw, emb, rrow, wb, True)
        good &= all(eqt(u, v) for u, v in zip(r0, r1))
ok("fuse2 rmsnorm_pair_q8 == gather + 2 norms + row copies + dlin_act (T 1 / 4, left normed / as stored)", good)
good = True
for T in (7, 28):
    a0, b0 = (randn(T, H) * 3).bfloat16().to(dev), randn(T, H).bfloat16().to(dev)
    good &= all(eqt(u, v) for u, v in zip(m.norm2(a0, wa, b0, wb, False), m.norm2(a0, wa, b0, wb, True)))
ok("fuse2 rmsnorm2_q8 == rmsnorm + rmsnorm_q8 (T 7 / 28)", good)
sel5 = rint(0, 9000, (4, 5, 2048)).int()
sel5[:, :, -200:] = -1
sl4 = torch.tensor([3, 0, 2, 1], dtype=torch.int32).to(dev)
an4 = torch.tensor([8192, 8190, 5000, 8100], dtype=torch.int32).to(dev)
ok("fuse2 dhead_lists_all == dhead_lists a layer (5 layers, B 4 × Q 7)",
   eqt(m.lists_all(sel5.to(dev), 5, 5, sl4, an4, 7, 2176, False),
       m.lists_all(sel5.to(dev), 5, 5, sl4, an4, 7, 2176, True)))
xg = randn(28, H).bfloat16().to(dev)
gg0, gg1, gg2 = (randn(H).bfloat16().to(dev) for _ in range(3))
fg = randn(4, H).bfloat16().to(dev)
ok("fuse2 dhead_gate_add3 == gate_add × 3 (B 4 × Q 7)",
   eqt(m.gate3(xg, 7, gg0, gg1, gg2, fg, False), m.gate3(xg, 7, gg0, gg1, gg2, fg, True)))

# ---- chain (P3210–P3212 together) ------------------------------------------------------------------------------------
CH = [(8192, 1024), (4096, 3072), (3072, 4096), (4608, 3072), (4608, 3072), (3072, 4608)]


def chain_run(M, mode, iters, flush, graph=False):
    xq, xo = randn(M, 1024).bfloat16().to(dev), randn(M, 4096).bfloat16().to(dev)
    xa, xb = (randn(M, 3072) * 3).bfloat16().to(dev), randn(M, 3072).bfloat16().to(dev)
    wi, wp = (randn(3072) * 0.3 + 1).bfloat16().to(dev), (randn(3072) * 0.3 + 1).bfloat16().to(dev)
    return m.chain([c for c, _ in CW], [sc for _, sc in CW], xq, xo, xa, xb, wi, wp, mode, iters, flush, graph)


# ---- dec2 (P3210) ----------------------------------------------------------------------------------------------------
# (name, n, k, kind, calls a drafting): kind L / L2 at 7·B rows (L2: two matrices of one k), B / B2 at B rows
SH = [("q_b", 8192, 1024, "L", 5), ("gate", 4096, 3072, "L", 5), ("o", 3072, 4096, "L", 5),
      ("mlp gate+up", 4608, 3072, "L2", 5), ("mlp down", 3072, 4608, "L", 5), ("head", 60416, 3072, "L", 1),
      ("eh", 3072, 6144, "B", 1), ("lc gate+up", 1536, 6144, "B2", 7), ("lc down", 128, 1536, "B", 7),
      ("lc out", 60416, 128, "B", 7)]


def mat(n, k):  # random codes, checkpoint-like bf16 scales
    c = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    sc = (torch.rand(n, k // 128, generator=g) * 0.01 + 0.001).bfloat16()
    return c.to(dev), b16(sc).to(dev)


def cfgs(M, nsc):  # (S, D, NT): the decode kind (S −1), dec2 schedules, the rule (0). K splits above 16 rows (NT 1 / 2,
    # several row CTAs) and narrower S 1 CTAs were slower than S 1 there (12-26 runs t3 / t4): not offered
    nt = min(4, (M + 7) // 8)
    out = [(-1, 0, 0), (1, 2, nt), (1, 4, nt)]
    for S in (2, 4, 8):
        if M <= 16 and nsc >= S and -(-nsc // S) * nt <= 12:
            out += [(S, 2, nt), (S, 4, nt)]
    return out + [(0, 0, 0)]


def cfgs3(M):  # dec3 (S 102 / 104 / 108: 2 / 4 / 8 warps a pair, the groups round-robin), D 2 / 4
    return [(S, D, 0) for S in (102, 104, 108) for D in (2, 4)]


def lab(S, D, NT):
    return "dec" if S < 0 else ("rule" if S == 0 else (f"R{S - 100}D{D}" if S >= 100 else f"S{S}D{D}"))


tot = {}
for B in (1, 4):
    for name, n, k, kind, cnt in SH:
        M = (7 * B) if kind.startswith("L") else B
        two = kind.endswith("2")
        c1, s1 = mat(n, k)
        c2, s2 = mat(n, k) if two else (torch.empty(0, dtype=torch.uint8, device=dev),) * 2
        q, qs = m.act(randn(M, k).bfloat16().to(dev))
        res, base = {}, None
        for S, D, NT in cfgs(M, k // 128) + cfgs3(M):
            y, y2, _ = m.i4time(c1, s1, c2, s2, q, qs, S, D, NT, 1, False)
            if base is None:
                base = (b16(y), b16(y2))
            elif not (torch.equal(b16(y), base[0]) and torch.equal(b16(y2), base[1])):
                ok(f"dec2 {name} M {M} {lab(S, D, NT)} == dec", False)
            if a.time == "all" or (a.time == "dec3" and S >= 100):
                res[(S, D, NT)] = [float(m.i4time(c1, s1, c2, s2, q, qs, S, D, NT, 20, True)[2])]
                if kind.startswith("B") and name != "eh":
                    res[(S, D, NT)].append(float(m.i4time(c1, s1, c2, s2, q, qs, S, D, NT, 50, False)[2]))
        if a.time == "dec3":
            fl = (2 if two else 1) * (n // 32) * (k // 128) * 2112 / 237.6e9 * 1e3
            bk = min(res, key=lambda x: res[x][0])
            print(f"[dh] t3 B {B} {name} {n}×{k} M {M}: " + " · ".join(
                f"{lab(*x)} {'/'.join(f'{v:.4f}' for v in res[x])}" for x in res) +
                f" ms · best {lab(*bk)} ×{res[bk][0] / fl:.2f} (floor {fl:.4f})", flush=True)
        if a.time == "all":
            fl = (2 if two else 1) * (n // 32) * (k // 128) * 2112 / 237.6e9 * 1e3
            bk = min((x for x in res if x[0] >= 0), key=lambda x: res[x][0])
            print(f"[dh] t B {B} {name} {n}×{k} M {M}: " + " · ".join(
                f"{lab(*x)} {'/'.join(f'{v:.4f}' for v in res[x])}" for x in res) +
                f" ms · best {lab(*bk)} {res[bk][0]:.4f} (floor {fl:.4f}, ×{res[bk][0] / fl:.2f}; dec ×"
                f"{res[(-1, 0, 0)][0] / fl:.2f}; rule ×{res[(0, 0, 0)][0] / fl:.2f})", flush=True)
            t = tot.setdefault(B, [0.0, 0.0, 0.0, 0.0])
            t[0] += cnt * res[(-1, 0, 0)][0]
            t[1] += cnt * res[bk][0]
            t[2] += cnt * res[(0, 0, 0)][0]
            t[3] += cnt * fl
ok("dec2 == dec bitwise at the drafter's shapes (B 1, 4; every schedule)", not any(x.startswith("dec2 ") for x in BAD))
for M in (13, 40):  # two token tiles under the splits; two 32-row passes
    c1, s1 = mat(4096, 3072)
    c2, s2 = mat(1536, 3072)
    q, qs = m.act(randn(M, 3072).bfloat16().to(dev))
    y0, z0, _ = m.i4time(c1, s1, c2, s2, q, qs, -1, 0, 0, 1, False)
    good = True
    for S, D, NT in cfgs(M, 24) + cfgs3(M):
        y, z, _ = m.i4time(c1, s1, c2, s2, q, qs, S, D, NT, 1, False)
        good &= torch.equal(b16(y), b16(y0)) and torch.equal(b16(z), b16(z0))
    ok(f"dec2 == dec bitwise at {M} rows (4096 + 1536 × 3072, every schedule)", good)
CW = [mat(n, k) for n, k in CH]
CHF = sum((n // 32) * (k // 128) * 2112 for n, k in CH) / 237.6e9 * 1e3
MODES = ((0, "dec"), (1, "P3210"), (5, "P3210+P3212"), (3, "P3210+P3211"), (7, "P3210+P3211+P3212"),
         (15, "P3210–P3212+P3215"))
GMODES = ((7, "graph P3210–P3212"), (15, "graph P3210–P3212+P3215"))  # (--time graph: the chain replayed as a graph)
for M in (7, 28):
    outs = {}
    for mode, name in (MODES if a.time != "graph" else ()) + (GMODES if a.time == "graph" else ((15, "graph"),)):
        g.manual_seed(1000 + M)  # (the same inputs in every mode)
        tm = a.time in ("chain", "graph")
        r = chain_run(M, mode, 20 if tm else 1, tm, name.startswith("graph"))
        outs[name] = r
    if "dec" not in outs:  # (graph-only timing: the reference chain once, untimed)
        g.manual_seed(1000 + M)
        outs = {"dec": chain_run(M, 0, 1, False), **outs}
    ref = outs["dec"]
    same = all(all(eqt(u, v) for u, v in zip(ref[:6], r[:6])) for r in outs.values())
    ok(f"chain M {M}: every mode == the decode kind's chain, bitwise", same)
    if a.time in ("chain", "graph"):
        print(f"[dh] tc chain M {M} (L2-cold, one layer's INT4 linears + their activation launches): " +
              " · ".join(f"{name} {float(r[6]):.4f}" for name, r in outs.items()) +
              f" ms (weight bytes floor {CHF:.4f})", flush=True)
for B, t in sorted(tot.items()):
    print(f"[dh] t drafting B {B} (L2-cold calls, Σ calls × ms): dec {t[0]:.3f} ms → best {t[1]:.3f} · rule {t[2]:.3f}"
          f" (byte floor {t[3]:.3f})", flush=True)

print(f"[dh] {'all ok' if not BAD else 'FAILED: ' + ', '.join(BAD)}")
sys.exit(1 if BAD else 0)
