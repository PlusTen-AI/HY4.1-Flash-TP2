#!/usr/bin/env python3
"""test_moe.py — kernels/moe (moe.h) on synthetic data (no checkpoint):
1. router: the bf16 instantiation (Hy4.1) == HY4's fp16 instantiation, bitwise (logits, ids, w), on router weights exact
   in both formats, T = 1, 6, 32, 33, 300, P2603 / P2604 off and on (decode, fused decode route, prefill, P2604 logits)
2. experts == a reference built from the library's verified pieces, bitwise (yl): per (token, slot) the library's
   row-major chain k_ref on the rank's checkpoint slices (gate‖up, then down), torch for the elementwise steps (bf16
   w13, SwiGLU-clamp in fp32 with silu x / (1 + exp(−x)): torch's exp if it equals the kernel's expf on every bf16
   input, else the kernel's own silu helper), the library's quantizer k_act_tok, fl(d · w) → bf16, the slot-order fp32
   sum → bf16. Synthetic full-width experts sliced as the tensor table does (gate rows 768r…, up rows 1536 + 768r…,
   down K slice), ranks 0 and 1; skewed random routing (repeated experts, several n8 tiles / 64-row tiles), T = 1, 5,
   32, 33, 700 (decode and prefill paths, both plans); batch invariance: T < 700 and a T = 1 call on row 345 equal to
   the same rows of T = 700. Intermediate buffers poisoned (NaN) before every call.
3. P2735 / P2736 (prefill experts) == the defaults before them (P2729 + P2730 + P2732, themselves == the base:
   --old-arms repeats those), bitwise: yl and the down input (hq, hs), T = 33 / 700 / 1144 / 2414 / 8192, uniform and
   skewed routing.
4. (--time) ms by stage of one moe_experts call at T = 8192 (uniform, skewed, 16 hot experts) and 1144 / 2414 (uniform),
   the defaults before P2735 / P2736 against them; (--ko, the knockout build tests/bind/moe_ko.cu) the k_ws
   knockouts at T = 8192 (HY41_MOE_KO: 1 no MMA, 2 no INT4 decode, 4 no operand copies, 8 no epilogue, sums) and
   (--trace) item durations and mbarrier wait shares.
5. P2731 (decode T ≤ 8, one launch) == the base, bitwise yl, T = 1…8 on real routing windows (--routes) or skewed;
   (--dec-time) one call's µs as a CUDA graph, L2 flushed, at 1 / 8 / 32 rows against the byte floor.
  tools/agent.sh moe --gpu python3 engine/tests/test_moe.py [--time]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-moe.log")
ap.add_argument("--time", action="store_true", help="section 4: ms by stage at T = 8192")
ap.add_argument("--routes", default="", help="section 5: real routing windows (json r1 / r8 / r32: [layer][rows][16])")
ap.add_argument("--route-time", action="store_true", help="section 6: route call µs, old order vs P2616")
ap.add_argument("--dec-time", action="store_true", help="section 5: decode call ms (graph, L2 flushed) at 1 / 8 / 32 rows")
ap.add_argument("--ko", action="store_true", help="the knockout build (tests/bind/moe_ko.cu: the same kernels + knockouts)")
ap.add_argument("--ko-time", action="store_true", help="section 4: the knockout timings (with --ko)")
ap.add_argument("--t-arms", default="before,P2735 + P2736", help="section 4: arms timed (comma list)")
ap.add_argument("--s3-arms", default="", help="section 3: only these new arms (comma list; default all)")
ap.add_argument("--trace", action="store_true", help="section 4 (with --ko): item traces and mbarrier waits, T = 8192")
ap.add_argument("--only", default="", help="sections to run (e.g. 3,4; default all)")
ap.add_argument("--old-arms", action="store_true", help="section 3: also P2729 / P2730 / P2732 against the base")
a = ap.parse_args()
m = ext.load("moeko" if a.ko else "moe", ["tests/bind/moe_ko.cu" if a.ko else "src/kernels/moe/moe.cu",
                                          "src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"],
             log=a.log)


def want(n):
    return not a.only or str(n) in a.only.split(",")


print("[moe] built", flush=True)
dev = torch.device("cuda")
E, TOPK, H, LAT, IR = 512, 16, 3072, 1536, 768
BAD = []


def ok(name, cond, detail=""):
    print(f"[moe] {name}: {'ok' if cond else 'FAIL'}{' · ' + detail if detail else ''}", flush=True)
    if not cond:
        BAD.append(name)


def b16(t):
    return t.contiguous().view(torch.int16)


def b32(t):
    return t.contiguous().view(torch.int32)


g = torch.Generator(device=dev).manual_seed(20261225)


def randn(*s):
    return torch.randn(*s, generator=g, device=dev)


def rbytes(*s):
    return torch.randint(0, 256, s, generator=g, device=dev, dtype=torch.uint8)


# ---- 1. router: bf16 instantiation vs HY4's fp16 instantiation ----------------------------------------------------------
TR = [1, 6, 32, 33, 300]
wr = (randn(E, H) * 0.02).to(torch.bfloat16)
wr = torch.where(wr.float().abs() < 2.0 ** -14, torch.zeros_like(wr), wr).contiguous()  # fp16 normals only
wr16 = wr.half().contiguous()
assert torch.equal(wr16.float(), wr.float()), "router weights not exact in fp16"
bias = (randn(E) * 0.02).float().contiguous()
xr = randn(max(TR), H).to(torch.bfloat16).contiguous()
m.set_layer(wr, bias, torch.zeros(16, dtype=torch.uint8, device=dev))
m.scratch(8192)
m.set_patch("moe_route_seq", False)  # section 1 tests the old order's kernels (P2616: section 6)
PATCHES = ["moe_route_topk", "moe_route_pf"]
res = {}
for on in ((False, True) if want(1) else ()):
    for p_ in PATCHES:
        m.set_patch(p_, on)
    for T in TR:
        xs = xr[:T].contiguous()
        for inst in ("f16", "bf16"):
            ids, w = m.route_f16(wr16, xs) if inst == "f16" else m.route(xs)
            res[on, T, inst] = (ids.clone(), b32(w).clone(), b32(m.logits(T)).clone())
for p_ in PATCHES:
    m.set_patch(p_, True)  # the defaults (patches.def)
for T in (TR if want(1) else ()):
    base = res[False, T, "f16"]
    for on in (False, True):
        for inst in ("f16", "bf16"):
            if (on, inst) == (False, "f16"):
                continue
            r = res[on, T, inst]
            same = [torch.equal(x_, y_) for x_, y_ in zip(base, r)]
            ok(f"1. router T={T} {inst} patches {'on' if on else 'off'} == fp16 base", all(same),
               "" if all(same) else "differ: " + ", ".join(n for n, s in zip(("ids", "w", "logits"), same) if not s))
    ids = base[0]
    ok(f"1. router T={T} ids sane", bool(((ids >= 0) & (ids < E)).all()) and
       all(len(set(row)) == TOPK for row in ids.tolist()))

m.set_patch("moe_route_seq", True)

# ---- 2. experts ---------------------------------------------------------------------------------------------------------
# silu: torch's exp against the kernel's expf, every bf16 input
gall = torch.arange(-32768, 32768, dtype=torch.int32, device=dev).to(torch.int16).view(torch.bfloat16)
gall = gall[torch.isfinite(gall.float())].contiguous()


def silu_torch(gb):
    gg = gb.float().clamp(max=10.0)
    return (gg / (1.0 + torch.exp(-gg))).to(torch.bfloat16)


nd = int((b16(silu_torch(gall)) != b16(m.silu(gall))).sum())
USE_HELPER = nd > 0
print(f"[moe] silu: torch exp vs kernel expf differ on {nd} of {gall.numel()} bf16 inputs → reference silu from "
      f"{'the kernel helper' if USE_HELPER else 'torch'}", flush=True)


def silu_ref(gb):
    return m.silu(gb.contiguous()) if USE_HELPER else silu_torch(gb)


def scales(*s):  # bf16 bits, magnitudes that drive g / u past the ±10 clamp now and then
    return b16((randn(*s).abs() * 0.03 + 1e-3).to(torch.bfloat16))


# full-width synthetic experts, the checkpoint's form: gate_up_proj_packed [512, 3072 rows, 1536 / 2 B] (gate rows
# 0..1535, up rows 1536..3071), scales [512, 3072, 12]; down_proj_packed [512, 1536 rows, 768 B], scales [512, 1536, 12]
FGU, FGUS = rbytes(E, 2 * LAT, LAT // 2), scales(E, 2 * LAT, LAT // 128)
FDN, FDNS = rbytes(E, LAT, LAT // 2), scales(E, LAT, LAT // 128)

TX = 700
xl = randn(TX, LAT).to(torch.bfloat16).contiguous()
hot = torch.ones(E, device=dev)
hot[:20] = 40.0  # 20 hot experts: many rows an expert (several n8 tiles at T ≤ 32, several 64-row tiles at 700)
rid = torch.multinomial(hot.expand(TX, E).contiguous(), TOPK, replacement=False, generator=g).int().contiguous()
rw = (torch.rand(TX, TOPK, generator=g, device=dev) * 0.5).float().contiguous()
cnt = torch.bincount(rid.flatten().long(), minlength=E)
print(f"[moe] routing T={TX}: {(cnt > 0).sum().item()} experts, max {cnt.max().item()} rows; T=32: "
      f"max {torch.bincount(rid[:32].flatten().long(), minlength=E).max().item()} rows", flush=True)


def ref_yl(T, S):
    """S = (gu codes [512, 1536, 768], gu scales, dn codes [512, 1536, 384], dn scales) of the rank"""
    gu, gus, dn, dns = S
    xq, xs = m.act(xl[:T].contiguous())
    ids, w = rid[:T], rw[:T]
    O = torch.zeros(T, TOPK, LAT, device=dev)
    for e in ids.unique().tolist():
        rows, slot = torch.where(ids == e)
        w13 = m.ref(xq[rows].contiguous(), xs[rows].contiguous(), gu[e], gus[e]).to(torch.bfloat16)
        act = silu_ref(w13[:, :IR])
        h = (act.float() * w13[:, IR:].float().clamp(-10.0, 10.0)).to(torch.bfloat16).contiguous()
        hq, hs = m.act(h)
        d = m.ref(hq, hs, dn[e], dns[e])
        O[rows, slot] = (d * w[rows, slot][:, None]).to(torch.bfloat16).float()
    acc = torch.zeros(T, LAT, device=dev)
    for k in range(TOPK):
        acc = acc + O[:, k]
    return acc.to(torch.bfloat16)


for r in (0, 1):
    S = (torch.cat([FGU[:, IR * r:IR * r + IR], FGU[:, LAT + IR * r:LAT + IR * r + IR]], 1).contiguous(),
         torch.cat([FGUS[:, IR * r:IR * r + IR], FGUS[:, LAT + IR * r:LAT + IR * r + IR]], 1).contiguous(),
         FDN[:, :, (IR // 2) * r:(IR // 2) * (r + 1)].contiguous(),
         FDNS[:, :, (IR // 128) * r:(IR // 128) * (r + 1)].contiguous())
    m.set_layer(wr, bias, m.pack(*S))
    if not want(2):
        continue
    out = {}
    for T in (700, 1, 5, 32, 33):
        m.poison()
        out[T] = m.experts(xl[:T].contiguous(), rid[:T].contiguous(), rw[:T].contiguous()).clone()
        ref = ref_yl(T, S)
        bad = (b16(out[T]) != b16(ref))
        dmax = (out[T].float() - ref.float()).abs().max().item()
        ok(f"2. rank {r} T={T} ({'decode' if T <= 32 else 'prefill'}) == reference", not bool(bad.any()),
           f"{int(bad.sum())} of {bad.numel()} values differ, max |diff| {dmax:.3g}, |ref| max "
           f"{ref.float().abs().max().item():.3g}" if bad.any() else f"|yl| max {ref.float().abs().max().item():.3g}")
        if T < 700:
            ok(f"2. rank {r} T={T} rows == T=700 rows", torch.equal(b16(out[T]), b16(out[700][:T])))
    m.poison()
    y1 = m.experts(xl[345:346].contiguous(), rid[345:346].contiguous(), rw[345:346].contiguous())
    ok(f"2. rank {r} T=1 row 345 == T=700 row 345", torch.equal(b16(y1), b16(out[700][345:346])))
del S

# ---- 3. P2729 moe_pf_fuse / P2730 moe_pf_pw == the base (both off), bitwise: yl and the down input (hq, hs) ---------
# the rank-1 experts packed above; uniform and skewed routing (expert weights e^(σ·N(0,1)), σ = 1), T = 33, 700, 8192
XB = randn(8192, LAT).to(torch.bfloat16).contiguous()


def routing(T, sig):
    pw = torch.exp(randn(E) * sig) if sig > 0 else torch.ones(E, device=dev)
    ids_ = torch.multinomial(pw.expand(T, E).contiguous(), TOPK, replacement=False, generator=g).int().contiguous()
    return ids_, (torch.rand(T, TOPK, generator=g, device=dev) * 0.5).float().contiguous()


ROUT = {(T, sig): routing(T, sig) for T in (33, 700, 1144, 2414, 8192) for sig in (0.0, 1.0)}
ARMS = ((False, False, False), (True, False, False), (True, True, False), (False, True, False), (True, True, True))
# (P2729 moe_pf_fuse, P2730 moe_pf_pw, P2732 moe_pf_epi); first = base
NEW = (("P2735", True, False), ("P2736", False, True), ("P2735 + P2736", True, True))
# (name, moe_pf_tmaw, moe_pf_silut); retired 12-30: P2733 moe_pf_skip, P2734 moe_pf_mix (code in 5e5b62d1), P2737 moe_pf_l2pf


def arm(fu, pw, ep=True, tw=False, lt=False):
    m.set_patch("moe_pf_fuse", fu)
    m.set_patch("moe_pf_pw", pw)
    m.set_patch("moe_pf_epi", ep)
    m.set_patch("moe_pf_tmaw", tw)
    m.set_patch("moe_pf_silut", lt)


def call(T, ids_, w_):
    m.poison()
    y_ = m.experts(XB[:T].contiguous(), ids_, w_).clone()
    hq_, hs_, inf_ = m.inter(T * TOPK)
    return y_, hq_.clone(), hs_.clone(), inf_.tolist()


def ndiff(r0, r1):
    return [int((b16(r0[0]) != b16(r1[0])).sum()), int((r0[1] != r1[1]).sum()), int((b32(r0[2]) != b32(r1[2])).sum())]


for (T, sig), (ids_, w_) in (ROUT.items() if want(3) else ()):
    if a.old_arms and T in (33, 700, 8192):
        got = []
        for fu, pw, ep in ARMS:
            arm(fu, pw, ep)
            got.append(call(T, ids_, w_))
        for (fu, pw, ep), r1 in zip(ARMS[1:], got[1:]):
            nd = ndiff(got[0], r1)
            name = " + ".join(n for n, on in (("P2729", fu), ("P2730", pw), ("P2732", ep and fu and pw)) if on)
            ok(f"3. {name} T={T} σ={sig:g} == base ({got[0][3][0]} tiles, {got[0][3][1]} experts)",
               nd == [0, 0, 0] and got[0][3] == r1[3], f"yl / hq / hs differ: {nd}")
    arm(True, True, True)
    r0 = call(T, ids_, w_)
    for name, tw, lt in NEW:
        if a.s3_arms and name not in a.s3_arms.split(","):
            continue
        arm(True, True, True, tw, lt)
        r1 = call(T, ids_, w_)
        nd = ndiff(r0, r1)
        ok(f"3. {name} T={T} σ={sig:g} == P2729 + P2730 + P2732 ({r0[3][0]} tiles, {r0[3][1]} experts)",
           nd == [0, 0, 0] and r0[3] == r1[3], f"yl / hq / hs differ: {nd}")
arm(True, True, True)

# ---- 4. ms by stage, T = 8192 (one layer call, after a warm one; 10 calls averaged) ------------------------------------
if a.time and want(4):
    STG = ("act", "plan", "gate/up", "swiglu+q", "down", "comb")
    # hot16: every token on experts 0…15 (own order) — weights mostly from L2: the kernels' SM-side time
    hot = torch.argsort(torch.rand(8192, E, generator=g, device=dev)[:, :TOPK], 1).int().contiguous()
    ROUT["hot16"] = (hot, (torch.rand(8192, TOPK, generator=g, device=dev) * 0.5).float().contiguous())
    # (P2729 alone, the base and its exact grid: run 1 / run 2 logs of 2026-12-26 — results/runs/2026-12-25-hy41/speed/6b-moe)
    # (P2729 + P2730 without P2732: run 9 of 12-26, hy41-k-moe 35b74512 — uniform 12.10, hot16 10.10 ms)
    # (C, 6f-moe frun1–3 of 12-26 — gate/up uniform / skewed / hot16: P2732 with epilogue warps 5.64 / 5.58 / 5.24,
    # interleaved (now P2732) 5.38 / 5.33 / 4.82, smooth schedule 5.41 / — / 4.75, h through shared memory 6.08 / 6.11
    # / 5.22 ms; P2732 off 6.01 / 5.99 / 5.23, 2026-12-25-hy41/speed/6f-moe frun1 / frun3)
    # 12-30 (P2735 / P2736): the defaults before them against them (2026-12-30-hy41-r3/pfmoe h3 / h4; P2733 / P2734 /
    # P2737 retired: patches.def)
    if a.ko and a.ko_time:
        for key in (0.0, "hot16"):
            ids_, w_ = ROUT[key] if key == "hot16" else ROUT[8192, key]
            arm(True, True, True)
            for ko in (1, 2, 4, 8, 11, 12, 13):  # (0 = the "before" arm below)
                os.environ["HY41_MOE_KO"] = str(ko)
                t = m.prof(XB, ids_, w_, 10, False)
                print(f"[moe] t {key if key == 'hot16' else f'σ={key:g}'} KO {ko:2d}           total {sum(t):7.3f} ms · " +
                      " · ".join(f"{n} {v:.3f}" for n, v in zip(STG, t)), flush=True)
            os.environ["HY41_MOE_KO"] = "0"
    if a.ko and a.trace:
        def tstats(tr, region, label):
            t = tr[region].cpu()
            it = t[:, :510]
            ok_ = it[:, :, 2] > 0
            t0, t1 = it[:, :, 2][ok_].double(), it[:, :, 3][ok_].double()
            kind = it[:, :, 0][ok_]
            lo, hi = t0.min(), t1.max()
            span = (hi - lo) / 1e3
            mid = (t0 >= lo + 0.1 * (hi - lo)) & (t0 <= lo + 0.9 * (hi - lo))
            for kd, kn in ((0, "gate/up"), (1, "down")):
                sel = kind == kd
                if not bool(sel.any()):
                    continue
                d = (t1 - t0)[sel] / 1e3
                dm = (t1 - t0)[sel & mid] / 1e3
                print(f"[moe] trace {label} {kn:7s}: {int(sel.sum())} items, µs mean {d.mean():.1f} · median "
                      f"{d.median():.1f} · p90 {d.quantile(0.9):.1f} · middle 80 % mean {dm.mean():.1f} · span {span:.0f} µs",
                      flush=True)
            w = t[:, 510:512]  # [64][2][4]: consumer / producer thread 0 (cycles)
            act = w[:, 0, 3] > 0
            if bool(act.any()):
                c, pr = w[act, 0].double(), w[act, 1].double()
                f = lambda x, i: float(x[:, i].sum() / x[:, 3].sum() * 100)  # noqa: E731
                print(f"[moe] waits {label}: consumer full {f(c, 0):.1f} % · gempty {f(c, 1):.1f} % · rfull {f(c, 2):.1f} % "
                      f"| producer empty {f(pr, 0):.1f} % · gready {f(pr, 1):.1f} % · rempty {f(pr, 2):.1f} % of their "
                      f"cycles ({int(act.sum())} CTAs)", flush=True)

        for key in (0.0, "hot16"):
            ids_, w_ = ROUT[key] if key == "hot16" else ROUT[8192, key]
            lab = key if key == "hot16" else f"σ={key:g}"
            for name, ko in (("before", 272), ("P2735 + P2736", 1272)):
                arm(True, True, True)
                os.environ["HY41_MOE_KO"] = str(ko)
                t = m.prof(XB, ids_, w_, 10, False)
                m.trace(True)  # one more call alone in the trace (a persistent CTA's item count varies by call)
                m.experts(XB, ids_, w_)
                tr = m.trace(False)
                os.environ["HY41_MOE_KO"] = "0"
                print(f"[moe] t {lab} {name} (KO {ko}) total {sum(t):7.3f} ms · " +
                      " · ".join(f"{n} {v:.3f}" for n, v in zip(STG, t)), flush=True)
                tstats(tr, 0, f"{lab} {name} k_ws<gu>")
                tstats(tr, 1, f"{lab} {name} k_ws<dn>")
        arm(True, True, True)
    for key in (0.0, 1.0, "hot16", 1144, 2414):
        if key in (1144, 2414):
            ids_, w_ = ROUT[key, 0.0]
            xT = XB[:key].contiguous()
        else:
            ids_, w_ = ROUT[key] if key == "hot16" else ROUT[8192, key]
            xT = XB
        for name, tw, lt in (("before", False, False),) + NEW:
            if name not in a.t_arms.split(","):
                continue
            arm(True, True, True, tw, lt)
            t = m.prof(xT, ids_, w_, 10, False)
            lab = key if key == "hot16" else f"T={key}" if key in (1144, 2414) else f"σ={key:g}"
            print(f"[moe] t {lab} {name:16s} total {sum(t):7.3f} ms · " +
                  " · ".join(f"{n} {v:.3f}" for n, v in zip(STG, t)), flush=True)
    arm(True, True, True)

# ---- 5. P2731 moe_dec_fused == the base (off), bitwise yl, T = 1 … 8; real routing windows when given ---------------
import json  # noqa: E402

if a.routes:
    RJ = json.load(open(a.routes))
    RR = {k: torch.tensor(v, dtype=torch.int32, device=dev) for k, v in RJ.items()}  # [41, rows, 16]
else:
    RR = {"r8": torch.stack([routing(8, 1.0)[0] for _ in range(8)])}
nL = RR["r8"].shape[0]
nd = 0
for T in (range(1, 9) if want(5) else ()):
    for L in range(nL):
        ids_ = RR["r8"][L, :T].contiguous()
        w_ = (torch.rand(T, TOPK, generator=g, device=dev) * 0.5).float().contiguous()
        x_ = randn(T, LAT).to(torch.bfloat16).contiguous()
        m.set_patch("moe_dec_fused", False)
        y0 = m.experts(x_, ids_, w_).clone()
        m.set_patch("moe_dec_fused", True)
        y1 = m.experts(x_, ids_, w_).clone()
        nd += int((b16(y0) != b16(y1)).sum())
if want(5):
    ok(f"5. P2731 T=1…8 × {nL} routings ({'real' if a.routes else 'skewed'}) == base", nd == 0, f"{nd} values differ")
if a.dec_time and a.routes:
    EB = 1824768  # an expert a rank (P41::kExpertBytes)
    for T, key in ((1, "r1"), (8, "r8"), (32, "r32")):
        ids_all = RR[key].contiguous()
        w_all = (torch.rand(*ids_all.shape, generator=g, device=dev) * 0.5).float().contiguous()
        x_ = randn(T, LAT).to(torch.bfloat16).contiguous()
        dist = sum(len(set(ids_all[L].flatten().tolist())) for L in range(nL)) / nL
        fl = dist * EB / 237.6e9 * 1e3
        arms = (("base", False), ("P2731", True)) if T <= 8 else (("base", False),)
        res = []
        for name, on in arms:
            m.set_patch("moe_dec_fused", on)
            res.append(f"{name} {m.graph_ms(x_, ids_all, w_all, 3) * 1e3:.1f} µs")
        print(f"[moe] t dec T={T} ({dist:.1f} experts a layer, byte floor {fl * 1e3:.1f} µs): " + " · ".join(res), flush=True)
    m.set_patch("moe_dec_fused", True)

# ---- 6. P2616 moe_route_seq (the router as a common BF16 linear, fp32 logits): deterministic, a token's logits the same
# alone and in any batch (decode kernel ≤ 64 rows, tiled above), against an fp64 reference; old-vs-new selections
if not want(6):
    print(f"[moe] {'ALL OK' if not BAD else 'FAILED: ' + ', '.join(BAD)}", flush=True)
    sys.exit(1 if BAD else 0)
m.set_layer(wr, bias, torch.zeros(16, dtype=torch.uint8, device=dev))
m.set_router_lin(wr.cpu().contiguous())
X6 = randn(8192, H).to(torch.bfloat16).contiguous()
m.set_patch("moe_route_seq", True)
ids_a, w_a = m.route(X6)
La = b32(m.logits(8192)).clone()
ids_b, w_b = m.route(X6)
Lb = b32(m.logits(8192)).clone()
ok("6. P2616 T=8192 repeat: logits / ids / w identical",
   torch.equal(La, Lb) and torch.equal(ids_a, ids_b) and torch.equal(b32(w_a), b32(w_b)))
bad6 = []
for T, r0 in ((1, 0), (1, 4321), (5, 17), (8, 8184), (9, 1000), (32, 0), (32, 5000), (33, 77), (64, 64), (65, 128),
              (100, 3000), (256, 0), (300, 7892)):
    m.route(X6[r0:r0 + T].contiguous())
    if not torch.equal(b32(m.logits(T)), La[r0:r0 + T]):
        bad6.append(f"T={T}@{r0}")
ok("6. P2616 a token's logits alone / in batches of 1 … 300 == in the T=8192 call (decode and tiled kernels)", not bad6,
   ", ".join(bad6))
xs64, ws64 = X6[:64].double(), wr.double()
ref = xs64 @ ws64.T
bound = (xs64.abs() @ ws64.abs().T) * H * 2.0 ** -24
err = (La[:64].view(torch.float32).double() - ref).abs()
ok("6. P2616 vs fp64 within the fp32 chain bound (k · 2^-24 · Σ|x·w|)", bool((err <= bound).all()),
   f"max err / Σ|x·w| = {(err / (xs64.abs() @ ws64.abs().T)).max().item():.2e}")
m.set_patch("moe_route_seq", False)
ids_o, _ = m.route(X6)
same = sum(set(a_.tolist()) == set(b_.tolist()) for a_, b_ in zip(ids_o, ids_a))
print(f"[moe] 6. old order vs P2616: top-16 sets identical on {same} of 8192 tokens (random inputs; information)",
      flush=True)
if a.route_time:
    flush = torch.empty(64 << 18, dtype=torch.float32, device=dev)  # 64 MB, read before each decode call (cold weights)
    res = []
    for T, cold in ((8192, False), (32, True), (8, True), (1, True)):
        xT = X6[:T].contiguous()
        line = []
        for name, on in (("old", False), ("P2616", True)):
            m.set_patch("moe_route_seq", on)
            m.route(xT)
            tot = 0.0
            for _ in range(20):
                if cold:
                    flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                m.route(xT)
                e1.record()
                torch.cuda.synchronize()
                tot += e0.elapsed_time(e1)
            line.append(f"{name} {tot / 20 * 1e3:.1f} µs")
        print(f"[moe] t route T={T} ({'L2 read-flushed' if cold else 'weights L2-warm'}): " + " · ".join(line), flush=True)
m.set_patch("moe_route_seq", True)

print(f"[moe] {'ALL OK' if not BAD else 'FAILED: ' + ', '.join(BAD)}", flush=True)
sys.exit(1 if BAD else 0)
