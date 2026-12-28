#!/usr/bin/env python3
"""test_fp8lin.py — the FP8 block linears and their neighbours on synthetic data at Hy4.1's rank shapes (no checkpoint):
q_b (8192 × 1024), linear_gate (SWA 8192 / DSA 4096 × 3072), o_proj (3072 × SWA 8192 / DSA 4096) on the format GEMM
(kGemmFp8e8: common gemmlib binding, UE8M0 power-of-two block scales, the upload's split rule), the absorb (W_UK, 32
heads), W_UV · gate (attn_out: SWA 32 / DSA 16 heads) and the router (moe_route).
  --probe   ms of the current pieces (decides which to change): prefill — GEMM alone on a quantized activation, GEMM + its
            act quant from bf16, the act quant alone, absorb, attn_out, the router (T 8192 / 1024 / 32 / 8 / 1); dec —
            the five GEMMs and the absorb at M 1 / 8 / 16 / 32 (cold weights) vs the byte floor
  default   out: P4780 out_q8 — attn_out_q == gemm_act_quant(kGemmFp8e8, attn_out(…)), bitwise (q bytes and scale bytes),
            32 / 16 heads × M 8192 / 2048 / 300 / 1; ms at M 8192 / 2048. gemm: P1022 e8_rast (q_b) and the library's
            other e8b prefill schedules (P900 tune_force) == the rule's output, bitwise, with their ms. dec: P1027
            e8_mid16 and mid picked through P900 at 9 / 16 / 32 rows == the rule's kernels, bitwise, with their µs. route:
            P2610 moe_route_ps == P2604 at T 33 / 300 / 1000 / 1024 / 8192, bitwise; ms at T 8192 / 1024. qfuse: P4781
            attn_q_fused == q_b + attn_q_absorb (q576 bitwise) at M 8192 / 2048 / 300 / 1; ms at M 8192 / 2048
Prefill M: 8192 (the eager chunk, step_prof's parts) and 2048 (a lane of the served chunk: P260 lanes of 2048 rows).
  docker (B): python3 engine/tests/test_fp8lin.py [--probe] [--only gemm,attn,route,dec,out,qfuse,prep]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--probe", action="store_true")
ap.add_argument("--only", default="", help="comma list: gemm, attn, route, out")
ap.add_argument("--log", default="/tmp/build-fp8lin.log")
ap.add_argument("--qf-time", action="store_true", help="qfuse: also the ms at M 8192 / 2048")
a = ap.parse_args()
ONLY = set(x for x in a.only.split(",") if x)
dev = torch.device("cuda")
g = torch.Generator(device=dev).manual_seed(20261226)
gc = torch.Generator().manual_seed(20261226)
BAD = []
FP8E8, PREFILL, EPI_BF16 = 4, 1, 0


def want(x):
    return not ONLY or x in ONLY


def ok(name, cond, detail=""):
    print(f"[fp8lin] {name}: {'ok' if cond else 'FAIL'}{' · ' + detail if detail else ''}", flush=True)
    if not cond:
        BAD.append(name)


def randn(*s, scale=1.0):
    return (torch.randn(*s, generator=g, device=dev) * scale).to(torch.bfloat16).contiguous()


def ms_loop(fn, iters):
    for _ in range(3):
        fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / iters


fl = ext.load("fp8lin", ["src/kernels/attn/attn.cu", "src/kernels/moe/moe.cu", "src/kernels/linear/linear.cu",
                         "src/kernels/gemm/gemm.cu", "src/core/weights.cc", "src/model/patches.cc"], log=a.log)
print("[fp8lin] built fp8lin", flush=True)
gl = ext.load("gemmlib", ["tests/bind/gemmlib_inst.cu", "src/core/weights.cc"], log=a.log)
print("[fp8lin] built gemmlib", flush=True)

GEMMS = [("q_b", 8192, 1024, 41), ("gate.swa", 8192, 3072, 30), ("gate.dsa", 4096, 3072, 11),
         ("o.swa", 3072, 8192, 30), ("o.dsa", 3072, 4096, 11)]  # name, n, k, layers a chunk
MS = (8192, 2048)


def e8_weight(n, k):
    w = torch.randint(0, 256, (n, k), generator=gc, dtype=torch.uint8)
    w[(w & 0x7F) == 0x7F] = 0x38  # no e4m3 NaN
    s = torch.pow(2.0, torch.randint(-10, -5, ((n + 127) // 128, k // 128), generator=gc).float()).contiguous()
    return gl.make(FP8E8, w, [s], [n], 0, 0)


if a.probe and want("gemm"):
    print("[fp8lin] probe gemm: ms (TFLOPS of 206) — GEMM alone (quantized activation) | act quant + GEMM from bf16 | "
          "act quant alone; path; chunk ms = layers × (act quant + GEMM)", flush=True)
    tot = {m: 0.0 for m in MS}
    for name, n, k, nl in GEMMS:
        h = e8_weight(n, k)
        for M in MS:
            x = randn(M, k)
            q, qs = gl.act_quant(x, FP8E8)
            it = 20 if M == 8192 else 50
            t_g = gl.bench(PREFILL, [h], [EPI_BF16], x, M, it, True, q, qs)
            t_b = gl.bench(PREFILL, [h], [EPI_BF16], x, M, it, True)
            t_a = ms_loop(lambda: gl.act_quant(x, FP8E8), it)
            tf = 2.0 * M * n * k / t_g / 1e9
            lanes = 8192 // M
            tot[M] += nl * lanes * t_b
            print(f"[fp8lin] gemm {name} n {n} k {k} split {gl.info(h)[4]} M {M}: {t_g:.4f} ({tf:.0f} TF) | {t_b:.4f} | "
                  f"act {t_a:.4f} · {gl.path(PREFILL, h, M, EPI_BF16)} · chunk {nl * lanes * t_b:.1f} ms "
                  f"(floor {nl * lanes * 2.0 * M * n * k / 206e9:.1f})", flush=True)
        gl.release(h)
    for M in MS:
        print(f"[fp8lin] gemm chunk total at M {M}: {tot[M]:.1f} ms", flush=True)

if a.probe and want("attn"):
    for M in MS:
        lanes = 8192 // M
        rows = torch.zeros(M, 5, dtype=torch.int32, device=dev)
        rows[:, 0] = torch.arange(M, device=dev, dtype=torch.int32)
        rows[:, 4] = M - 1
        q = randn(M, 32 * 256)
        uk = randn(32, 512, 192, scale=0.05)
        t = fl.bench(0, q, uk, rows, 1e4, 20 if M == 8192 else 50, False)
        byt = M * 32 * (256 + 576) * 2
        print(f"[fp8lin] absorb 32 heads M {M}: {t:.4f} ms ({byt / t / 1e6:.0f} GB/s of q + q576) · chunk "
              f"{41 * lanes * t:.1f} ms", flush=True)
        del q
        for H, nl in ((32, 30), (16, 11)):
            o = randn(M, H * 512)
            uv = randn(H, 256, 512, scale=0.05)
            gate = randn(M, H * 256)
            t = fl.bench(1, o, uv, gate, 0.0, 20 if M == 8192 else 50, False)
            print(f"[fp8lin] attn_out {H} heads M {M}: {t:.4f} ms · chunk {nl * lanes * t:.1f} ms", flush=True)

if a.probe and want("route"):
    wr = randn(512, 3072, scale=0.02)
    bias = (torch.randn(512, generator=g, device=dev) * 0.02).float().contiguous()
    for T, it in ((8192, 20), (1024, 50), (32, 200), (8, 200), (1, 200)):
        x = randn(T, 3072)
        t = fl.bench_route(wr, bias, x, it, True)
        print(f"[fp8lin] route T {T} (cold weights): {t * 1000:.1f} µs · 41 layers {41 * t:.2f} ms", flush=True)

if not a.probe and want("out"):
    for H in (32, 16):
        uv = randn(H, 256, 512, scale=0.05)
        for M in (8192, 2048, 300, 1):
            o = randn(M, H * 512)
            gate = randn(M, H * 256, scale=2.0)
            y = fl.out(o, uv, gate)
            qr, qsr = gl.act_quant(y, FP8E8)
            fl.set_patch("out_q8", True)
            for gp in (False, True):  # P4802 out_gpre: the gate words loaded before the K loop
                fl.set_patch("out_gpre", gp)
                q, qs = fl.out_q(o, uv, gate)
                same = torch.equal(q, qr) and torch.equal(qs, qsr)
                tag = " +out_gpre" if gp else ""
                ok(f"P4780 out_q{tag} {H} heads M {M} == act_quant(attn_out)", same,
                   "" if same else f"q differ {int((q != qr).sum())}, qs differ {int((qs != qsr).sum())}")
                if M in MS:
                    t = fl.bench(2, o, uv, gate, 0.0, 20 if M == 8192 else 50, False)
                    print(f"[fp8lin] attn_out_q{tag} {H} heads M {M}: {t:.4f} ms", flush=True)
            fl.set_patch("out_gpre", False)

if a.probe and want("dec"):
    # decode / verify (dec kind, cold weights, bf16 activation as aproj passes it): the five FP8 shapes and the absorb at
    # M 1 / 8 / 16 / 32 (16: c = 4's rule-① verify widths, 13.6–18.3 rows), µs vs the byte floor (weights ÷ 237 GB/s)
    tot = {}
    for name, n, k, nl in GEMMS:
        h = e8_weight(n, k)
        for M in (1, 8, 16, 32):
            x = randn(M, k)
            t = gl.bench(0, [h], [EPI_BF16], x, M, 200, True)
            fl_ = n * k / 237e3
            tot[M] = tot.get(M, 0.0) + nl * t
            print(f"[fp8lin] dec {name} M {M}: {t * 1000:.1f} µs (floor {fl_:.1f}, ×{t * 1000 / fl_:.2f}) · "
                  f"{gl.path(0, h, M, EPI_BF16)}", flush=True)
        gl.release(h)
    uk = randn(32, 512, 192, scale=0.05)
    for M in (1, 8, 16, 32):
        rows = torch.zeros(M, 5, dtype=torch.int32, device=dev)
        rows[:, 0] = torch.arange(8192, 8192 + M, device=dev, dtype=torch.int32)
        rows[:, 4] = 8192 + M - 1
        q = randn(M, 32 * 256)
        t = fl.bench(0, q, uk, rows, 1e4, 200, True)
        fl_ = 32 * 512 * 192 * 2 / 237e3
        tot[M] += 41 * t
        print(f"[fp8lin] dec absorb M {M}: {t * 1000:.1f} µs (floor {fl_:.1f}, ×{t * 1000 / fl_:.2f})", flush=True)
    for M in (1, 8, 16, 32):
        print(f"[fp8lin] dec step sum M {M}: {tot[M]:.2f} ms (floor 10.04)", flush=True)

if not a.probe and want("gemm"):
    # P1022 e8_rast on q_b (split 1, K 1024, M · K ≤ 8 MB) and the library's other e8b schedules forced through P900's
    # pick (tune_force: 40 tile, 50 pf, 30 + c seq config c on split-2 weights) — each bitwise the rule's output; ms
    # (the rule's own ms: --probe's "GEMM alone" line, not re-measured)
    for name, n, k, nl in GEMMS:
        h = e8_weight(n, k)
        split = gl.info(h)[4]
        cands = [("rast", None)] if name == "q_b" else []
        cands += [("pf", 50)] + ([(f"seq{c}", 30 + c) for c in (0, 1, 4, 6)] if split == 2 else [])
        for M in MS:
            x = randn(M, k)
            q, qs = gl.act_quant(x, FP8E8)
            ref = gl.run(PREFILL, [h], [EPI_BF16], x, M, q, qs)[0].clone()
            it = 20 if M == 8192 else 50
            for cn, v in cands:
                if v is None:
                    gl.set_e8("rast", True)
                else:
                    gl.tune_force(4, v)
                y = gl.run(PREFILL, [h], [EPI_BF16], x, M, q, qs)[0]
                same = torch.equal(y.view(torch.int16), ref.view(torch.int16))
                t = gl.bench(PREFILL, [h], [EPI_BF16], x, M, it, True, q, qs)
                ok(f"gemm {name} M {M} {cn} == rule", same,
                   f"{t:.4f} ms ({2.0 * M * n * k / t / 1e9:.0f} TF)")
                gl.set_e8("rast", False)
                gl.tune_force(4, -1)
        gl.release(h)

if not a.probe and want("dec"):
    # decode / verify (dec kind, bf16 activation, cold weights): P1027 e8_mid16 (mid from 9 rows: the shapes P1000 cannot
    # stage, gate.swa / o.swa) and mid forced through P900 (pick 21: token tile 32) on the shapes P1000 takes (q_b at 16
    # / 32 rows, the DSA gate / o at 16) — each == the rule's kernels (every switch off), bitwise; µs (the rule's µs:
    # --probe's "dec" lines, run 3)
    for name, n, k, nl in GEMMS:
        h = e8_weight(n, k)
        for M in (9, 16, 32):
            x = randn(M, k)
            ref = gl.run(0, [h], [EPI_BF16], x, M)[0].clone()
            arms = []
            if name in ("gate.swa", "o.swa") and M <= 16:
                arms.append(("mid16", ["mid16"], -1))
            if name in ("q_b", "gate.dsa", "o.dsa") and M <= 16:
                arms.append(("mid16 + pick mid", ["mid16"], 21))
            if name == "q_b" and M == 32:
                arms.append(("pick mid", [], 21))
            for an, sw, force in arms:
                for w_ in sw:
                    gl.set_e8(w_, True)
                gl.tune_force(4, force)
                y = gl.run(0, [h], [EPI_BF16], x, M)[0]
                same = torch.equal(y.view(torch.int16), ref.view(torch.int16))
                det = ""
                if M in (16, 32):
                    t = gl.bench(0, [h], [EPI_BF16], x, M, 200, True)
                    det = f"{t * 1000:.1f} µs (floor {n * k / 237e3:.1f}, ×{t * 1000 / (n * k / 237e3):.2f})"
                ok(f"dec {name} M {M} {an} == rule", same, det)
                for w_ in sw:
                    gl.set_e8(w_, False)
                gl.tune_force(4, -1)
        gl.release(h)

if not a.probe and want("route"):
    # P2610 moe_route_ps == P2604 (logits, ids, w), bitwise; ms (P2604's: --probe's route lines)
    wr = randn(512, 3072, scale=0.02)
    bias = (torch.randn(512, generator=g, device=dev) * 0.02).float().contiguous()
    for T in (33, 300, 1024, 1000, 8192):
        x = randn(T, 3072)
        fl.set_patch("moe_route_ps", False)
        r0 = [t.clone() for t in fl.route(wr, bias, x)]
        fl.set_patch("moe_route_ps", True)
        r1 = fl.route(wr, bias, x)
        same = [torch.equal(u.view(torch.int32), v.view(torch.int32)) for u, v in zip(r0, r1)]
        det = ""
        if T in (8192, 1024):
            det = f"{fl.bench_route(wr, bias, x, 20 if T == 8192 else 50, True) * 1000:.1f} µs"
        ok(f"P2610 route T {T} == P2604 (ids, w, logits)", all(same), det if all(same) else str(same))

if not a.probe and want("qfuse"):
    # P4781 q_fuse: act quant + attn_q_fused == today's q op (q_b's act quant + GEMM, attn_q_absorb), q576 bitwise, at
    # M 8192 / 2048 / 300 / 1 (synthetic: random e4m3 q_b weights, UE8M0 scales, cq with an outlier column);
    # with --qf-time the ms at M 8192 / 2048 (today's separate op in this harness: run7, 3.5074 / 0.9253 ms)
    w = torch.randint(0, 256, (8192, 1024), generator=gc, dtype=torch.uint8)
    w[(w & 0x7F) == 0x7F] = 0x38
    sc = torch.pow(2.0, torch.randint(-10, -5, (64, 8), generator=gc).float()).contiguous()
    uk = randn(32, 512, 192, scale=0.05)
    for M in (8192, 2048, 300, 1):
        x = randn(M, 1024)
        x[:, 7] *= 40  # a large column: some groups' scales far from the others
        x = x.contiguous()
        rows = torch.zeros(M, 5, dtype=torch.int32, device=dev)
        rows[:, 0] = torch.arange(M, device=dev, dtype=torch.int32) + 1000
        rows[:, 4] = M - 1 + 1000
        ref = fl.qfuse(w, sc, x, uk, rows, 0, 0)[0].clone()
        y, t = fl.qfuse(w, sc, x, uk, rows, 1, (20 if M == 8192 else 50) if M in MS and a.qf_time else 0)
        same = torch.equal(y.view(torch.int16), ref.view(torch.int16))
        det = f"{float(t):.4f} ms" if M in MS and a.qf_time else ""
        if not same:
            d = (y.view(torch.int16) != ref.view(torch.int16)).view(M, 32, 576)
            det = f"differ {int(d.sum())} (nope {int(d[:, :, :512].sum())}, pe {int(d[:, :, 512:].sum())})"
        ok(f"P4781 q_fuse M {M} == q_b + absorb (q576)", same, det)

if not a.probe and want("prep"):
    # P4781: attn_prep_e8's c_q == attn_prep's, its q / qs == gemm_act_quant(kGemmFp8e8, c_q), bitwise (M 8192 / 2048 /
    # 300 / 1; c_q rows with an outlier column so groups differ)
    wq = randn(1024, scale=1.0)
    wkv = randn(512, scale=1.0)
    for M in (8192, 2048, 300, 1):
        qkv = randn(M, 1600)
        qkv[:, 5] *= 30
        qkv = qkv.contiguous()
        rows = torch.zeros(M, 5, dtype=torch.int32, device=dev)
        rows[:, 0] = torch.arange(M, device=dev, dtype=torch.int32)
        rows[:, 4] = M - 1
        c0, c1, q, qs = fl.prep_e8(qkv, wq, wkv, rows)
        qr, qsr = gl.act_quant(c0, FP8E8)
        same = torch.equal(c0.view(torch.int16), c1.view(torch.int16)) and torch.equal(q, qr) and torch.equal(qs, qsr)
        ok(f"P4781 attn_prep_e8 M {M} == attn_prep + act_quant", same)

print(f"[fp8lin] {'FAIL: ' + ', '.join(BAD) if BAD else 'all ok'}", flush=True)
sys.exit(1 if BAD else 0)
