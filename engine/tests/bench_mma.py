#!/usr/bin/env python3
"""bench_mma.py — what one GB10 SM sustains for the decode attention core's inner patterns (one GPU, no global memory
in the loop, one CTA an SM over every SM): m16n8k16 bf16 MMAs from registers, ldmatrix.x4 + MMA (the score chain),
ldmatrix.x4 alone, ldmatrix.x2.trans + MMA (P·V) — warps × independent chains a warp → MMAs (or ldmatrix) a µs an SM
and the chip's bf16 TFLOPS.  python3 engine/tests/bench_mma.py [--build]"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="/tmp/build-mmab.log")
ap.add_argument("--build", action="store_true")
a = ap.parse_args()
m = ext.load("mmab", ["tests/bind/mmab_k.cu"], log=a.log)
print(f"[mmab] built (log {a.log})", flush=True)
if a.build:
    sys.exit(0)
sms = torch.cuda.get_device_properties(0).multi_processor_count
out = torch.zeros(sms * 512, device="cuda")
NAMES = {0: "mma (regs)", 1: "ldsm.x4 + mma", 2: "ldsm.x4 only", 3: "ldsm.x2.t + mma"}
for mode in (0, 1, 2, 3):
    for thr in (128, 256, 512):
        row = []
        for c in (1, 2, 4, 8):
            it = 4096 // c
            m.bench(mode, c, sms, thr, 64, out.data_ptr())  # warm
            torch.cuda.synchronize()
            s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(5):
                s0.record()
                m.bench(mode, c, sms, thr, it, out.data_ptr())
                e0.record()
                e0.synchronize()
                ts.append(s0.elapsed_time(e0) * 1e3)
            us = sorted(ts)[2]
            ops = (thr // 32) * c * it  # per SM
            tf = ops * 4096 * sms / (us * 1e-6) / 1e12
            row.append(f"C {c}: {ops / us:.0f}/µs" + ("" if mode == 2 else f" {tf:.1f} TF"))
        print(f"[mmab] {NAMES[mode]:<16} {thr // 32:2d} warps · " + " · ".join(row), flush=True)
