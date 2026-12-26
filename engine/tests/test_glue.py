#!/usr/bin/env python3
"""test_glue.py — kernels/glue's epilogues (add_round: the MoE addmm's bf16(fp32(a) + b); bias_round: the Engram
projection's bf16(y + fp32(bias)), rank 1 bf16(y)) bitwise against torch on random values with extremes (±0, bf16
subnormals, large, ties of the bf16 rounding). Synthetic data, one GPU:
  tools/agent.sh eng --gpu python3 engine/tests/test_glue.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext  # noqa: E402

m = ext.load("glue", ["src/kernels/glue/glue.cu"])
torch.manual_seed(0)
dev = "cuda"


def spice(x):  # extremes into a fp32 tensor
    n = x.numel()
    x.view(-1)[: n // 50] = 0.0
    x.view(-1)[n // 50: n // 25] = -0.0
    x.view(-1)[n // 25: n // 20] *= 1e-38
    x.view(-1)[n // 20: n // 16] *= 1e30
    return x


ok = True
for n in (1, 7, 3072 * 5 + 3, 1 << 20):
    a = spice(torch.randn(n, device=dev)).to(torch.bfloat16)
    b = spice(torch.randn(n, device=dev) * 3)
    ref = (a.float() + b).to(torch.bfloat16)
    got = m.add_round(a, b)
    d = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
    print(f"[glue] add_round n {n}: {d} differ")
    ok &= d == 0
for M, N in ((1, 15360), (5, 15360), (300, 15360), (3, 7)):
    y = spice(torch.randn(M, N, device=dev) * 2)
    bias = spice(torch.randn(N, device=dev)).to(torch.bfloat16)
    for bb in (bias, None):
        ref = (y + bb.float()).to(torch.bfloat16) if bb is not None else y.to(torch.bfloat16)
        got = m.bias_round(y, bb)
        d = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
        print(f"[glue] bias_round {M}×{N} {'bias' if bb is not None else 'no bias'}: {d} differ")
        ok &= d == 0
print("[glue] all ok" if ok else "[glue] FAILED")
sys.exit(0 if ok else 1)
