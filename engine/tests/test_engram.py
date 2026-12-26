#!/usr/bin/env python3
"""test_engram.py — kernels/engram (engram.h) on synthetic data (no checkpoint), one run:
1. table load of a synthetic shard (unaligned data offset, the table's rows then other bytes; rank 0's rows from 0,
   rank 1's from the middle; many pieces on 8 threads + one load in the default piece; the local read path):
   form bf16 rows = the file's; form fp8 q / s bitwise vs tools/ref/hy41_ref.py fp8_rows's own expressions (torch,
   CUDA) — rows with zeros, −0, tiny / subnormal / large values, e4m3-subnormal results. Plus every positive bf16
   amax: the kernel's scale step (IEEE division by 448) vs torch's CUDA scalar division (× fp32(1/448)).
2. lookup, both forms, both ranks, bitwise vs a torch port in the kernel's order (hashes with −1 entries and all-−1
   rows); embed (a copy) checked in the same section.
3. gated update: BF16 weights vs the fp16 instance (HY4's code) on weights exact in both — bitwise; BF16-only weights
   (values below 2^-17, bf16 subnormals) vs a torch port of hy41_ref.py engram's update half — bitwise with the
   kernel's IEEE division by 3072; the reference's literal `/ H` (on CUDA: × fp32(1/3072)) counted separately.
4. P2802: engram_update_post == ihc's post step (CPU fmaf, bf16) then engram_update — bitwise.
The hash is HY4's verified kernel unchanged: compiled here, not tested.
  tools/agent.sh engram --gpu python3 engine/tests/test_engram.py"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

try:
    E = ext.load("engram", ["src/kernels/engram/engram.cu", "src/kernels/engram/load.cu", "src/core/weights.cc"],
                 log="/tmp/build-engram.log")
except Exception:
    print("".join(ln for ln in open("/tmp/build-engram.log") if "error" in ln.lower())[-6000:])
    raise
dev = "cuda"
H, D = 3072, 96
EPS32 = float(torch.finfo(torch.float32).eps)
E4 = torch.float8_e4m3fn
WORK = "/work/dev/engram"
SYN = os.path.join(WORK, "synth-shard.bin")
ok = True
rng = np.random.default_rng(0)
torch.manual_seed(0)


def bits(t):
    return t.contiguous().view(torch.int16) if t.element_size() == 2 else t.contiguous().view(torch.uint8)


def fma(x, y, z):
    x, y, z = torch.broadcast_tensors(x.float(), y.float(), z.float())
    return E.fma(x.contiguous(), y.contiguous(), z.contiguous())


def fold(x):  # warp xor fold over the last dim (32)
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def div(x, n):  # IEEE division (a tensor divisor: torch's CUDA scalar path would multiply by fp32(1/n))
    return x / torch.full_like(x, n)


def bf(x):
    return x.bfloat16().float()


def fp8_ref(x):
    """hy41_ref.fp8_rows up to the stored q, s — its own expressions on bf16 tensors."""
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
    q = (x / s).clamp(-448.0, 448.0).to(E4)
    return q, s


def nbits(a, b):
    return int((bits(a) != bits(b)).sum())


# ---- synthetic shard: header junk, the table [N, 96] bf16, trailing bytes ----
sizes = rng.integers(1800, 2600, 16).astype(np.int64)
offs = np.concatenate([[0], np.cumsum(sizes)[:-1]])
N, CUT = int(sizes.sum()), int(sizes[:8].sum())
DATA_OFF = 1242  # even, not 16-B / 4 KiB aligned
g = torch.Generator().manual_seed(1)
W = torch.randn(N, D, generator=g) * torch.exp(torch.randn(N, 1, generator=g) * 2.0)
kinds = rng.choice(N, 400, replace=False)
for j, r in enumerate(kinds):
    k = j % 8
    if k == 0:
        W[r] = 0.0
    elif k == 1:
        W[r] = -0.0
    elif k == 2:
        W[r] *= 1e-20 / W[r].abs().max()                    # amax < 1e-12: the clamp
    elif k == 3:
        W[r] = torch.randn(D, generator=g) * 1e-39           # bf16 subnormals
    elif k == 4:
        W[r] *= 1e30
    elif k == 5:                                             # one large value, the rest → e4m3 subnormals / 0
        W[r] = torch.rand(D, generator=g) * 1e-3 * torch.sign(torch.randn(D, generator=g))
        W[r, int(rng.integers(D))] = 1.0
    elif k == 6:
        W[r, ::3] = -0.0
    else:
        W[r] = torch.randint(-448, 449, (D,), generator=g).float()  # amax 448-ish, x / s near the edges
Wb = W.bfloat16()
os.makedirs(WORK, exist_ok=True)
with open(SYN, "wb") as f:
    f.write(rng.integers(0, 256, DATA_OFF, dtype=np.uint8).tobytes())
    f.write(Wb.view(torch.int16).numpy().tobytes())
    f.write(rng.integers(0, 256, 777 * 192, dtype=np.uint8).tobytes())
Wd = Wb.to(dev)
qr, sr = fp8_ref(Wd)
sr = sr[:, 0]

try:
    # ---- 1. table load ----
    print(f"[engram] 1. table load (synthetic shard: {N} rows at byte {DATA_OFF}, rank cut {CUT}) — form bf16 copy, "
          f"form fp8 vs hy41_ref.fp8_rows")
    E.piece_rows(1000)
    tab = {}
    for form in (0, 1):
        for rank, (r0, r1) in enumerate(((0, CUT), (CUT, N))):
            h = E.table_load(SYN, DATA_OFF, r0, r1, form)
            info = E.table_info(h)
            data = E.table_data(h)
            if form == 0:
                same = torch.equal(bits(data[0]), bits(Wd[r0:r1]))
                what = "rows " + ("= the file's (bitwise)" if same else "DIFFERENT")
            else:
                sq, ss = nbits(data[0], qr[r0:r1].view(torch.uint8)), nbits(data[1], sr[r0:r1])
                same = sq == 0 and ss == 0
                what = (f"q {'bitwise' if sq == 0 else f'{sq} bytes DIFFERENT'} · "
                        f"s {'bitwise' if ss == 0 else f'{ss} DIFFERENT'}")
            ok &= same
            tab[form, rank] = h
            print(f"  form {('bf16', 'fp8')[form]} rank {rank} rows [{r0}, {r1}): {what} · "
                  f"{'O_DIRECT' if info[3] else 'buffered'} · {info[2] * 1e3:.0f} ms")
    E.piece_rows(0)
    h = E.table_load(SYN, DATA_OFF, CUT, N, 1)
    d1, d0 = E.table_data(h), E.table_data(tab[1, 1])
    same = torch.equal(bits(d1[0]), bits(d0[0])) and torch.equal(bits(d1[1]), bits(d0[1]))
    ok &= same
    E.table_free(h)
    print(f"  default piece (one piece) rank 1 fp8: {'same as 1000-row pieces' if same else 'DIFFERENT'}")
    allb = torch.arange(1, 0x7f80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).to(dev)  # all > 0 finite
    ieee = div(allb.float(), 448.0).bfloat16()
    same = torch.equal(bits(ieee), bits(allb / 448.0))
    ok &= same
    print(f"  scale step over all {allb.numel()} positive bf16 amax: IEEE ÷ 448 vs torch CUDA bf16 / 448.0 "
          f"{'identical' if same else 'DIFFERENT'} after the bf16 rounding")
    nz = int((qr.view(torch.uint8) & 0x78 == 0).logical_and(qr.view(torch.uint8) & 0x07 != 0).sum())
    print(f"  coverage: {nz} e4m3 subnormal q, {int((sr == torch.tensor(1e-12).bfloat16().to(dev) / 448.0).sum())} rows on "
          f"the 1e-12 clamp, {int((qr.view(torch.uint8) == 0x80).sum())} q = −0")

    # ---- 2. lookup + embed ----
    print("[engram] 2. lookup (both forms, both ranks) vs torch port (kernel order); embed")
    T = 512
    hs = torch.from_numpy(offs[None, :] + rng.integers(0, 1 << 30, (T, 16)) % sizes[None, :]).int()
    hs[torch.from_numpy(rng.random((T, 16)) < 0.03)] = -1
    hs[:10] = -1
    HS = hs.to(dev)
    hn = (1.0 + 0.3 * torch.randn(16, D, generator=g)).bfloat16().to(dev)
    xs = {0: Wd.float(), 1: qr.float() * sr.float()[:, None]}  # rows as fp32 per form
    for form in (0, 1):
        for rank in (0, 1):
            Xk = E.lookup(tab[form, rank], hn[rank * 8:rank * 8 + 8].contiguous(), HS, rank)
            b = HS[:, rank * 8:rank * 8 + 8].long()
            x = xs[form][b.clamp_min(0)]
            x = torch.where((b >= 0)[..., None], x, torch.zeros_like(x))  # [T, 8, 96]
            xv = x.view(T, 8, 3, 32)
            acc = torch.zeros(T, 8, 32, device=dev)
            for u in range(3):
                acc = fma(xv[:, :, u], xv[:, :, u], acc)
            rs = torch.rsqrt(div(fold(acc), 96.0) + EPS32)
            Xp = ((x * rs[..., None]) * hn[rank * 8:rank * 8 + 8].float()).bfloat16().view(T, 768)
            n = nbits(Xk, Xp)
            ok &= n == 0
            print(f"  form {('bf16', 'fp8')[form]} rank {rank}: X {'bitwise' if n == 0 else f'{n} elements DIFFERENT'}"
                  f" ({int((b < 0).sum())} −1 entries)")
    tbl = torch.randn(1000, H, generator=g).bfloat16().to(dev)
    ids = torch.from_numpy(rng.integers(0, 1000, 64)).int().to(dev)
    R = E.embed(tbl, ids)
    same = torch.equal(bits(R), bits(tbl[ids.long()][:, None].expand(-1, 4, -1)))
    ok &= same
    print(f"  embed T=64: R {'= table rows × 4' if same else 'DIFFERENT'}")
    for h in tab.values():
        E.table_free(h)

    # ---- 3. gated update ----
    print("[engram] 3. gated update")
    T = 256
    R0 = (torch.randn(T, 4, H, generator=g) * torch.exp(torch.randn(T, 4, 1, generator=g))).bfloat16().to(dev)
    P = (torch.randn(T, 5 * H, generator=g) * torch.exp(torch.randn(T, 1, generator=g))).bfloat16().to(dev)
    hs = torch.from_numpy(rng.integers(0, 1 << 20, (T, 16))).int()
    hs[:16] = -1
    hs[16:32, :8] = -1  # partly live: still updated
    HS = hs.to(dev)

    def exact16(shape, lo, hi):  # bf16 values exact in fp16: normal fp16 range
        m = torch.exp2(torch.empty(shape).uniform_(lo, hi, generator=g)) * torch.sign(torch.randn(shape, generator=g))
        return m.bfloat16()

    nk, nq = exact16((4, H), -3, 1), exact16((4, H), -3, 1)
    bs, gm = exact16((4, H), -10, -2), (1.0 + 0.2 * torch.randn(H, generator=g)).bfloat16()
    assert all(torch.equal(w.half().bfloat16(), w) for w in (nk, nq, bs))
    gh = E.gate_make(nk.view(torch.int16), nq.view(torch.int16), bs.view(torch.int16), gm.view(torch.int16))
    Ra, Rb = R0.clone(), R0.clone()
    E.update(gh, Ra, P, HS)
    E.update_fp16(nk.half().to(dev), nq.half().to(dev), bs.half().to(dev), gm.to(dev), Rb, P, HS)
    n = nbits(Ra, Rb)
    ok &= n == 0
    print(f"  BF16 weights vs the fp16 instance (values exact in both): {'bitwise' if n == 0 else f'{n} DIFFERENT'} · "
          f"{float((bits(Ra) != bits(R0)).float().mean()) * 100:.1f} % of elements changed, rows 0–15 (all −1) "
          f"{'unchanged' if torch.equal(bits(Ra[:16]), bits(R0[:16])) else 'CHANGED'}")

    def tiny(w, cnt):  # BF16-only values: below 2^-17 (fp16 flushes / rounds them), bf16 subnormals among them
        w = w.clone().view(-1)
        i = torch.from_numpy(rng.choice(w.numel(), cnt, replace=False))
        sub = torch.from_numpy(rng.integers(1, 0x80, cnt)).to(torch.int16).view(torch.bfloat16)  # 9e-41 … 1.2e-38
        small = (torch.exp2(torch.empty(cnt).uniform_(-40, -17, generator=g))).bfloat16()
        v = torch.where(torch.arange(cnt) % 2 == 0, sub, small) * torch.sign(torch.randn(cnt, generator=g)).bfloat16()
        w[i] = v
        return w.view(4, H)

    nk2, nq2, bs2 = tiny(nk, 490), tiny(nq, 490), tiny(bs, 490)
    gh2 = E.gate_make(nk2.view(torch.int16), nq2.view(torch.int16), bs2.view(torch.int16), gm.view(torch.int16))
    Rk = R0.clone()
    E.update(gh2, Rk, P, HS)

    def row_sum(a, b=None):  # hy41_ref.row_sum's order; fmaf exact (CPU)
        sh = a.shape[:-1]
        a = a.reshape(*sh, 12, 32, 8)
        b = None if b is None else b.reshape(*sh, 12, 32, 8)
        c = torch.zeros(a.shape[:-1], device=dev)
        for v in range(8):
            c = fma(a[..., v], b[..., v], c) if b is not None else c + a[..., v]
        s = fold(c)
        tot = s[..., 0]
        for k in range(1, 12):
            tot = tot + s[..., k]
        return tot

    def ref_update(R, P, live, dv):
        """hy41_ref.engram's update half; dv(x, n) = the division by n."""
        nkf, nqf, hsf, g0 = nk2.float().to(dev), nq2.float().to(dev), bs2.float().to(dev), gm.float().to(dev)
        value = P[:, 4 * H:].float()
        signal = (g0 * value) * torch.rsqrt(dv(row_sum(value, value)[:, None], H) + EPS32)
        inv_sqrt = (torch.tensor(1.0, dtype=torch.float32) / torch.sqrt(torch.tensor(float(H), dtype=torch.float32))).item()
        out = []
        for ch in range(4):
            q = R[:, ch].float()
            key = P[:, ch * H:(ch + 1) * H].float()
            kn = bf((key * torch.rsqrt(dv(row_sum(key, key)[:, None], H) + EPS32)) * nkf[ch])
            qn = bf((q * torch.rsqrt(dv(row_sum(q, q)[:, None], H) + EPS32)) * nqf[ch])
            dot = bf(row_sum(bf(kn * qn)))
            dot = bf(dot * inv_sqrt)
            mag = bf(torch.sqrt(torch.clamp_min(dot.abs(), 1e-6)))
            gate = bf(1.0 / (1.0 + torch.exp(-(torch.sign(dot) * mag))))
            upd = bf((gate[:, None] + hsf[ch]) * signal)
            out.append(torch.where(live[:, None], (q + upd).bfloat16(), R[:, ch]))
        return torch.stack(out, 1)

    live = (HS >= 0).any(1)
    Rp = ref_update(R0, P, live, div)
    n = nbits(Rk, Rp)
    ok &= n == 0
    Rl = ref_update(R0, P, live, lambda x, k: x / k)
    nl = nbits(Rk, Rl)
    assert float(np.float32(0.018042195912175804)) == (torch.tensor(1.0) / torch.sqrt(torch.tensor(3072.0))).item()
    print(f"  BF16-only weights ({3 * 490} values below 2^-17, half bf16 subnormals) vs hy41_ref update (IEEE ÷ 3072): "
          f"{'bitwise' if n == 0 else f'{n} elements DIFFERENT'} · fp16 instance on them would lose "
          f"{int((nk2.half().bfloat16() != nk2).sum() + (nq2.half().bfloat16() != nq2).sum() + (bs2.half().bfloat16() != bs2).sum())} values")
    print(f"  vs the reference's literal `/ H` on CUDA (× fp32(1/3072)): {nl} of {Rk.numel()} elements differ")

    # ---- 4. P2802: the iHC post step folded into the update ----
    print("[engram] 4. update with the iHC post step (P2802)")
    Y = (torch.randn(T, H, generator=g) * torch.exp(torch.randn(T, 1, generator=g))).bfloat16().to(dev)
    PO = (torch.rand(T, 4, generator=g) * 2).float().to(dev)
    Rr = E.fma(PO[:, :, None].expand(T, 4, H).contiguous(), Y[:, None, :].expand(T, 4, H).contiguous(),
               R0.float()).bfloat16()  # ihc post: bf16(fmaf(post, y, R)), CPU fmaf
    E.update(gh, Rr, P, HS)
    Rf = R0.clone()
    E.update_post(gh, Rf, P, HS, Y, PO)
    n = nbits(Rf, Rr)
    ok &= n == 0
    print(f"  update_post vs post (fmaf, bf16) then update: {'bitwise' if n == 0 else f'{n} elements DIFFERENT'}")
    # ms at a prefill lane's 2048 rows (engram.update alone vs with the post step; ihc.post's own pass: 6a/final staged)
    T2 = 2048
    R2 = torch.randn(T2, 4, H, device=dev).bfloat16()
    P2 = torch.randn(T2, 5 * H, device=dev).bfloat16()
    H2 = torch.randint(0, 1 << 20, (T2, 16), device=dev, dtype=torch.int32)
    Y2 = torch.randn(T2, H, device=dev).bfloat16()
    O2 = torch.rand(T2, 4, device=dev)

    def tm(f, it=50):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        best = 1e9
        for _ in range(3):
            f()
            torch.cuda.synchronize()
            e0.record()
            for _ in range(it):
                f()
            e1.record()
            e1.synchronize()
            best = min(best, e0.elapsed_time(e1) / it)
        return best
    t_u = tm(lambda: E.update(gh, R2, P2, H2))
    t_up = tm(lambda: E.update_post(gh, R2, P2, H2, Y2, O2))
    print(f"  T {T2}: update {t_u:.3f} ms · update_post {t_up:.3f} ms (ihc.post's pass: R read + write + y ≈ "
          f"{T2 * (2 * 4 * H * 2 + H * 2) / 237e9 * 1e3:.3f} ms by bytes)")
finally:
    os.remove(SYN)
print("[engram] " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
