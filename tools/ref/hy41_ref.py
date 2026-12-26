#!/usr/bin/env python3
"""hy41_ref.py — reference forward of Hy4.1 flash (tencent/Hy4.1-flash-INT4) in plain PyTorch: the answer key of the
correctness gate, and the instrument of the Engram BF16-vs-FP8 KL (design decision 5).

Written from the official serving code, not from an engine: vLLM main @ c5b74da (vllm/models/hy_v4_flash/*,
vllm/models/hy_v4/*; Hy4.1 = PR #77374) for the model, humming-kernels 0.1.21.post1 (@ 4d4bbbf) for the INT4 W4A8
expert arithmetic and DeepGEMM's UE8M0 path for the block-FP8 linears (docs/model.md §Linear layers). Ported from
models/hy4-flash/tools/ref/hy4_ref.py (same target model; the EXL3 parts replaced by the INT4 checkpoint's formats):
  routed experts  INT4 g128 (uint4b8 nibbles, low nibble first, gate ‖ up rows) × e4m3 activations per token
                  (s = max(amax / 448, 1e-30), q = e4m3(x · (1 / s))): per 128-k group P_g = Σ q·w (fp32), acc =
                  fma(P_g, s_w, acc) in ascending g, y = acc · s (humming mainloop_arith.cuh / quantization.cuh). The
                  down GEMM's token scale covers this rank's 768 slice (design decision 2).
  q_b / linear_gate / o_proj (layers 1–41)  FP8 block re-rounded at load to UE8M0 block scales (vLLM
                  requant_weight_ue8m0_inplace: fp32 dequant, sf = 2^ceil(log2(max(amax, 1e-4) / 448)), e4m3(w / sf));
                  activations per token per 128-k group with UE8M0 scales; the GEMM in fp32 over those exact values.
  everything else BF16 / F32 as stored (fp32 accumulation; router and lm_head fp32).
TP2 partial roundings are emulated where our layout has them (o_proj and dense / shared-expert downs row-split, the
routed experts' 768 + 768 halves, the Engram projection split at vLLM's head_range with the bias on rank 0): each
all-reduce sums the two bf16 partials once in fp32 and rounds once. iHC, IndexPool, attention and the Engram update
keep hy4_ref.py's verified forms (vLLM's rounding points; fixed sum orders where vLLM's are warp-dependent).

Engram rows (the BF16 table, gathered through np.memmap — only the rows the tokens hit): arm "bf16" reads them as
stored (vLLM), arm "fp8" stores each 96-value row as Hy4's FP8 form first — s = bf16(max(amax, 1e-12) / 448),
q = e4m3(bf16(x / s)) (transformers PR #50903 @ 905486f `_fp8_round_trip`, the engram_fp8_embedding QAT form) — and
reads fp32(q) · fp32(s) into the head norm (vLLM engram_ops.py FP8 table path).

Layer weights are read from the shards (pread, pages dropped) on first use and kept; routed experts are read one
expert slice at a time into an LRU (--expert-cache-gb). No full load.

  python3 tools/ref/hy41_ref.py --model <ckpt> --prompts <ids.json> --out <dir> --kl [--decode N] [--layers N]

--kl: every prompt runs as two streams (arms bf16 / fp8) in lockstep: one batched prefill, then greedy decoding on the
bf16 arm's argmax with both arms fed the same token. KL(p_bf16 ‖ p_fp8) and top-1 agreement are taken at every answer
position (the prompt's last row and each decoded row: the rows that predict the model-written tokens); the prompt rows'
KL is printed as a reference line. Writes <out>/kl.json (per prompt and overall: mean, median, p99, max, top-1) and
<out>/kl_pos.pt (per-position values, the answers' ids).

  python3 tools/ref/hy41_ref.py --model <ckpt> --prompts <ids.json> --out <dir> --dump [--arms fp8,floor,bf16:ko_short]
                                [--decode N --decode-names ko_short,en_tools] [--names a,b] [--layers N]

--dump: the correctness gate's answer key (HY4's dump, models/hy4-flash/tools/ref/hy4_ref.py — the same keys, which
engine/tests/gate.py and the engine binding's taps share). Every (prompt, arm) is one stream; all of them go through one
batched prefill (rows of different streams never meet: caches, IndexPool and Engram hashes are per stream). Arms:
  fp8    Engram rows in the served FP8 form (design decision 5, the gate's default)   → <out>/<name>.safetensors
  bf16   Engram rows as stored (the lossless base path)                               → <out>/<name>.engram-bf16.safetensors
  floor  fp8, with attention's P rounded to bf16 before P·V (FlashMLA's form; HY4_REF_PBF16): a second lossless form of
         the same arithmetic — its distance from fp8 is the gate's noise floor (noise_floor.py) → <name>.floor.safetensors
  floor-tp1  fp8 at the TP1 / EP layout (floor arm #2): every TP2 partial rounding gone — o_proj, the dense and shared
         downs and the Engram projection one GEMM and one bf16 rounding where TP2 all-reduces two bf16 partials, each
         routed expert's down with its token scale over the full 1536 (the model card's EP recipe) instead of the
         rank's 768; attention P fp32 as the reference. The official engine at another parallel layout: a lossless form
         whose perturbation sits in the linears' reductions and activation-scale groups, none of it in attention — so
         independent of arm floor (attention P only). Runs in a process of its own (the layout is per process; with
         --teacher <dir> its decode is fed the reference's greedy tokens)          → <out>/<name>.floor-tp1.safetensors
`arm:a+b` limits an arm to prompts a, b. An image prompt (stage 4): a prompt with <media>/<name>.media.json and .rgb.npy
beside the prompts file (tools/ref/img_prompt.py — the server's own render, resize, pad expansion and M-RoPE positions):
its pad rows take the tower's rows (tools/ref/vision_ref.py, the bf16 served form; with --teacher the teacher dump's
vis_out, so every arm reads the same rows), every rope — MLA (both layer kinds) and IndexPool (queries and pooled groups:
a group at its first member's position) — runs at the interleaved M-RoPE positions (t, h, w) (section 12 / 10 / 10;
rows after the picture at row + delta), caches and masks stay on rows; Engram skips the pad id. Extra dump keys:
pos3 [e, 3] int32, delta [1], vis_out [rows, H] bf16. Per dump:
  ids [T] · pos_sel [P] (every 16th position + the last 32) · resid [42, P, 4, H] bf16 (residual after each layer) ·
  attn [42, P, H] / ffn [42, P, H] bf16 (sublayer outputs after their post norm) · engram [4, P, 4, H] bf16 (residual
  right after the Engram update of layers 1, 11, 21, 31) · route [42, T, 16] int16 (slot order; -1 on layer 0) ·
  route_w [42, P, 16] fp32 · dsa_sel [12, P, 2048] int32 (IndexPool index lists, ascending, -1 padded) · hidden [P, H]
  bf16 (after hc_head + model.norm) · logits_sel [P, V] fp32 · top_ids / top_vals [T, 8] · nll_pos [T - 1] ·
  dfly_kv [5, T, 576] bf16 (MLA cache rows of layers 25, 29, 33, 37, 41, for dfly21_ref.py) ·
  with --decode (arms fp8 and floor, --decode-names; the floor stream is fed the fp8 stream's tokens, so its decode rows
  stand at the same positions for dfly21_ref.py's floor): greedy [N] int32 (the fp8 stream's greedy continuation,
  greedy[0] = the prompt's argmax) and
  the N − 1 decode steps that fed greedy[0 … N−2] at positions T … T+N−2: gen_logits [N−1, V] fp32, gen_hidden
  [N−1, H] bf16, gen_sel [5, N−1, 2048] int32 (the five DFly layers' lists), gen_kv [5, N−1, 576] bf16 (their cache rows)
Writes <out>/prompts.json (the prompts dumped) and <out>/meta.json beside them."""
import argparse
import json
import math
import os
import resource
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as Fn

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
F32, F64, BF, E4 = torch.float32, torch.float64, torch.bfloat16, torch.float8_e4m3fn
DEV = os.environ.get("HY41_REF_DEV", "cuda")
DFLY_LAYERS = (25, 29, 33, 37, 41)
H, HC, V = 3072, 4, 120832
EPS = 1e-5                                   # rms_norm_eps (all RMSNorms, iHC statistics)
EPS32 = torch.finfo(torch.float32).eps       # Engram norms (vLLM passes torch.finfo(float32).eps)
HC_EPS = 1e-6
PAD, EOS = 120002, 120025
IMAGE_START, IMAGE_PAD, IMAGE_END = 120118, 120120, 120119
IDX_NORM = 0.08838834764831845               # indexpool_ops.py: FWHT scale
IDX_WS = 16 ** -0.5 * 128 ** -0.5            # head-weight scale (heads^-½ · dim^-½)


# ---------------------------------------------------------------------------------------------------------- checkpoint
class Cfg:
    def __init__(self, d):
        c = json.load(open(os.path.join(d, "config.json")))
        t = c["text_config"]
        self.types = t["layer_types"]
        self.dsa = tuple(i for i, k in enumerate(self.types) if k == "deepseek_sparse_attention")
        self.theta = {k: float(v["rope_theta"]) for k, v in t["rope_parameters"].items()}
        self.engram = {i - 1: i for i in t["engram_layer_ids"]}          # 0-based layer → 1-based id (hash keys)
        self.primes = {i: [p for o in t["engram_layer_head_vocab_sizes"][str(i)] for p in o] for i in self.engram.values()}
        self.seed = int(t.get("engram_seed", 0))
        self.rsf = float(t["routed_scaling_factor"])
        self.limit = float(t["swiglu_limit"])
        self.skip = [PAD] + [c[k] for k in ("image_token_id", "video_token_id") if k in c]
        assert all(tuple(v.get("mrope_section", ())) == MROPE_SECTION and v.get("mrope_interleaved", True)
                   for v in t["rope_parameters"].values()), t["rope_parameters"]
        assert IMAGE_PAD in self.skip, ("Engram must skip the image pad", self.skip)
        assert t["engram_fp8_embedding"] is False and t["hidden_size"] == H and t["vocab_size"] == V


class Ckpt:
    """Tensors read with pread into fresh memory, their file pages dropped right after (on GB10 the GPU takes system
    memory; cached shard pages would starve it). Engram rows through np.memmap of the table (only the rows hit)."""
    DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I32": torch.int32, "I64": torch.int64,
          "F8_E4M3": torch.uint8, "U8": torch.uint8}

    def __init__(self, d, expert_cache_gb):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        self.cfg = Cfg(d)
        self.experts, self.exp_cap, self.exp_bytes = OrderedDict(), int(expert_cache_gb * 2 ** 30), 0
        self.exp_reads = 0

    def _h(self, f):
        if f not in self.hdr:
            fd = os.open(os.path.join(self.d, f), os.O_RDONLY)
            n = int.from_bytes(os.pread(fd, 8, 0), "little")
            self.hdr[f] = (fd, json.loads(os.pread(fd, n, 8)), 8 + n)
        return self.hdr[f]

    def meta(self, name):
        fd, h, base = self._h(self.map[name])
        return fd, h[name], base

    def _read(self, fd, off, n):
        buf = bytearray(n)
        mv, done = memoryview(buf), 0
        while done < n:
            k = os.preadv(fd, [mv[done:]], off + done)
            if k <= 0:
                raise IOError(f"short read at {off + done}")
            done += k
        os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
        return buf

    def get(self, name, dtype=None):
        fd, m, base = self.meta(name)
        a, b = m["data_offsets"]
        t = torch.frombuffer(self._read(fd, base + a, b - a), dtype=self.DT[m["dtype"]]).reshape(m["shape"])
        if m["dtype"] == "F8_E4M3":
            t = t.view(E4)
        t = t.to(DEV)
        return t if dtype is None else t.to(dtype)

    def get_item(self, name, i):
        """Item i of the leading dim of a 3-D tensor (one expert of a packed [512, …] tensor)."""
        fd, m, base = self.meta(name)
        a, _ = m["data_offsets"]
        shape = m["shape"][1:]
        n = int(np.prod(shape)) * torch.tensor([], dtype=self.DT[m["dtype"]]).element_size()
        return torch.frombuffer(self._read(fd, base + a + i * n, n), dtype=self.DT[m["dtype"]]).reshape(shape).to(DEV)

    def rows(self, name, idx):
        """Rows idx (sorted np.int64) of a BF16 2-D tensor through np.memmap, then the pages dropped."""
        fd, m, base = self.meta(name)
        a, b = m["data_offsets"]
        mm = np.memmap(os.path.join(self.d, self.map[name]), dtype=np.int16, mode="r", offset=base + a,
                       shape=tuple(m["shape"]))
        out = torch.from_numpy(np.ascontiguousarray(mm[idx])).to(DEV).view(BF)
        del mm
        os.posix_fadvise(fd, base + a, b - a, os.POSIX_FADV_DONTNEED)
        return out

    def expert(self, L, e):
        """Layer L expert e: packed INT4 gate ‖ up [3072, 192] int32 + bf16 scales [3072, 12], down [1536, 192] +
        [1536, 12]; kept in an LRU of expert_cache_gb."""
        k = (L, e)
        if k in self.experts:
            self.experts.move_to_end(k)
            return self.experts[k]
        p = f"model.layers.{L}.mlp.experts."
        t = tuple(self.get_item(p + n, e) for n in ("gate_up_proj_packed", "gate_up_proj_scale", "down_proj_packed",
                                                     "down_proj_scale"))
        self.exp_reads += 1
        if self.exp_reads == 1:                     # one-time look at the format: nibbles centred on 8, scales sane
            wi = unpack_int4(t[0])
            print(f"  experts: L{L} e{e} int4 values min {int(wi.min())} max {int(wi.max())} mean "
                  f"{wi.float().mean().item():+.4f} · |scale| mean {t[1].float().abs().mean().item():.3e}", flush=True)
        nb = sum(x.numel() * x.element_size() for x in t)
        if self.exp_cap:
            self.experts[k] = t
            self.exp_bytes += nb
            while self.exp_bytes > self.exp_cap and self.experts:
                _, old = self.experts.popitem(last=False)
                self.exp_bytes -= sum(x.numel() * x.element_size() for x in old)
        return t


class W:
    """One layer's weights (prefix model.layers.N.), read on first use and kept with the object."""

    def __init__(self, ck, prefix):
        self.ck, self.p, self.c = ck, prefix, {}

    def __call__(self, name, dtype=None):
        key = (name, dtype)
        if key not in self.c:
            self.c[key] = self.ck.get(self.p + name, dtype)
        return self.c[key]

    def has(self, name):
        return self.p + name in self.ck.map

    def lin(self, name):
        """A linear's weight as the GEMM sees it: ("bf16", W [out, in]) or ("fp8", W' bf16 [out, in] = the UE8M0
        re-rounded e4m3 · 2^k values, exact in bf16)."""
        key = (name, "lin")
        if key not in self.c:
            if self.has(name + ".weight_scale"):
                w8, sb = self(name + ".weight"), self(name + ".weight_scale")
                self.c[key] = ("fp8", fp8_requant_ue8m0(w8, sb))
                if not getattr(W, "_said", False):          # one-time look: how much the UE8M0 re-rounding moves
                    W._said = True
                    N, K = w8.shape
                    old = (w8.float().view(N // 128, 128, K // 128, 128) * sb.float()[:, None, :, None]).view(N, K)
                    d = (self.c[key][1].float() - old)
                    print(f"  fp8 requant {self.p}{name}: changed {(d != 0).float().mean().item():.3f} of weights · "
                          f"rel rms {(d.pow(2).mean() / old.pow(2).mean()).sqrt().item():.4f}", flush=True)
                self.c.pop((name + ".weight", None), None)
                self.c.pop((name + ".weight_scale", None), None)
            else:
                self.c[key] = ("bf16", self(name + ".weight"))
        return self.c[key]


# ---------------------------------------------------------------------------------------------------------- numerics
def bf(x):
    return x.to(BF)


def _fold(x):
    """Warp xor fold (offsets 16, 8, 4, 2, 1) over the last dim (32 lanes); every lane ends with lane 0's sum."""
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def fma32(a, b, c):
    """fp32 fmaf(a, b, c): the exact a·b + c in fp64, one rounding to fp32."""
    return (a.double() * b.double() + c.double()).float()


def row_sum(a, b=None):
    """Σ over the last dim (3072) in a fixed order (hy4 engine's ihc.h / engram.h: thread i owns h = 8i + v, chain over v,
    warp xor fold, the 12 warp sums in order). a fp32 [..., 3072] → [...]."""
    sh = a.shape[:-1]
    a = a.reshape(*sh, 12, 32, 8)
    b = None if b is None else b.reshape(*sh, 12, 32, 8)
    c = torch.zeros(a.shape[:-1], dtype=F32, device=a.device)
    for v in range(8):
        c = fma32(a[..., v], b[..., v], c) if b is not None else c + a[..., v]
    s = _fold(c)
    tot = s[..., 0]
    for k in range(1, 12):
        tot = tot + s[..., k]
    return tot


def rms(x, w, eps=EPS):
    """RMSNorm: bf16((x · rsqrt(Σx²/n + eps)) · w) in fp32, one rounding."""
    x = x.float()
    n = x.shape[-1]
    ss = row_sum(x, x)[..., None] if n == H else x.pow(2).sum(-1, keepdim=True)
    return bf((x * torch.rsqrt(ss / n + eps)) * w.float())


def plin(x, w):
    """BF16 / F32 stored weight [out, in]: exact products, fp32 accumulation."""
    return x.float() @ w.float().t()


def act_ue8m0(x):
    """Activation per token per 128-k group with UE8M0 scales (vLLM per_token_group_quant_fp8, use_ue8m0): s =
    2^ceil(log2(max(amax, 1e-10) · (1/448))), q = e4m3(clamp(x / s, ±448)); returns the exact values q · s (fp32)."""
    xf = x.float().reshape(*x.shape[:-1], x.shape[-1] // 128, 128)
    s = torch.exp2(torch.ceil(torch.log2(xf.abs().amax(-1, keepdim=True).clamp_min(1e-10) * (1.0 / 448.0))))
    q = (xf / s).clamp(-448.0, 448.0).to(E4).float()
    return (q * s).reshape(x.shape)


def fp8_requant_ue8m0(w8, sb):
    """vLLM requant_weight_ue8m0_inplace (DeepGEMM E8M0 on SM100): dequant e4m3 · fp32(bf16 block scale) in fp32, per
    128 × 128 block sf = 2^ceil(log2(max(amax, 1e-4) / 448)), e4m3(w · (1 / sf)). Returns q · sf as bf16 (exact)."""
    N, K = w8.shape
    wd = w8.float().view(N // 128, 128, K // 128, 128) * sb.float()[:, None, :, None]
    sf = torch.exp2(torch.ceil(torch.log2(wd.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448.0)))
    q = (wd * (1.0 / sf)).to(E4).float()
    return bf(q * sf).view(N, K)


def lin(x, t, a=None, b=None):
    """A linear → fp32, optionally over input columns [a, b) only (a TP rank's row-split partial; 128-aligned, so the
    FP8 path's activation groups are that rank's own)."""
    if t[0] == "w4":                                # ("w4", int values [N, K], bf16 scales [N, K/128]): W4A8 (humming)
        _, wi, ws = t
        if a is not None:
            wi, ws, x = wi[:, a:b], ws[:, a // 128:b // 128], x[:, a:b]
        q, s = act_tok(x)
        return w4a8(q, s, wi, ws)
    kind, wt = t
    if a is not None:
        wt = wt[:, a:b]
        x = x[:, a:b]
    if kind == "fp8":
        return act_ue8m0(x) @ wt.float().t()
    return plin(x, wt)


TP = 2   # the partial-rounding layout emulated: 2 = TP2 (the engine's; default), 1 = TP1 / EP (floor arm floor-tp1)


def row_lin(x, t):
    """a row-split (K-split) linear → bf16: TP2 = each rank's bf16 partial over its half of K (a W4A8 / FP8 GEMM's
    activation scales over that half), all-reduced (ar); TP1 = one GEMM over the full K, one rounding."""
    if TP == 1:
        return bf(lin(x, t))
    h = x.shape[1] // 2
    return ar([bf(lin(x, t, r * h, (r + 1) * h)) for r in range(2)])


def ar(parts):
    """TP2 all-reduce of two bf16 partials: one fp32 sum, one rounding."""
    return bf(parts[0].float() + parts[1].float())


def sigm(x):
    return 1.0 / (1.0 + torch.exp(-x))


def silu_bf(g, u):
    """vLLM SiluAndMul: bf16(bf16(silu(g)) · u)."""
    return bf(bf(Fn.silu(g.float())).float() * u.float())


def bf_rn(x):
    """fp64 → bf16, correctly rounded (half to even) in one step."""
    m, e = torch.frexp(x)
    return (torch.round(m * 256.0) * torch.exp2((e - 8).double())).to(F32).to(BF)


def softmax_sink(s, sink):
    """s [..., heads, K] fp32 (-inf outside the index set), sink [heads] → softmax over {s} ∪ {sink}, sink dropped."""
    m = torch.maximum(s.amax(-1), sink)
    e = torch.exp(s - m[..., None])
    return e / (e.sum(-1) + torch.exp(sink - m))[..., None]


def fwht(x, n=128):
    """Sylvester (natural order) Walsh–Hadamard over the last dim, fp32, ascending strides; unnormalized."""
    shape = x.shape
    x = x.float().reshape(-1, shape[-1] // n, n)
    s = 1
    while s < n:
        x = x.view(*x.shape[:-1], n // (2 * s), 2, s)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-3], n)
        s *= 2
    return x.reshape(shape)


# INT4 W4A8 (humming) ---------------------------------------------------------------------------------------------------
_SH = None


def unpack_int4(p):
    """int32 [N, K/8] → int32 [N, K]: 8 nibbles a word, the lower k in the lower bits, uint4b8 (nibble − 8)."""
    global _SH
    if _SH is None:
        _SH = torch.arange(0, 32, 4, device=DEV, dtype=torch.int32)
    return (((p[..., None] >> _SH) & 0xF) - 8).reshape(p.shape[0], -1)


def act_tok(x):
    """humming dynamic_token e4m3: s = max(amax / 448, 1e-30) (fp32), q = e4m3_rn_sat(x · (1 / s)). → q (fp32), s."""
    xf = x.float()
    s = (xf.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-30)
    q = (xf * (1.0 / s)).clamp(-448.0, 448.0).to(E4).float()
    return q, s


def w4a8(q, s, wi, ws):
    """humming W4A8: per 128-k group P_g = Σ_k q·w in fp32 (exact products), acc = fma(P_g, s_w, acc) in ascending g,
    y = acc · s (the token scale in the epilogue). q [m, K] e4m3 values, s [m, 1], wi int [N, K], ws bf16 [N, K/128]."""
    m, K = q.shape
    G = K // 128
    P = torch.einsum("gmk,gnk->gmn", q.view(m, G, 128).transpose(0, 1), wi.float().view(-1, G, 128).transpose(0, 1))
    acc = torch.zeros(m, wi.shape[0], dtype=F32, device=q.device)
    wsf = ws.float()
    for g in range(G):
        acc = fma32(P[g], wsf[None, :, g], acc)
    return acc * s


# rope ------------------------------------------------------------------------------------------------------------------
MROPE_SECTION = (12, 10, 10)                 # rope_parameters mrope_section (interleaved; checked in Cfg)


def mrope_axis():
    """the position axis of each of the 32 rotary pairs, interleaved M-RoPE (vLLM apply_interleaved_rope; IndexPool
    _rope_frequency): pair j reads h when j % 3 == 1 and j < 3·S1, w when j % 3 == 2 and j < 3·S2, else t"""
    j = torch.arange(32, device=DEV)
    ax = torch.zeros(32, dtype=torch.long, device=DEV)
    ax[(j % 3 == 1) & (j < 3 * MROPE_SECTION[1])] = 1
    ax[(j % 3 == 2) & (j < 3 * MROPE_SECTION[2])] = 2
    return ax


def angles(pos, inv):
    """fp32 angles [N, 32]: pos [N] (one position) or [N, 3] ((t, h, w): each pair its axis' position) × inv. A text row
    (t = h = w) gives the same angles both ways."""
    if pos.dim() == 1:
        return pos.to(F32)[:, None] * inv[None, :]
    return pos.to(F32)[:, mrope_axis()] * inv[None, :]


def rope_cs(theta, pos):
    """MLA RoPE: vLLM's cos_sin_cache — fp32 inv_freq 1/θ^(2j/64), angles pos·inv, cos / sin rounded to bf16 (M-RoPE:
    set_token_rope gathers each pair's row of the cache at its axis' position — the same values)."""
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, dtype=F32, device=DEV) / 64))
    f = angles(pos, inv)
    return bf(f.cos()).float(), bf(f.sin()).float()


def rope_gptj(x, cs):
    """Interleaved pairs over the last dim of x (fp32 [T, ..., 64]); cs = (cos, sin) [T, 32]."""
    cos, sin = cs
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [cos.shape[-1]]
    cos, sin = cos.view(shape), sin.view(shape)
    e, o = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = e * cos - o * sin
    out[..., 1::2] = o * cos + e * sin
    return out


def rfq(v, pos, theta):
    """IndexPool RoPE → FWHT → FP8 (indexpool_ops.py _rotate_fwht_quantize): v bf16 [N, 128] at positions pos. Returns
    the e4m3 values (fp32) and the power-of-two scale."""
    inv = theta ** (-torch.arange(0, 64, 2, device=DEV, dtype=F32) / 64)
    f = angles(pos, inv)
    cos, sin = f.cos(), f.sin()
    v = v.float()
    even, odd = v[:, 64::2], v[:, 65::2]
    r0 = bf(even * cos + (-odd) * sin).float()
    r1 = bf(odd * cos + even * sin).float()
    y = fwht(torch.cat([v[:, :64], r0, r1], -1)) * IDX_NORM
    s = torch.exp2(torch.ceil(torch.log2(torch.clamp_min(y.abs().amax(-1), 1e-4) / 448.0)))
    q = (y * (1.0 / s)[:, None]).clamp(-448.0, 448.0).to(E4).float()
    return q, s


# ---------------------------------------------------------------------------------------------------------- state
class Stream:
    """One sequence: its token ids, its Engram arm and its caches (MLA rows of every layer, IndexPool raw keys and
    pooled group keys of the DSA layers)."""

    def __init__(self, name, arm, ids, cfg, cap, pbf16=False, fla=False, p25=False):
        self.name, self.arm, self.ids, self.pbf16, self.fla, self.p25 = name, arm, list(ids), pbf16, fla, p25
        self.kv = [torch.zeros(cap, 576, dtype=BF, device=DEV) for _ in cfg.types]
        self.kt = {L: torch.zeros(cap, 128, dtype=BF, device=DEV) for L in cfg.dsa}
        self.k8 = {L: torch.zeros(cap // 4 + 1, 128, dtype=F32, device=DEV) for L in cfg.dsa}
        self.ks = {L: torch.zeros(cap // 4 + 1, dtype=F32, device=DEV) for L in cfg.dsa}
        self.ng = {L: 0 for L in cfg.dsa}
        self.pos3, self.delta, self.vis, self.vis_row0 = None, 0, None, 0   # (an image prompt: run_dump sets them)

    def rp3(self, p):
        """(t, h, w) positions [len, 3] (long, DEV) of rows p: rows inside pos3 (an image prompt's rows up to its last
        picture's end) as listed, later rows p + delta, a prompt without pictures (p, p, p)"""
        p = torch.as_tensor(p, device=DEV).long()
        out = (p + self.delta)[:, None].expand(-1, 3).clone()
        if self.pos3 is not None:
            m = p < self.pos3.shape[0]
            out[m] = self.pos3[p[m]]
        return out


# ---------------------------------------------------------------------------------------------------------- blocks
def ihc_mix(R, fn, rows=256):
    """mix · rstd of the iHC mixers in hy4_ref's fixed order. R bf16 [T, 4, H], fn fp32 [nm, 12288] → fp32 [T, nm]."""
    T, nm = R.shape[0], fn.shape[0]
    out = torch.empty(T, nm, dtype=F32, device=DEV)
    wv = fn.view(1, nm, 48, 32, 8)
    for a in range(0, T, rows):
        F = R[a:a + rows].reshape(-1, 1, 48, 32, 8).float()
        c = torch.zeros(F.shape[0], nm + 1, 48, 32, dtype=F32, device=DEV)
        for v in range(8):
            fv = F[..., v]
            c = fma32(torch.cat([fv.expand(-1, nm, -1, -1), fv], 1),
                      torch.cat([wv[..., v].expand(fv.shape[0], -1, -1, -1), fv], 1), c)
        p = _fold(c)
        tot = p[..., 0]
        for k in range(1, 48):
            tot = tot + p[..., k]
        out[a:a + rows] = tot[:, :nm] * torch.rsqrt(tot[:, nm:] / (HC * H) + EPS)
    return out


def ihc_pre(R, w, which, normw):
    """iHC pre + the following RMSNorm (vLLM's fused boundary op: the pre sum not rounded before the norm)."""
    T = R.shape[0]
    fn, base, sc = (w(f"{which}.hc_pre.hc_{k}", F32) for k in ("fn", "base", "scale"))
    mr = ihc_mix(R, fn)
    pre = sigm(fma32(mr[:, :4], sc[0], base[:4])) + HC_EPS
    post = 2.0 * sigm(fma32(mr[:, 4:], sc[1], base[4:])) + HC_EPS
    a = torch.zeros(T, H, dtype=F32, device=DEV)
    for j in range(HC):
        a = fma32(pre[:, j:j + 1], R[:, j].float(), a)
    return post, rms(a, normw)


def ihc_post(y, R, post):
    """R'_j = bf16(fma(post_j, y, R_j)) (one rounding)."""
    return bf_rn(post.double()[..., None] * y.double()[:, None, :] + R.double())


def ihc_head(R, hw):
    """hc_head (a = Σ_j pre_j·R_j rounded to bf16) → model.norm."""
    T = R.shape[0]
    fn, base, sc = hw["fn"], hw["base"], hw["scale"]
    pre = sigm(fma32(ihc_mix(R, fn), sc[0], base)) + HC_EPS
    a = torch.zeros(T, H, dtype=F32, device=DEV)
    for j in range(HC):
        a = a + pre[:, j:j + 1] * R[:, j].float()
    return rms(bf(a), hw["norm"])


def head_range(sizes, tp, rank):
    """vLLM common/engram.py head_range."""
    prefix = np.cumsum([0, *sizes]).tolist()
    bounds = [0]
    for r in range(1, tp):
        target = prefix[-1] * r / tp
        cands = range(bounds[-1] + 1, len(sizes) - (tp - r) + 1)
        bounds.append(min(cands, key=lambda i: abs(prefix[i] - target)))
    bounds.append(len(sizes))
    return bounds[rank], bounds[rank + 1]


# engram ----------------------------------------------------------------------------------------------------------------
class EngramTables:
    """Per Engram layer (vLLM FlashEngramLayout): token map padded with map[pad] up to V, multipliers (numpy PCG64,
    seed engram_seed + 10007·id), primes, offsets, the TP2 head cut."""

    def __init__(self, ck):
        self.t = {}
        cfg = ck.cfg
        for L, lid in cfg.engram.items():
            pe = f"model.layers.{L}.engram_layer."
            tm = ck.get(pe + "lookup_table").cpu().numpy().astype(np.int64)
            pad = int(tm[PAD])
            cvs = int(tm.max()) + 1
            tm = np.concatenate([tm, np.full(V - len(tm), pad, dtype=np.int64)])
            bound = max(1, (np.iinfo(np.int64).max // cvs) // 2)
            mult = np.random.default_rng(cfg.seed + 10007 * lid).integers(0, bound, size=3, dtype=np.int64) * 2 + 1
            primes = np.array(cfg.primes[lid], dtype=np.int64)
            offs = np.cumsum([0, *primes[:-1]]).astype(np.int64)
            fd, m, _ = ck.meta(pe + "multi_head_embedding.embedding.weight")
            assert m["shape"] == [int(primes.sum()), 96], (m["shape"], int(primes.sum()))
            cut = head_range(primes.tolist(), 2, 0)[1]
            self.t[L] = dict(tm=tm, pad=pad, mult=mult, primes=primes, offs=offs, cut=cut,
                             name=pe + "multi_head_embedding.embedding.weight")
            print(f"  engram L{L} (id {lid}): lookup max {cvs - 1} pad→{pad} · mult {mult.tolist()} · rows "
                  f"{int(primes.sum())} · TP2 heads 0..{cut - 1} | {cut}..15", flush=True)

    def hashes(self, L, ids, pos, skip):
        """[n, 16] global buckets of the n-grams ending at positions pos (np), -1 rows for skipped tokens."""
        t = self.t[L]
        ids = np.asarray(ids, dtype=np.int64)
        c = []
        for s in range(3):
            hp = pos - s
            c.append(np.where(hp >= 0, t["tm"][ids[np.maximum(hp, 0)]], t["pad"]))
        h2 = (c[0] * t["mult"][0]) ^ (c[1] * t["mult"][1])
        h3 = h2 ^ (c[2] * t["mult"][2])
        b = np.concatenate([h2[:, None] % t["primes"][None, :8], h3[:, None] % t["primes"][None, 8:]], 1)
        b = b + t["offs"][None, :]
        return np.where(np.isin(ids[pos], skip)[:, None], -1, b)


def fp8_rows(x):
    """Hy4's FP8 Engram row form (transformers #50903 @ 905486f _fp8_round_trip, bf16 arithmetic): s = bf16(max(amax,
    1e-12) / 448), q = e4m3(bf16(x / s)); read as vLLM's FP8 table: fp32(q) · fp32(s). x bf16 [..., 96] → fp32."""
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
    q = (x / s).clamp(-448.0, 448.0).to(E4)
    return q.float() * s.float()


def engram(R, segs, w, ck, et, L, nrm):
    """Engram update of the four streams for rows of several streams (segs: (stream, pos np, row slice)) — vLLM
    engram_ops.py lookup_norm + gated_update; TP2 partial projections split at head_range, bias on rank 0."""
    t = et.t[L]
    n = R.shape[0]
    b = np.concatenate([et.hashes(L, s.ids, p, ck.cfg.skip) for s, p, _ in segs], 0)       # [n, 16]
    fp8 = torch.cat([torch.full((len(p),), s.arm == "fp8", dtype=torch.bool) for s, p, _ in segs]).to(DEV)
    live = torch.as_tensor((b >= 0).any(1), device=DEV)
    uniq, inv = np.unique(np.maximum(b.reshape(-1), 0), return_inverse=True)
    rows = ck.rows(t["name"], uniq)                                                         # bf16 [U, 96]
    xb = rows[torch.as_tensor(inv.reshape(-1), device=DEV)].view(n, 16, 96)
    x = torch.where(fp8[:, None, None], fp8_rows(xb), xb.float())
    x = (x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) / 96 + EPS32)) * nrm["head"].float()[None]
    x = bf(x).reshape(n, 16 * 96)
    c = t["cut"] * 96
    if TP == 1:                                                                             # one GEMM + bias
        P = bf(plin(x, nrm["W"]) + nrm["bias"])
    else:
        P = ar([bf(plin(x[:, :c], nrm["W"][:, :c]) + nrm["bias"]), bf(plin(x[:, c:], nrm["W"][:, c:]))])  # [n, 5H]
    nk, nq, hs, g0 = nrm["nk"], nrm["nq"], nrm["hs"], nrm["g0"]
    value = P[:, 4 * H:].float()
    signal = (g0 * value) * torch.rsqrt(row_sum(value, value)[:, None] / H + EPS32)
    inv_sqrt = (torch.tensor(1.0, dtype=F32) / torch.sqrt(torch.tensor(float(H), dtype=F32))).item()
    out = []
    for ch in range(HC):
        q = R[:, ch].float()
        key = P[:, ch * H:(ch + 1) * H].float()
        kn = bf((key * torch.rsqrt(row_sum(key, key)[:, None] / H + EPS32)) * nk[ch]).float()
        qn = bf((q * torch.rsqrt(row_sum(q, q)[:, None] / H + EPS32)) * nq[ch]).float()
        dot = bf(row_sum(bf(kn * qn).float())).float()
        dot = bf(dot * inv_sqrt).float()
        mag = bf(torch.sqrt(torch.clamp_min(dot.abs(), 1e-6))).float()
        gate = bf(sigm(torch.sign(dot) * mag)).float()
        upd = bf((gate[:, None] + hs[ch]) * signal).float()
        out.append(torch.where(live[:, None], bf(q + upd), R[:, ch]))
    return torch.stack(out, 1)


def engram_weights(w):
    p = "engram_layer."
    return dict(
        head=torch.stack([w(f"{p}lookup_per_head_norms.{k}.weight") for k in range(16)]),
        W=torch.cat([w(f"{p}key_projs.{c}.weight") for c in range(HC)] + [w(p + "value_proj.weight")], 0),
        bias=torch.cat([w(f"{p}key_projs.{c}.bias") for c in range(HC)] + [w(p + "value_proj.bias")], 0).float(),
        nk=torch.stack([w(f"{p}norm_key.{c}.weight") for c in range(HC)]).float(),
        nq=torch.stack([w(f"{p}norm_query.{c}.weight") for c in range(HC)]).float(),
        hs=torch.stack([w(f"{p}unified_per_hc_scales.{c}") for c in range(HC)]).float(),
        g0=w(p + "unified_pre_gamma").float())


# attention -------------------------------------------------------------------------------------------------------------
def mla_project(x, w, nh, cs):
    """Q [n, nh, 576] bf16 (absorbed q_nope·W_UK | roped q_pe), the cache row [n, 576] (c_kv | roped k_pe), c_q, kv_b."""
    n = x.shape[0]
    cq = rms(bf(lin(x, w.lin("self_attn.q_a_proj"))), w("self_attn.q_a_layernorm.weight"))
    kva = bf(lin(x, w.lin("self_attn.kv_a_proj_with_mqa")))
    ckv = rms(kva[:, :512], w("self_attn.kv_a_layernorm.weight"))
    kpe = bf(rope_gptj(kva[:, 512:].float(), cs))
    q = bf(lin(cq, w.lin("self_attn.q_b_proj"))).view(n, nh, 256)
    qpe = bf(rope_gptj(q[..., 192:].float(), cs))
    kvb = w("self_attn.kv_b_proj.weight", F32).view(nh, 448, 512)                    # per head [W_UK 192 | W_UV 256]
    ql = bf(torch.einsum("nhd,hdc->nhc", q[..., :192].float(), kvb[:, :192]))
    return torch.cat([ql, qpe], -1), torch.cat([ckv, kpe], -1), cq, kvb


def attend_fla(Q, K, mask, sink):
    """Diagnostic arm "fla" (stage-3 gate, ko_short NLL): attention in the form of the engine's base prefill / decode core
    (engine/src/kernels/attn attn.cu k_core, p280_core_pf.cuh): the keys in chunks of 128 entries, inside a chunk tiles of
    32 with the online softmax — p = exp(s − running max) rounded to bf16 for P·V, l summed from the unrounded p (fp32),
    o and l rescaled by exp(m_old − m_new) — the chunks merged by their (m, l, o), the sink added at the end. Assumes
    the masked set is a prefix of K's rows (true below 2,048 keys and inside the window: ko_short)."""
    n, nh = Q.shape[0], Q.shape[1]
    Kf = K.float()
    s = torch.einsum("nhc,kc->nhk", Q.float(), Kf) * (1.0 / 16)
    s = s.masked_fill(~mask[:, None, :], float("-inf"))
    k = Kf.shape[0]
    parts = []
    for c0 in range(0, k, 128):
        m = torch.full((n, nh), float("-inf"), device=Q.device)
        l = torch.zeros(n, nh, device=Q.device)
        o = torch.zeros(n, nh, 512, device=Q.device)
        for t0 in range(c0, min(k, c0 + 128), 32):
            st = s[:, :, t0:t0 + 32]
            mn = torch.maximum(m, st.amax(-1))
            safe = torch.where(torch.isinf(mn), torch.zeros_like(mn), mn)
            p = torch.exp(st - safe[..., None])
            fac = torch.where(torch.isinf(m), torch.zeros_like(m), torch.exp(m - safe))
            l = l * fac + p.sum(-1)
            o = o * fac[..., None] + torch.einsum("nhk,kc->nhc", bf(p).float(), Kf[t0:t0 + 32, :512])
            m = mn
        parts.append((m, l, o))
    M = torch.stack([pm for pm, _, _ in parts]).amax(0)
    M = torch.maximum(M, sink[None, :])
    L = torch.exp(sink[None, :] - M)
    O = torch.zeros(n, nh, 512, device=Q.device)
    for pm, pl, po in parts:
        f = torch.where(torch.isinf(pm), torch.zeros_like(pm), torch.exp(pm - M))
        L = L + pl * f
        O = O + po * f[..., None]
    return bf(O / L[..., None])


def attend_p25(Q, K, mask, sink):
    """Diagnostic arm "p25": attention in the form of P2025 attn_pf3 (common kernels/latent/pf.cuh one-pass core): one
    online softmax over 16-key tiles, each tile's p = exp(s − ref) rounded to bf16 for P·V with ref = the tile's own max
    (the running max when it is more than 64 above), o rescaled by exp(ref_prev − ref) before the tile's P·V, l += Σp ·
    exp(ref − m) in fp32; the sink at the end."""
    n, nh = Q.shape[0], Q.shape[1]
    Kf = K.float()
    s = torch.einsum("nhc,kc->nhk", Q.float(), Kf) * (1.0 / 16)
    s = s.masked_fill(~mask[:, None, :], float("-inf"))
    m = torch.full((n, nh), float("-inf"), device=Q.device)
    rp = torch.full((n, nh), float("-inf"), device=Q.device)
    l = torch.zeros(n, nh, device=Q.device)
    o = torch.zeros(n, nh, 512, device=Q.device)
    z = lambda x: torch.where(torch.isnan(x), torch.zeros_like(x), x)  # noqa: E731  (exp(−inf − (−inf)))
    for t0 in range(0, Kf.shape[0], 16):
        st = s[:, :, t0:t0 + 16]
        mt = st.amax(-1)
        mn = torch.maximum(m, mt)
        ref = torch.where(m - mt > 64.0, mn, mt)
        p = z(torch.exp(st - ref[..., None]))
        up, dn, fac = z(torch.exp(rp - ref)), z(torch.exp(ref - mn)), z(torch.exp(m - mn))
        l = l * fac + p.sum(-1) * dn
        o = o * up[..., None] + torch.einsum("nhk,kc->nhc", bf(p).float(), Kf[t0:t0 + 16, :512])
        m, rp = torch.where(torch.isinf(mn) & (mn < 0), m, mn), torch.where(torch.isinf(ref) & (ref < 0), rp, ref)
    M = torch.maximum(m, sink[None, :])
    L = l * z(torch.exp(m - M)) + torch.exp(sink[None, :] - M)
    O = o * z(torch.exp(rp - M))[..., None]
    return bf(O / L[..., None])


def mla_attend(Q, K, mask, sink, qchunk=128, pbf16=False, fla=False, p25=False):
    """o_h = softmax_sink((Q_h · K_j)/16 over the masked set) · c_kv, fp32 → bf16 [n, nh, 512]. pbf16: P rounded to
    bf16 before P·V (FlashMLA's form; the noise-floor arm)."""
    if fla:
        return attend_fla(Q, K, mask, sink)
    if p25:
        return attend_p25(Q, K, mask, sink)
    n = Q.shape[0]
    o = torch.empty(n, Q.shape[1], 512, dtype=BF, device=DEV)
    Kf = K.float()
    for a in range(0, n, qchunk):
        b = min(n, a + qchunk)
        s = torch.einsum("nhc,kc->nhk", Q[a:b].float(), Kf) * (1.0 / 16)
        s = s.masked_fill(~mask[a:b, None, :], float("-inf"))
        pr = softmax_sink(s, sink)
        if pbf16:
            pr = bf(pr).float()
        o[a:b] = bf(torch.einsum("nhk,kc->nhc", pr, Kf[:, :512]))
    return o


def mla_finish(o, x, w, kvb, nh):
    """out_h = bf16(bf16(o_h) @ W_UVᵀ); bf16(out · sigmoid(gate)); o_proj as two rank partials → all-reduce → norm."""
    n = x.shape[0]
    out = bf(torch.einsum("nhc,hvc->nhv", o.float(), kvb[:, 192:])).reshape(n, nh * 256)
    g = bf(out.float() * sigm(bf(lin(x, w.lin("self_attn.linear_gate"))).float()))
    y = row_lin(g, w.lin("self_attn.o_proj"))
    return rms(y, w("self_attn.post_proj_norm.weight"))


def indexer(x, cq, w, pos, st, L, theta, qchunk=256):
    """IndexPool (vllm hy_v4_flash/nvidia/compressed_indexer.py, indexpool_ops.py): writes the raw token keys and every
    group these rows complete, scores the visible groups, top-511 (higher score, then lower group), expands.
    Returns the key mask [n, p_max + 1] and the index lists [n, 2048] int32 (ascending, -1 padded)."""
    ip = "self_attn.compressed_indexer."
    n, p0, p1 = x.shape[0], int(pos[0]), int(pos[-1]) + 1
    st.kt[L][p0:p1] = rms(bf(plin(x, w(ip + "token_key_projection.weight"))), w(ip + "token_key_norm.weight"))
    g0, g1 = st.ng[L], p1 // 4
    if g1 > g0:
        Rg = st.kt[L][4 * g0:4 * g1].float().view(-1, 4, 128)
        VG = Rg @ torch.cat([w(ip + "key_value_projection.weight", F32),
                             w(ip + "key_gate_projection.weight", F32)], 0).t()
        val, a = VG[..., :128], VG[..., 128:] + w(ip + "intra_group_ape", F32)[None]
        peak = a.amax(1)
        tot = torch.zeros_like(peak)
        for r in range(4):
            tot = tot + torch.exp(a[:, r] - peak)
        pooled = torch.zeros_like(peak)
        for r in range(4):
            pooled = pooled + val[:, r] * (torch.exp(a[:, r] - peak) / tot)
        ss = ((pooled[:, 0:32].pow(2).sum(-1) + pooled[:, 32:64].pow(2).sum(-1)) +
              pooled[:, 64::2].pow(2).sum(-1)) + pooled[:, 65::2].pow(2).sum(-1)
        kbar = bf(pooled * torch.rsqrt(ss / 128 + EPS)[:, None] * w(ip + "key_norm.weight", F32))
        # a group's position: its first member's (indexpool_prepare.py _gather_groups coordinates)
        st.k8[L][g0:g1], st.ks[L][g0:g1] = rfq(kbar, st.rp3(torch.arange(g0, g1, device=DEV) * 4), theta)
        st.ng[L] = g1
    qi = bf(plin(cq, w(ip + "query_projection.weight"))).view(n * 16, 128)
    q8, sq = rfq(qi, st.rp3(pos).repeat_interleave(16, 0), theta)
    q8, sq = q8.view(n, 16, 128), sq.view(n, 16)
    wts = bf(plin(x, w(ip + "head_weight_projection.weight"))).float() * IDX_WS * sq
    G, Tk = g1, p1
    k8, ks = st.k8[L][:G].double(), st.ks[L][:G]
    mask = torch.zeros(n, Tk, dtype=torch.bool, device=DEV)
    lists = torch.full((n, 2048), -1, dtype=torch.int32, device=DEV)
    j = torch.arange(Tk, device=DEV)
    gi = torch.arange(G, device=DEV)
    for a in range(0, n, qchunk):
        b = min(n, a + qchunk)
        p = pos[a:b]
        U = p // 4
        chosen = torch.zeros(b - a, G, dtype=torch.bool, device=DEV)
        if G:
            dot = torch.einsum("nhd,gd->nhg", q8[a:b].double(), k8).float()
            sc = torch.relu(ks[None, None, :] * dot)
            Lg = torch.zeros(b - a, G, dtype=F32, device=DEV)
            for h in range(16):
                Lg = Lg + wts[a:b, h, None] * sc[:, h]
            Lg = Lg.masked_fill(gi[None, :] >= U[:, None], float("-inf"))
            order = torch.sort(Lg, dim=-1, descending=True, stable=True).indices
            take = gi[None, :] < torch.clamp(U, max=511)[:, None]
            chosen.scatter_(1, order, take)
        m = torch.zeros(b - a, Tk, dtype=torch.bool, device=DEV)
        m[:, :4 * G] = chosen.repeat_interleave(4, 1)
        m |= (j[None, :] >= 4 * U[:, None]) & (j[None, :] <= p[:, None])
        mask[a:b] = m
        srt = torch.where(m, j[None, :], Tk + j[None, :]).sort(-1).values[:, :2048]
        lists[a:b, :srt.shape[1]] = torch.where(srt < Tk, srt, -1).int()
    return mask, lists


def attention(x, w, L, segs, cfg):
    dsa = L in cfg.dsa
    nh = 32 if dsa else 64
    theta = cfg.theta[cfg.types[L]]
    pos3 = torch.cat([st.rp3(p) for st, p, _ in segs])                  # rope positions; caches / masks use rows
    Q, row, cq, kvb = mla_project(x, w, nh, rope_cs(theta, pos3))
    sink = w("self_attn.learnable_sink_param", F32)
    o = torch.empty(x.shape[0], nh, 512, dtype=BF, device=DEV)
    lists = torch.full((x.shape[0], 2048), -1, dtype=torch.int32, device=DEV) if dsa else None
    for st, p, sl in segs:
        pt = torch.as_tensor(p, device=DEV)
        p0, p1 = int(p[0]), int(p[-1]) + 1
        st.kv[L][p0:p1] = row[sl]
        if dsa:
            mask, lists[sl] = indexer(x[sl], cq[sl], w, pt, st, L, theta)
            o[sl] = mla_attend(Q[sl], st.kv[L][:p1], mask, sink, pbf16=st.pbf16, fla=st.fla, p25=st.p25)
        else:
            k0 = max(0, p0 - 511)
            jj = torch.arange(k0, p1, device=DEV)
            mask = (jj[None, :] >= pt[:, None] - 511) & (jj[None, :] <= pt[:, None])
            o[sl] = mla_attend(Q[sl], st.kv[L][k0:p1], mask, sink, pbf16=st.pbf16, fla=st.fla, p25=st.p25)
    return mla_finish(o, x, w, kvb, nh), lists


# ffn -------------------------------------------------------------------------------------------------------------------
def dense_ffn(x, w):
    """Layer 0 (BF16): SwiGLU (no clamp), intermediate 13824 split 6912 + 6912 across the ranks → post_fc2_norm."""
    a = silu_bf(bf(lin(x, w.lin("mlp.gate_proj"))), bf(lin(x, w.lin("mlp.up_proj"))))
    y = row_lin(a, w.lin("mlp.down_proj"))
    return rms(y, w("mlp.post_fc2_norm.weight"))


def route(x, w, rsf):
    """Router: fp32 logits, sigmoid 0.5·tanh(0.5x)+0.5, top 16 of s + bias (ties to the lower id), w = s · (rsf /
    (Σ + 1e-20)) with Σ the warp xor-tree sum."""
    lg = plin(x, w("mlp.gate.weight"))
    s = 0.5 * torch.tanh(0.5 * lg) + 0.5
    ids = torch.sort(s + w("mlp.gate.e_score_correction_bias", F32), dim=-1, descending=True, stable=True).indices[:, :16]
    ss = s.gather(1, ids)
    t = ss[:, :8] + ss[:, 8:]
    t = t[:, :4] + t[:, 4:]
    t = t[:, :2] + t[:, 2:]
    tot = t[:, 0] + t[:, 1]
    scale = torch.tensor(rsf, dtype=F32, device=DEV) / (tot + torch.tensor(1e-20, dtype=F32, device=DEV))
    return ids, ss * scale[:, None]


def moe(x, w, ck, L):
    """LatentMoE at TP2: experts W4A8 in the shared 1536 latent; gate‖up input quantized per token over the full 1536
    (replicated), each rank holds half of every expert's intermediate (768) and quantizes its h slice per token;
    o_k,r = bf16(W4A8(h_r) · w_k), yl_r = bf16(Σ_k o_k,r) in slot order, z_r = bf16(bf16(shared_r) + yl_r @ upᵀ)
    → all-reduce → combine_output_norm."""
    n = x.shape[0]
    lim = ck.cfg.limit
    ids, wk = route(x, w, ck.cfg.rsf)
    xl = bf(lin(x, w.lin("mlp.routed_expert_down_proj")))
    qx, sx = act_tok(xl)
    nr = 1 if TP == 1 else 2                        # TP1 / EP: the down input's token scale over the full 1536
    O = [torch.zeros(n, 16, 1536, dtype=BF, device=DEV) for _ in range(nr)]
    for e in ids.unique().tolist():
        rows, slot = torch.where(ids == e)
        gu, gus, dn, dns = ck.expert(L, e)
        y = bf(w4a8(qx[rows], sx[rows], unpack_int4(gu), gus))                     # [m, 3072]: gate ‖ up
        act = silu_bf(torch.clamp(y[:, :1536], max=lim), torch.clamp(y[:, 1536:], -lim, lim))
        di = unpack_int4(dn)
        k0 = 1536 // nr
        for r in range(nr):
            qh, sh = act_tok(act[:, r * k0:(r + 1) * k0])
            d = w4a8(qh, sh, di[:, r * k0:(r + 1) * k0], dns[:, r * k0 // 128:(r + 1) * k0 // 128])
            O[r][rows, slot] = bf(d * wk[rows, slot, None])
    yl = []
    for r in range(nr):
        acc = torch.zeros(n, 1536, dtype=F32, device=DEV)
        for k in range(16):
            acc = acc + O[r][:, k].float()
        yl.append(bf(acc))
    del O
    hs = silu_bf(bf(lin(x, w.lin("mlp.shared_experts.gate_proj"))), bf(lin(x, w.lin("mlp.shared_experts.up_proj"))))
    sd, up = w.lin("mlp.shared_experts.down_proj"), w.lin("mlp.routed_expert_up_proj")
    if TP == 1:
        z = bf(bf(lin(hs, sd)).float() + lin(yl[0], up))
    else:
        z = ar([bf(bf(lin(hs, sd, r * 768, (r + 1) * 768)).float() + lin(yl[r], up)) for r in range(2)])
    return rms(z, w("mlp.combine_output_norm.weight")), ids, wk


# ---------------------------------------------------------------------------------------------------------- driver
def layer(ck, et, w, L, R, segs, eng):
    """One decoder layer over the rows of several streams (segs: (stream, positions np, row slice), contiguous per
    stream and appended to its caches). Returns R and the layer's taps (engram residual, attention / FFN outputs,
    routed ids / weights, index lists)."""
    cfg, tp = ck.cfg, {}
    if L in cfg.engram:
        R = engram(R, segs, w, ck, et, L, eng)
        tp["engram"] = R
    post, inp = ihc_pre(R, w, "hc_attn_layer", w("input_layernorm.weight"))
    a, tp["sel"] = attention(inp, w, L, segs, cfg)
    R = ihc_post(a, R, post)
    post, inp = ihc_pre(R, w, "hc_mlp_layer", w("post_attention_layernorm.weight"))
    if L == 0:
        f, tp["route"], tp["route_w"] = dense_ffn(inp, w), None, None
    else:
        f, tp["route"], tp["route_w"] = moe(inp, w, ck, L)
    tp["attn"], tp["ffn"] = a, f
    return ihc_post(f, R, post), tp


class Model:
    def __init__(self, ck, n_layers):
        self.ck, self.n = ck, n_layers              # n < 42: a smoke run (the head then reads a partial residual)
        self.et = EngramTables(ck)
        self.w = [W(ck, f"model.layers.{L}.") for L in range(n_layers)]
        self.eng = {}
        self.emb = None
        self.hw = None

    def embed(self, ids):
        if self.emb is None:
            self.emb = self.ck.get("model.embed_tokens.weight")
        return self.emb[torch.as_tensor(ids, device=DEV).long()]

    def hidden(self, R):
        """hc_head + model.norm → bf16 [n, H]."""
        if self.hw is None:
            g = self.ck.get
            self.hw = dict(fn=g("model.hc_head.hc_head_fn", F32), base=g("model.hc_head.hc_head_base", F32),
                           scale=g("model.hc_head.hc_head_scale", F32), norm=g("model.norm.weight"),
                           lm=g("lm_head.weight", F32))
        return ihc_head(R, self.hw)

    def logits(self, h):
        return torch.cat([plin(h[a:a + 256], self.hw["lm"]) for a in range(0, h.shape[0], 256)])

    def head(self, R):
        return self.logits(self.hidden(R))

    def forward(self, segs, verbose=False):
        """Rows of several streams through every layer: segs (stream, positions np); returns fp32 logits [n, V]."""
        return self.head(self.trunk(segs, verbose)[0])

    def trunk(self, segs, verbose=False, taps=None):
        """The layers over the rows of several streams: segs (stream, positions np). taps: None, or one entry a seg —
        None (no taps) or a LongTensor of that seg's local rows to keep — filled per seg with {key: [per layer, CPU]}.
        Returns (R after the last layer, [(stream, positions, row slice)], taps)."""
        ids = np.concatenate([np.asarray(s.ids)[p] for s, p in segs])
        E = self.embed(ids)
        sg, a = [], 0
        for s, p in segs:
            sg.append((s, p, slice(a, a + len(p))))
            if s.vis is not None:                       # pad rows take the tower's rows (vl_model masked_scatter)
                k = torch.as_tensor(np.asarray(p) - s.vis_row0, device=DEV)
                m = (k >= 0) & (k < s.vis.shape[0])
                if bool(m.any()):
                    E[a:a + len(p)][m] = s.vis[k[m]]
            a += len(p)
        R = E[:, None, :].expand(len(ids), HC, H).contiguous()
        got = None if taps is None else [None if t is None else {} for t in taps]
        for L in range(self.n):
            t0 = time.time()
            if L in self.ck.cfg.engram and L not in self.eng:
                self.eng[L] = engram_weights(self.w[L])
            R, tp = layer(self.ck, self.et, self.w[L], L, R, sg, self.eng.get(L))
            if got is not None:
                for (s, p, sl), rows, g in zip(sg, taps, got):
                    if g is not None:
                        tap_rows(g, tp, R, sl, rows, L)
            del tp
            if verbose:
                bad = "" if torch.isfinite(R.float()).all() else " NON-FINITE"
                print(f"  layer {L:2d} {'DSA' if L in self.ck.cfg.dsa else 'SWA'} {time.time() - t0:5.1f}s |R| "
                      f"{R.float().pow(2).mean().sqrt().item():.4f} · experts read {self.ck.exp_reads} · cache "
                      f"{self.ck.exp_bytes / 2 ** 30:.1f} GiB{bad}", flush=True)
        return R, sg, got


def tap_rows(g, tp, R, sl, rows, L):
    """One layer's taps of one seg (row slice sl, its local rows `rows`) into g (lists of CPU tensors)."""
    def put(k, v):
        g.setdefault(k, []).append(v.cpu())
    n = sl.stop - sl.start
    put("resid", R[sl][rows])
    put("attn", tp["attn"][sl][rows])
    put("ffn", tp["ffn"][sl][rows])
    if tp["route"] is None:
        put("route", torch.full((n, 16), -1, dtype=torch.int16))
        put("route_w", torch.zeros(len(rows), 16))
    else:
        put("route", tp["route"][sl].to(torch.int16))
        put("route_w", tp["route_w"][sl][rows])
    if tp["sel"] is not None:
        put("dsa_sel", tp["sel"][sl][rows])
    if "engram" in tp:
        put("engram", tp["engram"][sl][rows])


def kl_rows(lp, lq):
    """KL(p ‖ q) per row from fp32 logits; top-1 agreement."""
    a, b = torch.log_softmax(lp.double(), -1), torch.log_softmax(lq.double(), -1)
    return (a.exp() * (a - b)).sum(-1).float(), (lp.argmax(-1) == lq.argmax(-1))


def stats(v):
    v = torch.as_tensor(v, dtype=F64)
    if v.numel() == 0:
        return {}
    s = v.sort().values
    return dict(n=int(v.numel()), mean=float(v.mean()), median=float(s[(len(s) - 1) // 2]),
                p99=float(s[min(len(s) - 1, int(math.ceil(0.99 * len(s))) - 1)]), max=float(s[-1]))


def run_kl(m, prompts, n_dec, out):
    cfg = m.ck.cfg
    S = {}
    for name, ids in prompts.items():
        cap = len(ids) + n_dec + 8
        S[name] = (Stream(name, "bf16", ids, cfg, cap), Stream(name, "fp8", ids, cfg, cap))
    segs = [(s, np.arange(len(s.ids))) for pair in S.values() for s in pair]
    t0 = time.time()
    lg = m.forward(segs, verbose=True)
    print(f"[kl] prefill {sum(len(p) for _, p in segs)} rows · {time.time() - t0:.0f}s", flush=True)
    res = {n: dict(kl=[], top1=[], ans=[], prompt_kl=None) for n in S}
    a = 0
    last = {}
    for s, p in segs:
        last[(s.name, s.arm)] = lg[a + len(p) - 1]
        if s.arm == "bf16":
            pb = lg[a:a + len(p) - 1]
        else:
            k, _ = kl_rows(pb, lg[a:a + len(p) - 1])
            res[s.name]["prompt_kl"] = stats(k.tolist())
        a += len(p)
    del lg
    live = set(S)
    t1 = time.time()
    for step in range(n_dec):
        segs = []
        for n in sorted(live):
            lb, lf = last[(n, "bf16")], last[(n, "fp8")]
            k, t = kl_rows(lb[None], lf[None])
            tok = int(lb.argmax())
            r = res[n]
            r["kl"].append(float(k[0]))
            r["top1"].append(bool(t[0]))
            r["ans"].append(tok)
            if tok == EOS or step == n_dec - 1:
                live.discard(n)
                continue
            for s in S[n]:
                s.ids.append(tok)
                segs.append((s, np.array([len(s.ids) - 1])))
        if not segs:
            break
        lg = m.forward(segs)
        for i, (s, _) in enumerate(segs):
            last[(s.name, s.arm)] = lg[i]
        if step % 16 == 0:
            print(f"[kl] step {step} · {len(live)} live · {(time.time() - t1) / (step + 1):.2f} s/step · experts read "
                  f"{m.ck.exp_reads} · GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == 'cuda' else 0:.1f}"
                  f" GiB", flush=True)
    allk, allt = [], []
    summary = {}
    for n, r in res.items():
        allk += r["kl"]
        allt += r["top1"]
        summary[n] = dict(answer=stats(r["kl"]), top1=sum(r["top1"]) / max(1, len(r["top1"])),
                          answer_tokens=len(r["kl"]), prompt=r["prompt_kl"])
        print(f"[kl] {n}: answer KL mean {summary[n]['answer'].get('mean', float('nan')):.5f} p99 "
              f"{summary[n]['answer'].get('p99', float('nan')):.5f} max {summary[n]['answer'].get('max', float('nan')):.4f}"
              f" · top-1 {summary[n]['top1']:.4f} over {len(r['kl'])} · prompt-row KL mean "
              f"{(r['prompt_kl'] or {}).get('mean', float('nan')):.5f}", flush=True)
    summary["all"] = dict(answer=stats(allk), top1=sum(allt) / max(1, len(allt)), answer_tokens=len(allk))
    print(f"[kl] ALL answer tokens {len(allk)}: KL(bf16 ‖ fp8) mean {summary['all']['answer']['mean']:.5f} median "
          f"{summary['all']['answer']['median']:.5f} p99 {summary['all']['answer']['p99']:.5f} max "
          f"{summary['all']['answer']['max']:.4f} · top-1 {summary['all']['top1']:.4f} · decode "
          f"{time.time() - t1:.0f}s", flush=True)
    json.dump(summary, open(os.path.join(out, "kl.json"), "w"), indent=1)
    torch.save({n: dict(kl=torch.tensor(r["kl"]), top1=torch.tensor(r["top1"]), ans=torch.tensor(r["ans"]))
                for n, r in res.items()}, os.path.join(out, "kl_pos.pt"))


# dump mode ----------------------------------------------------------------------------------------------------------
ARM_FILE = {"fp8": "{}.safetensors", "bf16": "{}.engram-bf16.safetensors", "floor": "{}.floor.safetensors",
            "floor-tp1": "{}.floor-tp1.safetensors", "fla": "{}.fla.safetensors",
            "p25": "{}.p25.safetensors"}
FLOOR_ARMS = ("floor", "floor-tp1")


def sel_positions(T, every=16, tail=32):
    """the rows a dump keeps (HY4's: every 16th position and the last 32; engine/tests/gate.py uses the same)"""
    return sorted(set(range(0, T, every)) | set(range(max(0, T - tail), T)))


def parse_arms(spec, names):
    """--arms "fp8,floor,bf16:ko_short+en_tools" → [(prompt, arm)]"""
    out = []
    for part in filter(None, spec.split(",")):
        arm, _, only = part.partition(":")
        if arm not in ARM_FILE:
            raise SystemExit(f"--arms: {arm!r} is not one of {sorted(ARM_FILE)}")
        out += [(n, arm) for n in names if not only or n in only.split("+")]
    return out


def mrope_positions(ids, grids):
    """(t, h, w) of every row — vl_model.py get_mrope_input_positions (images, cat_extra_token 0), written here apart
    from server/media.py's so the two check each other: text rows on a running counter s, a picture's rows · cols pad
    rows at (s, s + r, s + c), then s moves on by max(rows, cols). grids: (rows, cols) a picture, in order."""
    out, s, i, k = [], 0, 0, 0
    while i < len(ids):
        if ids[i] == IMAGE_PAD:
            rows, cols = grids[k]
            assert ids[i - 1] == IMAGE_START and ids[i + rows * cols] == IMAGE_END, "pad rows not between the markers"
            out += [(s, s + r, s + c) for r in range(rows) for c in range(cols)]
            i, s, k = i + rows * cols, s + max(rows, cols), k + 1
        else:
            out.append((s, s, s))
            s, i = s + 1, i + 1
    return out


def picture(m, name, ids, media_dir, teacher):
    """an image prompt's (pos3 [e, 3] long, delta, first pad row, tower rows bf16 [n, H]) from <media_dir>/<name>
    .media.json and .rgb.npy (tools/ref/img_prompt.py, the server's path), or None. The tower: vision_ref.py's bf16
    form (the served one, VIS's gate reference) — or the teacher dump's vis_out (the same rows in every arm)."""
    f = os.path.join(media_dir, f"{name}.media.json") if media_dir else ""
    if not f or not os.path.exists(f):
        return None
    mj = json.load(open(f))
    _, _, rows, cols = mj["grid"]
    row0, n = mj["span"]
    pos3 = torch.tensor(mj["pos3"], dtype=torch.long).view(-1, 3)
    own = torch.tensor(mrope_positions(ids, [(rows, cols)]), dtype=torch.long)
    e = pos3.shape[0]
    assert torch.equal(own[:e], pos3), f"{name}: server/media.py's positions differ from vl_model's"
    assert torch.equal(own[e:], (torch.arange(e, len(ids)) + mj["delta"])[:, None].expand(-1, 3)), f"{name}: delta"
    tf = os.path.join(teacher, ARM_FILE["fp8"].format(name)) if teacher else ""
    if tf and os.path.exists(tf):
        from safetensors import safe_open
        with safe_open(tf, "pt") as sf:
            vis = sf.get_tensor("vis_out").to(DEV)
        how = f"the tower rows of {tf}"
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import vision_ref as VR
        rgb = np.load(os.path.join(media_dir, f"{name}.rgb.npy"))
        pix, (gh, gw) = VR.pixel_values(rgb)
        tw = VR.Tower(VR.load_state(m.ck.d), DEV, BF)
        vis = tw.run(pix, gh, gw)["out"].to(BF).contiguous()
        how = f"vision_ref bf16 tower ({VR.FUSED_USED.get(BF, '?')} attention) on {rgb.shape[1]} × {rgb.shape[0]}"
        del tw
        torch.cuda.empty_cache() if DEV == "cuda" else None
    assert vis.shape == (n, H) and rows * cols == n, (tuple(vis.shape), rows, cols, n)
    print(f"[dump] {name}: picture {rows} × {cols} = {n} rows at {row0} … {row0 + n - 1} · positions checked against "
          f"vl_model's (delta {mj['delta']}) · {how}", flush=True)
    return pos3.to(DEV), int(mj["delta"]), int(row0), vis


def run_dump(m, prompts, arms, n_dec, dec_names, out, tok=None, teacher=None, media_dir=""):
    global TP
    cfg = m.ck.cfg
    tps = {2 - (arm == "floor-tp1") for _, arm in arms}
    if len(tps) > 1:
        raise SystemExit("--arms: floor-tp1 (TP1 layout) runs alone — the layout is per process")
    TP = tps.pop()
    streams, pics = [], {}
    for name, arm in arms:
        ids = prompts[name]
        nd = n_dec if arm in ("fp8",) + FLOOR_ARMS and name in dec_names else 0
        s = Stream(name, "bf16" if arm == "bf16" else "fp8", ids, cfg, len(ids) + nd + 8, pbf16=arm == "floor",
                   fla=arm == "fla", p25=arm == "p25")
        s.tag, s.nd, s.T = arm, nd, len(ids)
        s.sel = torch.tensor(sel_positions(len(ids)), device=DEV)
        if name not in pics:
            pics[name] = picture(m, name, ids, media_dir, teacher)
        if pics[name] is not None:
            s.pos3, s.delta, s.vis_row0, s.vis = pics[name]
        streams.append(s)
    t0 = time.time()
    R, sg, got = m.trunk([(s, np.arange(s.T)) for s in streams], verbose=True, taps=[s.sel for s in streams])
    print(f"[dump] prefill {sum(s.T for s in streams)} rows of {len(streams)} streams · {time.time() - t0:.0f}s",
          flush=True)
    res = {}
    for (s, _, sl), g in zip(sg, got):
        T = s.T
        d = {"ids": torch.tensor(s.ids[:T], dtype=torch.int32), "pos_sel": s.sel.int().cpu()}
        for k, v in g.items():
            d[k] = torch.stack(v)
        h = m.hidden(R[sl])
        nxt = torch.tensor(s.ids[1:T], device=DEV)
        ti_, tv_, nl_, ls_ = [], [], [], []
        keep = s.sel.tolist()
        for a in range(0, T, 256):
            b = min(T, a + 256)
            lg = m.logits(h[a:b])
            tv, ti = lg.topk(8, -1)
            ti_.append(ti.int().cpu())
            tv_.append(tv.cpu())
            k = min(b, T - 1) - a
            if k > 0:
                nl_.append((-torch.log_softmax(lg[:k], -1).gather(1, nxt[a:a + k, None])[:, 0]).cpu())
            r = [i - a for i in keep if a <= i < b]
            if r:
                ls_.append(lg[r].cpu())
        d["top_ids"], d["top_vals"], d["nll_pos"] = torch.cat(ti_), torch.cat(tv_), torch.cat(nl_)
        d["logits_sel"], d["hidden"] = torch.cat(ls_), h[s.sel].cpu()
        d["dfly_kv"] = torch.stack([s.kv[L][:T].cpu() for L in DFLY_LAYERS])
        if s.vis is not None:
            d["pos3"], d["delta"] = s.pos3.int().cpu(), torch.tensor([s.delta], dtype=torch.int32)
            d["vis_out"] = s.vis.cpu()
        acc = (d["top_ids"][:T - 1, 0] == torch.tensor(s.ids[1:T], dtype=torch.int32)).float().mean().item()
        print(f"[dump] {s.name} ({s.tag}): {T} tokens · NLL {d['nll_pos'].mean():.3f} nats/token · next-token "
              f"accuracy {acc:.3f} · |h| {h.float().pow(2).mean().sqrt().item():.3f}", flush=True)
        res[s] = d
        del h
    del R, got
    dec = [s for s in streams if s.nd]
    if dec:
        lead = {}                                       # a prompt's tokens come from its fp8 stream; floor follows
        for s in dec:
            if s.name not in lead or s.tag == "fp8":
                lead[s.name] = s
        fixed = {}                                      # --teacher: the tokens of an earlier fp8 dump
        for n in lead:
            f = os.path.join(teacher, ARM_FILE["fp8"].format(n)) if teacher else ""
            if f and os.path.exists(f):
                from safetensors import safe_open
                with safe_open(f, "pt") as sf:
                    fixed[n] = sf.get_tensor("greedy").tolist()[:lead[n].nd]
                print(f"[dump] {n}: decode fed the {len(fixed[n])} greedy tokens of {f}", flush=True)
        gen = {n: fixed[n][:1] if n in fixed else [int(res[s]["top_ids"][-1, 0])] for n, s in lead.items()}
        cap = {n: min(s.nd, len(fixed[n])) if n in fixed else s.nd for n, s in lead.items()}
        gl, gh, gs = ({s: [] for s in dec} for _ in range(3))
        li = [cfg.dsa.index(L) for L in DFLY_LAYERS]
        one = torch.zeros(1, dtype=torch.long, device=DEV)
        t1, steps = time.time(), 0
        while True:
            on = {n for n, s in lead.items() if gen[n][-1] != EOS and len(gen[n]) < cap[n]}
            live = [s for s in dec if s.name in on]
            if not live:
                break
            for s in live:
                s.ids.append(gen[s.name][-1])
            R, _, got = m.trunk([(s, np.array([len(s.ids) - 1])) for s in live], taps=[one] * len(live))
            h = m.hidden(R)
            lg = m.logits(h)
            for i, s in enumerate(live):
                gl[s].append(lg[i].cpu())
                gh[s].append(h[i].cpu())
                ds = got[i].get("dsa_sel", [])                  # (a --layers smoke run has fewer DSA layers)
                gs[s].append(torch.stack([ds[k][0] if k < len(ds) else torch.full((2048,), -1, dtype=torch.int32)
                                          for k in li]))
            for i, s in enumerate(live):
                if s is lead[s.name]:
                    gen[s.name].append(fixed[s.name][len(gen[s.name])] if s.name in fixed else int(lg[i].argmax()))
            steps += 1
        print(f"[dump] greedy {steps} decode steps · {(time.time() - t1) / max(1, steps):.1f} s/step", flush=True)
        for s in dec:
            n = len(gl[s])
            d = res[s]
            d["greedy"] = torch.tensor(gen[s.name], dtype=torch.int32)
            d["gen_logits"] = torch.stack(gl[s]) if n else torch.zeros(0, V)
            d["gen_hidden"] = torch.stack(gh[s]) if n else torch.zeros(0, H, dtype=BF)
            d["gen_sel"] = torch.stack(gs[s], 1) if n else torch.zeros(5, 0, 2048, dtype=torch.int32)
            d["gen_kv"] = torch.stack([s.kv[L][s.T:s.T + n].cpu() for L in DFLY_LAYERS])
            if s is lead[s.name]:
                txt = tok.decode(gen[s.name], skip_special_tokens=False) if tok is not None else gen[s.name]
                print(f"[dump] {s.name}: greedy {len(gen[s.name])} tokens {txt!r}", flush=True)
    from safetensors.torch import save_file
    for s, d in res.items():
        f = os.path.join(out, ARM_FILE[s.tag].format(s.name))
        save_file({k: v.contiguous() for k, v in d.items()}, f)
        print(f"[dump] wrote {f} · {os.path.getsize(f) / 2 ** 20:.0f} MiB", flush=True)
    json.dump({n: prompts[n] for n in dict.fromkeys(n for n, _ in arms)}, open(os.path.join(out, "prompts.json"), "w"))
    json.dump(dict(tp=TP, teacher=teacher or "", engram_default="fp8", arms=[f"{n}:{a}" for n, a in arms], files=ARM_FILE, decode=n_dec,
                   decode_names=sorted(dec_names), sel="every 16th + last 32", ref=os.environ.get("HY41_REF_COMMIT", "")),
              open(os.path.join(out, "meta.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--layers", type=int, default=42)
    ap.add_argument("--kl", action="store_true")
    ap.add_argument("--dump", action="store_true", help="the gate's dumps (see the module doc)")
    ap.add_argument("--arms", default="fp8", help="--dump: fp8 | bf16 | floor, comma-separated, arm:a+b = only a, b")
    ap.add_argument("--decode", type=int, default=None, help="greedy tokens (--kl default 320, --dump default 0)")
    ap.add_argument("--decode-names", default="ko_short,en_tools", help="--dump: the prompts decoded (fp8, floor arms)")
    ap.add_argument("--media", default="", help="--dump: the folder of <name>.media.json / .rgb.npy (img_prompt.py; "
                    "default: the --prompts file's)")
    ap.add_argument("--teacher", default="", help="--dump: decode fed the greedy tokens of this dir's fp8 dumps (a "
                    "floor arm run alone: its decode rows at the reference's tokens)")
    ap.add_argument("--expert-cache-gb", type=float, default=56.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prompts = {k: v for k, v in json.load(open(a.prompts)).items() if not a.names or k in a.names.split(",")}
    ck = Ckpt(a.model, a.expert_cache_gb)
    m = Model(ck, a.layers)
    t0 = time.time()
    with torch.no_grad():
        if a.kl:
            run_kl(m, prompts, 320 if a.decode is None else a.decode, a.out)
        elif a.dump:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
            run_dump(m, prompts, parse_arms(a.arms, list(prompts)), a.decode or 0, set(a.decode_names.split(",")),
                     a.out, tok, a.teacher or None, a.media or os.path.dirname(os.path.abspath(a.prompts)))
        else:                                       # one stream per arm, the prompts' prefill only
            segs = [(Stream(n, arm, ids, ck.cfg, len(ids) + 8), np.arange(len(ids)))
                    for n, ids in prompts.items() for arm in ("bf16", "fp8")]
            lg = m.forward(segs, verbose=True)
            print(f"[ref] forward done · logits {tuple(lg.shape)}", flush=True)
    print(f"[ref] done · {time.time() - t0:.0f}s · GPU peak "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == 'cuda' else 0:.1f} GiB · RSS peak "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
