#!/usr/bin/env python3
"""vision_ref.py — Hy4.1-flash's image path in plain PyTorch: the answer key of the engine's vision tower
(engine/src/model/vision.{h,cc}, kernels/vision/tower.h, the common kernels/vision vit::attn at head_dim 72).

Written from the official serving code, vLLM main @ c5b74da (Hy4.1 = PR #77374), op by op with its dtypes:
  pixels    vllm/transformers_utils/processors/hy_v4.py HYV4VLImageProcessor._preprocess: rescale_and_normalize (the
            fused mean / std: (x − 127.5) / 127.5 in fp32 for image_mean = image_std = 0.5, rescale 1/255), patchify
            (:57-72, rows (i, j), features (c, py, px)); the tower's input_norm IdentityInputNorm casts to bf16
            (layers/fusion/mm_input_norm.py:202-217; mm_device_do_normalize off by default)
  embed     models/hy_v4/common/vision.py:138-190 HYV4VisionPatchEmbed: nn.Conv2d(3, 1152, 16, 16, bias) on the patch
            rows, the fp32 position table (nn.Embedding(..., dtype=float32), 128 × 128 + 1 rows) bilinearly
            interpolated by F.interpolate(scale_factor=((h + 0.1) / 128, (w + 0.1) / 128), align_corners=False), cast
            to the tower dtype, added
  blocks    :121-135 HYV4VisionBlock: x + attn(LayerNorm(x)), x + mlp(LayerNorm(x)) (nn.LayerNorm, eps = rms_norm_eps
            1e-5); :39-91 HYV4VisionAttention: QKVParallelLinear (q ‖ k ‖ v, bias) → no rotary (config.use_2d_rope is
            absent from the checkpoint's vision_config → HYV4VLVisionConfig's default False,
            transformers_utils/configs/hy_v4.py:198) → MMEncoderAttention (scale 72^-½, one sequence an image, the
            FLASH_ATTN ViT backend on Blackwell: platforms/cuda.py:550-603 → FlashAttention-2's form) → o_proj (bias);
            :94-118 HYV4VisionMLP: dense_h_to_4h (bias) → get_act_fn("gelu") (nn.GELU, erf) → dense_4h_to_h (bias)
  merger    :193-284 HYV4VisionPatchMerger, projector_type rmsnorm_mlp_adapter: RMSNorm (vLLM ir/ops/layernorm.py
            rms_norm: fp32 normalize, .to(weight dtype) · weight), Conv2d(1152, 4608, 2, stride 2) → nn.GELU →
            Conv2d(4608, 3072, 1), image_newline appended to every merged row (use_image_newline_token default
            True), flattened row-major; perceive_post_norm False and projector set → no before / after norms
Two dtypes of the same code: bf16 (as served: torch's own ops — cuBLAS addmm with the bias epilogue, cuDNN conv then
add_(bias), the LayerNorm / GELU kernels, attention by SDPA's FlashAttention backend = FlashAttention-2, else the
memory-efficient one, named in the output) and fp32 (every parameter upcast, TF32 off, attention by the math SDPA: the
"truth" both bf16 forms' errors are set against). run() is the whole forward; local() runs every stage on given taps
of the stage before it (the engine's own rows: each kernel's error with no divergence carried in).

  python3 tools/ref/vision_ref.py cpu        the Mac / CPU check (no weights: random ones, 2 blocks, a 6 × 10 grid):
      the engine's index formulas (tower.cu patchify, unfold with proj.0's columns reordered, place) emulated in fp32
      against this reference's fp32 forward — max rel ≤ 1e-5 at every tap."""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BF = torch.bfloat16
D, HEADS, HD, DEPTH, INTER, OUT, POS_SIDE, PATCH = 1152, 16, 72, 27, 4304, 3072, 128, 16
EPS = 1e-5
# pass: the engine's rms error against the fp32 truth ≤ this × the served bf16 form's — per stage on the same input
# (stage_gate) and at the end output against the official bf16 forward (end_gate); DeepSeek-V4.1-Flash's tower gate form
BF16_MARGIN = 1.25


def load_state(model_dir, layers=None):
    """vit.* tensors from the checkpoint folder (its index); layers: only blocks < layers"""
    from safetensors import safe_open
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    files = {}
    for k, f in idx.items():
        if k.startswith("vit."):
            if layers is not None and k.startswith("vit.layers.") and int(k.split(".")[2]) >= layers:
                continue
            files.setdefault(f, []).append(k)
    sd = {}
    for f, ks in sorted(files.items()):
        with safe_open(os.path.join(model_dir, f), framework="pt", device="cpu") as h:
            for k in ks:
                sd[k] = h.get_tensor(k)
    if not sd:
        raise SystemExit(f"{model_dir}: no vit.* tensors")
    return sd


def synthetic(h, w, seed=0):
    """a deterministic picture (uint8 [h, w, 3]): gradients, rectangles, stripes and noise"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    a = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), ((x + y) * 7) % 256], -1).astype(np.int32)
    for _ in range(8):
        y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
        a[y0:y0 + h // 6, x0:x0 + w // 5] = rng.integers(0, 256, 3)
    a[(y // 4) % 9 == 0] = a[(y // 4) % 9 == 0] // 3  # stripes (fine detail)
    a = a + rng.integers(-12, 13, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def patchify(frames, p=PATCH):
    """processors/hy_v4.py patchify: frames [t, c, H, W] → [t · H/p · W/p, c · p · p]"""
    t, c, h, w = frames.shape
    return frames.reshape(t, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(-1, c * p * p)


def pixel_values(rgb):
    """the processor's pixel rows (fp32 [P, 768]) of an image already at its resized size (multiples of 32), the grid"""
    h, w, _ = rgb.shape
    assert h % 32 == 0 and w % 32 == 0, (h, w)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(torch.float32)
    mean = torch.tensor([0.5 * (1.0 / 0.00392156862745098)] * 3, dtype=torch.float32)  # the fused rescale: 127.5
    std = torch.tensor([0.5 * (1.0 / 0.00392156862745098)] * 3, dtype=torch.float32)
    x = x.sub(mean[None, :, None, None]).div(std[None, :, None, None])
    return patchify(x), (h // PATCH, w // PATCH)


def rms_norm(x, w, eps=EPS):
    """vLLM ir/ops/layernorm.py rms_norm (the native form; its CUDA kernel rounds the same two places)"""
    orig = x.dtype
    x = x.to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x.to(w.dtype) * w).to(orig)


FUSED_USED = {}


def attention(q, k, v, how):
    """q, k, v [1, 16, P, 72] → o [P, 1152]. how: "flash" (SDPA's FlashAttention-2 backend, else memory-efficient:
    FUSED_USED) or "math" (fp32 truth)"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if how == "math":
        with sdpa_kernel(SDPBackend.MATH):
            o = F.scaled_dot_product_attention(q, k, v, scale=HD ** -0.5)
    else:
        o, err = None, None
        for name, b in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
            if FUSED_USED.get(q.dtype, name) != name:
                continue
            try:
                with sdpa_kernel(b):
                    o = F.scaled_dot_product_attention(q, k, v, scale=HD ** -0.5)
                FUSED_USED[q.dtype] = name
                break
            except RuntimeError as x:
                err = x
        if o is None:
            raise RuntimeError(f"no fused SDPA for {q.dtype}: {err}")
    return o[0].transpose(0, 1).reshape(q.shape[2], -1)


class Tower:
    """vision.py's tower and merger in `dtype` (bf16 as served; fp32 the truth) on `device`"""

    def __init__(self, sd, device, dtype, layers=DEPTH):
        t = lambda k: sd[k].to(device, dtype)  # noqa: E731
        self.device, self.dtype, self.layers = device, dtype, layers
        self.attn = "math" if dtype == torch.float32 else "flash"
        self.patch_w, self.patch_b = t("vit.embeddings.patch_embedding.weight"), t("vit.embeddings.patch_embedding.bias")
        self.pos = sd["vit.embeddings.position_embedding.weight"].to(device, torch.float32)  # nn.Embedding fp32
        self.L = []
        for i in range(layers):
            p = f"vit.layers.{i}."
            self.L.append(dict(
                ln1w=t(p + "input_layernorm.weight"), ln1b=t(p + "input_layernorm.bias"),
                ln2w=t(p + "post_attention_layernorm.weight"), ln2b=t(p + "post_attention_layernorm.bias"),
                qkvw=torch.cat([t(p + f"self_attn.{n}_proj.weight") for n in "qkv"]),
                qkvb=torch.cat([t(p + f"self_attn.{n}_proj.bias") for n in "qkv"]),
                ow=t(p + "self_attn.o_proj.weight"), ob=t(p + "self_attn.o_proj.bias"),
                f1w=t(p + "mlp.dense_h_to_4h.weight"), f1b=t(p + "mlp.dense_h_to_4h.bias"),
                f2w=t(p + "mlp.dense_4h_to_h.weight"), f2b=t(p + "mlp.dense_4h_to_h.bias")))
        self.pn = t("vit.perceive.norm.weight")
        self.p0w, self.p0b = t("vit.perceive.proj.0.weight"), t("vit.perceive.proj.0.bias")
        self.p2w, self.p2b = t("vit.perceive.proj.2.weight"), t("vit.perceive.proj.2.bias")
        self.newline = t("vit.perceive.image_newline")

    def embed(self, pix, gh, gw):
        x = pix.to(self.device).to(self.dtype)
        patches = F.conv2d(x.reshape(-1, 3, PATCH, PATCH), self.patch_w, self.patch_b, stride=PATCH).flatten(1)
        pos = self.pos[1:].float().reshape(1, POS_SIDE, POS_SIDE, D).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, scale_factor=((gh + 0.1) / POS_SIDE, (gw + 0.1) / POS_SIDE), mode="bilinear",
                            align_corners=False)
        return patches + pos.flatten(2).transpose(1, 2).to(self.dtype)[0]

    def block(self, x, i):
        L, P = self.L[i], x.shape[0]
        n = F.layer_norm(x, (D,), L["ln1w"], L["ln1b"], EPS)
        q, k, v = F.linear(n, L["qkvw"], L["qkvb"]).chunk(3, dim=-1)
        q, k, v = (z.reshape(1, P, HEADS, HD).transpose(1, 2) for z in (q, k, v))
        x = x + F.linear(attention(q, k, v, self.attn), L["ow"], L["ob"])
        n = F.layer_norm(x, (D,), L["ln2w"], L["ln2b"], EPS)
        return x + F.linear(F.gelu(F.linear(n, L["f1w"], L["f1b"])), L["f2w"], L["f2b"])

    def norm(self, x):
        return rms_norm(x, self.pn)

    def adapter(self, n, gh, gw):
        y = n.reshape(1, gh, gw, D).permute(0, 3, 1, 2).contiguous()
        y = F.conv2d(F.gelu(F.conv2d(y, self.p0w, self.p0b, stride=2)), self.p2w, self.p2b)
        b, c, h, _ = y.shape
        y = torch.cat((y, self.newline.reshape(1, c, 1, 1).expand(b, c, h, 1).to(y.dtype)), dim=-1)
        return y.flatten(2).transpose(1, 2).reshape(-1, c).contiguous()

    @torch.inference_mode()
    def run(self, pix, gh, gw):
        """pix [P, 768] (the processor's rows, any float dtype) → taps {embed, block<i>, norm, out}"""
        taps = {"embed": self.embed(pix, gh, gw)}
        x = taps["embed"]
        for i in range(self.layers):
            x = taps[f"block{i}"] = self.block(x, i)
        taps["norm"] = self.norm(x)
        taps["out"] = self.adapter(taps["norm"], gh, gw)
        return taps

    @torch.inference_mode()
    def local(self, pix, eng, gh, gw):
        """every stage on the engine's tap of the stage before it (upcast exactly for fp32) → {stage: output}"""
        y = lambda k: eng[k].to(self.device, self.dtype)  # noqa: E731
        out = {"embed": self.embed(pix, gh, gw)}
        for i in range(self.layers):
            out[f"block{i}"] = self.block(y(f"block{i - 1}" if i else "embed"), i)
        out["norm"] = self.norm(y(f"block{self.layers - 1}"))
        out["out"] = self.adapter(y("norm"), gh, gw)
        return out


# ----------------------------------------------------------------------------------------------------------- gates
def rel(a, b):
    """max |a − b| / max |b| and the relative RMS (fp32)"""
    a, b = a.float().cpu(), b.float().cpu()
    d = (a - b).abs()
    return float(d.max() / b.abs().max().clamp_min(1e-30)), float(d.pow(2).mean().sqrt() / b.pow(2).mean().sqrt())


def bitwise(a, b):
    return float((a.to(BF).cpu().view(torch.int16) == b.to(BF).cpu().view(torch.int16)).float().mean())


def stage_gate(eng, loc16, loc32, names):
    """each stage on the engine's own input: engine rms error vs the fp32 op ≤ BF16_MARGIN × the served bf16 op's
    → [(stage, engine err, served err, bitwise share vs served, ok)]"""
    rows = []
    for k in names:
        er, sr = rel(eng[k], loc32[k])[1], rel(loc16[k], loc32[k])[1]
        rows.append((k, er, sr, bitwise(eng[k], loc16[k]), er <= BF16_MARGIN * sr))
    return rows


def end_gate(eng, truth, served):
    """the end output: engine rms error vs the fp32 forward ≤ BF16_MARGIN × the served bf16 forward's"""
    er, sr = rel(eng, truth)[1], rel(served, truth)[1]
    return er, sr, BF16_MARGIN * sr, er <= BF16_MARGIN * sr


# ------------------------------------------------------------------------------------------------- the engine's layout
def emu(tw, rgb):
    """the engine's index formulas in fp32 (no rounding) on Tower tw's fp32 weights: tower.cu patchify (rows from the
    uint8 image by its index formula, the pixel table), the patch linear, the position value by its expression, the
    blocks as the reference's, unfold with proj.0's columns reordered as vision.cc packs them, place → taps"""
    H, W, _ = rgb.shape
    gh, gw = H // PATCH, W // PATCH
    P = gh * gw
    table = (torch.arange(256, dtype=torch.float32) - 127.5) / 127.5
    x = torch.empty(P, 768)
    flat = torch.from_numpy(rgb.reshape(-1).astype(np.int64))
    for f0 in range(0, 768, 8):  # k_patchify's index formula, one 8-feature piece at a time
        c, py, px0 = f0 // 256, (f0 % 256) // 16, f0 % 16
        i = torch.arange(P) // gw
        j = torch.arange(P) % gw
        for e in range(8):
            src = ((i * PATCH + py) * W + j * PATCH + px0 + e) * 3 + c
            x[:, f0 + e] = table[flat[src]]
    y = x @ tw.patch_w.reshape(D, 768).t()
    rh, rw = np.float32(1.0 / ((gh + 0.1) / POS_SIDE)), np.float32(1.0 / ((gw + 0.1) / POS_SIDE))
    tab = tw.pos[1:].reshape(POS_SIDE, POS_SIDE, D)
    pos = torch.empty(P, D)
    for p in range(P):  # k_embed's expression
        i, j = p // gw, p % gw
        h1r = max(np.float32(rh * np.float32(i + 0.5) - np.float32(0.5)), np.float32(0))
        w1r = max(np.float32(rw * np.float32(j + 0.5) - np.float32(0.5)), np.float32(0))
        h1, w1 = int(h1r), int(w1r)
        h1p, w1p = int(h1 < POS_SIDE - 1), int(w1 < POS_SIDE - 1)
        hl1, wl1 = float(h1r - h1), float(w1r - w1)
        pos[p] = (1 - hl1) * ((1 - wl1) * tab[h1, w1] + wl1 * tab[h1, w1 + w1p]) + \
            hl1 * ((1 - wl1) * tab[h1 + h1p, w1] + wl1 * tab[h1 + h1p, w1 + w1p])
    taps = {"embed": y + tw.patch_b + pos}
    r = taps["embed"]
    for i in range(tw.layers):
        r = taps[f"block{i}"] = tw.block(r, i)
    n = taps["norm"] = tw.norm(r)
    rows, cols = gh // 2, gw // 2
    w0 = tw.p0w.reshape(4 * D, D, 4).permute(0, 2, 1).reshape(4 * D, 4 * D)  # [o][(2ky + kx)·1152 + c]
    u = torch.empty(rows * cols, 4 * D)
    for q in range(4):  # k_unfold
        ky, kx = q >> 1, q & 1
        src = (2 * (torch.arange(rows * cols) // cols) + ky) * gw + 2 * (torch.arange(rows * cols) % cols) + kx
        u[:, q * D:(q + 1) * D] = n[src]
    g = F.gelu(u @ w0.t() + tw.p0b)
    yo = g @ tw.p2w.reshape(OUT, 4 * D).t() + tw.p2b
    out = torch.empty(rows * (cols + 1), OUT)
    for o in range(rows * (cols + 1)):  # k_place
        ci, cj = o // (cols + 1), o % (cols + 1)
        out[o] = tw.newline if cj == cols else yo[ci * cols + cj]
    taps["out"] = out
    return taps


def random_state(layers, seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=0.02: (torch.randn(*s, generator=g) * sc).to(BF)  # noqa: E731
    sd = {"vit.embeddings.patch_embedding.weight": r(D, 3, 16, 16), "vit.embeddings.patch_embedding.bias": r(D),
          "vit.embeddings.position_embedding.weight": r(POS_SIDE * POS_SIDE + 1, D, sc=0.5),
          "vit.perceive.norm.weight": 1 + r(D), "vit.perceive.proj.0.weight": r(4 * D, D, 2, 2),
          "vit.perceive.proj.0.bias": r(4 * D), "vit.perceive.proj.2.weight": r(OUT, 4 * D, 1, 1),
          "vit.perceive.proj.2.bias": r(OUT), "vit.perceive.image_newline": r(OUT, sc=1.0)}
    for i in range(layers):
        p = f"vit.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            sd[p + n + ".weight"], sd[p + n + ".bias"] = 1 + r(D), r(D)
        for n in "qkvo":
            sd[p + f"self_attn.{n}_proj.weight"], sd[p + f"self_attn.{n}_proj.bias"] = r(D, D), r(D)
        sd[p + "mlp.dense_h_to_4h.weight"], sd[p + "mlp.dense_h_to_4h.bias"] = r(INTER, D), r(INTER)
        sd[p + "mlp.dense_4h_to_h.weight"], sd[p + "mlp.dense_4h_to_h.bias"] = r(D, INTER), r(D)
    return sd


def cpu_check():
    torch.backends.cuda.matmul.allow_tf32 = False
    sd = random_state(2)
    tw = Tower(sd, "cpu", torch.float32, layers=2)
    rgb = synthetic(6 * 32, 10 * 32, seed=3)  # a 12 × 20 patch grid → 6 × 10 cells, 6 × 11 rows
    pix, (gh, gw) = pixel_values(rgb)
    ref = tw.run(pix, gh, gw)
    em = emu(tw, rgb)
    ok = True
    for k in ref:
        mx, rr = rel(em[k], ref[k])
        good = mx <= 1e-5
        ok &= good
        print(f"[vision-ref cpu] {k:7s} emu vs reference fp32: max rel {mx:.2e} · rms rel {rr:.2e} · "
              f"{'ok' if good else 'FAIL'}")
    # the pixel table (bf16 of the fp32 normalize) == the processor's rows cast to bf16
    tb = ((torch.arange(256, dtype=torch.float32) - 127.5) / 127.5).to(BF)
    same = torch.equal(pix.to(BF).view(torch.int16),
                       tb[torch.from_numpy(rgb).permute(2, 0, 1)[None].reshape(1, 3, gh, 16, gw, 16)
                          .permute(0, 2, 4, 1, 3, 5).reshape(-1, 768).long()].view(torch.int16))
    ok &= same
    print(f"[vision-ref cpu] pixel table vs processor rows bitwise {same} · rows {ref['out'].shape[0]} "
          f"(= {gh // 2} × {gw // 2 + 1}) · {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cpu"])
    a = ap.parse_args()
    sys.exit(0 if cpu_check() else 1)
