// tower.h — Hy4.1-flash's vision-tower ops (the SigLIP2-So400m-based ViT 27 × 1152 + the rmsnorm_mlp_adapter;
// model/vision.cc runs them). The attention is the common kernels/vision/vit.h vit::attn at head_dim 72; every linear
// the common kernels/linear lin_forward on bf16 weights (the biased ones with the bias as one more K column: the input
// rows carry 1.0 there — DeepSeek-V4.1-Flash's tower form, models/deepseek-v4.1-flash/engine/src/model/vision.cc).
// Behaviour = vLLM main @ c5b74da vllm/models/hy_v4/common/vision.py (HYV4VisionPatchEmbed, HYV4VisionBlock,
// HYV4VisionAttention, HYV4VisionMLP, HYV4VisionPatchMerger, HYV4VisionTransformer) with the checkpoint's vision_config
// (tencent/Hy4.1-flash-INT4 @ 511b3709: projector_type rmsnorm_mlp_adapter, use_2d_rope absent → False (vLLM / SGLang
// HYV4VLVisionConfig default: no rotary embedding in the tower), use_image_newline_token default True,
// cat_extra_token 0), and the processor's pixels (vllm/transformers_utils/processors/hy_v4.py HYV4VLImageProcessor:
// (x · 1/255 − 0.5) / 0.5 = (x − 127.5) / 127.5 in fp32, patchify (c, py, px)), cast to bf16 by the tower's input
// (IdentityInputNorm: pixel_values.to(bf16)). Rounding: where the module code rounds (bf16 module outputs), fp32
// inside an op; a row's bits never depend on the other rows of the call.
//
// Ops (fp32 inside, bf16(·) = round to nearest even):
//   patchify  x[p][f] = table[rgb[(16i + py)·W + 16j + px][c]], p = i·gw + j, f = c·256 + py·16 + px (patchify's
//             permute(0, 2, 4, 1, 3, 5)), table[v] = bf16((v − 127.5f) / 127.5f) (normalize after the fused rescale)
//   gemm      lin_forward: y = bf16(Σ_k x·w) (fp32, one MMA chain); a bias column makes it bf16(Σ x·w + b) — the
//             cuBLASLt bias epilogue's one rounding (nn.Linear / QKVParallelLinear / RowParallelLinear: addmm)
//   embed     the patch Conv2d (cuDNN, then `output.add_(bias)`: two roundings) + the interpolated position table:
//             e = bf16(bf16(y + b) + bf16(pos)), pos = the bilinear value of position_embedding.weight[1:] (128 × 128,
//             fp32 = the stored bf16) at (i, j) by PyTorch's upsample_bilinear2d (align_corners False, the given scale
//             factors (h + 0.1) / 128, (w + 0.1) / 128): r = float(1 / scale) (double, then fp32), src = r·(i + 0.5) −
//             0.5 clamped at 0, i1 = int(src), λ1 = src − i1, λ0 = 1 − λ1, i1p = i1 < 127; val = λh0·(λw0·t00 + λw1·t01)
//             + λh1·(λw0·t10 + λw1·t11) (the kernel's expression) — then input_layernorm of block 0 (as add_ln)
//   add_ln    r = bf16(r + a) (the residual add), y = LayerNorm(r; w, b, 1e-5): mean = Σ r / 1152, var = Σ (r −
//             mean)² / 1152 (two passes, fp32), y = bf16(fmaf(w, (r − mean) · rsqrtf(var + 1e-5), b)); y rows of
//             kNormLd with the bias column (1.0 at 1152, zeros to 1216)
//   add_rms   r = bf16(r + a), y = perceive.norm(r): vLLM's RMSNorm (ir/ops/layernorm.py rms_norm, also its CUDA
//             kernel): y = bf16(bf16(r · rsqrtf(Σ r² / 1152 + 1e-5)) · w) — two roundings
//   gelu_col  h = bf16(gelu(g)) of the fc1 rows (bf16 already), gelu(x) = x · 0.5 · (1 + erff(x · √½)) left to right
//             (nn.GELU: torch's erf GELU in opmath); h rows of kInterLd with fc2's bias column (1.0 at 4304, zeros)
//   unfold    the merger's Conv2d(1152, 4608, 2, stride 2) input: u[l][(2ky + kx)·1152 + c] = n[(2ci + ky)·gw + 2cj +
//             kx][c], l = ci·(gw/2) + cj (the weight's columns permuted to the same order at load: a reduction order
//             only)
//   bias_gelu g = bf16(gelu(bf16(y + b))) (conv → add_(bias) → nn.GELU)
//   place     out row ci·(cw + 1) + cj = bf16(y[ci·cw + cj] + b) (the 1 × 1 conv → add_(bias)), out row ci·(cw + 1) +
//             cw = image_newline (the merger's torch.cat on the last axis, flattened row-major)
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {
namespace vis {

constexpr int kPatch = 16;                   // px a patch side
constexpr int kPatchFeat = 3 * 16 * 16;      // 768 values a patch row (c, py, px)
constexpr int kDim = 1152, kHeads = 16, kHeadDim = 72, kDepth = 27, kInter = 4304;
constexpr int kQkv = 3 * kDim;               // q ‖ k ‖ v (QKVParallelLinear's order), head-major 72 each
constexpr int kNormLd = 1216;                // kDim + the bias column, to the GEMM's K multiple (64)
constexpr int kInterLd = 4352;               // kInter + the bias column, to 64
constexpr int kMergeK = 4 * kDim;            // 4608: the 2 × 2 merge conv's input row (no bias column: conv form)
constexpr int kMergeHid = 4 * kDim;          // 4608: perceive_intermediate_size None → dim · merge²
constexpr int kOut = 3072;                   // out_hidden_size = the language model's hidden size
constexpr int kPosSide = 128;                // max_image_size 2048 / patch 16: the position table's side
constexpr int kMaxPatches = 16384;           // the processor's largest grid (max_pixels 4,194,304 = 2048² px)
constexpr int kMaxOut = 5120;                // output rows an image: (gh/2)·(gw/2 + 1) ≤ 4096 + 905 (aspect ≤ 200)
constexpr float kEps = 1e-5f;                // the LayerNorms (rms_norm_eps is passed to nn.LayerNorm) and perceive.norm

// rgb [H][W][3] uint8 (device; H = 16 gh, W = 16 gw), table [256] bf16 (device) → x [gh·gw][768]
void patchify(const uint8_t* rgb, int gh, int gw, const bf16* table, bf16* x, cudaStream_t s);
// the table above on the host (256 bf16 bits)
void pixel_table(uint16_t* t);
// y [P][1152] (the patch GEMM, no bias), b [1152], tab = position_embedding.weight [16385][1152] (row 0 unused) →
// r [P][1152] (the embeddings), n [P][kNormLd] (block 0's input_layernorm, bias column); P = gh·gw
void embed(const bf16* y, const bf16* b, const bf16* tab, int gh, int gw, const bf16* ln_w, const bf16* ln_b, bf16* r,
           bf16* n, cudaStream_t s);
// r [P][1152] in / out (a [P][1152] added first when given), w / b [1152] → y [P][kNormLd]
void add_ln(bf16* r, const bf16* a, const bf16* w, const bf16* b, bf16* y, int P, cudaStream_t s);
// r [P][1152] in / out (+ a), w [1152] → y [P][1152] (perceive.norm)
void add_rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int P, cudaStream_t s);
// x [rows][ld]: x[r][col] = 1, x[r][col + 1 … ld) = 0 (a bias column the producer leaves alone)
void bias_col(bf16* x, int rows, int ld, int col, cudaStream_t s);
// g [M][4304] → h [M][kInterLd]
void gelu_col(const bf16* g, bf16* h, int M, cudaStream_t s);
// n [gh·gw][1152] → u [(gh/2)·(gw/2)][4608]
void unfold(const bf16* n, int gh, int gw, bf16* u, cudaStream_t s);
// y [L][4608], b [4608] → g [L][4608]
void bias_gelu(const bf16* y, const bf16* b, bf16* g, int L, cudaStream_t s);
// y [rows·cols][3072], b [3072], newline [3072] → out [rows·(cols + 1)][3072]
void place(const bf16* y, const bf16* b, const bf16* newline, int rows, int cols, bf16* out, cudaStream_t s);

// ---- the engine hook (the prompt rows whose input embedding is given) ----------------------------------------------
// e [M][H] bf16: e[rows[i]] = zero ? 0 : src[i] for i < n (rows device int [n], src [n][H]). H a multiple of 8.
void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s);

}  // namespace vis
}  // namespace PLUS_NS
