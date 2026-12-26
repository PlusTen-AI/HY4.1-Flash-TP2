// consts.h — Hy4.1 flash's part of core/common.h (included at its end): the model's constants, read by every kernel
// family. Math: docs/model.md; formats and placement: docs/design.md.
//
// Weight formats in the checkpoint (tencent/Hy4.1-flash-INT4, compressed-tensors mixed precision), as they run:
//   INT4 g128 : routed experts (gate‖up, down) — W4A8 through kernels/expert fmt_int4_a8.cuh (kernels/moe's regime)
//   FP8 block : attention q_b / linear_gate / o_proj of layers 1–41 — re-rounded at load to UE8M0 block scales and run
//               W8A8 on kernels/gemm kGemmFp8e8 (gemm_upload kGemmFp8e8Rq; vLLM's DeepGEMM path)
//   BF16      : every other linear (kernels/linear: q_a‖kv_a, kv_b, layer 0's attention and dense FFN, indexer
//               projections, shared expert, latent down / up, Engram projections, lm_head), the router (kernels/moe's
//               fp32 chains), the embedding rows, the Engram tables (form "bf16"; form "fp8": rows converted at load)
//   fp32      : iHC mixers, sinks, IndexPool pooling weights, router bias.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

namespace hy41 {

// ---- model constants (config.json text_config; checked against the checkpoint at load) ------------------------------
constexpr int kHidden = 3072, kLayers = 42, kStreams = 4, kHcDim = kStreams * kHidden, kHcMix = 8;
constexpr int kVocab = 120832, kVocabHalf = 60416;
constexpr int kBos = 120000, kEos = 120025, kPad = 120002, kMask = 120009;
// image markers: <｜hy_image▁start｜> 120118, end 120119, pad 120120 (each picture's rows; Engram skips them)
constexpr int kImageStart = 120118, kImageEnd = 120119, kImagePad = 120120;
// MLA (both kinds): q_lora 1024, kv_lora 512 + rope 64 (cache row 576), qk 192 nope + 64 rope, v 256
constexpr int kQLora = 1024, kKvLora = 512, kRope = 64, kKvRow = kKvLora + kRope, kNope = 192, kQkDim = 256, kVDim = 256;
constexpr int kDsaHeads = 32, kSwaHeads = 64, kWindow = 512;
constexpr float kDsaTheta = 1e7f, kSwaTheta = 1e4f;
// IndexPool (DSA layers): 16 heads × 128, groups of 4 tokens, 511 best complete groups + the own group (≤ 2048)
constexpr int kIdxHeads = 16, kIdxDim = 128, kIdxGroup = 4, kIdxGroups = 511, kIdxTop = 2048;
constexpr int kIdxKeyBytes = 132;  // 128 e4m3 + fp32 power-of-two scale, per complete group
// FFN
constexpr int kDenseInter = 13824, kExperts = 512, kTopK = 16, kLatent = 1536, kExpInter = 1536, kSharedInter = 1536;
constexpr float kRouteScale = 3.998f, kSwigluLimit = 10.f;
constexpr float kEps = 1e-5f;                 // every RMSNorm and the iHC statistics
constexpr float kEngramEps = 1.1920929e-07f;  // Engram norms: fp32 machine epsilon
// Engram: decoder layers 1, 11, 21, 31 (config ids 2, 12, 22, 32), 16 hash heads × 96 (bigram 0–7, trigram 8–15)
constexpr int kEngramHeads = 16, kEngramDim = 96;
inline bool is_engram(int i) { return i == 1 || i == 11 || i == 21 || i == 31; }
// DSA at layers 0, 1, 5, 9, …, 41 (swa_pattern 0); SWA elsewhere (checked against the checkpoint at load)
inline bool is_dsa(int i) { return i < 2 || i % 4 == 1; }
// DFly2.1: 5 layers over target layers 25, 29, 33, 37, 41; block 8 = anchor + 7 drafts (dfly_block_size)
constexpr int kDflyLayers = 5, kDflyBlock = 8, kDflyInter = 9216;
constexpr int kDflyTarget[kDflyLayers] = {25, 29, 33, 37, 41};

// M-RoPE (interleaved, sections [12, 10, 10]: vLLM vl_model.py get_mrope_input_positions, rotary_embedding mrope.py
// apply_interleaved_rope): the rotary position of a slot's row p is (t, h, w) = p3[3p …] for p < e (its prompt up to
// the last picture's end, model.cc set_mrope), else p + delta on every axis; rotary frequency j (0 … 31) takes h when
// j % 3 == 1 and j < 30, w when j % 3 == 2 and j < 30, else t. A slot without pictures: e 0, delta 0 — the row index
// itself (the text path's position, unchanged). The kernels that rotate (kernels/attn prep / absorb, kernels/indexpool
// pool / query) read the engine's per-slot table (attn_rope_tab / idx_rope_tab; null: the row index).
struct RopeTab {
  const int* p3 = nullptr;
  int e = 0, delta = 0;
};
#ifdef __CUDACC__
__device__ __forceinline__ int rope_pos(const RopeTab* rt, int slot, int p, int j) {
  if (!rt) return p;
  const RopeTab t = rt[slot];
  if (p >= t.e) return p + t.delta;
  const int ax = (j < 30 && j % 3 == 1) ? 1 : (j < 30 && j % 3 == 2) ? 2 : 0;
  return t.p3[3 * p + ax];
}
#endif

}  // namespace hy41
