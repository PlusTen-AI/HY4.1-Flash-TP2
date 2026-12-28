// ihc.h — Hy4.1's (from HY4) identity hyper-connections (docs/model.md "iHC") with the numerics of vLLM's fused boundary
// (vllm/csrc/hy_v4_ihc_kernels.cu, round_before_norm = false for the sublayer pres, true for the head), and the plain
// RMSNorms of the post-norms (all-reduce + norm). Residual R [T, 4, 3072] bf16; runs replicated on both ranks (no TP).
//
// Arithmetic (one fp32 order for every T; the schedules): kernels/mhc/ihc_lib.h.
// RMSNorm (post_proj_norm, post_fc2_norm, combine_output_norm = norm after the TP2 all-reduce): x = bf16(a + b) of the
//   two ranks' bf16 partials (or x alone), out = bf16((x · rsqrtf(Σx² / n + eps)) · w) — the flashinfer
//   trtllm allreduce+norm form (fp32_acc sum rounded to bf16, norm in fp32, one rounding).
//
// Base: two kernels a boundary (slice statistics on 48 × ⌈T/tb⌉ one-warp CTAs, then one 384-thread CTA a token).
#pragma once
#include "core/common.h"

namespace hy41 {
struct IhcPolicy {  // the hyper-connection library's iHC policy (kernels/mhc/ihc_lib.h)
  static constexpr int kHidden = hy41::kHidden;
  static constexpr float kEps = hy41::kEps;
};
}  // namespace hy41
#include "kernels/mhc/ihc_lib.h"

namespace hy41 {

constexpr int kIhcSlices = ihclib::kSlices;  // 256-q slices of the 12288-long mixer rows
using IhcW = ihclib::IhcW;

// From host arrays (fn [nm, 12288], base [nm], scale [nm == 8 ? 2 : 1], normw [3072] bf16 bits).
IhcW ihc_make(int nm, const float* fn, const float* base, const float* scale, const uint16_t* normw);
void ihc_free(IhcW& w);

// Workspace for ihc_pre / ihc_head: floats needed at T tokens (slice partials [48][T][nm + 1]).
inline size_t ihc_ws_floats(int T) { return ihclib::ws_floats(T); }

// Shapes: R bf16 [T, 4, 3072] (updated in place when y is given); y bf16 [T, 3072]; post fp32 [T, 4]; inp/h bf16
// [T, 3072]. y == nullptr: no post step. post_in may alias post_out (read before it is written).
void ihc_post(bf16* R, const bf16* y, const float* post, int T, cudaStream_t s);
void ihc_pre(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, float* post_out, bf16* inp,
             cudaStream_t s);
void ihc_head(const IhcW& w, bf16* R, const bf16* y, const float* post_in, int T, float* ws, bf16* h, cudaStream_t s);
// y = RMSNorm_zw(z) (written to y: rmsnorm(z, nullptr, zw, T, kHidden, kEps, y)), then ihc_pre(w, R, y, post_in, …);
// P2412 (T ≤ 64, with P2411): one statistics launch does both (kernels/mhc/ihc_lib.cuh dec) — the same bits.
void ihc_pre_norm(const IhcW& w, bf16* R, const bf16* z, const bf16* zw, bf16* y, const float* post_in, int T,
                  float* ws, float* post_out, bf16* inp, cudaStream_t s);

// out [T, n] = RMSNorm_w(bf16(a + b)) (b == nullptr: x = a); n % 8 == 0, n ≤ 8192. sum_out (optional) = bf16(a + b).
void rmsnorm(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
             cudaStream_t s);
// rmsnorm, and its output rows quantized by the official per-token FP8 rule (the DFly drafter's INT4 W4A8 input, P3211:
// dlin_act / gemm_i4 act()'s ops on the stored bf16 values): q [T][ldq] e4m3, qs [T] — out / sum_out rmsnorm's bits,
// q / qs dlin_act's bytes; a PDL trigger at entry. ldq % 8 == 0
void rmsnorm_q8(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
                uint8_t* q, int ldq, float* qs, cudaStream_t s);
// P3216 dfly_fuse2 (the DFly drafter): fused forms with rmsnorm's bits and dlin_act's bytes, a PDL trigger at entry —
// rmsnorm_pair_q8: row t of q [T][ldq] / qs = dlin_act([left ; right]) with left = rmsnorm(L row lrow[t], lw) (lw null:
// the row as stored), right = rmsnorm(R row rrow[t], rw) (lrow / rrow null: row t); n each half, q 2n a row.
// rmsnorm2_q8: y = rmsnorm(a, w1) (stored when y non-null), then rmsnorm_q8(y, b, w2, …, out, sum_out, q, ldq, qs).
void rmsnorm_pair_q8(const bf16* L, long ldl, const int* lrow, const bf16* lw, const bf16* R, long ldr, const int* rrow,
                     const bf16* rw, int T, int n, float eps, uint8_t* q, int ldq, float* qs, cudaStream_t s);
void rmsnorm2_q8(const bf16* a, const bf16* w1, bf16* y, const bf16* b, const bf16* w2, int T, int n, float eps,
                 bf16* out, bf16* sum_out, uint8_t* q, int ldq, float* qs, cudaStream_t s);
// P3218 dfly_fuse3 (the drafter's head front): row t of T, block row hr = hrow[t] — H row hr = rmsnorm(a, b, w1) of row
// hr (stored), zh row t = rmsnorm(that stored row, w2), and its codes q [t][ldq] / qs[t] = dlin_act(the stored row) —
// rmsnorm, gather_rows by hrow, rmsnorm and dlin_act in one launch (their bits / bytes); hrow a permutation of the
// rows; a PDL trigger at entry. ldq % 8 == 0
void rmsnorm_head_q8(const bf16* a, const bf16* b, const bf16* w1, const int* hrow, const bf16* w2, int T, int n,
                     float eps, bf16* H, bf16* zh, uint8_t* q, int ldq, float* qs, cudaStream_t s);

}  // namespace hy41
