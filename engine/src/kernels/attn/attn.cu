// attn.cu — the absorbed MLA attention core (contract: attn.h).
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/log.h"
#include "kernels/latent/dec.cuh"  // the chunk-fold skeleton (P2026)
#include "kernels/latent/pf.cuh"   // the one-pass skeleton (P2025)
#include "kernels/latent/pfp.cuh"  // its persistent grid (P2037)
#include "kernels/gemm/gemm_act.cuh"  // the e8b act quant rule (attn_out_q: gk::act_scale_e8, gk::quant_e4m3)
#include "kernels/expert/fmt_int4_a8.cuh"  // the INT4 W4A8 per-token act rule (attn_prep_q8: act_tok's ops)
#include "kernels/misc/p380_pdl.cuh"  // P380 dec_pdl
#include "model/patches.h"
#include "model/pf_res.h"  // P4800 pf_res (the persistent prompt grids)

namespace hy41 {
namespace {

// ---- device helpers (kernels/latent: the primitives, the fold / final formulas with natural exp) ------------------
using latent::bf_hi;
using latent::bf_lo;
using latent::bar_arrive;
using latent::bar_sync;
using latent::cp_async16;
using latent::cp_commit;
using latent::cp_wait0;
using latent::ldsm_x2;
using latent::ldsm_x2_t;
using latent::ldsm_x4;
using latent::mma_bf16;
using latent::pack2;
using latent::rbf;
using latent::sm;
using latent::warp_max;
using latent::warp_sum;

// vLLM's RoPE table entry (RotaryEmbedding._compute_cos_sin_cache, built on the GPU in fp32, stored bf16):
// inv_j = 1 / θ^(2j/64) (powf, IEEE division), angle = fl(pos · inv_j), cosf / sinf → bf16
// the engine's M-RoPE table (consts.h RopeTab; attn_rope_tab): a row's rotary position by frequency (null: its row
// index — every text row, the base)
__device__ const RopeTab* g_rope = nullptr;
__device__ __forceinline__ void rope_cs(int pos, int j, float theta, float& c, float& s) {
  const float inv = __fdiv_rn(1.f, powf(theta, __fmul_rn(float(2 * j), 0.015625f)));
  const float a = __fmul_rn(float(pos), inv);
  c = rbf(cosf(a));
  s = rbf(sinf(a));
}
// interleaved pair (x[2j], x[2j+1]) → (x0·c − x1·s, x1·c + x0·s), fp32 (bf16 operands: every product exact)
__device__ __forceinline__ void rope_pair(float& x0, float& x1, float c, float s) {
  const float e = x0, o = x1;
  x0 = __fsub_rn(__fmul_rn(e, c), __fmul_rn(o, s));
  x1 = __fadd_rn(__fmul_rn(o, c), __fmul_rn(e, s));
}

// DSA cache placement of position t on this rank: local row, or −1 (the other rank's)
__device__ __forceinline__ int dsa_local(const AttnCache& c, int t) {
  if (c.split == 1) return t;
  if (((t >> 8) & 1) != c.rank) return -1;
  return ((t >> 9) << 8) | (t & 255);
}

// ---- fold / final (the one formula; attn.h): kernels/latent/math.cuh with expf ------------------------------------
// fold of state A (mA, lA) with partial B (mB, lB): mode 0 o = oA·fa + oB·fb, 1 o = oB (A empty), 2 o = oA (B empty)
using latent::Fold;
using latent::final_o;
using latent::fold_o;
__device__ __forceinline__ Fold fold_ml(float& mA, float& lA, float mB, float lB) {
  return latent::fold_ml<latent::ExpE>(mA, lA, mB, lB);
}
// final with the sink: o_out = (o · a) / den; a = −1 marks "no keys" (output 0)
__device__ __forceinline__ void final_ml(float m, float l, float sink, float& a, float& den) {
  latent::final_ml<latent::ExpE>(m, l, sink, a, den);
}

// ---- kv_b_proj → absorbed bf16 hi / lo ---------------------------------------------------------------------------
__global__ void k_wkvb_prep(const half* __restrict__ kvb, int H, bf16* uk_hi, bf16* uk_lo, bf16* uv_hi, bf16* uv_lo,
                            int* any_lo) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)H * 448 * kKvLora) return;
  const int n = int(i % kKvLora), row = int(i / kKvLora), h = row / 448, k = row % 448;
  const float w = __half2float(kvb[i]);
  const bf16 hi = __float2bfloat16_rn(w);
  const bf16 lo = __float2bfloat16_rn(w - __bfloat162float(hi));  // exact: ≤ 4 significant bits remain
  if (__bfloat162float(lo) != 0.f) atomicOr(any_lo, 1);
  if (k < kNope) {
    const size_t o = ((size_t)h * kKvLora + n) * kNope + k;
    uk_hi[o] = hi, uk_lo[o] = lo;
  } else {
    const size_t o = ((size_t)h * kVDim + (k - kNope)) * kKvLora + n;
    uv_hi[o] = hi, uv_lo[o] = lo;
  }
}

// P380 dec_pdl and __restrict__: a PDL instance's inputs that an earlier kernel of the step writes (k_prep's cq / kv,
// k_bmm's x / gate, k_merge2's partials, k_ring_store's krow) are plain pointers. A `const __restrict__` pointer's loads
// are invariant to the compiler (ld.global.nc), and invariant loads may be scheduled above p380::enter()'s
// griddepcontrol.wait, i.e. before the predecessor's stores: k_bmm<64, 1, true> (attn_out above 16 rows) did — its
// first 4 x loads (merge2's o) ahead of the wait in SASS, the drafter's TP2 B 4 race (P3215, 12-26). Weights and
// the step's row table stay __restrict__ (no kernel of the step writes them).
// ---- prep: q_a / kv_a norms, k_pe RoPE, cache rows. One CTA (128 threads) per row ------------------------------------
// QA (attn_prep_q8): the normed c_q row also quantized by the INT4 W4A8 per-token rule (fmt_int4_a8 act_tok: amax over
// the row's stored bf16 values, fmax exact in any order; s = tok_scale, codes tok_q2 of value pairs) into q / qs.
// QE (attn_prep_e8, P4781): the normed c_q row quantized by the e8b act quant (ge8 k_act_quant: per 128 columns — 16
// threads of 8 — amax by fmaxf, order-free; gk::act_scale_e8(amax, 1e-10); gk::quant_e4m3) into qa / qes (UE8M0 bytes
// [M][ldqa / 128]): gemm_act_quant(kGemmFp8e8, cq_out)'s bytes
template <bool PDL = false, bool QA = false, bool QE = false>  // (P380)
__global__ void __launch_bounds__(128) k_prep(const bf16* cq, int ldcq, const bf16* __restrict__ wq,
                                              bf16* cqo, int ldo, const bf16* kv, int ldkv,
                                              const bf16* __restrict__ wkv, const AttnRow* __restrict__ rows,
                                              float theta, AttnCache c, bf16* krow, uint8_t* qa = nullptr,
                                              int ldqa = 0, float* qas = nullptr, uint8_t* qes = nullptr) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
  __shared__ float red[2][4];
  const AttnRow rw = rows[r];
  // kv latent: dims 4t … 4t+3
  float x[4];
  {
    const uint2 u = *reinterpret_cast<const uint2*>(kv + (size_t)r * ldkv + 4 * t);
    x[0] = bf_lo(u.x), x[1] = bf_hi(u.x), x[2] = bf_lo(u.y), x[3] = bf_hi(u.y);
  }
  float sk = __fadd_rn(__fadd_rn(__fmul_rn(x[0], x[0]), __fmul_rn(x[1], x[1])),
                       __fadd_rn(__fmul_rn(x[2], x[2]), __fmul_rn(x[3], x[3])));
  // c_q: dims 8t … 8t+7
  float y[8], sq = 0.f;
  if (cq) {
    const uint4 u = *reinterpret_cast<const uint4*>(cq + (size_t)r * ldcq + 8 * t);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; i++) y[2 * i] = bf_lo(w[i]), y[2 * i + 1] = bf_hi(w[i]);
#pragma unroll
    for (int i = 0; i < 8; i++) sq = __fadd_rn(sq, __fmul_rn(y[i], y[i]));
  }
  sk = warp_sum(sk), sq = warp_sum(sq);
  if (lane == 0) red[0][warp] = sk, red[1][warp] = sq;
  __syncthreads();
  const float tk = __fadd_rn(__fadd_rn(__fadd_rn(red[0][0], red[0][1]), red[0][2]), red[0][3]);
  const float rk = rsqrtf(__fadd_rn(__fdiv_rn(tk, float(kKvLora)), kEps));
  float out[4];
  {
    const uint2 u = *reinterpret_cast<const uint2*>(wkv + 4 * t);
    const float w[4] = {bf_lo(u.x), bf_hi(u.x), bf_lo(u.y), bf_hi(u.y)};
#pragma unroll
    for (int i = 0; i < 4; i++) out[i] = __fmul_rn(__fmul_rn(x[i], rk), w[i]);
  }
  const uint2 lat = make_uint2(pack2(out[0], out[1]), pack2(out[2], out[3]));
  // k_pe: pair t (t < 32)
  uint32_t pe = 0;
  if (t < 32) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(kv + (size_t)r * ldkv + kKvLora + 2 * t);
    float e = bf_lo(u), o = bf_hi(u), cs, sn;
    rope_cs(rope_pos(g_rope, rw.slot, rw.pos, t), t, theta, cs, sn);
    rope_pair(e, o, cs, sn);
    pe = pack2(e, o);
  }
  if (krow) {
    bf16* d = krow + (size_t)r * kKvRow;
    *reinterpret_cast<uint2*>(d + 4 * t) = lat;
    if (t < 32) *reinterpret_cast<uint32_t*>(d + kKvLora + 2 * t) = pe;
  }
  if (c.kv && c.ring == 0) {
    const int lr = dsa_local(c, rw.pos);
    if (lr >= 0) {
      bf16* d = c.kv + ((size_t)rw.slot * c.rows + lr) * kKvRow;
      *reinterpret_cast<uint2*>(d + 4 * t) = lat;
      if (t < 32) *reinterpret_cast<uint32_t*>(d + kKvLora + 2 * t) = pe;
    }
  }
  if (c.kv && c.ring > 0 && c.prep_ring && rw.pos > rw.pend - c.ring) {  // P2039: k_ring_store's row, now
    bf16* d = c.kv + ((size_t)rw.slot * c.rows + rw.pos % c.ring) * kKvRow;
    *reinterpret_cast<uint2*>(d + 4 * t) = lat;
    if (t < 32) *reinterpret_cast<uint32_t*>(d + kKvLora + 2 * t) = pe;
  }
  if (cq && cqo) {
    const float tq = __fadd_rn(__fadd_rn(__fadd_rn(red[1][0], red[1][1]), red[1][2]), red[1][3]);
    const float rq = rsqrtf(__fadd_rn(__fdiv_rn(tq, float(kQLora)), kEps));
    const uint4 u = *reinterpret_cast<const uint4*>(wq + 8 * t);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
      o[i] = pack2(__fmul_rn(__fmul_rn(y[2 * i], rq), bf_lo(w[i])), __fmul_rn(__fmul_rn(y[2 * i + 1], rq), bf_hi(w[i])));
    *reinterpret_cast<uint4*>(cqo + (size_t)r * ldo + 8 * t) = make_uint4(o[0], o[1], o[2], o[3]);
    if constexpr (QE) {  // 16 threads a 128-column group (half a warp)
      float v[8], am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) v[2 * i] = bf_lo(o[i]), v[2 * i + 1] = bf_hi(o[i]);
#pragma unroll
      for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(v[i]));
#pragma unroll
      for (int x = 1; x < 16; x <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, x));
      const uint32_t e = gk::act_scale_e8(am, 1e-10f);
      uint32_t c0 = 0, c1 = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) c0 |= gk::quant_e4m3(v[i], e) << (8 * i), c1 |= gk::quant_e4m3(v[4 + i], e) << (8 * i);
      *reinterpret_cast<uint2*>(qa + (size_t)r * ldqa + 8 * t) = make_uint2(c0, c1);
      if ((t & 15) == 0) qes[(size_t)r * (ldqa / 128) + (t >> 4)] = uint8_t(e);
    }
    if constexpr (QA) {  // (cq, cqo: the same for every thread of the CTA — the barrier below is uniform)
      namespace x4 = expert::int4a8;
      float v[8], am = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) v[2 * i] = bf_lo(o[i]), v[2 * i + 1] = bf_hi(o[i]);
#pragma unroll
      for (int i = 0; i < 8; i++) am = fmaxf(am, fabsf(v[i]));
      am = gk::warp_max(am);
      __shared__ float rm[4];
      if (lane == 0) rm[warp] = am;
      __syncthreads();
      const float m = fmaxf(fmaxf(fmaxf(fmaxf(0.f, rm[0]), rm[1]), rm[2]), rm[3]);
      const float sc = x4::tok_scale(m), mu = x4::tok_mult(sc);
      const uint32_t c0 = x4::tok_q2(v[0], v[1], mu) | x4::tok_q2(v[2], v[3], mu) << 16;
      const uint32_t c1 = x4::tok_q2(v[4], v[5], mu) | x4::tok_q2(v[6], v[7], mu) << 16;
      *reinterpret_cast<uint2*>(qa + (size_t)r * ldqa + 8 * t) = make_uint2(c0, c1);
      if (t == 0) qas[r] = sc;
    }
  }
}

// ---- batched GEMM Y[m][h][n] = Σ_k X[m][h][k]·W[h][n][k], W = hi (+ lo): grid (H, N/64 [+1], ⌈M/MT⌉), 4 warps;
// warp w: cols 16w … 16w+15 of the block's 64. Per k16 step: the hi MMA then the lo MMA (both exact products, fp32
// sums); the k order is the same for every MT, so a row's bits do not depend on M.
// EPI 0 (W_UK): bf16 out; block y = N/64 is the q_pe RoPE of the CTA's rows (x + 192 → y + 512).
// EPI 1 (W_UV): bf16(bf16(acc) · sigmoid(gate)), gate laid out like y.
template <int MT, int EPI, bool PDL = false>  // (P380)
__global__ void __launch_bounds__(128) k_bmm(const bf16* x, long xm, long xh, const bf16* __restrict__ whi,
                                             const bf16* __restrict__ wlo, int N, int K, int M, bf16* y, long ym,
                                             long yh, const bf16* gate, long gm,
                                             const AttnRow* __restrict__ rows, float theta) {
  if constexpr (PDL) p380::enter();
  const int h = blockIdx.x, m0 = blockIdx.z * MT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (EPI == 0 && blockIdx.y == N / 64) {  // q_pe RoPE: MT rows × 32 pairs
    for (int i = tid; i < MT * 32; i += 128) {
      const int m = m0 + i / 32, j = i % 32;
      if (m >= M) break;
      const uint32_t u = *reinterpret_cast<const uint32_t*>(x + m * xm + h * xh + kNope + 2 * j);
      float e = bf_lo(u), o = bf_hi(u), cs, sn;
      rope_cs(rope_pos(g_rope, rows[m].slot, rows[m].pos, j), j, theta, cs, sn);
      rope_pair(e, o, cs, sn);
      *reinterpret_cast<uint32_t*>(y + m * ym + h * yh + kKvLora + 2 * j) = pack2(e, o);
    }
    return;
  }
  __shared__ __align__(16) bf16 sa[MT][72];
  __shared__ __align__(16) bf16 sb[2][64][72];
  const int n0 = blockIdx.y * 64;
  const bool lo = wlo != nullptr;
  constexpr int NA = MT * 8 / 128;  // uint4 of X per thread per k64 step
  float acc[MT / 16][2][4];
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int b = 0; b < 2; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const bf16* wh = whi + (size_t)h * N * K;
  const bf16* wl = lo ? wlo + (size_t)h * N * K : nullptr;
  uint4 ra[NA], rb[4], rl[4];
  auto load = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7, m = m0 + rr;
      ra[j] = m < M ? *reinterpret_cast<const uint4*>(x + m * xm + h * xh + k0 + c8 * 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7;
      const size_t off = (size_t)(n0 + rr) * K + k0 + c8 * 8;
      rb[j] = __ldg(reinterpret_cast<const uint4*>(wh + off));
      if (lo) rl[j] = __ldg(reinterpret_cast<const uint4*>(wl + off));
    }
  };
  load(0);
  for (int k0 = 0; k0 < K; k0 += 64) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sa[i >> 3][(i & 7) * 8]) = ra[j];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sb[0][i >> 3][(i & 7) * 8]) = rb[j];
      if (lo) *reinterpret_cast<uint4*>(&sb[1][i >> 3][(i & 7) * 8]) = rl[j];
    }
    __syncthreads();
    if (k0 + 64 < K) load(k0 + 64);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t b[2][2][2];
#pragma unroll
      for (int nb = 0; nb < 2; nb++) {
        ldsm_x2(b[0][nb][0], b[0][nb][1], &sb[0][16 * warp + 8 * nb + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
        if (lo) ldsm_x2(b[1][nb][0], b[1][nb][1], &sb[1][16 * warp + 8 * nb + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
      }
#pragma unroll
      for (int a = 0; a < MT / 16; a++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &sa[16 * a + (lane & 15)][16 * kk + (lane >> 4) * 8]);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) {
          mma_bf16(acc[a][nb], a0, a1, a2, a3, b[0][nb][0], b[0][nb][1]);
          if (lo) mma_bf16(acc[a][nb], a0, a1, a2, a3, b[1][nb][0], b[1][nb][1]);
        }
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) {
      const int n = n0 + 16 * warp + 8 * nb + 2 * t;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int m = m0 + 16 * a + g + 8 * half;
        if (m >= M) continue;
        float v0 = acc[a][nb][2 * half], v1 = acc[a][nb][2 * half + 1];
        if (EPI == 1) {
          const uint32_t gu = *reinterpret_cast<const uint32_t*>(gate + m * gm + h * yh + n);
          const float s0 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_lo(gu))));
          const float s1 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_hi(gu))));
          v0 = __fmul_rn(rbf(v0), s0), v1 = __fmul_rn(rbf(v1), s1);
        }
        *reinterpret_cast<uint32_t*>(y + m * ym + h * yh + n) = pack2(v0, v1);
      }
    }
}

// ---- attn_out_merge (P2041 attn_out_mg): k_merge2 folded into k_bmm<MT, 1>'s A loads -------------------------------
// k_bmm<MT, 1>'s grid, tiles, MMAs and epilogue (no W_UV lo); the A element (row m, head h, dim k) is k_merge2's
// output: final_o(fold_o(fold_o(0, pa, f0), pb, f1), a, den) rounded to bf16 (pack2), with f0 / f1 / a / den of
// (m, h) as k_merge2 computes them (empty → fold A → fold B, final with sink[h]) — the same o bits in the tile.
template <int MT, bool PDL = false>  // (P380)
__global__ void __launch_bounds__(128) k_out_mg(const float* pa, const float* pb, const float* __restrict__ sink,
                                                const bf16* __restrict__ whi, int M, bf16* y, long ym,
                                                const bf16* gate, long gm) {
  constexpr int N = kVDim, K = kKvLora, NH = 16;  // (one 16-head set: its partials [16 heads o | m | l])
  if constexpr (PDL) p380::enter();
  const int h = blockIdx.x, m0 = blockIdx.z * MT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) bf16 sa[MT][72];
  __shared__ __align__(16) bf16 sb[64][72];
  __shared__ Fold fd[2][MT];
  __shared__ float fin[2][MT];
  for (int i = tid; i < MT; i += 128) {
    const int m = m0 + i;
    if (m < M) {
      const float* A = pa + (size_t)m * kAttnSlab;
      const float* B = pb + (size_t)m * kAttnSlab;
      float mm = -INFINITY, ll = 0.f;
      fd[0][i] = fold_ml(mm, ll, A[NH * kKvLora + h], A[NH * kKvLora + NH + h]);
      fd[1][i] = fold_ml(mm, ll, B[NH * kKvLora + h], B[NH * kKvLora + NH + h]);
      final_ml(mm, ll, sink[h], fin[0][i], fin[1][i]);
    }
  }
  __syncthreads();
  const int n0 = blockIdx.y * 64;
  constexpr int NA = MT * 8 / 128;  // 8-value pieces of the A tile per thread per k64 step
  float acc[MT / 16][2][4];
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int b = 0; b < 2; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const bf16* wh = whi + (size_t)h * N * K;
  uint4 ra[NA], rb[4];
  auto load = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7, m = m0 + rr;
      ra[j] = make_uint4(0, 0, 0, 0);
      if (m < M) {
        const size_t e = (size_t)m * kAttnSlab + (size_t)h * kKvLora + k0 + c8 * 8;
        const float4 x0 = *reinterpret_cast<const float4*>(pa + e), x1 = *reinterpret_cast<const float4*>(pa + e + 4);
        const float4 y0 = *reinterpret_cast<const float4*>(pb + e), y1 = *reinterpret_cast<const float4*>(pb + e + 4);
        const Fold f0 = fd[0][rr], f1 = fd[1][rr];
        const float a = fin[0][rr], den = fin[1][rr];
        const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const float yv[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
        float v[8];
#pragma unroll
        for (int q = 0; q < 8; q++) v[q] = final_o(fold_o(fold_o(0.f, xv[q], f0), yv[q], f1), a, den);
        ra[j] = make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7]));
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7;
      rb[j] = __ldg(reinterpret_cast<const uint4*>(wh + (size_t)(n0 + rr) * K + k0 + c8 * 8));
    }
  };
  load(0);
  for (int k0 = 0; k0 < K; k0 += 64) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sa[i >> 3][(i & 7) * 8]) = ra[j];
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sb[i >> 3][(i & 7) * 8]) = rb[j];
    }
    __syncthreads();
    if (k0 + 64 < K) load(k0 + 64);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t b[2][2];
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
        ldsm_x2(b[nb][0], b[nb][1], &sb[16 * warp + 8 * nb + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int a = 0; a < MT / 16; a++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &sa[16 * a + (lane & 15)][16 * kk + (lane >> 4) * 8]);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) mma_bf16(acc[a][nb], a0, a1, a2, a3, b[nb][0], b[nb][1]);
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int nb = 0; nb < 2; nb++) {
      const int n = n0 + 16 * warp + 8 * nb + 2 * t;
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int m = m0 + 16 * a + g + 8 * half;
        if (m >= M) continue;
        float v0 = acc[a][nb][2 * half], v1 = acc[a][nb][2 * half + 1];
        const uint32_t gu = *reinterpret_cast<const uint32_t*>(gate + m * gm + h * N + n);
        const float s0 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_lo(gu))));
        const float s1 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_hi(gu))));
        v0 = __fmul_rn(rbf(v0), s0), v1 = __fmul_rn(rbf(v1), s1);
        *reinterpret_cast<uint32_t*>(y + m * ym + h * N + n) = pack2(v0, v1);
      }
    }
}

// ---- attn_out_q (P4780 out_q8): k_bmm<64, 1>'s W_UV · gate with o_proj's FP8 activation in its store ---------------
// A CTA of 8 warps covers one 128-column quantization group of a head (k_bmm's 4 warps cover 64): warp w computes
// columns 16w … 16w + 15 with k_bmm's per-warp code (the same smem operands, ldmatrix fragments, k16 steps in the same
// order into one fp32 accumulator from 0) and EPI 1's v = bf16(bf16(acc) · σ(gate)); the bf16 v of the group are then
// quantized as the e8b act quant does (ge8 k_act_quant: amax = fmaxf of |v| over the 128 columns — order-free —,
// gk::act_scale_e8(amax, 1e-10), gk::quant_e4m3) into q [M, ldq] (head h at columns 256h …) and the UE8M0 byte into
// qs [M, ldq / 128]: the bytes gemm_act_quant(kGemmFp8e8) writes from attn_out's y, without the bf16 y round trip.
// W_UV must be bf16-exact (no lo half: Hy4.1's BF16 kv_b).
// GPRE (P4802 out_gpre): the thread's gate words loaded before the K loop (under its loads and MMAs) instead of after
// it, the out step's arithmetic on them unchanged — the same values: same bits (Muse Glimmer P4791's lesson: the out
// step's DRAM reads were exposed one CTA after another).
template <int MT, bool GPRE = false>
__global__ void __launch_bounds__(256) k_out_q(const bf16* __restrict__ x, long xm, const bf16* __restrict__ whi,
                                               int M, const bf16* __restrict__ gate, long gm, uint8_t* __restrict__ q,
                                               int ldq, uint8_t* __restrict__ qs) {
  constexpr int N = kVDim, K = kKvLora, XH = kKvLora, YH = kVDim, NB = 128;
  const int h = blockIdx.x, m0 = blockIdx.z * MT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  uint32_t gw[MT / 16][2][2];  // GPRE: [a][half][nb]
  if constexpr (GPRE) {
    const int g0 = lane >> 2, t0 = lane & 3;
#pragma unroll
    for (int a = 0; a < MT / 16; a++)
#pragma unroll
      for (int half = 0; half < 2; half++) {
        const int m = m0 + 16 * a + g0 + 8 * half;
#pragma unroll
        for (int nb = 0; nb < 2; nb++)
          gw[a][half][nb] = m < M ? __ldg(reinterpret_cast<const unsigned int*>(
                                        gate + m * gm + h * YH + blockIdx.y * NB + 16 * warp + 8 * nb + 2 * t0))
                                  : 0u;
      }
  }
  __shared__ __align__(16) bf16 sa[MT][72];
  __shared__ __align__(16) bf16 sb[NB][72];
  __shared__ float red[8][MT];
  __shared__ uint32_t es[MT];
  const int n0 = blockIdx.y * NB;
  constexpr int NA = MT * 8 / 256, NW = NB * 8 / 256;  // uint4 of X / W per thread per k64 step
  float acc[MT / 16][2][4];
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int b = 0; b < 2; b++) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;
  const bf16* wh = whi + (size_t)h * N * K;
  uint4 ra[NA], rb[NW];
  auto load = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 256 * j, rr = i >> 3, c8 = i & 7, m = m0 + rr;
      ra[j] = m < M ? *reinterpret_cast<const uint4*>(x + m * xm + h * XH + k0 + c8 * 8) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < NW; j++) {
      const int i = tid + 256 * j, rr = i >> 3, c8 = i & 7;
      rb[j] = __ldg(reinterpret_cast<const uint4*>(wh + (size_t)(n0 + rr) * K + k0 + c8 * 8));
    }
  };
  load(0);
  for (int k0 = 0; k0 < K; k0 += 64) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 256 * j;
      *reinterpret_cast<uint4*>(&sa[i >> 3][(i & 7) * 8]) = ra[j];
    }
#pragma unroll
    for (int j = 0; j < NW; j++) {
      const int i = tid + 256 * j;
      *reinterpret_cast<uint4*>(&sb[i >> 3][(i & 7) * 8]) = rb[j];
    }
    __syncthreads();
    if (k0 + 64 < K) load(k0 + 64);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t b[2][2];
#pragma unroll
      for (int nb = 0; nb < 2; nb++)
        ldsm_x2(b[nb][0], b[nb][1], &sb[16 * warp + 8 * nb + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int a = 0; a < MT / 16; a++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &sa[16 * a + (lane & 15)][16 * kk + (lane >> 4) * 8]);
#pragma unroll
        for (int nb = 0; nb < 2; nb++) mma_bf16(acc[a][nb], a0, a1, a2, a3, b[nb][0], b[nb][1]);
      }
    }
  }
  // v = bf16(bf16(acc) · σ(gate)) (EPI 1's expression; kept as the bf16 value in fp32), the warp's 16-column amax
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int m = m0 + 16 * a + g + 8 * half;
      float mx = 0.f;
#pragma unroll
      for (int nb = 0; nb < 2; nb++) {
        float& v0 = acc[a][nb][2 * half];
        float& v1 = acc[a][nb][2 * half + 1];
        if (m < M) {
          const int n = n0 + 16 * warp + 8 * nb + 2 * t;
          const uint32_t gu = GPRE ? gw[a][half][nb] : *reinterpret_cast<const uint32_t*>(gate + m * gm + h * YH + n);
          const float s0 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_lo(gu))));
          const float s1 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_hi(gu))));
          v0 = rbf(__fmul_rn(rbf(v0), s0)), v1 = rbf(__fmul_rn(rbf(v1), s1));
        } else {
          v0 = v1 = 0.f;
        }
        mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (t == 0) red[warp][16 * a + g + 8 * half] = mx;
    }
  __syncthreads();  // (also: every warp is past its last sb read — sb is the byte staging below)
  if (tid < MT) {
    float mx = red[0][tid];
#pragma unroll
    for (int w = 1; w < 8; w++) mx = fmaxf(mx, red[w][tid]);
    const uint32_t e = gk::act_scale_e8(mx, 1e-10f);
    es[tid] = e;
    if (m0 + tid < M) qs[(size_t)(m0 + tid) * (ldq / 128) + h * (YH / 128) + blockIdx.y] = uint8_t(e);
  }
  __syncthreads();
  uint8_t* sq = reinterpret_cast<uint8_t*>(&sb[0][0]);  // [MT][NB + 16] bytes
  constexpr int SQ = NB + 16;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int r = 16 * a + g + 8 * half;
      const uint32_t e = es[r];
#pragma unroll
      for (int nb = 0; nb < 2; nb++) {
        const uint32_t b0 = gk::quant_e4m3(acc[a][nb][2 * half], e), b1 = gk::quant_e4m3(acc[a][nb][2 * half + 1], e);
        *reinterpret_cast<uint16_t*>(sq + r * SQ + 16 * warp + 8 * nb + 2 * t) = uint16_t(b0 | (b1 << 8));
      }
    }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < MT * (NB / 16) / 256; j++) {  // 16-byte rows pieces
    const int i = tid + 256 * j, r = i / (NB / 16), c = i % (NB / 16), m = m0 + r;
    if (m < M)
      *reinterpret_cast<uint4*>(q + (size_t)m * ldq + h * YH + n0 + 16 * c) =
          *reinterpret_cast<const uint4*>(sq + r * SQ + 16 * c);
  }
}

// ---- attn_q_fused (P4781 q_fuse): q_b (FP8 block, e8b) + the absorb of W_UK + RoPE(q_pe) in one kernel, q never in DRAM
// Persistent CTAs (one an SM) over tiles of one head (q_b rows 256h … 256h + 255) × 64 tokens (tile = token block · H +
// head), two warp groups running one tile apart, handing the bf16 q tile over in shared memory (named barriers FULL /
// EMPTY), so the q_b MMAs of tile i + 1 run under tile i's absorb and its q576 stores (the stores bound this op):
//   GEMM warps 0–3: q = bf16(e8b GEMM) on the 256 × 64 tile — the format GEMM's arithmetic (gemm.h kGemmFp8e8, split 1:
//     the k32 blocks ascending into one fp32 accumulator from 0, swap-AB m16n8k32 kind::mxf8f6f4.block_scale with the
//     weight tile's and the token's UE8M0 group scales, bf16(v) at the store): warp w = rows 64w … 64w + 63 × all 64
//     tokens (P1007's 64 × 64 warp tile, its packed A words, ldmatrix B), a 4-stage cp.async ring of one k32 block;
//     then (EMPTY) the q tile [64 tokens][256] into shared memory, FULL;
//   absorb warps 4–11: (FULL) warp 4 + a's q_nope A fragments of tokens 16(a & 3) … (k_bmm<., 0>'s ldmatrix of the same
//     [token][k] rows) into registers for all 12 k16 steps and RoPE(q_pe) of the tile (k_bmm's rope block), EMPTY; then
//     W_UK_h in 32 chunks of 16 rows through a 4-buffer cp.async ring, warp a taking n8 tile a >> 2 of each chunk (the
//     c_q activation: attn_prep_e8's bytes, written beside c_q): per n8 tile the 12 k16 MMAs in ascending k into one fp32
//     accumulator from 0 with k_bmm's B fragments (ldmatrix of [n][k] rows), bf16 store (evict-first) — the same operands,
//     order and roundings as attn_q_absorb on the q_b output: the same bytes of q576. W_UK must be bf16-exact (no lo half).
namespace qf {
constexpr int BM = 64, BN = kQkDim, KS = 32, ST = 4;  // tokens, q_b rows (one head), k bytes a stage, stages
constexpr int K = kQLora, KB = K / 32, KG = K / 128, NST = K / KS;
constexpr int AST = BN * KS, BST = BM * KS, STAGE = AST + BST;  // 8 KB + 2 KB
constexpr int QP = BN + 8;                                       // q tile row (bf16)
constexpr int WR = 16, WP = kNope + 8, WB = WR * WP * 2, NWB = 4, NCH = kKvLora / WR;  // W_UK chunks
constexpr int OSA = ST * STAGE, OSB = OSA + (BN / 16) * KG, OQ = OSB + BM * KG, OW = OQ + BM * QP * 2;
constexpr int SMEM = OW + NWB * WB;
static_assert(SMEM <= 101376 && OQ % 16 == 0 && OW % 16 == 0, "one CTA an SM");
}  // namespace qf

// named barriers by immediate (an id in a register makes ptxas reserve all 16): 1 GEMM group (GT threads), 2 absorb
// group (AT), 3 FULL (GEMM arrives, absorb waits), 4 EMPTY (absorb arrives, GEMM waits) — NT = GT + AT
template <int GT, int AT>
struct QfBar {
  static constexpr int NT = GT + AT;
  __device__ __forceinline__ static void gemm() { asm volatile("bar.sync 1, %0;\n" ::"n"(GT) : "memory"); }
  __device__ __forceinline__ static void absorb() { asm volatile("bar.sync 2, %0;\n" ::"n"(AT) : "memory"); }
  __device__ __forceinline__ static void wait_full() { asm volatile("bar.sync 3, %0;\n" ::"n"(NT) : "memory"); }
  __device__ __forceinline__ static void wait_empty() { asm volatile("bar.sync 4, %0;\n" ::"n"(NT) : "memory"); }
  __device__ __forceinline__ static void full() {  // (the shared-memory accesses before it ordered first)
    __threadfence_block();
    asm volatile("bar.arrive 3, %0;\n" ::"n"(NT) : "memory");
  }
  __device__ __forceinline__ static void empty() {
    __threadfence_block();
    asm volatile("bar.arrive 4, %0;\n" ::"n"(NT) : "memory");
  }
};

// GW GEMM warps (4: warp tile 64 rows × 64 tokens; 8: 64 × 32) and AW absorb warps (4: warp a = tokens 16a … of the tile
// and both n8 tiles of a W_UK chunk; 8: tokens 16(a & 3) …, n8 tile a >> 2). Built: GW 4 · AW 8 (measured: test_fp8lin
// forms — 4 · 4, 8 · 8, 8 · 4, the swizzled 32-row-chunk form and staged 16-byte stores were slower or equal).
// h0, nh (P4891 q_hs): the tiles of heads h0 … h0 + nh − 1 only (tile = token block · nh + head − h0); H the row's heads.
// KO (HY41_QPROBE builds, timing only): 1 no q_b weight copies, 2 no W_UK copies, 4 no q576 stores, 8 no GEMM MMAs,
// 16 no absorb MMAs
template <int GW, int AW, int KO = 0>
__global__ void __launch_bounds__(32 * (GW + AW), 1) k_q_fused(const uint8_t* __restrict__ w,
                                                               const uint8_t* __restrict__ ws, const uint8_t* xq,
                                                               const uint8_t* xs, int ld, int M,
                                                               const bf16* __restrict__ uk,
                                                               const AttnRow* __restrict__ rows, float theta, bf16* q576,
                                                               int H, int h0, int nh) {
  using namespace qf;
  using Bar = QfBar<32 * GW, 32 * AW>;
  constexpr int GT = 32 * GW, AT = 32 * AW;
  constexpr int TW = BM / (GW / 4), NJ = TW / 8;  // GEMM warp: tokens, n8 tiles
  extern __shared__ __align__(128) uint8_t smq[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int G = gridDim.x, ntiles = nh * cdiv(M, BM), mine = (ntiles - int(blockIdx.x) + G - 1) / G;
  bf16* sq = reinterpret_cast<bf16*>(smq + OQ);  // [BM tokens][QP]
  const long ym = (long)H * kKvRow, yh = kKvRow;
  // q576 stored evict-first (st.global.cs): its 302 MB a layer at 8192 rows would push the q_b / W_UK weights out of L2
  auto st32 = [](bf16* p, uint32_t v) { __stcs(reinterpret_cast<unsigned int*>(p), v); };

  if (warp < GW) {  // ================= GEMM group: q of tile k into the hand-over buffer =================
    uint8_t* ssa = smq + OSA;  // [16 tiles][KG] weight group scales
    uint8_t* ssb = smq + OSB;  // [BM tokens][KG]
    const int sld = ld >> 7;
    const int wr = warp & 3, wt = warp >> 2;          // rows 64wr …, tokens TW·wt …
    const int aoff = (wr * 4) * 512 + lane * 16;      // + i·512
    const int lrow = TW * wt + ((lane >> 4) << 3) + (lane & 7), lhi = (lane >> 3) & 1;
    for (int kt = 0; kt < mine; kt++) {
      const int tile = int(blockIdx.x) + kt * G, h = h0 + tile % nh, t0 = (tile / nh) * BM, T0 = h * (BN / 16);
      auto load = [&](int st, int buf) {
        uint8_t* sa = smq + buf * STAGE;
        uint8_t* sb = sa + AST;
#pragma unroll
        for (int i = 0; i < AST / 16 / GT; i++) {  // weight chunk p: tile p >> 5, 16 B (p & 31) of its k32 block st
          const int p = tid + GT * i;
          if constexpr (!(KO & 1)) gk::cp16(sa + p * 16, w + ((size_t)(T0 + (p >> 5)) * KB + st) * 512 + (p & 31) * 16, true);
        }
        if (tid < BST / 16) {  // token chunk: token tid >> 1, 16-B half tid & 1 (rows 4 … 7 of each 8 swap halves)
          const int r = tid >> 1, c = tid & 1, tok = t0 + r;
          const bool ok = tok < M;
          gk::cp16(sb + r * KS + ((c ^ ((r >> 2) & 1)) << 4), ok ? xq + (size_t)tok * ld + st * KS + c * 16 : xq, ok);
        }
      };
#pragma unroll
      for (int b = 0; b < ST - 1; b++) {
        load(b, b);
        gk::cp_commit();
      }
      for (int c = tid; c < (BN / 16) * KG; c += GT) ssa[c] = ws[(size_t)T0 * KG + c];
      for (int c = tid; c < BM * KG; c += GT) {
        const int r = c / KG, j = c - r * KG, tok = t0 + r;
        ssb[c] = tok < M ? xs[(size_t)tok * sld + j] : 0;
      }
      float acc[4][NJ][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
      for (int st = 0; st < NST; st++) {  // k32 block st
        gk::cp_wait<ST - 2>();
        Bar::gemm();  // stage st (and the tile's scales) landed for the group; buffer (st − 1) % ST is free
        if (st + ST - 1 < NST) load(st + ST - 1, (st + ST - 1) % ST);
        gk::cp_commit();
        const uint8_t* sa = smq + (st % ST) * STAGE;
        const uint8_t* sb = sa + AST;
        const int kg = st >> 2;
        uint4 A[4];
#pragma unroll
        for (int i = 0; i < 4; i++) A[i] = *reinterpret_cast<const uint4*>(sa + aoff + i * 512);
        uint32_t B[NJ][2];
#pragma unroll
        for (int jj = 0; jj < NJ; jj += 2) {
          const int r = lrow + jj * 8, c = lhi;
          gk::ldsm_x4(B[jj][0], B[jj][1], B[jj + 1][0], B[jj + 1][1], sb + r * KS + ((c ^ ((r >> 2) & 1)) << 4));
        }
        uint32_t sfa[4], sfb[NJ];
#pragma unroll
        for (int i = 0; i < 4; i++) sfa[i] = ssa[(4 * wr + i) * KG + kg];
#pragma unroll
        for (int j = 0; j < NJ; j++) sfb[j] = ssb[(TW * wt + 8 * j + g) * KG + kg];
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
          for (int i = 0; i < 4; i++)
            if constexpr (!(KO & 8)) gk::mma_mx(acc[i][j], A[i].x, A[i].y, A[i].z, A[i].w, B[j][0], B[j][1], sfa[i], sfb[j]);
      }
      Bar::wait_empty();  // EMPTY: the absorb group has the previous tile's fragments and rope
      // q = bf16(v): D[row g / g + 8][token 2t / 2t + 1] → [token][row]
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++) {
          const int rr = 64 * wr + 16 * i + g, tt = TW * wt + 8 * j + 2 * t;
          sq[tt * QP + rr] = __float2bfloat16_rn(acc[i][j][0]);
          sq[(tt + 1) * QP + rr] = __float2bfloat16_rn(acc[i][j][1]);
          sq[tt * QP + rr + 8] = __float2bfloat16_rn(acc[i][j][2]);
          sq[(tt + 1) * QP + rr + 8] = __float2bfloat16_rn(acc[i][j][3]);
        }
      Bar::full();   // FULL
      Bar::gemm();   // every GEMM warp past its MMAs: the ring and the scales may be rewritten
    }
    gk::cp_wait<0>();
    return;
  }

  // ================= absorb group: tile k's q576 from the hand-over buffer =================
  constexpr int NQ = AW == 4 ? WR / 8 : 1;  // n8 tiles of a chunk a warp
  const int aw = warp - GW, atid = tid - GT;
  const int at = AW == 4 ? aw : (aw & 3), aq0 = AW == 4 ? 0 : (aw >> 2);  // token tile, first n8 tile of a chunk
  Bar::empty();  // the buffer starts empty
  for (int kt = 0; kt < mine; kt++) {
    const int tile = int(blockIdx.x) + kt * G, h = h0 + tile % nh, t0 = (tile / nh) * BM;
    const bf16* wh = uk + (size_t)h * kKvLora * kNope;
    auto wload = [&](int ch, int buf) {  // rows 16ch … 16ch + 15, k 0 … 191: 384 pieces of 16 B
      bf16* d = reinterpret_cast<bf16*>(smq + OW + buf * WB);
      for (int p = atid; p < WR * (kNope / 8); p += AT) {
        const int r = p / (kNope / 8), c8 = p % (kNope / 8);
        if constexpr (!(KO & 2)) gk::cp16(d + r * WP + c8 * 8, wh + (size_t)(WR * ch + r) * kNope + c8 * 8, true);
      }
    };
#pragma unroll
    for (int b = 0; b < NWB - 1; b++) {
      wload(b, b);
      gk::cp_commit();
    }
    Bar::wait_full();  // FULL
    uint32_t af[kNope / 16][4];
#pragma unroll
    for (int kk = 0; kk < kNope / 16; kk++)
      ldsm_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3], sq + (16 * at + (lane & 15)) * QP + 16 * kk + (lane >> 4) * 8);
    for (int i = atid; i < BM * 32; i += AT) {
      const int r = i >> 5, j = i & 31, m = t0 + r;
      if (m >= M) continue;
      const uint32_t u = *reinterpret_cast<const uint32_t*>(sq + r * QP + kNope + 2 * j);
      float e = bf_lo(u), o = bf_hi(u), cs, sn;
      rope_cs(rope_pos(g_rope, rows[m].slot, rows[m].pos, j), j, theta, cs, sn);
      rope_pair(e, o, cs, sn);
      if constexpr (!(KO & 4)) st32(q576 + m * ym + h * yh + kKvLora + 2 * j, pack2(e, o));
    }
    if (kt + 1 < mine) Bar::empty();  // EMPTY (none after the last tile: every arrival has its wait)
    const int m0 = t0 + 16 * at + g;
    for (int ch = 0; ch < NCH; ch++) {
      gk::cp_wait<NWB - 2>();
      Bar::absorb();  // chunk ch landed for the group; buffer (ch − 1) % NWB is free
      if (ch + NWB - 1 < NCH) wload(ch + NWB - 1, (ch + NWB - 1) % NWB);
      gk::cp_commit();
      const bf16* sw = reinterpret_cast<const bf16*>(smq + OW + (ch % NWB) * WB);
      float a2[NQ][4];
#pragma unroll
      for (int q4 = 0; q4 < NQ; q4++) a2[q4][0] = a2[q4][1] = a2[q4][2] = a2[q4][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < kNope / 16; kk++)
#pragma unroll
        for (int q4 = 0; q4 < NQ; q4++) {
          uint32_t b0, b1;
          ldsm_x2(b0, b1, sw + (8 * (aq0 + q4) + (lane & 7)) * WP + 16 * kk + ((lane >> 3) & 1) * 8);
          if constexpr (!(KO & 16)) mma_bf16(a2[q4], af[kk][0], af[kk][1], af[kk][2], af[kk][3], b0, b1);
        }
#pragma unroll
      for (int q4 = 0; q4 < NQ; q4++) {
        const int n = WR * ch + 8 * (aq0 + q4) + 2 * t;
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const int m = m0 + 8 * half;
          if (!(KO & 4) && m < M) st32(q576 + m * ym + h * yh + n, pack2(a2[q4][2 * half], a2[q4][2 * half + 1]));
        }
      }
    }
    Bar::absorb();  // every absorb warp done with the W buffers before the next tile's first chunks
  }
  gk::cp_wait<0>();
}

// ---- attention core -----------------------------------------------------------------------------------------------
constexpr int kT = 256;              // threads
constexpr int kNH = 16;              // heads per CTA
constexpr int kKT = 32;              // keys per tile
constexpr int kRS = kKvRow + 8;      // smem row stride (bf16): 1168 B, conflict-free ldmatrix
constexpr int kMaxCh = (kAttnMaxList + kAttnChunk - 1) / kAttnChunk;
constexpr int kDecCtas = 48;         // rows × head sets below this: one CTA per chunk (+ fold by the last CTA)
constexpr size_t kCtrBytes = 1024;   // counters at the front of ws (≥ kDecCtas ints)

struct CoreP {
  const bf16* q;
  int H, h0, nhs;  // q heads per row, first head, head sets (of 16)
  const float* sink;
  const int* list;
  int ld, nch;
  const bf16* krow;
  const AttnRow* rows;
  AttnCache c;
  bf16* o;
  float* o32;
  float* part;
  int M;
  float* wsp;  // decode path: chunk partials [row·nhs + hs][nch][kAttnSlab]
  int* ctr;    // decode path: per (row, head set) finished-chunk count
  // P4803 dsa_hsplit (attn_core_hs: a DSA prompt chunk's own 16 heads over every listed key): positions ≥ kp0 are the
  // chunk's rows (krow, both ranks), earlier ones this rank's cache rows or the peer's (peer: its local rows 0 …),
  // cnt [M] the valid entries of each list row (lists ascending, −1 after)
  // (P4968 hs_rows: kp0 −1 = each row's own sequence start rows[r].p0 — a step of several sequences; poff [slots]:
  // each slot's peer rows at peer + poff[slot] rows, null: one block at peer)
  int kp0;
  const bf16* peer;
  const int* cnt;
  const long* poff;
  const int* items;  // P4898 hs_pairs: [nitems][2] rows of each item (a pair of positions 2j, 2j + 1, or −1); null: 3·it …
  int nitems;
};
// P4803's union of three adjacent rows' lists (k_union): a record of kUniRec ints an item — ≤ kUniLd entries (global
// position | the rows' mask << 29, ascending), the count at [kUniLd]
constexpr int kUniLd = 3 * 2048, kUniRec = kUniLd + 32, kUniPos = (1 << 29) - 1;

struct CoreSmem {
  bf16 k[2][kKT][kRS];
  float s[2][kNH][kKT + 1];
  bf16 p[kNH][kKT + 8];
  bf16 pl[kNH][kKT + 8];  // exact_p: p − bf16(p)
  float f[kNH], fa[kNH], fb[kNH];
  int fm[kNH];
  union {
    int key[kAttnMaxList];  // the CTA's compacted keys (codes)
    struct {
      float fa[kMaxCh][kNH], fb[kMaxCh][kNH];
      int fm[kMaxCh][kNH];
      float a[kNH], den[kNH];
      float m[kNH], l[kNH];
    } mg;  // decode merge
  } u;
  int cs[kMaxCh + 2];  // compacted count before each chunk of the CTA's range, and the total
  int wcnt[8];
  int last;
};

// list entry i of row r → key code (DSA: local cache row; SWA: position) or −1
__device__ __forceinline__ int entry_code(const CoreP& P, const AttnRow& rw, int r, int i) {
  if (!P.list) {
    const int t = rw.pos - (kWindow - 1) + i;
    return t >= 0 ? t : -1;
  }
  const int t = __ldg(P.list + (size_t)r * P.ld + i);
  return t < 0 ? -1 : dsa_local(P.c, t);
}
__device__ __forceinline__ const bf16* key_ptr(const CoreP& P, const AttnRow& rw, int code) {
  if (P.c.ring == 0) return P.c.kv + ((size_t)rw.slot * P.c.rows + code) * kKvRow;
  if (code >= rw.p0) return P.krow + (size_t)(rw.r0 + code - rw.p0) * kKvRow;
  return P.c.kv + ((size_t)rw.slot * P.c.rows + code % P.c.ring) * kKvRow;
}
// P4803: a listed key (global position t) → its key row: the chunk's rows (t ≥ kp0; krow is the call's
// first row, rw.p0 its position), this rank's cache (split 2: t on rank (t >> 8) & 1 at local row (t >> 9)·256 +
// (t & 255)), or the peer's rows gathered for this chunk (the same local row)
__device__ __forceinline__ const bf16* hs_ptr(const CoreP& P, const AttnRow& rw, int t) {
  if (t >= (P.kp0 >= 0 ? P.kp0 : rw.p0)) return P.krow + (long)(rw.r0 + t - rw.p0) * kKvRow;
  const size_t lr = (size_t)((t >> 9) << 8) + (t & 255);
  if (((t >> 8) & 1) == P.c.rank) return P.c.kv + ((size_t)rw.slot * P.c.rows + lr) * kKvRow;
  return P.peer + ((P.poff ? size_t(P.poff[rw.slot]) : 0) + lr) * kKvRow;
}

// grid: DEC: (row, head set, chunk) row-major; else (row, head set). 256 threads, 8 warps.
template <bool DEC, bool XP>
__global__ void __launch_bounds__(kT, 1) k_core(CoreP P) {
  extern __shared__ __align__(16) uint8_t smraw[];
  CoreSmem& S = *reinterpret_cast<CoreSmem*>(smraw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  int b = blockIdx.x, c0 = 0, c1 = P.nch;
  if (DEC) c0 = b % P.nch, c1 = c0 + 1, b /= P.nch;
  const int hs = b % P.nhs, r = b / P.nhs;
  const AttnRow rw = P.rows[r];
  const int wlen = P.list ? P.ld : kWindow;

  // Q fragments (B operand of Sᵀ = K·Qᵀ): warp w → keys 16·(w&1) …, heads 8·((w>>1)&1) …, dims 288·(w>>2) …
  const int mt = warp & 1, nt = (warp >> 1) & 1, kh = warp >> 2;
  uint32_t qb[18][2];
  {
    const bf16* qr = P.q + ((size_t)r * P.H + P.h0 + kNH * hs + 8 * nt + g) * kKvRow + 288 * kh + 2 * t;
#pragma unroll
    for (int kk = 0; kk < 18; kk++)
      qb[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk)),
      qb[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(qr + 16 * kk + 8));
  }

  // compaction of entries [c0·C, min(wlen, c1·C)) in list order; cs[c − c0] = count before chunk c
  {
    const int e0 = c0 * kAttnChunk, e1 = min(wlen, c1 * kAttnChunk);
    int base = 0;
    for (int bb = e0; bb < e1; bb += kT) {
      const int i = bb + tid;
      const int code = i < e1 ? entry_code(P, rw, r, i) : -1;
      const unsigned bal = __ballot_sync(0xffffffffu, code >= 0);
      if (lane == 0) S.wcnt[warp] = __popc(bal);
      __syncthreads();
      int pre = base, tot = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pre += w < warp ? S.wcnt[w] : 0, tot += S.wcnt[w];
      pre += __popc(bal & ((1u << lane) - 1));
      if (code >= 0) S.u.key[pre - 0] = code;
      if (i < e1 && (i - e0) % kAttnChunk == 0) S.cs[(i - e0) / kAttnChunk] = pre;
      __syncthreads();
      base += tot;
    }
    const int nc = c1 - c0;
    if (tid == 0) {
      for (int c = (e1 - e0 + kAttnChunk - 1) / kAttnChunk; c < nc; c++) S.cs[c] = base;  // chunks past the list
      S.cs[nc] = base;
    }
    __syncthreads();
  }
  const int nc = c1 - c0;

  // tile stream over the compacted keys, chunk by chunk (empty chunks skipped)
  int cc = 0;
  while (cc < nc && S.cs[cc] == S.cs[cc + 1]) cc++;
  int off = cc < nc ? S.cs[cc] : 0;
  auto issue = [&](int o, int n, int buf) {
    for (int i = tid; i < kKT * 72; i += kT) {
      const int kk = i / 72, part = i - kk * 72;
      bf16* dst = &S.k[buf][kk][part * 8];
      if (kk < n) cp_async16(dst, key_ptr(P, rw, S.u.key[o + kk]) + part * 8, true);
      else cp_async16(dst, P.q, false);
    }
    cp_commit();
  };
  if (cc < nc) issue(off, min(kKT, S.cs[cc + 1] - off), 0);

  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float ac[8][4];  // folded o (prefill path)
#pragma unroll
  for (int j = 0; j < 8; j++) ac[j][0] = ac[j][1] = ac[j][2] = ac[j][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};    // chunk state of heads 2·warp, 2·warp + 1
  float am[2] = {-INFINITY, -INFINITY}, al[2] = {0.f, 0.f};  // folded state (prefill path)

  for (int ti = 0; cc < nc; ti++) {
    const int buf = ti & 1, n = min(kKT, S.cs[cc + 1] - off);
    const bool lastt = off + kKT >= S.cs[cc + 1];
    int ncc = cc, noff = off + kKT;
    if (lastt) {
      ncc = cc + 1;
      while (ncc < nc && S.cs[ncc] == S.cs[ncc + 1]) ncc++;
      noff = ncc < nc ? S.cs[ncc] : 0;
    }
    cp_wait0();
    __syncthreads();  // (A) tile ti visible; P·V of tile ti−1 done everywhere
    if (ncc < nc) issue(noff, min(kKT, S.cs[ncc + 1] - noff), buf ^ 1);
    {  // Sᵀ partial (half of the 576 dims) of keys 16mt … × heads 8nt …
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int kk = 0; kk < 18; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &S.k[buf][16 * mt + (lane & 15)][288 * kh + 16 * kk + (lane >> 4) * 8]);
        mma_bf16(acc, a0, a1, a2, a3, qb[kk][0], qb[kk][1]);
      }
      const int hh = 8 * nt + 2 * t, key = 16 * mt + g;
      S.s[kh][hh][key] = acc[0], S.s[kh][hh + 1][key] = acc[1];
      S.s[kh][hh][key + 8] = acc[2], S.s[kh][hh + 1][key + 8] = acc[3];
    }
    __syncthreads();  // (B)
    // softmax: warp → heads 2·warp + {0, 1}, lane → key
#pragma unroll
    for (int x = 0; x < 2; x++) {
      const int h = 2 * warp + x;
      const float sc = lane < n ? __fmul_rn(__fadd_rn(S.s[0][h][lane], S.s[1][h][lane]), 0.0625f) : -INFINITY;
      const float mn = fmaxf(m[x], warp_max(sc));
      const float pj = expf(__fsub_rn(sc, mn));
      const float fac = expf(__fsub_rn(m[x], mn));
      l[x] = __fadd_rn(__fmul_rn(l[x], fac), warp_sum(pj));
      m[x] = mn;
      S.p[h][lane] = __float2bfloat16_rn(pj);
      if (XP) S.pl[h][lane] = __float2bfloat16_rn(__fsub_rn(pj, rbf(pj)));
      if (lane == 0) S.f[h] = fac;
      if (lastt) {  // chunk end: partial (decode) or fold factors (prefill)
        if (DEC) {
          if (lane == 0) {
            float* w = P.wsp + ((size_t)b * P.nch + c0) * kAttnSlab;
            w[kNH * kKvLora + h] = m[x], w[kNH * kKvLora + kNH + h] = l[x];
          }
        } else {
          const Fold fd = fold_ml(am[x], al[x], m[x], l[x]);
          if (lane == 0) S.fa[h] = fd.fa, S.fb[h] = fd.fb, S.fm[h] = fd.mode;
          m[x] = -INFINITY, l[x] = 0.f;
        }
      }
    }
    __syncthreads();  // (C)
    {  // o = o·f + P·V: warp → dims 64·warp …
      const float f0 = S.f[g], f1 = S.f[g + 8];
#pragma unroll
      for (int j = 0; j < 8; j++) o[j][0] *= f0, o[j][1] *= f0, o[j][2] *= f1, o[j][3] *= f1;
#pragma unroll
      for (int ks = 0; ks < kKT / 16; ks++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &S.p[lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint32_t b0, b1;
          ldsm_x2_t(b0, b1, &S.k[buf][16 * ks + (lane & 15)][64 * warp + 8 * j]);
          mma_bf16(o[j], a0, a1, a2, a3, b0, b1);
          if (XP) {
            uint32_t c0, c1, c2, c3;
            ldsm_x4(c0, c1, c2, c3, &S.pl[lane & 15][16 * ks + (lane >> 4) * 8]);
            mma_bf16(o[j], c0, c1, c2, c3, b0, b1);
          }
        }
      }
    }
    if (lastt) {
      if (DEC) {
        float* w = P.wsp + ((size_t)b * P.nch + c0) * kAttnSlab;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const int d = 64 * warp + 8 * j + 2 * t;
          *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(o[j][0], o[j][1]);
          *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(o[j][2], o[j][3]);
        }
      } else {
        const Fold f0 = {S.fa[g], S.fb[g], S.fm[g]}, f1 = {S.fa[g + 8], S.fb[g + 8], S.fm[g + 8]};
#pragma unroll
        for (int j = 0; j < 8; j++) {
          ac[j][0] = fold_o(ac[j][0], o[j][0], f0), ac[j][1] = fold_o(ac[j][1], o[j][1], f0);
          ac[j][2] = fold_o(ac[j][2], o[j][2], f1), ac[j][3] = fold_o(ac[j][3], o[j][3], f1);
          o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
        }
      }
    }
    cc = ncc, off = noff;
  }

  const int hb = kNH * hs;  // first head of the set (relative to h0)
  auto emit = [&](int h, int d, float v0, float v1, float a, float den) {  // final output of (head h, dims d, d+1)
    const float x0 = final_o(v0, a, den), x1 = final_o(v1, a, den);
    const size_t i = ((size_t)r * (P.nhs * kNH) + hb + h) * kKvLora + d;
    if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
    if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
  };

  if (!DEC) {
    __syncthreads();
    if (lane == 0) {
#pragma unroll
      for (int x = 0; x < 2; x++) {
        const int h = 2 * warp + x;
        if (P.part) {
          float* w = P.part + ((size_t)hs * P.M + r) * kAttnSlab;
          w[kNH * kKvLora + h] = am[x], w[kNH * kKvLora + kNH + h] = al[x];
        } else {
          final_ml(am[x], al[x], P.sink[hb + h], S.fa[h], S.fb[h]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int d = 64 * warp + 8 * j + 2 * t;
      if (P.part) {
        float* w = P.part + ((size_t)hs * P.M + r) * kAttnSlab;
        *reinterpret_cast<float2*>(w + g * kKvLora + d) = make_float2(ac[j][0], ac[j][1]);
        *reinterpret_cast<float2*>(w + (g + 8) * kKvLora + d) = make_float2(ac[j][2], ac[j][3]);
      } else {
        emit(g, d, ac[j][0], ac[j][1], S.fa[g], S.fb[g]);
        emit(g + 8, d, ac[j][2], ac[j][3], S.fa[g + 8], S.fb[g + 8]);
      }
    }
    return;
  }

  // ---- decode path: an empty chunk posts m = −inf; the row's last CTA folds the chunk partials in chunk order
  if (S.cs[0] == S.cs[1] && tid < kNH) P.wsp[((size_t)b * P.nch + c0) * kAttnSlab + kNH * kKvLora + tid] = -INFINITY;
  __threadfence();
  __syncthreads();
  if (tid == 0) S.last = atomicAdd(P.ctr + b, 1) == P.nch - 1;
  __syncthreads();
  if (!S.last) return;
  __threadfence();
  const float* wr = P.wsp + (size_t)b * P.nch * kAttnSlab;
  if (tid < kNH) {
    const int h = tid;
    float fm_ = -INFINITY, fl_ = 0.f;
    for (int c = 0; c < P.nch; c++) {
      const Fold fd = fold_ml(fm_, fl_, __ldcg(wr + (size_t)c * kAttnSlab + kNH * kKvLora + h),
                              __ldcg(wr + (size_t)c * kAttnSlab + kNH * kKvLora + kNH + h));
      S.u.mg.fa[c][h] = fd.fa, S.u.mg.fb[c][h] = fd.fb, S.u.mg.fm[c][h] = fd.mode;
    }
    S.u.mg.m[h] = fm_, S.u.mg.l[h] = fl_;
    if (!P.part) final_ml(fm_, fl_, P.sink[hb + h], S.u.mg.a[h], S.u.mg.den[h]);
  }
  __syncthreads();
  float* pw = P.part ? P.part + ((size_t)hs * P.M + r) * kAttnSlab : nullptr;
  if (pw && tid < kNH) pw[kNH * kKvLora + tid] = S.u.mg.m[tid], pw[kNH * kKvLora + kNH + tid] = S.u.mg.l[tid];
  // thread: float4 i at e = 4·tid + 1024·i (head 2i + tid / 128); chunks outer, so a chunk's 8 loads are in flight at once
  float4 v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int c = 0; c < P.nch; c++) {
    if (S.u.mg.fm[c][0] == 2) continue;  // empty chunk (every head −inf)
    float4 x[8];
#pragma unroll
    for (int i = 0; i < 8; i++) x[i] = __ldcg(reinterpret_cast<const float4*>(wr + (size_t)c * kAttnSlab + 4 * tid + 1024 * i));
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int h = 2 * i + (tid >> 7);
      const Fold fd = {S.u.mg.fa[c][h], S.u.mg.fb[c][h], S.u.mg.fm[c][h]};
      v[i].x = fold_o(v[i].x, x[i].x, fd), v[i].y = fold_o(v[i].y, x[i].y, fd);
      v[i].z = fold_o(v[i].z, x[i].z, fd), v[i].w = fold_o(v[i].w, x[i].w, fd);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int e = 4 * tid + 1024 * i, h = e / kKvLora, d = e % kKvLora;
    if (pw) {
      *reinterpret_cast<float4*>(pw + e) = v[i];
    } else {
      emit(h, d, v[i].x, v[i].y, S.u.mg.a[h], S.u.mg.den[h]);
      emit(h, d + 2, v[i].z, v[i].w, S.u.mg.a[h], S.u.mg.den[h]);
    }
  }
  if (tid == 0) P.ctr[b] = 0;
}

// fold(pa, pb) + sink of one 16-head set: grid (M, 8) — heads 2y, 2y + 1 — 256 threads × 4 dims
template <bool PDL = false>  // (P380)
__global__ void __launch_bounds__(256) k_merge2(const float* pa, const float* pb,
                                                const float* __restrict__ sink, bf16* o, float* o32) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, tid = threadIdx.x;
  __shared__ Fold fd[2][2];
  __shared__ float fin[2][2];
  const float* A = pa + (size_t)r * kAttnSlab;
  const float* B = pb + (size_t)r * kAttnSlab;
  const int e = 1024 * blockIdx.y + 4 * tid, hl = tid >> 7;
  const float4 x = *reinterpret_cast<const float4*>(A + e), y = *reinterpret_cast<const float4*>(B + e);
  if (tid < 2) {  // empty → fold A → fold B (fold commutes: either order, the same bits)
    const int hh = 2 * blockIdx.y + tid;
    float m = -INFINITY, l = 0.f;
    fd[0][tid] = fold_ml(m, l, A[kNH * kKvLora + hh], A[kNH * kKvLora + kNH + hh]);
    fd[1][tid] = fold_ml(m, l, B[kNH * kKvLora + hh], B[kNH * kKvLora + kNH + hh]);
    final_ml(m, l, sink[hh], fin[0][tid], fin[1][tid]);
  }
  __syncthreads();
  const Fold f0 = fd[0][hl], f1 = fd[1][hl];
  const float a = fin[0][hl], den = fin[1][hl];
  const float v0 = final_o(fold_o(fold_o(0.f, x.x, f0), y.x, f1), a, den);
  const float v1 = final_o(fold_o(fold_o(0.f, x.y, f0), y.y, f1), a, den);
  const float v2 = final_o(fold_o(fold_o(0.f, x.z, f0), y.z, f1), a, den);
  const float v3 = final_o(fold_o(fold_o(0.f, x.w, f0), y.w, f1), a, den);
  const size_t i = (size_t)r * kNH * kKvLora + e;
  if (o) *reinterpret_cast<uint2*>(o + i) = make_uint2(pack2(v0, v1), pack2(v2, v3));
  if (o32) *reinterpret_cast<float4*>(o32 + i) = make_float4(v0, v1, v2, v3);
}

template <bool PDL = false>  // (P380)
__global__ void k_ring_store(const bf16* krow, const AttnRow* __restrict__ rows, AttnCache c) {
  if constexpr (PDL) p380::enter();
  const int r = blockIdx.x, i = threadIdx.x;  // 72 threads × 16 B
  const AttnRow rw = rows[r];
  if (rw.pos <= rw.pend - c.ring) return;
  bf16* d = c.kv + ((size_t)rw.slot * c.rows + rw.pos % c.ring) * kKvRow;
  reinterpret_cast<uint4*>(d)[i] = reinterpret_cast<const uint4*>(krow + (size_t)r * kKvRow)[i];
}

int smem_max() {
  static int v = 0;
  if (!v) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  }
  return v;
}

// ---- this core as a policy of the latent library (kernels/latent dec.cuh: P2026 / its fold; pf.cuh: P2025) ---------
// Natural exp, scores · 1/16 over 576 dims (two halves of 288 | four quarters of 144), the sink in the final, the
// partial [16 heads o | m | l] (kAttnSlab) of a 16-head set; keys: the DSA list (dsa_local) or the SWA window.
struct LatPol {
  using Params = CoreP;
  using Row = AttnRow;
  using Exp = latent::ExpE;
  static constexpr int kQk = kKvRow, kChunk = kAttnChunk, kMaxList = kAttnMaxList, kKeyPad = kAttnMaxList;
  static constexpr bool kFp8 = false;
  static constexpr int kRowBytes = kKvRow * 2;
  static constexpr float kScale = 0.0625f;
  __device__ __forceinline__ static AttnRow row(const CoreP& P, int r) { return P.rows[r]; }
  __device__ __forceinline__ static int pairs(const CoreP& P) { return P.nhs / 2; }
  __device__ __forceinline__ static int chunks(const CoreP& P) { return P.nch; }
  __device__ __forceinline__ static int width(const CoreP& P, const AttnRow&) { return P.list ? P.ld : kWindow; }
  __device__ __forceinline__ static int code(const CoreP& P, const AttnRow& rw, int r, int i) {
    return entry_code(P, rw, r, i);
  }
  __device__ __forceinline__ static const void* key(const CoreP& P, const AttnRow& rw, int code) {
    return key_ptr(P, rw, code);
  }
  __device__ __forceinline__ static const void* dummy(const CoreP& P) { return P.q; }
  __device__ __forceinline__ static const bf16* q(const CoreP& P, int r, int head) {
    return P.q + ((size_t)r * P.H + P.h0 + head) * kKvRow;
  }
  __device__ __forceinline__ static void expand(bf16*, int) {}
  __device__ __forceinline__ static float* part(const CoreP& P, int r, int hs) {
    return P.part + ((size_t)hs * P.M + r) * kAttnSlab;
  }
  __device__ __forceinline__ static size_t out(const CoreP& P, int r, int hs, int h, int d) {
    return ((size_t)r * (P.nhs * kNH) + kNH * hs + h) * kKvLora + d;
  }
  // chunk-fold, G = 1 (P2021's output): the folded partial, or the final with the sink
  __device__ __forceinline__ static void dec_head(const CoreP& P, int r, int hs, int h, float m, float l, float& a,
                                                  float& b, int&) {
    if (P.part) {
      float* w = part(P, r, hs);
      w[kNH * kKvLora + h] = m, w[kNH * kKvLora + kNH + h] = l;
    } else {
      final_ml(m, l, P.sink[kNH * hs + h], a, b);
    }
  }
  __device__ __forceinline__ static void dec_out2(const CoreP& P, int r, int hs, int h, int d, float v0, float v1,
                                                  float a, float b, int) {
    if (P.part) {
      *reinterpret_cast<float2*>(part(P, r, hs) + h * kKvLora + d) = make_float2(v0, v1);
      return;
    }
    const float x0 = final_o(v0, a, b), x1 = final_o(v1, a, b);
    const size_t i = out(P, r, hs, h, d);
    if (P.o) *reinterpret_cast<uint32_t*>(P.o + i) = pack2(x0, x1);
    if (P.o32) *reinterpret_cast<float2*>(P.o32 + i) = make_float2(x0, x1);
  }
  __device__ __forceinline__ static void fold_out(const CoreP& P, int r, int hs, int h, int d, float4 v, float m,
                                                  float l, bool first) {
    if (P.part) {
      float* pw = part(P, r, hs);
      *reinterpret_cast<float4*>(pw + h * kKvLora + d) = v;
      if (first) pw[kNH * kKvLora + h] = m, pw[kNH * kKvLora + kNH + h] = l;
      return;
    }
    float a, den;
    final_ml(m, l, P.sink[kNH * hs + h], a, den);
    const float x0 = final_o(v.x, a, den), x1 = final_o(v.y, a, den), x2 = final_o(v.z, a, den), x3 = final_o(v.w, a, den);
    const size_t i = out(P, r, hs, h, d);
    if (P.o) *reinterpret_cast<uint2*>(P.o + i) = make_uint2(pack2(x0, x1), pack2(x2, x3));
    if (P.o32) *reinterpret_cast<float4*>(P.o32 + i) = make_float4(x0, x1, x2, x3);
  }
  // one pass (P2025): DSA lists compacted, SWA the window max(0, pos − 511) … pos; partial (m, l, o·e^(ref − m)) or
  // the final o·c, c = e^(ref − m)·(e^(m − M) / (l·e^(m − M) + e^(sink − M))) — one division a head
  __device__ __forceinline__ static bool listed(const CoreP& P) { return P.list != nullptr; }
  __device__ __forceinline__ static void window(const CoreP&, const AttnRow& rw, int& st, int& nk) {
    st = max(0, rw.pos - (kWindow - 1)), nk = rw.pos - st + 1;
  }
  __device__ __forceinline__ static const int* pf_list(const CoreP& P, int r) { return P.list + (size_t)r * P.ld; }
  __device__ __forceinline__ static int pf_conv(const CoreP& P, int tp) { return tp < 0 ? -1 : dsa_local(P.c, tp); }
  __device__ __forceinline__ static int pf_code(const CoreP& P, const AttnRow&, int r, int i) {
    const int tp = __ldcs(P.list + (size_t)r * P.ld + i);
    return tp < 0 ? -1 : dsa_local(P.c, tp);
  }
  __device__ __forceinline__ static float pf_head(const CoreP& P, int r, int hs, int h, float m, float l, float rp) {
    const float e = m == -INFINITY ? 0.f : expf(__fsub_rn(rp, m));  // o against m
    if (P.part) {
      float* w = part(P, r, hs);
      __stcs(w + kNH * kKvLora + h, m), __stcs(w + kNH * kKvLora + kNH + h, l);
      return e;
    }
    float a, den;  // M = max(m, sink); no keys: 0
    final_ml(m, l, P.sink[kNH * hs + h], a, den);
    return a < 0.f ? 0.f : __fmul_rn(e, __fdiv_rn(a, den));
  }
  __device__ __forceinline__ static void pf_out2(const CoreP& P, int r, int hs, int h, int d, float x0, float x1) {
    if (P.part) {
      __stcs(reinterpret_cast<float2*>(part(P, r, hs) + h * kKvLora + d), make_float2(x0, x1));
      return;
    }
    const size_t i = out(P, r, hs, h, d);
    if (P.o) __stcs(reinterpret_cast<unsigned int*>(P.o + i), pack2(x0, x1));
    if (P.o32) __stcs(reinterpret_cast<float2*>(P.o32 + i), make_float2(x0, x1));
  }
};
static_assert(latent::dec::kSlab == kAttnSlab, "the library's 16-head partial is this core's");

#include "kernels/attn/p184_core_pf.cuh"  // P2020 attn_core_pf
#include "kernels/attn/p280_core_pf.cuh"  // P2021 attn_pf2
#include "kernels/attn/p290_core_dec.cuh"  // P2022 attn_dec
#include "kernels/attn/p2043_core_pfr.cuh"  // P2043 attn_pf_rows
#include "kernels/attn/p520_core_pf.cuh"  // P2025 attn_pf3
#include "kernels/attn/p291_kvb12.cuh"  // P2023 attn_kvb12
#include "kernels/attn/p2060_uv12.cuh"  // P2060 attn_uv12
#include "kernels/attn/p561_core_mrow.cuh"  // P2026 attn_mrow

bool g_dec_step = false;  // attn_dec_step
// P2026's workspace area: after the decode path's partials at the longest list
constexpr size_t kMrowOff = kCtrBytes + (size_t)kDecCtas * kMaxCh * kAttnSlab * 4;

}  // namespace

bool attn_wkvb_prep(const half* kvb, int H, bf16* uk_hi, bf16* uk_lo, bf16* uv_hi, bf16* uv_lo, cudaStream_t s) {
  int* flag;
  CUDA_CHECK(cudaMallocAsync(&flag, 4, s));
  CUDA_CHECK(cudaMemsetAsync(flag, 0, 4, s));
  const long n = (long)H * 448 * kKvLora;
  k_wkvb_prep<<<int((n + 255) / 256), 256, 0, s>>>(kvb, H, uk_hi, uk_lo, uv_hi, uv_lo, flag);
  CUDA_CHECK(cudaGetLastError());
  int h = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h, flag, 4, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  CUDA_CHECK(cudaFreeAsync(flag, s));
  return h != 0;
}

bool attn_wkvb_pack12(const uint16_t* kvb, int H, AttnWkvb& w, void* (*alloc)(void* ctx, size_t bytes), void* ctx) {
  std::vector<uint16_t> bf((size_t)H * 448 * kKvLora);
  for (size_t i = 0; i < bf.size(); i++) {  // fp16 → bf16 bits, exact only
    __half_raw hr;
    hr.x = kvb[i];
    const float f = __half2float(__half(hr));
    uint32_t u;
    memcpy(&u, &f, 4);
    if (u & 0xFFFFu) return false;
    bf[i] = uint16_t(u >> 16);
  }
  struct Planes {
    std::vector<uint8_t> blk, base;
    std::vector<uint32_t> xo, xe;
  } pk[1];
  // W_UK only: attn_out read through the 12-bit copy measured slower than the bf16 base (8 serial k64 steps a CTA)
  const bool ok = p291::pack(H, kKvLora, kNope, [&](int h, int n, int k) { return bf[((size_t)h * 448 + k) * kKvLora + n]; },
                             pk[0].blk, pk[0].base, pk[0].xo, pk[0].xe);
  if (!ok) return false;
  AttnW12 out[1];
  for (int i = 0; i < 1; i++) {
    auto up = [&](const void* src, size_t n) {
      void* d = alloc(ctx, std::max<size_t>(n, 16));
      if (n) CUDA_CHECK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
      return d;
    };
    Planes& q = pk[i];
    out[i].lo = static_cast<const uint8_t*>(up(q.blk.data(), q.blk.size()));
    out[i].base = static_cast<const uint8_t*>(up(q.base.data(), q.base.size()));
    out[i].xo = static_cast<const uint32_t*>(up(q.xo.data(), q.xo.size() * 4));
    out[i].xe = static_cast<const uint32_t*>(up(q.xe.data(), q.xe.size() * 4));
  }
  w.uk12 = out[0];
  return true;
}

bool attn_wkvb_pack12_bf16(const uint16_t* kvb, int H, bool uk, int uv0, int uvn, AttnWkvb& w,
                           void* (*alloc)(void* ctx, size_t bytes), void* ctx) {
  auto up = [&](const void* src, size_t n) {
    void* d = alloc(ctx, std::max<size_t>(n, 16));
    if (n) CUDA_CHECK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
    return d;
  };
  auto upload = [&](std::vector<uint8_t>& blk, std::vector<uint8_t>& base, std::vector<uint32_t>& xo,
                    std::vector<uint32_t>& xe) {
    AttnW12 o;
    o.lo = static_cast<const uint8_t*>(up(blk.data(), blk.size()));
    o.base = static_cast<const uint8_t*>(up(base.data(), base.size()));
    o.xo = static_cast<const uint32_t*>(up(xo.data(), xo.size() * 4));
    o.xe = static_cast<const uint32_t*>(up(xe.data(), xe.size() * 4));
    return o;
  };
  std::vector<uint8_t> kb, kbase, vb, vbase;
  std::vector<uint32_t> kxo, kxe, vxo, vxe;
  if (uk && !p291::pack(H, kKvLora, kNope, [&](int h, int n, int k) { return kvb[((size_t)h * 448 + k) * kKvLora + n]; },
                        kb, kbase, kxo, kxe))
    return false;
  if (uvn > 0 && !p291::pack(uvn, kVDim, kKvLora,
                             [&](int h, int v, int n) { return kvb[((size_t)(uv0 + h) * 448 + kNope + v) * kKvLora + n]; },
                             vb, vbase, vxo, vxe))
    return false;
  if (uk) w.uk12 = upload(kb, kbase, kxo, kxe);
  if (uvn > 0) w.uv12 = upload(vb, vbase, vxo, vxe);
  return true;
}

void attn_rope_tab(const RopeTab* rt) { CUDA_CHECK(cudaMemcpyToSymbol(g_rope, &rt, sizeof rt)); }

void attn_prep(const bf16* cq, int ldcq, const bf16* wq, bf16* cq_out, int ldo, const bf16* kv, int ldkv,
               const bf16* wkv, const AttnRow* rows, int M, float theta, AttnCache c, bf16* krow, cudaStream_t s) {
  if (M <= 0) return;
  if (ldkv % 4 || (cq && ldcq % 8) || (cq_out && ldo % 8)) qlog::fail("attn", "prep: leading dims");
  if (p380::on(M))  // P380
    p380::launch(k_prep<true>, dim3(M), dim3(128), 0, s, cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows, theta, c, krow,
                 static_cast<uint8_t*>(nullptr), 0, static_cast<float*>(nullptr), static_cast<uint8_t*>(nullptr));
  else k_prep<false><<<M, 128, 0, s>>>(cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows, theta, c, krow, nullptr, 0, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

void attn_prep_q8(const bf16* cq, int ldcq, const bf16* wq, bf16* cq_out, int ldo, const bf16* kv, int ldkv,
                  const bf16* wkv, const AttnRow* rows, int M, float theta, AttnCache c, bf16* krow, uint8_t* q,
                  int ldq, float* qs, cudaStream_t s) {
  if (M <= 0) return;
  if (!cq || !cq_out || ldkv % 4 || ldcq % 8 || ldo % 8 || ldq % 8) qlog::fail("attn", "prep_q8: c_q / leading dims");
  if (p380::on(M))  // P380
    p380::launch(k_prep<true, true>, dim3(M), dim3(128), 0, s, cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows, theta, c,
                 krow, q, ldq, qs, static_cast<uint8_t*>(nullptr));
  else
    k_prep<false, true><<<M, 128, 0, s>>>(cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows, theta, c, krow, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void attn_prep_e8(const bf16* cq, int ldcq, const bf16* wq, bf16* cq_out, int ldo, const bf16* kv, int ldkv,
                  const bf16* wkv, const AttnRow* rows, int M, float theta, AttnCache c, bf16* krow, uint8_t* q,
                  int ldq, uint8_t* qs, cudaStream_t s) {
  if (M <= 0) return;
  if (!cq || !cq_out || ldkv % 4 || ldcq % 8 || ldo % 8 || ldq % 128) qlog::fail("attn", "prep_e8: c_q / leading dims");
  if (p380::on(M))  // P380
    p380::launch(k_prep<true, false, true>, dim3(M), dim3(128), 0, s, cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows,
                 theta, c, krow, q, ldq, static_cast<float*>(nullptr), qs);
  else
    k_prep<false, false, true><<<M, 128, 0, s>>>(cq, ldcq, wq, cq_out, ldo, kv, ldkv, wkv, rows, theta, c, krow, q, ldq,
                                                 nullptr, qs);
  CUDA_CHECK(cudaGetLastError());
}

void attn_q_absorb(const bf16* q, const AttnWkvb& w, const AttnRow* rows, int M, float theta, bf16* q576,
                   cudaStream_t s) {
  if (M <= 0) return;
  const int H = w.heads;
  const long xm = (long)H * kQkDim, ym = (long)H * kKvRow;
  if (patch::on(patch::attn_kvb12) && w.uk12.lo && !w.uk_lo && M <= 64 && p380::on(M)) {  // P2023 (+ P380's launch)
    auto k = M <= 16 ? p291::k_bmm12<16, 3, 3, true> : p291::k_bmm12<64, 3, 3, true>;
    p380::launch(k, dim3(H, kKvLora / 64 + 1, 1), dim3(128), 0, s, q, xm, long(kQkDim), w.uk12, int(kKvLora), int(kNope),
                 M, q576, ym, long(kKvRow), rows, theta);
  } else if (patch::on(patch::attn_kvb12) && w.uk12.lo && !w.uk_lo && M <= 64) {  // P2023
    if (M <= 16)
      p291::k_bmm12<16, 3, 3><<<dim3(H, kKvLora / 64 + 1, 1), 128, 0, s>>>(q, xm, kQkDim, w.uk12, kKvLora, kNope, M, q576,
                                                                     ym, kKvRow, rows, theta);
    else
      p291::k_bmm12<64, 3, 3><<<dim3(H, kKvLora / 64 + 1, 1), 128, 0, s>>>(q, xm, kQkDim, w.uk12, kKvLora, kNope, M, q576,
                                                                     ym, kKvRow, rows, theta);
  } else if (p380::on(M)) {  // P380
    auto k = M <= 16 ? k_bmm<16, 0, true> : k_bmm<64, 0, true>;
    p380::launch(k, dim3(H, kKvLora / 64 + 1, 1), dim3(128), 0, s, q, xm, kQkDim, w.uk_hi, w.uk_lo, kKvLora, kNope, M,
                 q576, ym, kKvRow, nullptr, 0, rows, theta);
  } else if (M <= 16)
    k_bmm<16, 0><<<dim3(H, kKvLora / 64 + 1, 1), 128, 0, s>>>(q, xm, kQkDim, w.uk_hi, w.uk_lo, kKvLora, kNope, M, q576,
                                                             ym, kKvRow, nullptr, 0, rows, theta);
  else
    k_bmm<64, 0><<<dim3(H, kKvLora / 64 + 1, cdiv(M, 64)), 128, 0, s>>>(q, xm, kQkDim, w.uk_hi, w.uk_lo, kKvLora, kNope,
                                                                        M, q576, ym, kKvRow, nullptr, 0, rows, theta);
  CUDA_CHECK(cudaGetLastError());
}

void attn_dec_step(bool on) { g_dec_step = on; }

size_t attn_core_ws_bytes(int M, int nh, int ld) {
  (void)M;
  const int nch = cdiv(ld > 0 ? ld : kWindow, kAttnChunk);
  const size_t b = kCtrBytes + (size_t)kDecCtas * nch * kAttnSlab * 4;
  // P2026's area at the longest list's offset — whatever the patch's state now: it may be switched on after the
  // workspace was allocated (HY41_PATCHES-like toggles at run time), and its kernels write there unchecked
  if (ld < kAttnMaxList) return b;
  return kMrowOff + p561::ws_bytes(nh, ld);
}

void attn_core(const bf16* q576, int H, int h0, int nh, const float* sink, const int* list, int ld, const bf16* krow,
               const AttnRow* rows, int M, AttnCache c, bf16* o, float* o32, float* part, void* ws, cudaStream_t s,
               bool exact_p) {
  if (M <= 0) return;
  if (nh % kNH || h0 + nh > H) qlog::fail("attn", "core: heads %d + %d of %d", h0, nh, H);
  if (list && (ld <= 0 || ld > kAttnMaxList)) qlog::fail("attn", "core: list width %d", ld);
  if (!list && (c.ring < kWindow || !krow)) qlog::fail("attn", "core: SWA needs a ring ≥ 512 and the step rows");
  CoreP P;
  P.q = q576, P.H = H, P.h0 = h0, P.nhs = nh / kNH, P.sink = sink, P.list = list, P.ld = list ? ld : kWindow;
  P.nch = cdiv(P.ld, kAttnChunk), P.krow = krow, P.rows = rows, P.c = c, P.o = o, P.o32 = o32, P.part = part, P.M = M;
  P.ctr = static_cast<int*>(ws);
  P.wsp = reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + kCtrBytes);
  P.kp0 = 0, P.peer = nullptr, P.cnt = nullptr, P.poff = nullptr, P.items = nullptr, P.nitems = 0;
  const int smem = int(sizeof(CoreSmem));
  static bool attr = false;
  if (!attr) {
    if (smem > smem_max()) qlog::fail("attn", "core: %d B of shared memory > %d", smem, smem_max());
    CUDA_CHECK(cudaFuncSetAttribute(k_core<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaFuncSetAttribute(k_core<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaFuncSetAttribute(k_core<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaFuncSetAttribute(k_core<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  const int rs = M * P.nhs;
  // decode bits: a decode / verify step's rows (P4979 prompt_pf: by row kind, at any M — a prompt row takes the prefill
  // rule at any M); P4979 off: also any call of ≤ 64 rows (the 12-25 shape rule)
  const bool dec = g_dec_step || (M <= 64 && !patch::on(patch::prompt_pf));
  if (!dec && patch::on(patch::attn_pf3) && p520::run(P, rs, exact_p, s)) {  // P2025 (prefill rule), any M
  } else if (dec && ws && patch::on(patch::attn_mrow) && M <= 128 &&  // P2026
             p561::run(P, exact_p, reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + kMrowOff), s)) {
  } else if (rs < kDecCtas) {
    if (!ws) qlog::fail("attn", "core: no workspace");
    if (patch::on(patch::attn_dec) && p290::run(P, rs, exact_p, s)) {
    } else if (exact_p) k_core<true, true><<<rs * P.nch, kT, smem, s>>>(P);
    else k_core<true, false><<<rs * P.nch, kT, smem, s>>>(P);
  } else if (!(patch::on(patch::attn_pf2) && p280::run(P, rs, exact_p, s)) &&
             !(patch::on(patch::attn_core_pf) && p184::run(P, rs, exact_p, s))) {
    if (exact_p) k_core<false, true><<<rs, kT, smem, s>>>(P);
    else k_core<false, false><<<rs, kT, smem, s>>>(P);
  }
  CUDA_CHECK(cudaGetLastError());
}

// P4803 dsa_hsplit: item it = rows 3·it … 3·it + 2 → the union of their lists (each ascending, −1 after): a stable merge
// (each entry at i + Σ_{j<k} #(L_j ≤ x) + Σ_{j>k} #(L_j < x)), then the first of each run of equal positions kept with
// the run's masks OR'ed, by an exclusive scan — ascending distinct positions with bit 29 + k = row k lists it
constexpr int kUniThr = 512, kUniSmem = (3 * 2048 + kUniLd + 64) * 4;
__global__ void __launch_bounds__(kUniThr) k_union(const int* __restrict__ list, int ld, int M, int* __restrict__ uni,
                                                   const int* __restrict__ items = nullptr) {
  extern __shared__ int su[];
  int* L = su;                  // [3][2048]
  int* mv = su + 3 * 2048;      // [kUniLd] merged entries (position | 1 << (29 + k))
  int* sc = mv + kUniLd;        // [32] warp totals, [32 + k] the counts
  const int it = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int k = 0; k < 3; k++) {
    const int r = items ? (k < 2 ? __ldg(items + 2 * it + k) : -1) : 3 * it + k;  // (P4898: the item table's pair)
    for (int i = tid; i < 2048; i += kUniThr)
      L[k * 2048 + i] = r >= 0 && r < M && i < ld ? __ldg(list + (size_t)r * ld + i) : -1;
  }
  __syncthreads();
  if (tid < 3) {
    int lo = 0, hi = ld;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (L[tid * 2048 + mid] >= 0) lo = mid + 1;
      else hi = mid;
    }
    sc[32 + tid] = lo;
  }
  __syncthreads();
  const int n0 = sc[32], n1 = sc[33], n2 = sc[34], N = n0 + n1 + n2;
  for (int k = 0; k < 3; k++) {
    const int nk = k == 0 ? n0 : k == 1 ? n1 : n2;
    for (int i = tid; i < nk; i += kUniThr) {
      const int x = L[k * 2048 + i];
      int pos = i;
      for (int j = 0; j < 3; j++) {
        if (j == k) continue;
        const int* Lj = L + j * 2048;
        int lo = 0, hi = j == 0 ? n0 : j == 1 ? n1 : n2;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if (j < k ? Lj[mid] <= x : Lj[mid] < x) lo = mid + 1;
          else hi = mid;
        }
        pos += lo;
      }
      mv[pos] = x | int(1u << (29 + k));
    }
  }
  __syncthreads();
  const int E = (N + kUniThr - 1) / kUniThr, a0 = min(N, tid * E), a1 = min(N, a0 + E);
  int c = 0;
  for (int i = a0; i < a1; i++) c += i == 0 || (mv[i] & kUniPos) != (mv[i - 1] & kUniPos);
  int x = c;  // inclusive warp scan, then the warps' totals
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  if (lane == 31) sc[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < kUniThr / 32 ? sc[lane] : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, d);
      if (lane >= d) w += y;
    }
    if (lane < kUniThr / 32) sc[lane] = w;
  }
  __syncthreads();
  int off = x - c + (warp ? sc[warp - 1] : 0);
  int* out = uni + (size_t)it * kUniRec;
  for (int i = a0; i < a1; i++) {
    const int v = mv[i] & kUniPos;
    if (i > 0 && (mv[i - 1] & kUniPos) == v) continue;
    unsigned msk = unsigned(mv[i]) & ~unsigned(kUniPos);
    if (i + 1 < N && (mv[i + 1] & kUniPos) == v) msk |= unsigned(mv[i + 1]) & ~unsigned(kUniPos);
    if (i + 2 < N && (mv[i + 2] & kUniPos) == v) msk |= unsigned(mv[i + 2]) & ~unsigned(kUniPos);
    out[off++] = int(unsigned(v) | msk);
  }
  if (tid == kUniThr - 1) out[kUniLd] = sc[kUniThr / 32 - 1];
}
// P4968 hs_rows: cnt[r] = the valid entries of list row r (a prefix: ascending, −1 after) — one warp a row
__global__ void k_count(const int* __restrict__ list, int ld, int M, int* __restrict__ cnt) {
  const int w = int((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
  if (w >= M) return;
  const int* L = list + (size_t)w * ld;
  int n = 0;
  for (int i = lane; i < ld; i += 32) n += __ldg(L + i) >= 0;
#pragma unroll
  for (int d = 16; d; d >>= 1) n += __shfl_xor_sync(0xffffffffu, n, d);
  if (lane == 0) cnt[w] = n;
}
size_t attn_core_hs_ws(int M) { return (size_t)cdiv(M, 3) * kUniRec * 4; }
void attn_core_hs(const bf16* q576, int H, int h0, const float* sink, const int* list, int ld, const bf16* krow, int kp0,
                  const bf16* peer, const AttnRow* rows, int M, AttnCache c, bf16* o, int* ws, cudaStream_t s,
                  bool exact_p, const long* poff, const int* items, int nitems) {
  if (M <= 0 || (items && nitems <= 0)) return;
  if (h0 + kNH > H || !list || ld <= 0 || ld > 2048 || !krow || c.ring || c.split != 2)
    qlog::fail("attn", "core_hs: heads %d of %d, list width %d, ring %d split %d", h0, H, ld, c.ring, c.split);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_union, cudaFuncAttributeMaxDynamicSharedMemorySize, kUniSmem));
    attr = true;
  }
  // P4898 (items): the union of each item's pair; P4968: each row its own key stream (no union); else three adjacent rows
  const bool pr = !items && patch::on(patch::hs_rows);
  if (pr) k_count<<<cdiv(M * 32, 256), 256, 0, s>>>(list, ld, M, ws);
  else if (items) k_union<<<nitems, kUniThr, kUniSmem, s>>>(list, ld, M, ws, items);
  else k_union<<<cdiv(M, 3), kUniThr, kUniSmem, s>>>(list, ld, M, ws);
#ifdef HY41_PFPROBE
  if (p2043::probe_arm() == 18) return;  // (probe: k_union alone)
#endif
  CoreP P;
  P.q = q576, P.H = H, P.h0 = h0, P.nhs = 1, P.sink = sink, P.list = pr ? list : ws, P.ld = pr ? ld : kUniLd, P.nch = 1;
  P.krow = krow, P.rows = rows, P.c = c, P.o = o, P.o32 = nullptr, P.part = nullptr, P.M = M;
  P.ctr = nullptr, P.wsp = nullptr, P.kp0 = kp0, P.peer = peer, P.cnt = pr ? ws : nullptr, P.poff = poff;
  P.items = items, P.nitems = nitems;
  if (!pr && !items && (kp0 < 0 || poff)) qlog::fail("attn", "core_hs: several sequences need P4898 / P4968");
  if (!p2043::run_hs(P, exact_p, s)) qlog::fail("attn", "core_hs: shared memory short");
  CUDA_CHECK(cudaGetLastError());
}

void attn_merge2(const float* pa, const float* pb, const float* sink, int M, bf16* o, float* o32, cudaStream_t s) {
  if (M <= 0) return;
  if (p380::on(M)) p380::launch(k_merge2<true>, dim3(M, 8), dim3(256), 0, s, pa, pb, sink, o, o32);
  else k_merge2<false><<<dim3(M, 8), 256, 0, s>>>(pa, pb, sink, o, o32);
  CUDA_CHECK(cudaGetLastError());
}

void attn_out(const bf16* o, const AttnWkvb& w, const bf16* gate, int ldg, int M, bf16* y, int ldy, cudaStream_t s) {
  if (M <= 0) return;
  const int H = w.heads;
  const long xm = (long)H * kKvLora;
  if (patch::on(patch::attn_uv12) && w.uv12.lo && !w.uv_lo && M <= 64) {  // P2060
    const dim3 gr(H, kVDim / p2060::kRows, 1);
    const float* nf = nullptr;
    if (p380::on(M))
      p380::launch(M <= 16 ? p2060::k_uv12<16, 0, true> : p2060::k_uv12<64, 0, true>, gr, dim3(128), 0, s, o, xm, nf, nf,
                   nf, w.uv12, M, y, long(ldy), gate, long(ldg));
    else if (M <= 16)
      p2060::k_uv12<16, 0, false><<<gr, 128, 0, s>>>(o, xm, nullptr, nullptr, nullptr, w.uv12, M, y, ldy, gate, ldg);
    else
      p2060::k_uv12<64, 0, false><<<gr, 128, 0, s>>>(o, xm, nullptr, nullptr, nullptr, w.uv12, M, y, ldy, gate, ldg);
  } else if (p380::on(M)) {  // P380
    auto k = M <= 16 ? k_bmm<16, 1, true> : k_bmm<64, 1, true>;
    p380::launch(k, dim3(H, kVDim / 64, 1), dim3(128), 0, s, o, xm, kKvLora, w.uv_hi, w.uv_lo, kVDim, kKvLora, M, y,
                 ldy, kVDim, gate, ldg, nullptr, 0.f);
  } else if (M <= 16)
    k_bmm<16, 1><<<dim3(H, kVDim / 64, 1), 128, 0, s>>>(o, xm, kKvLora, w.uv_hi, w.uv_lo, kVDim, kKvLora, M, y, ldy,
                                                        kVDim, gate, ldg, nullptr, 0.f);
  else
    k_bmm<64, 1><<<dim3(H, kVDim / 64, cdiv(M, 64)), 128, 0, s>>>(o, xm, kKvLora, w.uv_hi, w.uv_lo, kVDim, kKvLora, M,
                                                                  y, ldy, kVDim, gate, ldg, nullptr, 0.f);
  CUDA_CHECK(cudaGetLastError());
}

int q_fused_sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}
void attn_q_fused(const uint8_t* qbw, const uint8_t* qbs, const uint8_t* xq, const uint8_t* xs, int ld, int M,
                  const AttnWkvb& w, const AttnRow* rows, float theta, bf16* q576, cudaStream_t s, int h0, int nh) {
  if (M <= 0) return;
  if (w.uk_lo || !w.uk_hi || ld % 128 || ld < kQLora) qlog::fail("attn", "q_fused: W_UK lo half / activation stride %d", ld);
  if (nh <= 0) h0 = 0, nh = w.heads;
  if (h0 < 0 || h0 + nh > w.heads) qlog::fail("attn", "q_fused: heads %d + %d of %d", h0, nh, w.heads);
  constexpr int GW = 4, AW = 8;
  const int ntiles = nh * cdiv(M, qf::BM);
  const auto go = [&](auto ko) {
    constexpr int KO = decltype(ko)::value;
    static bool attr = false;  // (one an instance)
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_q_fused<GW, AW, KO>, cudaFuncAttributeMaxDynamicSharedMemorySize, qf::SMEM));
      attr = true;
    }
    k_q_fused<GW, AW, KO><<<std::min(ntiles, pf_sms(q_fused_sms(), M)), 32 * (GW + AW), qf::SMEM, s>>>(
        qbw, qbs, xq, xs, ld, M, w.uk_hi, rows, theta, q576, w.heads, h0, nh);
  };
#ifdef HY41_QPROBE
  const char* e = getenv("HY41_QPROBE_KO");
  switch (e ? atoi(e) : 0) {
    case 1: go(std::integral_constant<int, 1>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    case 3: go(std::integral_constant<int, 3>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 8: go(std::integral_constant<int, 8>{}); break;
    case 16: go(std::integral_constant<int, 16>{}); break;
    default: go(std::integral_constant<int, 0>{});
  }
#else
  go(std::integral_constant<int, 0>{});
#endif
  CUDA_CHECK(cudaGetLastError());
}

void attn_out_q(const bf16* o, const AttnWkvb& w, const bf16* gate, int ldg, int M, uint8_t* q, int ldq, uint8_t* qs,
                cudaStream_t s) {
  if (M <= 0) return;
  const int H = w.heads;
  if (w.uv_lo || ldq % 128 || ldq < H * kVDim || ldg % 2) qlog::fail("attn", "out_q: W_UV lo half / ldq %d for %d heads", ldq, H);
  const long xm = (long)H * kKvLora;
  if (H >= 32 && patch::on(patch::out_gpre))  // P4802 (the SWA layers' 32-head calls; 16 heads measured slower)
    k_out_q<64, true><<<dim3(H, kVDim / 128, cdiv(M, 64)), 256, 0, s>>>(o, xm, w.uv_hi, M, gate, ldg, q, ldq, qs);
  else
    k_out_q<64><<<dim3(H, kVDim / 128, cdiv(M, 64)), 256, 0, s>>>(o, xm, w.uv_hi, M, gate, ldg, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void attn_out_merge(const float* pa, const float* pb, const float* sink, const AttnWkvb& w, const bf16* gate, int ldg,
                    int M, bf16* y, int ldy, cudaStream_t s) {
  if (M <= 0) return;
  if (w.heads != kNH || w.uv_lo) qlog::fail("attn", "out_merge: one 16-head set, no W_UV lo copy");
  const int H = w.heads;
  if (patch::on(patch::attn_uv12) && w.uv12.lo && M <= 64) {  // P2060
    const dim3 gr(H, kVDim / p2060::kRows, cdiv(M, M <= 16 ? 16 : 64));
    const bf16* nx = nullptr;
    if (p380::on(M))
      p380::launch(M <= 16 ? p2060::k_uv12<16, 1, true> : p2060::k_uv12<64, 1, true>, gr, dim3(128), 0, s, nx, 0L, pa, pb,
                   sink, w.uv12, M, y, long(ldy), gate, long(ldg));
    else if (M <= 16)
      p2060::k_uv12<16, 1, false><<<gr, 128, 0, s>>>(nullptr, 0, pa, pb, sink, w.uv12, M, y, ldy, gate, ldg);
    else
      p2060::k_uv12<64, 1, false><<<gr, 128, 0, s>>>(nullptr, 0, pa, pb, sink, w.uv12, M, y, ldy, gate, ldg);
  } else if (p380::on(M)) {  // P380
    auto k = M <= 16 ? k_out_mg<16, true> : k_out_mg<64, true>;
    p380::launch(k, dim3(H, kVDim / 64, cdiv(M, M <= 16 ? 16 : 64)), dim3(128), 0, s, pa, pb, sink, w.uv_hi, M, y,
                 long(ldy), gate, long(ldg));
  } else if (M <= 16) {
    k_out_mg<16><<<dim3(H, kVDim / 64, 1), 128, 0, s>>>(pa, pb, sink, w.uv_hi, M, y, ldy, gate, ldg);
  } else {
    k_out_mg<64><<<dim3(H, kVDim / 64, cdiv(M, 64)), 128, 0, s>>>(pa, pb, sink, w.uv_hi, M, y, ldy, gate, ldg);
  }
  CUDA_CHECK(cudaGetLastError());
}

void attn_ring_store(const bf16* krow, const AttnRow* rows, int M, AttnCache c, cudaStream_t s) {
  if (M <= 0) return;
  if (p380::on(M)) p380::launch(k_ring_store<true>, dim3(M), dim3(kKvRow * 2 / 16), 0, s, krow, rows, c);
  else k_ring_store<false><<<M, kKvRow * 2 / 16, 0, s>>>(krow, rows, c);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy41
