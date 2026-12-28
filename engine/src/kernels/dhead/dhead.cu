// dhead.cu — DFly2.1 drafting kernels (contract: dhead.h).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "core/log.h"
#include "kernels/dhead/dhead.h"
#include "kernels/gemm/gemm_i4.cuh"

namespace PLUS_NS {
namespace {
constexpr int kT = 256;

__global__ void k_lists(const int* __restrict__ sel, int nsel, int layer, const int* __restrict__ slot,
                        const int* __restrict__ anchor, int Q, int* __restrict__ list, int ld) {
  if (layer < 0) layer = blockIdx.y, list += size_t(blockIdx.y) * gridDim.x * ld;  // (P3216: every layer, one launch)
  const int row = blockIdx.x, b = row / Q, j = row - b * Q, a = anchor[b];
  const int* sr = sel + (size_t(slot[b]) * nsel + layer) * kDfSel;
  int* out = list + size_t(row) * ld;
  for (int i = threadIdx.x; i < ld; i += blockDim.x) {
    int v = -1;
    if (i < kDfSel) {
      v = sr[i];
      if (v >= a) v = -1;
    } else if (i <= kDfSel + j) {
      v = a + (i - kDfSel);
    }
    out[i] = v;
  }
}

__global__ void k_scale(const bf16* __restrict__ x, size_t n, const bf16* __restrict__ sc, bf16* __restrict__ y) {
  const float s = __bfloat162float(sc[0]);
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    y[i] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[i]), s));
}

// 4 values a thread: L / D as 8-byte loads, out as one float4
__global__ void k_lcadd(const bf16* __restrict__ L, const bf16* __restrict__ D, int V4, float* __restrict__ out,
                        long ldo) {
  const int b = blockIdx.y;
  const uint2* l = reinterpret_cast<const uint2*>(L + size_t(b) * V4 * 4);
  const uint2* d = reinterpret_cast<const uint2*>(D + size_t(b) * V4 * 4);
  float4* o = reinterpret_cast<float4*>(out + size_t(b) * ldo);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V4; i += gridDim.x * blockDim.x) {
    const uint2 lu = l[i], du = d[i];
    const bf16* lv = reinterpret_cast<const bf16*>(&lu);
    const bf16* dv = reinterpret_cast<const bf16*>(&du);
    float r[4];
#pragma unroll
    for (int c = 0; c < 4; c++)
      r[c] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(__bfloat162float(lv[c]), __bfloat162float(dv[c]))));
    o[i] = make_float4(r[0], r[1], r[2], r[3]);
  }
}

// one warp a row
__global__ void __launch_bounds__(128) k_conf(const bf16* __restrict__ H, const int* __restrict__ hrow,
                                              const bf16* __restrict__ low, const bf16* __restrict__ w,
                                              const bf16* __restrict__ bias, int R, float* __restrict__ out) {
  const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= R) return;
  const bf16* h = H + size_t(hrow[r]) * (kConfIn - kLcRank);
  const bf16* lo = low + size_t(r) * kLcRank;
  float acc = 0.f;
  for (int i = lane; i < kConfIn - kLcRank; i += 32)
    acc = __fmaf_rn(__bfloat162float(h[i]), __bfloat162float(w[i]), acc);
  for (int i = lane; i < kLcRank; i += 32)
    acc = __fmaf_rn(__bfloat162float(lo[i]), __bfloat162float(w[kConfIn - kLcRank + i]), acc);
  for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
  if (lane == 0) out[r] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(acc, __bfloat162float(bias[0]))));
}

__global__ void k_qrows(const float4* __restrict__ lg, int V4, const int* __restrict__ slot, int step, int nd,
                        float4* __restrict__ qs) {
  const int b = blockIdx.y;
  const float4* src = lg + size_t(b) * V4;
  float4* dst = qs + (size_t(slot[b]) * nd + step) * V4;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < V4; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

unsigned blocks_of(size_t n) { return unsigned(std::min<size_t>((n + kT - 1) / kT, 4096)); }
}  // namespace

void dhead_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int Q, int* list,
                 int ld, cudaStream_t s) {
  if (B <= 0) return;
  if (Q < 1 || ld < kDfSel + Q) qlog::fail("dhead", "lists: Q %d, ld %d", Q, ld);
  k_lists<<<B * Q, kT, 0, s>>>(sel, nsel, layer, slot, anchor, Q, list, ld);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_lists_all(const int* sel, int nsel, int nl, const int* slot, const int* anchor, int B, int Q, int* list,
                     int ld, cudaStream_t s) {
  if (B <= 0 || nl <= 0) return;
  if (ld < kDfSel + Q) qlog::fail("dhead", "lists_all: ld %d < %d", ld, kDfSel + Q);
  k_lists<<<dim3(B * Q, nl), 256, 0, s>>>(sel, nsel, -1, slot, anchor, Q, list, ld);
  CUDA_CHECK(cudaGetLastError());
}

// k_gate_add's op (kernels/misc gate_add: d = bf16(d + bf16(g · f))) for 3 gates on rows j = 0, 1, 2 of each block
__global__ void k_gate_add3(bf16* x, long ldx, const bf16* __restrict__ g0, const bf16* __restrict__ g1,
                            const bf16* __restrict__ g2, const bf16* __restrict__ f, long ldf, int n) {
  const int m = blockIdx.y, j = blockIdx.z;
  const bf16* g = j == 0 ? g0 : j == 1 ? g1 : g2;
  bf16* xr = x + size_t(j) * n + size_t(m) * ldx;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const float gf = __bfloat162float(__float2bfloat16_rn(
        __fmul_rn(__bfloat162float(g[i]), __bfloat162float(f[size_t(m) * ldf + i]))));
    xr[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(xr[i]), gf));
  }
}
void dhead_gate_add3(bf16* x, long ldx, const bf16* g0, const bf16* g1, const bf16* g2, const bf16* f, long ldf, int M,
                     int n, cudaStream_t s) {
  if (M <= 0) return;
  k_gate_add3<<<dim3((n + kT - 1) / kT, M, 3), kT, 0, s>>>(x, ldx, g0, g1, g2, f, ldf, n);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_scale(const bf16* x, size_t n, const bf16* scale, bf16* y, cudaStream_t s) {
  if (!n) return;
  k_scale<<<blocks_of(n), kT, 0, s>>>(x, n, scale, y);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_lcadd(const bf16* L, const bf16* D, int B, int V, float* out, long ldo, cudaStream_t s) {
  if (B <= 0) return;
  if (V % 4 || ldo % 4) qlog::fail("dhead", "lcadd: V %d, ldo %ld (multiples of 4)", V, ldo);
  k_lcadd<<<dim3(std::max(1, std::min(64, V / 4 / kT + 1)), B), kT, 0, s>>>(L, D, V / 4, out, ldo);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_conf(const bf16* H, const int* hrow, const bf16* low, const bf16* w, const bf16* bias, int R, float* out,
                cudaStream_t s) {
  if (R <= 0) return;
  k_conf<<<(R + 3) / 4, 128, 0, s>>>(H, hrow, low, w, bias, R, out);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_qrows(const float* lg, int B, int V, const int* slot, int step, int nd, float* qs, cudaStream_t s) {
  if (B <= 0) return;
  if (V % 4) qlog::fail("dhead", "qrows: V %d (multiple of 4)", V);
  k_qrows<<<dim3(32, B), kT, 0, s>>>(reinterpret_cast<const float4*>(lg), V / 4, slot, step, nd,
                                     reinterpret_cast<float4*>(qs));
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3211 / P3212: the activation quantized in its producer (dlin_act = gemm_i4 act() = fmt_int4_a8 act_tok) --
namespace {
namespace x4q = expert::int4a8;
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" :::); }
// fmax over a CTA's threads (blockDim a multiple of 32): exact in any order
__device__ __forceinline__ float block_max(float v, float* red) {
  v = gk::warp_max(v);
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) red[w] = v;
  __syncthreads();
  float m = 0.f;
  for (int i = 0; i < nw; i++) m = fmaxf(m, red[i]);
  return m;
}
// act_tok's code (bf16 rows, a warp a row) with a PDL trigger at entry — the same bytes
__global__ void __launch_bounds__(128) k_act_q8(const bf16* __restrict__ x, int ldx, int M, int K,
                                                uint8_t* __restrict__ q, int ldq, float* __restrict__ s) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= M) return;
  const bf16* xr = x + size_t(r) * ldx;
  float amax = 0.f;
  for (int k = 2 * lane; k < K; k += 64)
    amax = fmaxf(amax, fmaxf(fabsf(x4q::ld_f(xr + k)), fabsf(x4q::ld_f(xr + k + 1))));
  amax = gk::warp_max(amax);
  const float sc = x4q::tok_scale(amax), m = x4q::tok_mult(sc);
  uint8_t* qr = q + size_t(r) * ldq;
  for (int k = 2 * lane; k < K; k += 64)
    *reinterpret_cast<uint16_t*>(qr + k) = uint16_t(x4q::tok_q2(x4q::ld_f(xr + k), x4q::ld_f(xr + k + 1), m));
  if (lane == 0) s[r] = sc;
}
// silu(g) ⊙ u (kernels/misc k_silu_mul's ops, bf16 out) of a row, quantized as act_tok (the row's values computed
// twice: amax, then the codes); a CTA a row
__device__ __forceinline__ float silu_mul1(const bf16* g, const bf16* u, int i) {
  const float x = __bfloat162float(g[i]);
  const float sl = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(x, __fadd_rn(1.f, expf(-x)))));
  return __bfloat162float(__float2bfloat16_rn(__fmul_rn(sl, __bfloat162float(u[i]))));
}
__global__ void __launch_bounds__(256) k_silu_q8(const bf16* __restrict__ g, const bf16* __restrict__ u, int n,
                                                 uint8_t* __restrict__ q, int ldq, float* __restrict__ s) {
  pdl_trigger();
  __shared__ float red[8];
  const int r = blockIdx.x;
  const bf16 *gr = g + size_t(r) * n, *ur = u + size_t(r) * n;
  float amax = 0.f;
  for (int i = 2 * threadIdx.x; i < n; i += 2 * blockDim.x)
    amax = fmaxf(amax, fmaxf(fabsf(silu_mul1(gr, ur, i)), fabsf(silu_mul1(gr, ur, i + 1))));
  amax = block_max(amax, red);
  const float sc = x4q::tok_scale(amax), m = x4q::tok_mult(sc);
  uint8_t* qr = q + size_t(r) * ldq;
  for (int i = 2 * threadIdx.x; i < n; i += 2 * blockDim.x)
    *reinterpret_cast<uint16_t*>(qr + i) = uint16_t(x4q::tok_q2(silu_mul1(gr, ur, i), silu_mul1(gr, ur, i + 1), m));
  if (threadIdx.x == 0) s[r] = sc;
}
// y = bf16(x · scale[0]) (k_scale's op) of a row, written and quantized as act_tok; a warp a row, n ≤ 256
__global__ void __launch_bounds__(128) k_scale_q8(const bf16* __restrict__ x, int B, int n, const bf16* __restrict__ sc,
                                                  bf16* __restrict__ y, uint8_t* __restrict__ q, int ldq,
                                                  float* __restrict__ s) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (r >= B) return;
  const float f = __bfloat162float(sc[0]);
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int k = 2 * lane + 64 * j;
    if (k < n) {
      for (int e = 0; e < 2; e++) {
        const bf16 h = __float2bfloat16_rn(__fmul_rn(__bfloat162float(x[size_t(r) * n + k + e]), f));
        y[size_t(r) * n + k + e] = h;
        v[2 * j + e] = __bfloat162float(h);
      }
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
  }
  amax = gk::warp_max(amax);
  const float scl = x4q::tok_scale(amax), m = x4q::tok_mult(scl);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int k = 2 * lane + 64 * j;
    if (k < n) *reinterpret_cast<uint16_t*>(q + size_t(r) * ldq + k) = uint16_t(x4q::tok_q2(v[2 * j], v[2 * j + 1], m));
  }
  if (lane == 0) s[r] = scl;
}
}  // namespace

void dhead_silu_q8(const bf16* g, const bf16* u, int M, int n, uint8_t* q, int ldq, float* qs, cudaStream_t s) {
  if (M <= 0) return;
  if (n % 2 || ldq % 2) qlog::fail("dhead", "silu_q8: n %d, ldq %d (even)", n, ldq);
  k_silu_q8<<<M, 256, 0, s>>>(g, u, n, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void dhead_scale_q8(const bf16* x, int B, int n, const bf16* scale, bf16* y, uint8_t* q, int ldq, float* qs,
                    cudaStream_t s) {
  if (B <= 0) return;
  if (n % 2 || n > 256 || ldq % 2) qlog::fail("dhead", "scale_q8: n %d (even, ≤ 256), ldq %d", n, ldq);
  k_scale_q8<<<(B + 3) / 4, 128, 0, s>>>(x, B, n, scale, y, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

// ---- INT4 g128 W4A8 linears (gemm_i4) -------------------------------------------------------------------------------
DLin dlin_make(const uint8_t* codes, const uint16_t* scales, int n, int k, cudaStream_t s) {
  expert::int4a8::Src m;
  m.w = codes, m.s = scales, m.ldw = k / 2, m.lds = k / 128;
  const gk::i4::Lin L = gk::i4::make(m, n, k, s);
  DLin d;
  d.n = L.n, d.k = L.k, d.npairs = L.npairs, d.nsc = L.nsc, d.w = L.w;
  return d;
}

void dlin_free(DLin& L) {
  if (L.w) cudaFree(L.w);
  L = DLin{};
}

void dlin_act(const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, float* sc, cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  if (pdl) k_act_q8<<<(M + 3) / 4, 128, 0, s>>>(x, ldx, M, k, q, ldq, sc);
  else gk::i4::act(x, ldx, M, k, q, ldq, sc, s);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
gk::i4::Lin i4lin(const DLin& L) {
  gk::i4::Lin l;
  l.n = L.n, l.k = L.k, l.npairs = L.npairs, l.nsc = L.nsc, l.w = L.w;
  return l;
}
}  // namespace

void dlin_gemm_at(const DLin& A, const DLin* B, const uint8_t* q, const float* sc, int ldq, int M, bf16* ya, int lda,
                  bf16* yb, int ldb, int S, int D, int NT, cudaStream_t s, bool pdl) {
  if (M <= 0) return;
  gk::i4::ActRows x;
  x.q = q, x.s = sc, x.ld = ldq;
  if (S < 0 || M > 128) {
    gk::i4::gemm(M <= 128 ? 0 : 1, i4lin(A), x, M, ya, lda, gk::i4::kBf16, s);
    if (B) gk::i4::gemm(M <= 128 ? 0 : 1, i4lin(*B), x, M, yb, ldb, gk::i4::kBf16, s);
  } else {
    const gk::i4::Lin lb = B ? i4lin(*B) : gk::i4::Lin{};
    gk::i4::Dec2 c;
    c.S = S, c.D = D, c.NT = NT, c.pdl = pdl;
    if (S >= 100) c.S = 100 - S;  // (tests: S 102 / 104 / 108 = dec3, 2 / 4 / 8 warps)
    gk::i4::gemm_dec2(i4lin(A), B ? &lb : nullptr, x, M, ya, lda, yb, ldb, s, c);
  }
  CUDA_CHECK(cudaGetLastError());
}

// (P3212 above 16 rows: the layer chain at 28 rows −5–6 %, at 7 rows none / slower — test_dfly_dhead chain 12-26)
void dlin_gemm(const DLin& L, const uint8_t* q, const float* sc, int ldq, int M, bf16* y, int ldy, cudaStream_t s,
               bool dec2, bool pdl) {
  dlin_gemm_at(L, nullptr, q, sc, ldq, M, y, ldy, nullptr, 0, dec2 ? 0 : -1, 0, 0, s, pdl && M > 16);
}

void dlin_gemm2(const DLin& A, const DLin& B, const uint8_t* q, const float* sc, int ldq, int M, bf16* ya, int lda,
                bf16* yb, int ldb, cudaStream_t s, bool dec2, bool pdl) {
  dlin_gemm_at(A, &B, q, sc, ldq, M, ya, lda, yb, ldb, dec2 ? 0 : -1, 0, 0, s, pdl && M > 16);
}

void dlin_gemm2x(const DLin& A, const uint8_t* qa, const float* sa, int ldqa, const DLin& B, const uint8_t* qb,
                 const float* sb, int ldqb, int M, bf16* ya, int lda, bf16* yb, int ldb, cudaStream_t s, bool dec2,
                 bool pdl) {
  if (M <= 0) return;
  if (!dec2 || M > 128) {
    dlin_gemm(A, qa, sa, ldqa, M, ya, lda, s, dec2, pdl);
    dlin_gemm(B, qb, sb, ldqb, M, yb, ldb, s, dec2, pdl);
    return;
  }
  gk::i4::ActRows xa, xb;
  xa.q = qa, xa.s = sa, xa.ld = ldqa;
  xb.q = qb, xb.s = sb, xb.ld = ldqb;
  const gk::i4::Lin lb = i4lin(B);
  gk::i4::Dec2 c;
  c.pdl = pdl && M > 16;
  gk::i4::gemm_dec2(i4lin(A), &lb, xa, M, ya, lda, yb, ldb, s, c, &xb);
  CUDA_CHECK(cudaGetLastError());
}

DLin dlin_rows(const DLin& L, int r0, int n) {
  if (r0 % 32 || n % 32 || r0 < 0 || r0 + n > L.n) qlog::fail("dhead", "rows %d + %d of %d (pairs of 32)", r0, n, L.n);
  DLin v = L;
  v.n = n, v.npairs = n / 32, v.w = L.w + size_t(r0 / 32) * L.nsc * x4q::kSuperB;
  return v;
}

// ---- P3217 dfly_lclocal: a correction step's tail in one launch (dhead.h) ------------------------------------------
namespace {
// k_dec's shape (gemm_i4.cuh: grid ⌈npairs / 4⌉, 128 threads, warp w = pair 4·blockIdx.x + w, every n8 token tile);
// one 128-k super-chunk a pair (k = kLcRank): pair_chain with nsc 1 = sc_load, ldb, sc_mma — here ldb's words come
// from the CTA's own quantized rows in shared memory (the same e4m3 words, the same MMA operands)
template <bool PDL>
__global__ void __launch_bounds__(128) k_lco(const uint8_t* __restrict__ W, int npairs, const bf16* __restrict__ lowp,
                                             int B, const bf16* __restrict__ sc, bf16* __restrict__ low,
                                             const bf16* __restrict__ L, long ldl, float* __restrict__ out, long ldo,
                                             const int* __restrict__ slot, int step, int nd, float* __restrict__ qs,
                                             int V) {
  extern __shared__ __align__(16) uint8_t lsm[];
  uint8_t* sq = lsm;                                                   // [B][kLcRank] e4m3
  float* ss = reinterpret_cast<float*>(lsm + size_t(B) * kLcRank);     // [B] token scales
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, pair = blockIdx.x * 4 + warp, g = lane >> 2, t = lane & 3;
  const bool live = pair < npairs;
  x4q::Sc c;
  if (live) x4q::sc_load(c, W + size_t(pair) * x4q::kSuperB, lane);  // (the weights before the dependency)
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // k_scale_q8's ops a row (a warp a row, n = kLcRank = 128: k = 2·lane, 64 + 2·lane)
  const float f = __bfloat162float(sc[0]);
  for (int r = warp; r < B; r += 4) {
    float v[4];
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int k = 2 * lane + 64 * j;
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const bf16 h = __float2bfloat16_rn(__fmul_rn(__bfloat162float(lowp[size_t(r) * kLcRank + k + e]), f));
        if (blockIdx.x == 0) low[size_t(r) * kLcRank + k + e] = h;
        v[2 * j + e] = __bfloat162float(h);
      }
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
    amax = gk::warp_max(amax);
    const float scl = x4q::tok_scale(amax), m = x4q::tok_mult(scl);
#pragma unroll
    for (int j = 0; j < 2; j++)
      *reinterpret_cast<uint16_t*>(sq + size_t(r) * kLcRank + 2 * lane + 64 * j) =
          uint16_t(x4q::tok_q2(v[2 * j], v[2 * j + 1], m));
    if (lane == 0) ss[r] = scl;
  }
  __syncthreads();
  if (!live) return;
  for (int n0 = 0; n0 < B; n0 += 8) {
    const int r = n0 + g;
    x4q::BRow b;
#pragma unroll
    for (int j = 0; j < 4; j++) {  // (ldb's words: k 32j + 4t and 32j + 16 + 4t of row g; a row past B: zeros)
      b.b[j][0] = r < B ? *reinterpret_cast<const uint32_t*>(sq + size_t(r) * kLcRank + 32 * j + 4 * t) : 0u;
      b.b[j][1] = r < B ? *reinterpret_cast<const uint32_t*>(sq + size_t(r) * kLcRank + 32 * j + 16 + 4 * t) : 0u;
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    x4q::sc_mma(c, b, acc);
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int rr = n0 + 2 * t + cc;
      if (rr >= B) continue;
      const float s = ss[rr];
      const bf16* lr = L + size_t(rr) * ldl;
      float* orow = out + size_t(rr) * ldo;
      float* qrow = qs ? qs + (size_t(slot[rr]) * nd + step) * V : nullptr;
#pragma unroll
      for (int T = 0; T < 2; T++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int v = 32 * pair + 16 * T + g + 8 * h;
          const float d = __bfloat162float(x4q::out_bf16(acc[T][2 * h + cc], s));  // (gemm_i4 put<kBf16>)
          const float y = __bfloat162float(__float2bfloat16_rn(__fadd_rn(__bfloat162float(lr[v]), d)));
          orow[v] = y;
          if (qrow) qrow[v] = y;
        }
    }
  }
}
}  // namespace

void dhead_lco(const bf16* lowp, int B, const bf16* scale, bf16* low, const DLin& lco, const bf16* L, long ldl,
               float* out, long ldo, const int* slot, int step, int nd, float* qs, cudaStream_t s, bool pdl) {
  if (B <= 0) return;
  if (lco.k != kLcRank || lco.nsc != 1 || B > 64) qlog::fail("dhead", "lco: k %d (nsc %d), B %d", lco.k, lco.nsc, B);
  const unsigned grid = unsigned((lco.npairs + 3) / 4);
  const size_t smem = size_t(B) * (kLcRank + 4);
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = smem, cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_lco<true>, static_cast<const uint8_t*>(lco.w), lco.npairs, lowp, B, scale,
                                  low, L, ldl, out, ldo, slot, step, nd, qs, lco.n));
  } else {
    k_lco<false><<<grid, 128, smem, s>>>(lco.w, lco.npairs, lowp, B, scale, low, L, ldl, out, ldo, slot, step, nd, qs,
                                         lco.n);
  }
  CUDA_CHECK(cudaGetLastError());
}

// ---- load: RTN INT4 g128 (host) -------------------------------------------------------------------------------------
namespace {
float bf_f(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f_bf_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);  // NaN stays NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
float e4m3_f(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = (e == 15 && m == 7) ? NAN : e == 0 ? std::ldexp(float(m), -9) : std::ldexp(float(8 + m), e - 10);
  return (b & 0x80) ? -v : v;
}
template <class F>
void rtn(F val, int n, int k, uint8_t* codes, uint16_t* sc, int threads) {
  if (n <= 0 || k <= 0 || k % 128) qlog::fail("dhead", "rtn: %d × %d (k %% 128)", n, k);
  if (threads <= 0) threads = int(std::max(1u, std::min(16u, std::thread::hardware_concurrency())));
  threads = std::min(threads, n);
  const int G = k / 128;
  auto rows = [&](int i0, int i1) {
    float v[128];
    for (int i = i0; i < i1; i++)
      for (int g = 0; g < G; g++) {
        float amax = 0.f;
        for (int j = 0; j < 128; j++) v[j] = val(i, 128 * g + j), amax = std::max(amax, std::fabs(v[j]));
        const uint16_t sb = f_bf_rn(amax / 7.5f);
        const float s = bf_f(sb);
        sc[size_t(i) * G + g] = sb;
        uint8_t* c = codes + size_t(i) * (k / 2) + 64 * g;
        for (int j = 0; j < 128; j += 2) {
          int q[2] = {0, 0};
          for (int t = 0; t < 2; t++)
            if (s > 0.f) q[t] = int(std::min(7.f, std::max(-8.f, std::rint(v[j + t] / s))));
          c[j / 2] = uint8_t((q[0] + 8) | ((q[1] + 8) << 4));
        }
      }
  };
  std::vector<std::thread> th;
  const int per = (n + threads - 1) / threads;
  for (int t = 0; t < threads; t++) {
    const int i0 = t * per, i1 = std::min(n, i0 + per);
    if (i0 < i1) th.emplace_back(rows, i0, i1);
  }
  for (auto& x : th) x.join();
}
}  // namespace

void dhead_rtn_fp8(const uint8_t* w, const uint16_t* bs, int n, int k, uint8_t* codes, uint16_t* sc, int threads) {
  float lut[256];
  for (int b = 0; b < 256; b++) lut[b] = e4m3_f(uint8_t(b));
  const int kb = (k + 127) / 128;
  rtn([&](int i, int j) { return lut[w[size_t(i) * k + j]] * bf_f(bs[size_t(i / 128) * kb + j / 128]); }, n, k, codes,
      sc, threads);
}

void dhead_rtn_bf16(const uint16_t* w, int n, int k, uint8_t* codes, uint16_t* sc, int threads) {
  rtn([&](int i, int j) { return bf_f(w[size_t(i) * k + j]); }, n, k, codes, sc, threads);
}

}  // namespace PLUS_NS
