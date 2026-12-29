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

// ---- P3242 dfly_lcl2: L2 eviction priorities for the correction loop's operands ------------------------------------
namespace {
// the weights read again by the next correction steps: evict_last; rows read or written once a step: evict_first
__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// x4q::sc_load's requests (the same bytes into the same registers) with an L2 cache policy
__device__ __forceinline__ void sc_load_h(x4q::Sc& d, const uint8_t* p, int lane, uint64_t pol) {
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint8_t* q = p + w * 512 + lane * 16;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(d.w[w].x), "=r"(d.w[w].y), "=r"(d.w[w].z), "=r"(d.w[w].w) : "l"(q), "l"(pol));
  }
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(d.s.x), "=r"(d.s.y) : "l"(p + x4q::kCodeB + 8 * (lane >> 2)), "l"(pol));
}
template <bool H>
__device__ __forceinline__ void sc_load_p(x4q::Sc& d, const uint8_t* p, int lane, uint64_t pol) {
  if constexpr (H) sc_load_h(d, p, lane, pol);
  else x4q::sc_load(d, p, lane);
}
__device__ __forceinline__ float ld_bf_first(const bf16* p, uint64_t pol) {
  unsigned short h;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(h) : "l"(p), "l"(pol));
  return __uint_as_float(uint32_t(h) << 16);
}
__device__ __forceinline__ void st_f32_first(float* p, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(p), "f"(v), "l"(pol) : "memory");
}
// every 128-B line of the ranges back to the normal priority (the drafting's end: the verify step's L2 is its own)
struct L2Ranges {
  const uint8_t* b[8];
  size_t lines[8];
};
__global__ void k_l2normal(L2Ranges a, int nr) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  for (int r = 0; r < nr; r++)
    for (size_t j = i; j < a.lines[r]; j += st)
      asm volatile("applypriority.global.L2::evict_normal [%0], 128;" ::"l"(a.b[r] + 128 * j) : "memory");
}
}  // namespace

void dhead_l2normal(const DLin* const* L, int n, cudaStream_t s) {
  if (n <= 0 || n > 8) qlog::fail("dhead", "l2normal: %d ranges", n);
  L2Ranges a{};
  for (int i = 0; i < n; i++) {
    a.b[i] = L[i]->w;
    a.lines[i] = (size_t(L[i]->npairs) * L[i]->nsc * x4q::kSuperB + 127) / 128;  // (cudaMalloc'd: whole lines)
  }
  k_l2normal<<<96, 256, 0, s>>>(a, n);
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3217 dfly_lclocal: a correction step's tail in one launch (dhead.h) ------------------------------------------
namespace {
// k_dec's shape (gemm_i4.cuh: grid ⌈npairs / 4⌉, 128 threads, warp w = pair 4·blockIdx.x + w, every n8 token tile);
// one 128-k super-chunk a pair (k = kLcRank): pair_chain with nsc 1 = sc_load, ldb, sc_mma — here ldb's words come
// from the CTA's own quantized rows in shared memory (the same e4m3 words, the same MMA operands)
template <bool PDL, bool H>  // H: P3242's L2 policies (out_proj evict_last; L, out, qs evict_first)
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
  const uint64_t pl = H ? pol_last() : 0, pf = H ? pol_first() : 0;
  if (live) sc_load_p<H>(c, W + size_t(pair) * x4q::kSuperB, lane, pl);  // (the weights before the dependency)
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
          const float lv = H ? ld_bf_first(lr + v, pf) : __bfloat162float(lr[v]);
          const float y = __bfloat162float(__float2bfloat16_rn(__fadd_rn(lv, d)));
          if constexpr (H) {
            st_f32_first(orow + v, y, pf);
            if (qrow) st_f32_first(qrow + v, y, pf);
          } else {
            orow[v] = y;
            if (qrow) qrow[v] = y;
          }
        }
    }
  }
}
}  // namespace

void dhead_lco(const bf16* lowp, int B, const bf16* scale, bf16* low, const DLin& lco, const bf16* L, long ldl,
               float* out, long ldo, const int* slot, int step, int nd, float* qs, cudaStream_t s, bool pdl, bool l2) {
  if (B <= 0) return;
  if (lco.k != kLcRank || lco.nsc != 1 || B > 64) qlog::fail("dhead", "lco: k %d (nsc %d), B %d", lco.k, lco.nsc, B);
  const unsigned grid = unsigned((lco.npairs + 3) / 4);
  const size_t smem = size_t(B) * (kLcRank + 4);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = smem, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
  auto k = pdl ? (l2 ? k_lco<true, true> : k_lco<true, false>) : (l2 ? k_lco<false, true> : k_lco<false, false>);
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<const uint8_t*>(lco.w), lco.npairs, lowp, B, scale, low, L, ldl,
                                out, ldo, slot, step, nd, qs, lco.n));
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3240 dfly_lcmid: SiLU + quantization + down in one launch (dhead.h) -------------------------------------------
namespace {
namespace d2 = gk::i4::d2;
// grid npairs (one pair a CTA), 128 threads. Warp z holds groups [z·nsc/4, (z + 1)·nsc/4) (k_dec2's S 4 split, ≤ 4
// each), all requested before the dependency. The activation rows are made in shared memory with k_silu_q8's ops
// (each value silu_mul1, the row's |max| — fmax, exact in any order —, act_tok's scale and codes): at B ≤ 4 a row on
// 4 / B warps (their |max| joined in shared memory), above a warp a row. Then every warp computes its groups' stages
// for the NT token tiles and the warps in turn continue the running sum in k order (k_dec2's tail); warp 3 stores.
template <int NT, bool PDL>
__global__ void __launch_bounds__(128) k_silu_dn(const uint8_t* __restrict__ W, int nsc, const bf16* __restrict__ g,
                                                 const bf16* __restrict__ u, int B, int n, bf16* __restrict__ y,
                                                 int ldy) {
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sq = dsm;                                                   // [B][n] e4m3
  float* ss = reinterpret_cast<float*>(dsm + size_t(B) * n);           // [16] token scales
  float* rmx = ss + 16;                                                // [4] warp |max|
  float(*xs)[32] = reinterpret_cast<float(*)[32]>(rmx + 4);            // [NT·8][32] the running sums
  const int z = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, pair = blockIdx.x;
  const uint8_t* Wp = W + size_t(pair) * nsc * x4q::kSuperB;
  const int g0 = z * nsc / 4, gw = (z + 1) * nsc / 4 - g0;
  x4q::Sc f[4];
#pragma unroll
  for (int d = 0; d < 4; d++)
    if (d < gw) x4q::sc_load(f[d], Wp + size_t(g0 + d) * x4q::kSuperB, lane);
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (B <= 4) {
    const int wpr = 4 / B, r = z / wpr, sub = z - r * wpr, nt = 32 * wpr, ti = 32 * sub + lane;
    const bool live = r < B;
    const bf16 *gr = g + size_t(live ? r : 0) * n, *ur = u + size_t(live ? r : 0) * n;
    float amax = 0.f;
    if (live)
      for (int i = 2 * ti; i < n; i += 2 * nt)
        amax = fmaxf(amax, fmaxf(fabsf(silu_mul1(gr, ur, i)), fabsf(silu_mul1(gr, ur, i + 1))));
    amax = gk::warp_max(amax);
    if (lane == 0) rmx[z] = amax;
    __syncthreads();
    if (live) {
      float m = 0.f;
      for (int i = 0; i < wpr; i++) m = fmaxf(m, rmx[r * wpr + i]);
      const float sc = x4q::tok_scale(m), mu = x4q::tok_mult(sc);
      for (int i = 2 * ti; i < n; i += 2 * nt)
        *reinterpret_cast<uint16_t*>(sq + size_t(r) * n + i) =
            uint16_t(x4q::tok_q2(silu_mul1(gr, ur, i), silu_mul1(gr, ur, i + 1), mu));
      if (ti == 0) ss[r] = sc;
    }
  } else {
    for (int r = z; r < B; r += 4) {
      const bf16 *gr = g + size_t(r) * n, *ur = u + size_t(r) * n;
      float amax = 0.f;
      for (int i = 2 * lane; i < n; i += 64)
        amax = fmaxf(amax, fmaxf(fabsf(silu_mul1(gr, ur, i)), fabsf(silu_mul1(gr, ur, i + 1))));
      amax = gk::warp_max(amax);
      const float sc = x4q::tok_scale(amax), mu = x4q::tok_mult(sc);
      for (int i = 2 * lane; i < n; i += 64)
        *reinterpret_cast<uint16_t*>(sq + size_t(r) * n + i) =
            uint16_t(x4q::tok_q2(silu_mul1(gr, ur, i), silu_mul1(gr, ur, i + 1), mu));
      if (lane == 0) ss[r] = sc;
    }
  }
  __syncthreads();
  float st[4][NT][2][4];
  uint2 sg[4];
#pragma unroll
  for (int d = 0; d < 4; d++) {
    if (d < gw) {
      const int gz = g0 + d;
      d2::AOps o;
      d2::a_ops(f[d], o);
      sg[d] = f[d].s;
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const int r = 8 * nt + gq;
        x4q::BRow b;
#pragma unroll
        for (int j = 0; j < 4; j++) {  // (x4q::ldb's words from the shared rows; a row past B: zeros)
          b.b[j][0] = r < B ? *reinterpret_cast<const uint32_t*>(sq + size_t(r) * n + 128 * gz + 32 * j + 4 * t) : 0u;
          b.b[j][1] = r < B ? *reinterpret_cast<const uint32_t*>(sq + size_t(r) * n + 128 * gz + 32 * j + 16 + 4 * t)
                            : 0u;
        }
        d2::stage(o, b, st[d][nt]);
      }
    }
  }
  float acc[NT][2][4];
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int T = 0; T < 2; T++) acc[nt][T][0] = acc[nt][T][1] = acc[nt][T][2] = acc[nt][T][3] = 0.f;
#pragma unroll 1
  for (int zz = 0; zz < 4; zz++) {
    if (z == zz) {
      if (zz) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
          for (int v = 0; v < 8; v++) acc[nt][v >> 2][v & 3] = xs[8 * nt + v][lane];
      }
#pragma unroll
      for (int d = 0; d < 4; d++)
        if (d < gw) {
#pragma unroll
          for (int nt = 0; nt < NT; nt++) d2::join(acc[nt], st[d][nt], sg[d]);
        }
      if (zz + 1 < 4) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
          for (int v = 0; v < 8; v++) xs[8 * nt + v][lane] = acc[nt][v >> 2][v & 3];
      }
    }
    if (zz + 1 < 4) __syncthreads();
  }
  if (z != 3) return;
#pragma unroll
  for (int nt = 0; nt < NT; nt++)
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = 8 * nt + 2 * t + c;
      if (rr >= B) continue;
      const float s = ss[rr];
#pragma unroll
      for (int T = 0; T < 2; T++) {
        y[size_t(rr) * ldy + 32 * pair + 16 * T + gq] = x4q::out_bf16(acc[nt][T][c], s);
        y[size_t(rr) * ldy + 32 * pair + 16 * T + gq + 8] = x4q::out_bf16(acc[nt][T][2 + c], s);
      }
    }
}
}  // namespace

void dhead_silu_down(const bf16* g, const bf16* u, int B, const DLin& lcd, bf16* y, int ldy, cudaStream_t s, bool pdl) {
  if (B <= 0) return;
  const int n = lcd.k;
  if (lcd.nsc > 16 || B > 16 || size_t(n) * B > 40960 || n % 128)
    qlog::fail("dhead", "silu_down: k %d (nsc %d), B %d", n, lcd.nsc, B);
  const size_t smem = size_t(B) * n + 20 * 4 + size_t(B > 8 ? 16 : 8) * 32 * 4;
  auto go = [&](auto kern) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(unsigned(lcd.npairs)), cfg.blockDim = dim3(128), cfg.dynamicSmemBytes = smem, cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<const uint8_t*>(lcd.w), lcd.nsc, g, u, B, n, y, ldy));
  };
  if (B > 8) go(pdl ? k_silu_dn<2, true> : k_silu_dn<2, false>);
  else go(pdl ? k_silu_dn<1, true> : k_silu_dn<1, false>);
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3241 dfly_lcfront: a correction step's input norm pair + FP8 rows folded into its gate + up launch (dhead.h) ---
namespace {
__device__ __forceinline__ void unpack8f(const uint4& u, float (&f)[8]) {  // (norm.cu unpack8)
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 pack8f(const float (&f)[8]) {  // (norm.cu pack8: bf16 round to nearest)
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint2 codes8(const uint4& u, float mu) {  // (norm.cu q8x8 of the 8 bf16 values)
  float x[8];
  unpack8f(u, x);
  return make_uint2(x4q::tok_q2(x[0], x[1], mu) | x4q::tok_q2(x[2], x[3], mu) << 16,
                    x4q::tok_q2(x[4], x[5], mu) | x4q::tok_q2(x[6], x[7], mu) << 16);
}
// grid (both matrices' pairs), 128 threads, one pair a CTA. Warp z: groups [z·nsc/4, (z + 1)·nsc/4) (k_dec2's S 4
// split: D 4 in flight, every stage held), the first 4 requested before griddepcontrol.wait. Then warp z makes row z of
// the B ≤ 4 rows [L row ; RMS_rw(R row rrow[z])] with k_pair_q8's arithmetic (its 384 threads played as 12 rounds of
// the warp's 32 lanes: thread 32k + lane's 8 values, the fmaf chain, the xor tree — every lane holds its warp's sum —,
// the 12 sums folded in order, rsqrt, the two products, bf16; the left half as stored) and act_tok's codes and scale
// (the |max| over both halves: fmax, exact in any order) in shared memory. The stages on those rows, then the warps in
// turn continue the running sum in k order (k_dec2's tail) and warp 3 stores.
template <bool PDL, bool H>  // H: P3242's L2 policy on the weights (evict_last)
__global__ void __launch_bounds__(128) k_pair_gu(const uint8_t* __restrict__ W, int np1, int nsc,
                                                 const uint8_t* __restrict__ W2, const bf16* __restrict__ L, long ldl,
                                                 const bf16* __restrict__ R, long ldr, const int* __restrict__ rrow,
                                                 const bf16* __restrict__ rw, int B, float eps, bf16* __restrict__ y,
                                                 int ldy, bf16* __restrict__ y2, int ldy2) {
  constexpr int n = 3072, K = 2 * n, NV = n / 256;
  __shared__ __align__(16) uint8_t sq[4][K];
  __shared__ float ss[4];
  __shared__ float xs[8][32];
  const int z = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3, pair = blockIdx.x;
  const bool sec = pair >= np1;
  const int pm = sec ? pair - np1 : pair;
  const uint8_t* Wp = (sec ? W2 : W) + size_t(pm) * nsc * x4q::kSuperB;
  const int g0 = z * nsc / 4, gw = (z + 1) * nsc / 4 - g0;
  x4q::Sc f[4];
  const uint64_t pl = H ? pol_last() : 0;
#pragma unroll
  for (int d = 0; d < 4; d++)
    if (d < gw) sc_load_p<H>(f[d], Wp + size_t(g0 + d) * x4q::kSuperB, lane, pl);
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (z < B) {
    const uint4* lr = reinterpret_cast<const uint4*>(L + size_t(z) * ldl);
    const uint4* rr = reinterpret_cast<const uint4*>(R + size_t(rrow[z]) * ldr);
    const uint4* wv = reinterpret_cast<const uint4*>(rw);
    uint4 ul[NV], ur[NV];
#pragma unroll
    for (int k = 0; k < NV; k++) ul[k] = lr[32 * k + lane], ur[k] = rr[32 * k + lane];
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < NV; k++) {
      float x[8];
      unpack8f(ur[k], x);
      float s0 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) s0 = fmaf(x[e], x[e], s0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off));
      tot = k ? __fadd_rn(tot, s0) : s0;
    }
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), eps));
    float am = 0.f;
#pragma unroll
    for (int k = 0; k < NV; k++) {
      float xl[8], xr[8], gg[8];
      unpack8f(ul[k], xl);
      unpack8f(ur[k], xr);
      unpack8f(wv[32 * k + lane], gg);
#pragma unroll
      for (int e = 0; e < 8; e++) xr[e] = __fmul_rn(__fmul_rn(xr[e], rs), gg[e]);
      ur[k] = pack8f(xr);
      unpack8f(ur[k], xr);  // (the stored bf16 values: round8)
#pragma unroll
      for (int e = 0; e < 8; e++) am = fmaxf(am, fmaxf(fabsf(xl[e]), fabsf(xr[e])));
    }
    am = gk::warp_max(am);
    const float sc = x4q::tok_scale(am), mu = x4q::tok_mult(sc);
#pragma unroll
    for (int k = 0; k < NV; k++) {
      *reinterpret_cast<uint2*>(&sq[z][(32 * k + lane) * 8]) = codes8(ul[k], mu);
      *reinterpret_cast<uint2*>(&sq[z][n + (32 * k + lane) * 8]) = codes8(ur[k], mu);
    }
    if (lane == 0) ss[z] = sc;
  }
  __syncthreads();
  const int rq = gq;  // the lane's token row (one n8 tile)
  float st[12][2][4];
  uint2 sg[12];
#pragma unroll
  for (int i = 0; i < 12; i++) {
    if (i < gw) {
      const int sc = g0 + i;
      d2::AOps o;
      d2::a_ops(f[i & 3], o);
      sg[i] = f[i & 3].s;
      if (i + 4 < gw) sc_load_p<H>(f[i & 3], Wp + size_t(sc + 4) * x4q::kSuperB, lane, pl);
      x4q::BRow b;
#pragma unroll
      for (int j = 0; j < 4; j++) {  // (x4q::ldb's words from the shared rows; a row past B: zeros)
        b.b[j][0] = rq < B ? *reinterpret_cast<const uint32_t*>(&sq[rq & 3][128 * sc + 32 * j + 4 * t]) : 0u;
        b.b[j][1] = rq < B ? *reinterpret_cast<const uint32_t*>(&sq[rq & 3][128 * sc + 32 * j + 16 + 4 * t]) : 0u;
      }
      d2::stage(o, b, st[i]);
    }
  }
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
  for (int zz = 0; zz < 4; zz++) {
    if (z == zz) {
      if (zz) {
#pragma unroll
        for (int v = 0; v < 8; v++) acc[v >> 2][v & 3] = xs[v][lane];
      }
#pragma unroll
      for (int i = 0; i < 12; i++)
        if (i < gw) d2::join(acc, st[i], sg[i]);
      if (zz + 1 < 4) {
#pragma unroll
        for (int v = 0; v < 8; v++) xs[v][lane] = acc[v >> 2][v & 3];
      }
    }
    if (zz + 1 < 4) __syncthreads();
  }
  if (z != 3) return;
  bf16* yo = sec ? y2 : y;
  const int ld = sec ? ldy2 : ldy;
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const int rr = 2 * t + c;
    if (rr >= B) continue;
    const float s = ss[rr];
#pragma unroll
    for (int T = 0; T < 2; T++) {
      yo[size_t(rr) * ld + 32 * pm + 16 * T + gq] = x4q::out_bf16(acc[T][c], s);
      yo[size_t(rr) * ld + 32 * pm + 16 * T + gq + 8] = x4q::out_bf16(acc[T][2 + c], s);
    }
  }
}
}  // namespace

void dhead_pair_gu(const bf16* L, long ldl, const bf16* R, long ldr, const int* rrow, const bf16* rw, int B, float eps,
                   const DLin& A, const DLin& Bm, bf16* ya, int lda, bf16* yb, int ldb, cudaStream_t s, bool pdl,
                   bool l2) {
  if (B <= 0) return;
  if (B > 4 || A.k != 6144 || Bm.k != 6144 || A.nsc != Bm.nsc || A.nsc > 48 || ldl % 8 || ldr % 8)
    qlog::fail("dhead", "pair_gu: B %d, k %d / %d", B, A.k, Bm.k);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(A.npairs + Bm.npairs)), cfg.blockDim = dim3(128), cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
  auto k = pdl ? (l2 ? k_pair_gu<true, true> : k_pair_gu<true, false>)
               : (l2 ? k_pair_gu<false, true> : k_pair_gu<false, false>);
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, static_cast<const uint8_t*>(A.w),
                                A.npairs, A.nsc, static_cast<const uint8_t*>(Bm.w), L, ldl, R, ldr, rrow, rw, B, eps,
                                ya, lda, yb, ldb));
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3247 dfly_lcpk: a correction step's work between two all-reduces as one persistent launch (dhead.h) -----------
namespace {
namespace pk {
constexpr int kT = 512, kW = kT / 32;  // threads / warps a CTA (one CTA an SM, a cooperative launch)
struct Sync {
  unsigned cnt, gen;
};
// grid barrier (sense by generation: the count back to 0 at every barrier, so launch after launch reuse it)
__device__ __forceinline__ void gbar(Sync* b, unsigned n) {
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* gen = &b->gen;
    const unsigned g0 = *gen;
    __threadfence();
    if (atomicAdd(&b->cnt, 1u) == n - 1) {
      atomicExch(&b->cnt, 0u);
      __threadfence();
      atomicAdd(&b->gen, 1u);
    } else {
      while (*gen == g0) __nanosleep(20);
    }
    __threadfence();
  }
  __syncthreads();
}
// kernels/sample sample.cu's operations (sample.h's distribution), copied: Philox4x32-10, the weight of a logit, the
// argmax order — the same integers, so the same draws
__device__ __forceinline__ uint64_t philox(uint64_t seed, uint64_t ctr, uint32_t j, uint32_t tag) {
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
  uint32_t c0 = uint32_t(ctr), c1 = uint32_t(ctr >> 32), c2 = j, c3 = tag;
#pragma unroll
  for (int r = 0; r < 10; r++) {
    const uint32_t h0 = __umulhi(0xD2511F53u, c0), l0 = 0xD2511F53u * c0;
    const uint32_t h1 = __umulhi(0xCD9E8D57u, c2), l1 = 0xCD9E8D57u * c2;
    c0 = h1 ^ c1 ^ k0, c1 = l1, c2 = h0 ^ c3 ^ k1, c3 = l0;
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return uint64_t(c1) << 32 | c0;
}
__device__ __forceinline__ float temp_scale(float t) { return __fdiv_rn(1.44269504088896341f, t); }
__device__ __forceinline__ uint64_t weight(float x, float m, float c) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(__fsub_rn(x, m), c)));
  e = fmaxf(e, 0.f);
  const float hf = __fmaf_rn(e, 0x1p22f, 0x1p23f), r = __fmaf_rn(e, 0x1p22f, -__fsub_rn(hf, 0x1p23f));
  const uint32_t h = __float_as_uint(hf) - 0x4B000000u, l = __float_as_uint(__fmaf_rn(r, 0x1p22f, 0x1.8p23f)) - 0x4B400000u;
  return (uint64_t(h) << 22) + uint64_t(int64_t(int32_t(l)));
}
struct Arg {
  float v;
  int i;
};
__device__ __forceinline__ bool beats(float v, int i, const Arg& b) {  // torch.argmax order (NaN max, lower index)
  if (v != v) return b.v == b.v || i < b.i;
  return b.v == b.v && (v > b.v || (v == b.v && i < b.i));
}
__device__ __forceinline__ void upd(Arg& a, float v, int i) {
  if (a.i < 0 || beats(v, i, a)) a = {v, i};
}
__device__ __forceinline__ Arg warp_arg(Arg a) {  // (beats is a total order: any reduction order, the same result)
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    Arg b{__shfl_xor_sync(~0u, a.v, o), __shfl_xor_sync(~0u, a.i, o)};
    if (b.i >= 0) upd(a, b.v, b.i);
  }
  return a;
}
__device__ __forceinline__ uint64_t warp_sum(uint64_t v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
}  // namespace pk

struct PkArgs {
  // the step's tail (dhead_lco's operands)
  const uint8_t* wo;
  int npo;
  const bf16 *lowp, *scale;
  bf16* low;
  const bf16* L;
  long ldl;
  float* out;
  long ldo;
  const int* slot;
  int step, nd;
  float* qs;
  int V, B;
  // the draw (sample_rows' operands without truncation: temp ≤ 0 → argmax)
  const float* temp;
  const uint64_t *seed, *ctr;
  int* tok;
  int drawn;  // any row drawn (a host fact: the extra barriers)
  // the next step's front (none at the last step): [zh row ; RMS_lce(emb row tok)] → gate / up → SiLU → down → lowp
  int next;
  const uint8_t *wg, *wu, *wd;
  int npg, nscg, npd, nscd;
  const bf16 *zh, *emb, *lce;
  float eps;
  bf16 *yg, *yu, *ylow;
  // scratch
  pk::Arg* parts;     // [grid][4]
  uint64_t* wparts;   // [grid][4]
  pk::Sync* bar;
};

__global__ void __launch_bounds__(pk::kT, 1) k_lcpk(PkArgs a) {
  __shared__ __align__(16) uint8_t sq[4][6144];  // the step's rows: low codes (phase L), the input rows (G), SiLU (D)
  __shared__ float ss[4];
  __shared__ pk::Arg red[pk::kW][4];
  __shared__ pk::Arg am[4];
  __shared__ uint64_t wred[pk::kW];
  __shared__ uint64_t scan[pk::kT];
  __shared__ int ptok[4];
  __shared__ float rmx[pk::kW];
  __shared__ float xs[2][8][32];
  const int nC = gridDim.x, c = blockIdx.x, z = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int B = a.B;
  const uint64_t pl = pol_last(), pf = pol_first();
  // the down's weights of this CTA (CTAs < npd: pair c, warp z < nscd: group z) requested first
  x4q::Sc fd;
  const bool dn = a.next && c < a.npd && z < a.nscd;
  if (dn) sc_load_h(fd, a.wd + (size_t(c) * a.nscd + z) * x4q::kSuperB, lane, pl);
  // ---- phase L: dhead_lco's work on this CTA's pairs [p0, p1) (vocabulary [32·p0, 32·p1)) -------------------------
  const int p0 = int(long(c) * a.npo / nC), p1 = int(long(c + 1) * a.npo / nC);
  {
    const float f = __bfloat162float(a.scale[0]);
    if (z < B) {  // k_scale_q8's ops of row z (k = 2·lane, 64 + 2·lane)
      const int r = z;
      float v[4];
      float amax = 0.f;
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int k = 2 * lane + 64 * j;
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const bf16 h = __float2bfloat16_rn(__fmul_rn(__bfloat162float(a.lowp[size_t(r) * kLcRank + k + e]), f));
          if (c == 0) a.low[size_t(r) * kLcRank + k + e] = h;
          v[2 * j + e] = __bfloat162float(h);
        }
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
      }
      amax = gk::warp_max(amax);
      const float scl = x4q::tok_scale(amax), m = x4q::tok_mult(scl);
#pragma unroll
      for (int j = 0; j < 2; j++)
        *reinterpret_cast<uint16_t*>(&sq[r][2 * lane + 64 * j]) = uint16_t(x4q::tok_q2(v[2 * j], v[2 * j + 1], m));
      if (lane == 0) ss[r] = scl;
    }
  }
  __syncthreads();
  pk::Arg ta[4] = {{-INFINITY, -1}, {-INFINITY, -1}, {-INFINITY, -1}, {-INFINITY, -1}};
  {
    x4q::BRow b;
    const int r = gq;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      b.b[j][0] = r < B ? *reinterpret_cast<const uint32_t*>(&sq[r][32 * j + 4 * t]) : 0u;
      b.b[j][1] = r < B ? *reinterpret_cast<const uint32_t*>(&sq[r][32 * j + 16 + 4 * t]) : 0u;
    }
    x4q::Sc cw[2];
    int p = p0 + z;
    if (p < p1) sc_load_h(cw[0], a.wo + size_t(p) * x4q::kSuperB, lane, pl);
    if (p + pk::kW < p1) sc_load_h(cw[1], a.wo + size_t(p + pk::kW) * x4q::kSuperB, lane, pl);
    for (int i = 0; p < p1; i++, p += pk::kW) {
      const x4q::Sc cc0 = cw[i & 1];
      if (p + 2 * pk::kW < p1) sc_load_h(cw[i & 1], a.wo + size_t(p + 2 * pk::kW) * x4q::kSuperB, lane, pl);
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      x4q::sc_mma(cc0, b, acc);
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int rr = 2 * t + q;
        if (rr >= B) continue;
        const float s = ss[rr];
        const bf16* lr = a.L + size_t(rr) * a.ldl;
        float* orow = a.out + size_t(rr) * a.ldo;
        float* qrow = a.qs ? a.qs + (size_t(a.slot[rr]) * a.nd + a.step) * a.V : nullptr;
#pragma unroll
        for (int T = 0; T < 2; T++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int v = 32 * p + 16 * T + gq + 8 * h;
            const float d = __bfloat162float(x4q::out_bf16(acc[T][2 * h + q], s));
            const float y = __bfloat162float(__float2bfloat16_rn(__fadd_rn(ld_bf_first(lr + v, pf), d)));
            st_f32_first(orow + v, y, pf);
            if (qrow) st_f32_first(qrow + v, y, pf);
            pk::upd(ta[rr], y, v);
          }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const pk::Arg w = pk::warp_arg(ta[r]);
    if (lane == 0) red[z][r] = w;
  }
  __syncthreads();
  if (threadIdx.x < B) {
    pk::Arg m{-INFINITY, -1};
    for (int w = 0; w < pk::kW; w++)
      if (red[w][threadIdx.x].i >= 0) pk::upd(m, red[w][threadIdx.x].v, red[w][threadIdx.x].i);
    a.parts[size_t(c) * 4 + threadIdx.x] = m;
  }
  pk::gbar(a.bar, nC);
  // ---- the draw: the argmax over the CTAs' parts (every CTA alike); drawn rows: Σ weights, the owner's search -----
  if (threadIdx.x < B) {
    pk::Arg m{-INFINITY, -1};
    for (int k = 0; k < nC; k++) {
      pk::Arg p;
      p.v = __ldcg(&a.parts[size_t(k) * 4 + threadIdx.x].v), p.i = __ldcg(&a.parts[size_t(k) * 4 + threadIdx.x].i);
      if (p.i >= 0) pk::upd(m, p.v, p.i);
    }
    am[threadIdx.x] = m;
    ptok[threadIdx.x] = m.i;
  }
  __syncthreads();
  if (a.drawn) {
    for (int r = 0; r < B; r++) {  // this CTA's weight sum of each drawn row (its own values: written above)
      const float T = a.temp[r];
      if (!(T > 0.f)) continue;
      const float cs = pk::temp_scale(T), m = am[r].v;
      const float* row = a.out + size_t(r) * a.ldo;
      uint64_t sw = 0;
      for (int v = 32 * p0 + threadIdx.x; v < 32 * p1; v += pk::kT) sw += pk::weight(__ldcg(row + v), m, cs);
      sw = pk::warp_sum(sw);
      if (lane == 0) wred[z] = sw;
      __syncthreads();
      if (threadIdx.x == 0) {
        uint64_t tot = 0;
        for (int w = 0; w < pk::kW; w++) tot += wred[w];
        a.wparts[size_t(c) * 4 + r] = tot;
      }
      __syncthreads();
    }
    pk::gbar(a.bar, nC);
    for (int r = 0; r < B; r++) {
      const float T = a.temp[r];
      if (!(T > 0.f)) continue;
      uint64_t W = 0;
      for (int k = 0; k < nC; k++) W += __ldcg(a.wparts + size_t(k) * 4 + r);
      if (W == 0) continue;  // (degenerate row: the argmax, as k_sample)
      const uint64_t U = pk::philox(a.seed[r], a.ctr[r], 0, 0);
      uint64_t rv = __umul64hi(U, W), ex = 0;
      int o = 0;
      for (; o < nC; o++) {
        const uint64_t w = __ldcg(a.wparts + size_t(o) * 4 + r);
        if (rv < ex + w) break;
        ex += w;
      }
      if (o != c) continue;
      const uint64_t tl = rv - ex;  // within this CTA's range, index order
      const float cs = pk::temp_scale(T), m = am[r].v;
      const float* row = a.out + size_t(r) * a.ldo;
      const int n = 32 * (p1 - p0), per = (n + pk::kT - 1) / pk::kT, v0 = 32 * p0 + threadIdx.x * per;
      uint64_t sw = 0;
      for (int i = 0; i < per; i++)
        if (threadIdx.x * per + i < n) sw += pk::weight(__ldcg(row + v0 + i), m, cs);
      scan[threadIdx.x] = sw;
      __syncthreads();
      if (threadIdx.x == 0) {  // exclusive prefix in thread order (exact integers)
        uint64_t run = 0;
        for (int i = 0; i < pk::kT; i++) {
          const uint64_t x = scan[i];
          scan[i] = run;
          run += x;
        }
      }
      __syncthreads();
      const uint64_t e0 = scan[threadIdx.x];
      if (tl >= e0 && tl < e0 + sw) {
        uint64_t run = e0;
        for (int i = 0; i < per && threadIdx.x * per + i < n; i++) {
          const uint64_t w = pk::weight(__ldcg(row + v0 + i), m, cs);
          if (tl < run + w) {
            a.tok[r] = v0 + i;
            break;
          }
          run += w;
        }
      }
      __syncthreads();
    }
    if (c == 0 && threadIdx.x < B && !(a.temp[threadIdx.x] > 0.f)) a.tok[threadIdx.x] = am[threadIdx.x].i;
    if (c == 0 && threadIdx.x < B && a.temp[threadIdx.x] > 0.f) {  // (W == 0 rows: the argmax)
      uint64_t W = 0;
      for (int k = 0; k < nC; k++) W += __ldcg(a.wparts + size_t(k) * 4 + threadIdx.x);
      if (W == 0) a.tok[threadIdx.x] = am[threadIdx.x].i;
    }
    if (!a.next) return;
    pk::gbar(a.bar, nC);
    if (threadIdx.x < B) ptok[threadIdx.x] = __ldcg(a.tok + threadIdx.x);
    __syncthreads();
  } else {
    if (c == 0 && threadIdx.x < B) a.tok[threadIdx.x] = am[threadIdx.x].i;
    if (!a.next) return;
  }
  // ---- phase G: the next step's input rows (k_pair_gu's front) and its gate / up pairs [c·npg2/nC, …) -------------
  const int npg2 = 2 * a.npg;
  const int q0 = int(long(c) * npg2 / nC), q1 = int(long(c + 1) * npg2 / nC), nq = q1 - q0;  // (≤ 2 a CTA)
  if (z < B) {  // warp z: row z (k_pair_gu's arithmetic: k_pair_q8's 384 threads as 12 rounds of 32 lanes)
    constexpr int n = 3072, NV = n / 256;
    const uint4* lr = reinterpret_cast<const uint4*>(a.zh + size_t(z) * n);
    const uint4* rr = reinterpret_cast<const uint4*>(a.emb + size_t(ptok[z]) * n);
    const uint4* wv = reinterpret_cast<const uint4*>(a.lce);
    uint4 ul[NV], ur[NV];
#pragma unroll
    for (int k = 0; k < NV; k++) ul[k] = lr[32 * k + lane], ur[k] = rr[32 * k + lane];
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < NV; k++) {
      float x[8];
      unpack8f(ur[k], x);
      float s0 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) s0 = fmaf(x[e], x[e], s0);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, off));
      tot = k ? __fadd_rn(tot, s0) : s0;
    }
    const float rs = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), a.eps));
    float amx = 0.f;
#pragma unroll
    for (int k = 0; k < NV; k++) {
      float xl[8], xr[8], gg[8];
      unpack8f(ul[k], xl);
      unpack8f(ur[k], xr);
      unpack8f(wv[32 * k + lane], gg);
#pragma unroll
      for (int e = 0; e < 8; e++) xr[e] = __fmul_rn(__fmul_rn(xr[e], rs), gg[e]);
      ur[k] = pack8f(xr);
      unpack8f(ur[k], xr);
#pragma unroll
      for (int e = 0; e < 8; e++) amx = fmaxf(amx, fmaxf(fabsf(xl[e]), fabsf(xr[e])));
    }
    amx = gk::warp_max(amx);
    const float sc = x4q::tok_scale(amx), mu = x4q::tok_mult(sc);
#pragma unroll
    for (int k = 0; k < NV; k++) {
      *reinterpret_cast<uint2*>(&sq[z][(32 * k + lane) * 8]) = codes8(ul[k], mu);
      *reinterpret_cast<uint2*>(&sq[z][n + (32 * k + lane) * 8]) = codes8(ur[k], mu);
    }
    if (lane == 0) ss[z] = sc;
  }
  __syncthreads();
  {
    // warp z: pair slot j = z / 8 (< nq), split zz = z % 8: groups [zz·nscg/8, (zz + 1)·nscg/8) (≤ 6)
    const int j = z >> 3, zz = z & 7, SP = 8;
    const bool live = j < nq;
    const int pp = q0 + j;
    const bool sec = pp >= a.npg;
    const int pm = sec ? pp - a.npg : pp;
    const uint8_t* Wp = (sec ? a.wu : a.wg) + size_t(pm) * a.nscg * x4q::kSuperB;
    const int g0 = zz * a.nscg / SP, gw = (zz + 1) * a.nscg / SP - g0;
    float st[6][2][4];
    uint2 sg[6];
    if (live) {
      x4q::Sc f[2];
      sc_load_h(f[0], Wp + size_t(g0) * x4q::kSuperB, lane, pl);
      if (gw > 1) sc_load_h(f[1], Wp + size_t(g0 + 1) * x4q::kSuperB, lane, pl);
#pragma unroll
      for (int i = 0; i < 6; i++) {
        if (i < gw) {
          const int scx = g0 + i;
          d2::AOps o;
          d2::a_ops(f[i & 1], o);
          sg[i] = f[i & 1].s;
          if (i + 2 < gw) sc_load_h(f[i & 1], Wp + size_t(scx + 2) * x4q::kSuperB, lane, pl);
          x4q::BRow b;
#pragma unroll
          for (int jj = 0; jj < 4; jj++) {
            b.b[jj][0] = gq < B ? *reinterpret_cast<const uint32_t*>(&sq[gq & 3][128 * scx + 32 * jj + 4 * t]) : 0u;
            b.b[jj][1] = gq < B ? *reinterpret_cast<const uint32_t*>(&sq[gq & 3][128 * scx + 32 * jj + 16 + 4 * t]) : 0u;
          }
          d2::stage(o, b, st[i]);
        }
      }
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
    for (int k = 0; k < SP; k++) {
      if (live && zz == k) {
        if (k) {
#pragma unroll
          for (int v = 0; v < 8; v++) acc[v >> 2][v & 3] = xs[j][v][lane];
        }
#pragma unroll
        for (int i = 0; i < 6; i++)
          if (i < gw) d2::join(acc, st[i], sg[i]);
        if (k + 1 < SP) {
#pragma unroll
          for (int v = 0; v < 8; v++) xs[j][v][lane] = acc[v >> 2][v & 3];
        }
      }
      if (k + 1 < SP) __syncthreads();
    }
    if (live && zz == SP - 1) {
      bf16* yo = sec ? a.yu : a.yg;
#pragma unroll
      for (int q = 0; q < 2; q++) {
        const int rr = 2 * t + q;
        if (rr >= B) continue;
        const float s = ss[rr];
#pragma unroll
        for (int T = 0; T < 2; T++) {
          yo[size_t(rr) * (a.npg * 32) + 32 * pm + 16 * T + gq] = x4q::out_bf16(acc[T][q], s);
          yo[size_t(rr) * (a.npg * 32) + 32 * pm + 16 * T + gq + 8] = x4q::out_bf16(acc[T][2 + q], s);
        }
      }
    }
  }
  pk::gbar(a.bar, nC);
  // ---- phase D (CTAs < npd): the SiLU rows (k_silu_q8's ops) and the down's pair c, a group a warp --------------
  if (c >= a.npd) return;
  {
    const int n = a.npg * 32;  // (1536)
    const int wpr = pk::kW / B, r = z / wpr, sub = z - r * wpr, nt = 32 * wpr, ti = 32 * sub + lane;
    const bool lv = r < B;
    const bf16 *gr = a.yg + size_t(lv ? r : 0) * n, *ur = a.yu + size_t(lv ? r : 0) * n;
    float amax = 0.f;
    if (lv)
      for (int i = 2 * ti; i < n; i += 2 * nt)
        amax = fmaxf(amax, fmaxf(fabsf(silu_mul1(gr, ur, i)), fabsf(silu_mul1(gr, ur, i + 1))));
    amax = gk::warp_max(amax);
    if (lane == 0) rmx[z] = amax;
    __syncthreads();
    if (lv) {
      float m = 0.f;
      for (int i = 0; i < wpr; i++) m = fmaxf(m, rmx[r * wpr + i]);
      const float sc = x4q::tok_scale(m), mu = x4q::tok_mult(sc);
      for (int i = 2 * ti; i < n; i += 2 * nt)
        *reinterpret_cast<uint16_t*>(&sq[r][i]) = uint16_t(x4q::tok_q2(silu_mul1(gr, ur, i), silu_mul1(gr, ur, i + 1), mu));
      if (ti == 0) ss[r] = sc;
    }
  }
  __syncthreads();
  float st[2][4];
  if (dn) {
    d2::AOps o;
    d2::a_ops(fd, o);
    x4q::BRow b;
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      b.b[jj][0] = gq < B ? *reinterpret_cast<const uint32_t*>(&sq[gq & 3][128 * z + 32 * jj + 4 * t]) : 0u;
      b.b[jj][1] = gq < B ? *reinterpret_cast<const uint32_t*>(&sq[gq & 3][128 * z + 32 * jj + 16 + 4 * t]) : 0u;
    }
    d2::stage(o, b, st);
  }
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 1
  for (int k = 0; k < a.nscd; k++) {
    if (z == k) {
      if (k) {
#pragma unroll
        for (int v = 0; v < 8; v++) acc[v >> 2][v & 3] = xs[0][v][lane];
      }
      d2::join(acc, st, fd.s);
      if (k + 1 < a.nscd) {
#pragma unroll
        for (int v = 0; v < 8; v++) xs[0][v][lane] = acc[v >> 2][v & 3];
      }
    }
    if (k + 1 < a.nscd) __syncthreads();
  }
  if (z != a.nscd - 1) return;
#pragma unroll
  for (int q = 0; q < 2; q++) {
    const int rr = 2 * t + q;
    if (rr >= B) continue;
    const float s = ss[rr];
#pragma unroll
    for (int T = 0; T < 2; T++) {
      a.ylow[size_t(rr) * kLcRank + 32 * c + 16 * T + gq] = x4q::out_bf16(acc[T][q], s);
      a.ylow[size_t(rr) * kLcRank + 32 * c + 16 * T + gq + 8] = x4q::out_bf16(acc[T][2 + q], s);
    }
  }
}
}  // namespace

void dhead_lcpk(const bf16* lowp, int B, const bf16* scale, bf16* low, const DLin& lco, const bf16* L, long ldl,
                float* out, long ldo, const int* slot, int step, int nd, float* qs, const float* temp,
                const uint64_t* seed, const uint64_t* ctr, int* tok, bool drawn, const DLin* lcg, const DLin* lcu,
                const DLin* lcd, const bf16* zh, const bf16* emb, const bf16* lce, float eps, bf16* yg, bf16* yu,
                cudaStream_t s) {
  if (B <= 0) return;
  const bool nx = lcg != nullptr;
  static int nsm0 = 0;
  if (!nsm0) CUDA_CHECK(cudaDeviceGetAttribute(&nsm0, cudaDevAttrMultiProcessorCount, 0));
  if (B > 4 || lco.k != kLcRank || lco.nsc != 1 || (nx && nsm0 < lcg->npairs) ||  // (≤ 2 gate / up pairs a CTA)
     
      (nx && (lcg->k != 6144 || lcu->k != 6144 || lcg->npairs != lcu->npairs || lcg->nsc > 48 || lcd->nsc > pk::kW ||
              lcd->k != lcg->n || lcd->n != kLcRank)))
    qlog::fail("dhead", "lcpk: B %d or the correction's shapes", B);
  static int nsm = 0;
  static pk::Arg* parts = nullptr;
  static uint64_t* wparts = nullptr;
  static pk::Sync* bar = nullptr;
  if (!nsm) {  // (the first call is never inside a graph capture: the drafting's first call of a key is eager)
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaMalloc(&parts, size_t(nsm) * 4 * sizeof(pk::Arg)));
    CUDA_CHECK(cudaMalloc(&wparts, size_t(nsm) * 4 * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&bar, sizeof(pk::Sync)));
    CUDA_CHECK(cudaMemset(bar, 0, sizeof(pk::Sync)));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  PkArgs a{};
  a.wo = lco.w, a.npo = lco.npairs, a.lowp = lowp, a.scale = scale, a.low = low, a.L = L, a.ldl = ldl, a.out = out;
  a.ldo = ldo, a.slot = slot, a.step = step, a.nd = nd, a.qs = qs, a.V = lco.n, a.B = B;
  a.temp = temp, a.seed = seed, a.ctr = ctr, a.tok = tok, a.drawn = drawn;
  a.next = nx;
  if (nx) {
    a.wg = lcg->w, a.wu = lcu->w, a.wd = lcd->w, a.npg = lcg->npairs, a.nscg = lcg->nsc, a.npd = lcd->npairs;
    a.nscd = lcd->nsc, a.zh = zh, a.emb = emb, a.lce = lce, a.eps = eps, a.yg = yg, a.yu = yu;
    a.ylow = const_cast<bf16*>(lowp);
  }
  a.parts = parts, a.wparts = wparts, a.bar = bar;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(nsm)), cfg.blockDim = dim3(pk::kT), cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_lcpk, a));
  CUDA_CHECK(cudaGetLastError());
}

// ---- P3246 dfly_mlppk: a drafter layer's MLP between its two all-reduces as one persistent launch (dhead.h) ---------
namespace {
namespace mp {
constexpr int kT = 512, kW = kT / 32, kNV = 12;  // k_norm2_q8's CTA: 384 threads (n 3072 / 8), 12 warps
// x4q::ldb's words with coherent loads (rows written by other CTAs of this launch: not the read-only path)
__device__ __forceinline__ void ldb_cg(x4q::BRow& d, const uint8_t* row, int sc, int t) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    d.b[j][0] = row ? __ldcg(reinterpret_cast<const unsigned*>(row + 128 * sc + 32 * j + 4 * t)) : 0u;
    d.b[j][1] = row ? __ldcg(reinterpret_cast<const unsigned*>(row + 128 * sc + 32 * j + 16 + 4 * t)) : 0u;
  }
}
// norm.cu norm8 with its 12-warp CTA played by threads < 384 of this one (on: tid < n / 8)
__device__ __forceinline__ void norm8x(float (&x)[8], bool on, const bf16* __restrict__ w, int n, float eps,
                                       float* red) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float sq = 0.f;
  if (on) {
#pragma unroll
    for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
  if (lane == 0 && warp < kNV) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
  for (int i = 1; i < kNV; i++) tot = __fadd_rn(tot, red[i]);
  __syncthreads();
  if (!on) return;
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), eps));
  float g[8];
  unpack8f(*reinterpret_cast<const uint4*>(w + threadIdx.x * 8), g);
#pragma unroll
  for (int v = 0; v < 8; v++) x[v] = __fmul_rn(__fmul_rn(x[v], r), g[v]);
}
// one GEMM phase: this CTA's pairs [c·np/nC, (c+1)·np/nC) of W (pairs < np1) ‖ W2, S = kW / pairs warps a pair, the
// groups round-robin (k_dec3's form: round r — group r·S + z of every warp z — its stages for all NT tiles, then the
// round's groups join the running sum in k order through shared memory, one barrier a group); the owner of the last
// group stores bf16(acc · s_tok)
template <int NT>
__device__ void gemm_phase(const uint8_t* W, int np1, const uint8_t* W2, int np, int nsc, const uint8_t* q, int ldq,
                           const float* qs, int M, bf16* y1, int ld1, bf16* y2, int ld2, float (*xs)[32]) {
  const int nC = gridDim.x, c = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2,
            t = lane & 3;
  const int q0 = int(long(c) * np / nC), npc = int(long(c + 1) * np / nC) - q0;
  if (npc <= 0) return;  // (no barrier inside for such a CTA: npc is CTA-uniform)
  const int S = kW / npc, j = w / S, z = w - j * S;
  const bool live = j < npc;
  const int pp = q0 + (live ? j : 0);
  const bool sec = pp >= np1;
  const int pm = sec ? pp - np1 : pp;
  const uint8_t* Wp = (sec ? W2 : W) + size_t(pm) * nsc * x4q::kSuperB;
  const uint8_t* rows[NT];
#pragma unroll
  for (int n = 0; n < NT; n++) rows[n] = 8 * n + gq < M ? q + size_t(8 * n + gq) * ldq : nullptr;
  const int R = (nsc + S - 1) / S;
  x4q::Sc f[2];
  if (live && z < nsc) x4q::sc_load(f[0], Wp + size_t(z) * x4q::kSuperB, lane);
  if (live && S + z < nsc) x4q::sc_load(f[1], Wp + size_t(S + z) * x4q::kSuperB, lane);
  float acc[NT][2][4];
  float(*xj)[32] = xs + size_t(live ? j : 0) * NT * 8;
#pragma unroll 1
  for (int r = 0; r < R; r++) {
    const int gz = r * S + z;
    float st[NT][2][4];
    uint2 sg = make_uint2(0u, 0u);
    if (live && gz < nsc) {
      d2::AOps o;
      d2::a_ops(f[r & 1], o);
      sg = f[r & 1].s;
      if (gz + 2 * S < nsc) x4q::sc_load(f[r & 1], Wp + size_t(gz + 2 * S) * x4q::kSuperB, lane);
#pragma unroll
      for (int n = 0; n < NT; n++) {
        x4q::BRow b;
        ldb_cg(b, rows[n], gz, t);
        d2::stage(o, b, st[n]);
      }
    }
    const int ge = min(nsc, (r + 1) * S);
    for (int gg = r * S; gg < ge; gg++) {
      if (live && gg == gz) {
        if (gg == 0) {
#pragma unroll
          for (int n = 0; n < NT; n++)
#pragma unroll
            for (int T = 0; T < 2; T++) acc[n][T][0] = acc[n][T][1] = acc[n][T][2] = acc[n][T][3] = 0.f;
        } else {
#pragma unroll
          for (int n = 0; n < NT; n++)
#pragma unroll
            for (int v = 0; v < 8; v++) acc[n][v >> 2][v & 3] = xj[8 * n + v][lane];
        }
#pragma unroll
        for (int n = 0; n < NT; n++) d2::join(acc[n], st[n], sg);
        if (gg + 1 < nsc) {
#pragma unroll
          for (int n = 0; n < NT; n++)
#pragma unroll
            for (int v = 0; v < 8; v++) xj[8 * n + v][lane] = acc[n][v >> 2][v & 3];
        }
      }
      if (gg + 1 < nsc) __syncthreads();
    }
  }
  if (!live || z != (nsc - 1) % S) return;
  bf16* yo = sec ? y2 : y1;
  const int ld = sec ? ld2 : ld1;
#pragma unroll
  for (int n = 0; n < NT; n++)
#pragma unroll
    for (int cc = 0; cc < 2; cc++) {
      const int rr = 8 * n + 2 * t + cc;
      if (rr >= M) continue;
      const float s = __ldcg(qs + rr);
#pragma unroll
      for (int T = 0; T < 2; T++) {
        yo[size_t(rr) * ld + 32 * pm + 16 * T + gq] = x4q::out_bf16(acc[n][T][cc], s);
        yo[size_t(rr) * ld + 32 * pm + 16 * T + gq + 8] = x4q::out_bf16(acc[n][T][2 + cc], s);
      }
    }
}
}  // namespace mp

struct MpArgs {
  const bf16 *a, *w1, *b, *w2;  // rmsnorm2_q8: y = RMS_w1(a) (not stored), x = bf16(y + b) → sum_out, RMS_w2(x) → out
  bf16 *out, *sum_out;
  float eps;
  uint8_t* q;   // the FP8 rows (gate / up's, then the down's)
  float* qs;
  const uint8_t *wg, *wu, *wd;
  int npg, nscg, npd, nscd;
  bf16 *yg, *yu, *y;  // gate / up [M][npg·32], the down's output [M][npd·32]
  int M;
  pk::Sync* bar;
};

template <int NT>
__global__ void __launch_bounds__(mp::kT, 1) k_mlppk(MpArgs a) {
  __shared__ float red[3][32];
  __shared__ float xs[6 * NT * 8][32];
  const int nC = gridDim.x, c = blockIdx.x, tid = threadIdx.x, n = 3072, ng = a.npg * 32;
  // ---- phase N: k_norm2_q8's rows (row c, c + nC, …) -----------------------------------------------------------
  for (int t = c; t < a.M; t += nC) {
    const bool on = tid * 8 < n;
    const size_t o = size_t(t) * n + tid * 8;
    float x[8];
    if (on) unpack8f(*reinterpret_cast<const uint4*>(a.a + o), x);
    mp::norm8x(x, on, a.w1, n, a.eps, red[0]);
    if (on) {
      const uint4 yv = pack8f(x);
      unpack8f(yv, x);
      float cb[8];
      unpack8f(*reinterpret_cast<const uint4*>(a.b + o), cb);
#pragma unroll
      for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(x[v], cb[v])));
      *reinterpret_cast<uint4*>(a.sum_out + o) = pack8f(x);
    }
    mp::norm8x(x, on, a.w2, n, a.eps, red[1]);
    float am = 0.f;
    if (on) {
      *reinterpret_cast<uint4*>(a.out + o) = pack8f(x);
      const uint4 u = pack8f(x);
      unpack8f(u, x);
#pragma unroll
      for (int v = 0; v < 8; v++) am = fmaxf(am, fabsf(x[v]));
    }
    am = gk::warp_max(am);
    if ((tid & 31) == 0) red[2][tid >> 5] = am;
    __syncthreads();
    float m = 0.f;
    for (int i = 0; i < mp::kW; i++) m = fmaxf(m, red[2][i]);
    const float sc = x4q::tok_scale(m), mu = x4q::tok_mult(sc);
    if (on) {
      const uint4 u = pack8f(x);
      *reinterpret_cast<uint2*>(a.q + size_t(t) * n + tid * 8) = codes8(u, mu);
    }
    if (tid == 0) a.qs[t] = sc;
    __syncthreads();
  }
  pk::gbar(a.bar, nC);
  // ---- phase GU: the MLP's gate / up --------------------------------------------------------------------------------
  mp::gemm_phase<NT>(a.wg, a.npg, a.wu, 2 * a.npg, a.nscg, a.q, n, a.qs, a.M, a.yg, ng, a.yu, ng, xs);
  pk::gbar(a.bar, nC);
  // ---- phase S: k_silu_q8's rows -------------------------------------------------------------------------------
  for (int r = c; r < a.M; r += nC) {
    const bf16 *gr = a.yg + size_t(r) * ng, *ur = a.yu + size_t(r) * ng;
    float amax = 0.f;
    for (int i = 2 * tid; i < ng; i += 2 * mp::kT)
      amax = fmaxf(amax, fmaxf(fabsf(silu_mul1(gr, ur, i)), fabsf(silu_mul1(gr, ur, i + 1))));
    amax = gk::warp_max(amax);
    if ((tid & 31) == 0) red[2][tid >> 5] = amax;
    __syncthreads();
    float m = 0.f;
    for (int i = 0; i < mp::kW; i++) m = fmaxf(m, red[2][i]);
    const float sc = x4q::tok_scale(m), mu = x4q::tok_mult(sc);
    for (int i = 2 * tid; i < ng; i += 2 * mp::kT)
      *reinterpret_cast<uint16_t*>(a.q + size_t(r) * ng + i) =
          uint16_t(x4q::tok_q2(silu_mul1(gr, ur, i), silu_mul1(gr, ur, i + 1), mu));
    if (tid == 0) a.qs[r] = sc;
    __syncthreads();
  }
  pk::gbar(a.bar, nC);
  // ---- phase D: the down ------------------------------------------------------------------------------------------------
  mp::gemm_phase<NT>(a.wd, a.npd, nullptr, a.npd, a.nscd, a.q, ng, a.qs, a.M, a.y, a.npd * 32, nullptr, 0, xs);
}
}  // namespace

void dhead_mlppk(const bf16* a, const bf16* w1, const bf16* b, const bf16* w2, int M, float eps, bf16* out,
                 bf16* sum_out, uint8_t* q, float* qs, const DLin& mg, const DLin& mu, const DLin& md, bf16* yg,
                 bf16* yu, bf16* y, cudaStream_t s) {
  if (M <= 0) return;
  static int nsm = 0;
  static pk::Sync* bar = nullptr;
  if (!nsm) {
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
    CUDA_CHECK(cudaMalloc(&bar, sizeof(pk::Sync)));
    CUDA_CHECK(cudaMemset(bar, 0, sizeof(pk::Sync)));
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  if (M > 32 || mg.k != 3072 || mu.k != 3072 || mg.npairs != mu.npairs || md.k != mg.n || md.n != 3072 ||
      (2 * mg.npairs + nsm - 1) / nsm > 6 || (md.npairs + nsm - 1) / nsm > 6)
    qlog::fail("dhead", "mlppk: M %d or the MLP's shapes", M);
  MpArgs x{};
  x.a = a, x.w1 = w1, x.b = b, x.w2 = w2, x.out = out, x.sum_out = sum_out, x.eps = eps, x.q = q, x.qs = qs;
  x.wg = mg.w, x.wu = mu.w, x.wd = md.w, x.npg = mg.npairs, x.nscg = mg.nsc, x.npd = md.npairs, x.nscd = md.nsc;
  x.yg = yg, x.yu = yu, x.y = y, x.M = M, x.bar = bar;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(unsigned(nsm)), cfg.blockDim = dim3(mp::kT), cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  const int NT = (M + 7) / 8;
  if (NT == 1) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_mlppk<1>, x));
  else if (NT == 2) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_mlppk<2>, x));
  else if (NT == 3) CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_mlppk<3>, x));
  else CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_mlppk<4>, x));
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
