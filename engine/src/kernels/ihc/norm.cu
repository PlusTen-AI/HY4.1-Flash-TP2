// norm.cu — plain RMSNorm with the optional fused TP2 partial sum (contract: ihc.h "RMSNorm"); rmsnorm_q8 (P3211): the
// same kernel that also quantizes its output rows by the official per-token FP8 rule (kernels/expert/fmt_int4_a8.cuh
// act_tok's ops).
#include "core/log.h"
#include "kernels/expert/fmt_int4_a8.cuh"
#include "kernels/ihc/ihc.h"

namespace hy41 {
namespace {

__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// one CTA a row, thread i owns 8i..8i+7; threads past n/8 contribute 0 to the fold. Q: also the output row's e4m3
// codes q [t][ldq] and token scale qs[t] (act_tok: amax over the row's bf16 values — fmax, exact in any order —, s =
// tok_scale(amax), the codes tok_q2 of value pairs), and a PDL trigger at entry (a dependent GEMM may request weights)
template <bool Q>
__global__ void k_rmsnorm(const bf16* __restrict__ a, const bf16* __restrict__ b, const bf16* __restrict__ w, int n,
                          float eps, bf16* __restrict__ out, bf16* __restrict__ sum_out, uint8_t* __restrict__ q,
                          int ldq, float* __restrict__ qs) {
  if constexpr (Q) asm volatile("griddepcontrol.launch_dependents;\n" :::);
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  __shared__ float red[32];
  const bool on = tid * 8 < n;
  const size_t o = size_t(t) * n + tid * 8;
  float x[8];
  float sq = 0.f;
  if (on) {
    unpack8(*reinterpret_cast<const uint4*>(a + o), x);
    if (b) {
      float y[8];
      unpack8(*reinterpret_cast<const uint4*>(b + o), y);
#pragma unroll
      for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(x[v], y[v])));
      if (sum_out) *reinterpret_cast<uint4*>(sum_out + o) = pack8(x);
    }
#pragma unroll
    for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
  if (lane == 0) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
  for (int i = 1; i < nw; i++) tot = __fadd_rn(tot, red[i]);
  if constexpr (!Q) {
    if (!on) return;
  }
  if (on) {
    const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), eps));
    float g[8];
    unpack8(*reinterpret_cast<const uint4*>(w + tid * 8), g);
#pragma unroll
    for (int v = 0; v < 8; v++) x[v] = __fmul_rn(__fmul_rn(x[v], r), g[v]);
    *reinterpret_cast<uint4*>(out + o) = pack8(x);
  }
  if constexpr (Q) {
    __shared__ float rm[32];
    float am = 0.f;
    if (on) {
#pragma unroll
      for (int v = 0; v < 8; v++) {
        x[v] = __bfloat162float(__float2bfloat16_rn(x[v]));  // (the stored value)
        am = fmaxf(am, fabsf(x[v]));
      }
    }
    am = gk::warp_max(am);
    if (lane == 0) rm[warp] = am;
    __syncthreads();
    float m = 0.f;
    for (int i = 0; i < nw; i++) m = fmaxf(m, rm[i]);
    const float sc = expert::int4a8::tok_scale(m), mu = expert::int4a8::tok_mult(sc);
    if (on) {
      uint32_t c[2];
#pragma unroll
      for (int h = 0; h < 2; h++)
        c[h] = expert::int4a8::tok_q2(x[4 * h], x[4 * h + 1], mu) |
               expert::int4a8::tok_q2(x[4 * h + 2], x[4 * h + 3], mu) << 16;
      *reinterpret_cast<uint2*>(q + size_t(t) * ldq + tid * 8) = make_uint2(c[0], c[1]);
    }
    if (tid == 0) qs[t] = sc;
  }
}

// ---- P3216 dfly_fuse2: fused forms of k_rmsnorm (the same thread layout, sums and products: the same bits) ----------
// k_rmsnorm's reduction and scaling of the thread's x[8] (on: thread within n / 8) by w → x, the CTA's red[] its own
__device__ __forceinline__ void norm8(float (&x)[8], bool on, const bf16* __restrict__ w, int n, float eps,
                                      float* red) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  float sq = 0.f;
  if (on) {
#pragma unroll
    for (int v = 0; v < 8; v++) sq = fmaf(x[v], x[v], sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
  if (lane == 0) red[warp] = sq;
  __syncthreads();
  float tot = red[0];
  for (int i = 1; i < nw; i++) tot = __fadd_rn(tot, red[i]);
  if (!on) return;
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, float(n)), eps));
  float g[8];
  unpack8(*reinterpret_cast<const uint4*>(w + threadIdx.x * 8), g);
#pragma unroll
  for (int v = 0; v < 8; v++) x[v] = __fmul_rn(__fmul_rn(x[v], r), g[v]);
}
// the stored bf16 values of x[8] (as pack8 writes them) and their |max|
__device__ __forceinline__ float round8(float (&x)[8]) {
  float am = 0.f;
#pragma unroll
  for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(x[v])), am = fmaxf(am, fabsf(x[v]));
  return am;
}
__device__ __forceinline__ float block_max(float v, float* red) {  // fmax over the CTA (exact in any order)
  v = gk::warp_max(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float m = 0.f;
  for (int i = 0; i < nw; i++) m = fmaxf(m, red[i]);
  return m;
}
__device__ __forceinline__ uint2 q8x8(const float (&x)[8], float mu) {  // act_tok's codes of 8 values (pairs)
  namespace x4 = expert::int4a8;
  return make_uint2(x4::tok_q2(x[0], x[1], mu) | x4::tok_q2(x[2], x[3], mu) << 16,
                    x4::tok_q2(x[4], x[5], mu) | x4::tok_q2(x[6], x[7], mu) << 16);
}

// rmsnorm_pair_q8: row t → [left ; right] quantized as one 2n row (act_tok: amax over both halves)
__global__ void k_pair_q8(const bf16* __restrict__ L, long ldl, const int* __restrict__ lrow,
                          const bf16* __restrict__ lw, const bf16* __restrict__ R, long ldr,
                          const int* __restrict__ rrow, const bf16* __restrict__ rw, int n, float eps,
                          uint8_t* __restrict__ q, int ldq, float* __restrict__ qs) {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  __shared__ float red[3][32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const bool on = tid * 8 < n;
  float xl[8], xr[8];
  if (on) {
    unpack8(*reinterpret_cast<const uint4*>(L + size_t(lrow ? lrow[t] : t) * ldl + tid * 8), xl);
    unpack8(*reinterpret_cast<const uint4*>(R + size_t(rrow ? rrow[t] : t) * ldr + tid * 8), xr);
  }
  if (lw) norm8(xl, on, lw, n, eps, red[0]);  // (lw: a CTA-uniform branch)
  norm8(xr, on, rw, n, eps, red[1]);
  float am = 0.f;
  if (on) am = fmaxf(round8(xl), round8(xr));
  const float m = block_max(am, red[2]);
  namespace x4 = expert::int4a8;
  const float sc = x4::tok_scale(m), mu = x4::tok_mult(sc);
  if (on) {
    *reinterpret_cast<uint2*>(q + size_t(t) * ldq + tid * 8) = q8x8(xl, mu);
    *reinterpret_cast<uint2*>(q + size_t(t) * ldq + n + tid * 8) = q8x8(xr, mu);
  }
  if (tid == 0) qs[t] = sc;
}

// rmsnorm2_q8: y = RMS_w1(a) (stored y), x = bf16(y + b) (stored sum_out), out = RMS_w2(x) (stored) and its codes
__global__ void k_norm2_q8(const bf16* __restrict__ a, const bf16* __restrict__ w1, bf16* __restrict__ y,
                           const bf16* __restrict__ b, const bf16* __restrict__ w2, int n, float eps,
                           bf16* __restrict__ out, bf16* __restrict__ sum_out, uint8_t* __restrict__ q, int ldq,
                           float* __restrict__ qs) {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  __shared__ float red[3][32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const bool on = tid * 8 < n;
  const size_t o = size_t(t) * n + tid * 8;
  float x[8];
  if (on) unpack8(*reinterpret_cast<const uint4*>(a + o), x);
  norm8(x, on, w1, n, eps, red[0]);
  if (on) {
    const uint4 yv = pack8(x);
    if (y) *reinterpret_cast<uint4*>(y + o) = yv;
    unpack8(yv, x);  // (the stored y)
    float c[8];
    unpack8(*reinterpret_cast<const uint4*>(b + o), c);
#pragma unroll
    for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(x[v], c[v])));
    if (sum_out) *reinterpret_cast<uint4*>(sum_out + o) = pack8(x);
  }
  norm8(x, on, w2, n, eps, red[1]);
  float am = 0.f;
  if (on) {
    *reinterpret_cast<uint4*>(out + o) = pack8(x);
    am = round8(x);
  }
  const float m = block_max(am, red[2]);
  namespace x4 = expert::int4a8;
  const float sc = x4::tok_scale(m), mu = x4::tok_mult(sc);
  if (on) *reinterpret_cast<uint2*>(q + size_t(t) * ldq + tid * 8) = q8x8(x, mu);
  if (tid == 0) qs[t] = sc;
}

// rmsnorm_head_q8 (P3218): row t (block row hr = hrow[t]): x = bf16(a + b) of row hr, h = RMS_w1(x) → H row hr; then
// from h as stored: z = RMS_w2(h) → zh row t, and h's codes → q row t (k_rmsnorm with b, then k_rmsnorm, then act_tok)
__global__ void k_head_q8(const bf16* __restrict__ a, const bf16* __restrict__ b, const bf16* __restrict__ w1,
                          const int* __restrict__ hrow, const bf16* __restrict__ w2, int n, float eps,
                          bf16* __restrict__ H, bf16* __restrict__ zh, uint8_t* __restrict__ q, int ldq,
                          float* __restrict__ qs) {
  asm volatile("griddepcontrol.launch_dependents;\n" :::);
  __shared__ float red[3][32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const bool on = tid * 8 < n;
  const size_t o = size_t(hrow[t]) * n + tid * 8, oz = size_t(t) * n + tid * 8;
  float x[8], z[8];
  if (on) {
    float y[8];
    unpack8(*reinterpret_cast<const uint4*>(a + o), x);
    unpack8(*reinterpret_cast<const uint4*>(b + o), y);
#pragma unroll
    for (int v = 0; v < 8; v++) x[v] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(x[v], y[v])));
  }
  norm8(x, on, w1, n, eps, red[0]);
  if (on) {
    const uint4 hv = pack8(x);
    *reinterpret_cast<uint4*>(H + o) = hv;
    unpack8(hv, x);  // (h as stored)
#pragma unroll
    for (int v = 0; v < 8; v++) z[v] = x[v];
  }
  norm8(z, on, w2, n, eps, red[1]);
  float am = 0.f;
  if (on) {
    *reinterpret_cast<uint4*>(zh + oz) = pack8(z);
    am = round8(x);  // (h's stored values: already bf16)
  }
  const float m = block_max(am, red[2]);
  namespace x4 = expert::int4a8;
  const float sc = x4::tok_scale(m), mu = x4::tok_mult(sc);
  if (on) *reinterpret_cast<uint2*>(q + size_t(t) * ldq + tid * 8) = q8x8(x, mu);
  if (tid == 0) qs[t] = sc;
}

}  // namespace

void rmsnorm_head_q8(const bf16* a, const bf16* b, const bf16* w1, const int* hrow, const bf16* w2, int T, int n,
                     float eps, bf16* H, bf16* zh, uint8_t* q, int ldq, float* qs, cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192 || ldq % 8) qlog::fail("norm", "head_q8: width %d, ldq %d", n, ldq);
  k_head_q8<<<T, cdiv(n / 8, 32) * 32, 0, s>>>(a, b, w1, hrow, w2, n, eps, H, zh, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_pair_q8(const bf16* L, long ldl, const int* lrow, const bf16* lw, const bf16* R, long ldr, const int* rrow,
                     const bf16* rw, int T, int n, float eps, uint8_t* q, int ldq, float* qs, cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192 || ldq % 8 || ldl % 8 || ldr % 8)
    qlog::fail("norm", "pair_q8: width %d, lds %ld %ld %d", n, ldl, ldr, ldq);
  k_pair_q8<<<T, cdiv(n / 8, 32) * 32, 0, s>>>(L, ldl, lrow, lw, R, ldr, rrow, rw, n, eps, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm2_q8(const bf16* a, const bf16* w1, bf16* y, const bf16* b, const bf16* w2, int T, int n, float eps,
                 bf16* out, bf16* sum_out, uint8_t* q, int ldq, float* qs, cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192 || ldq % 8) qlog::fail("norm", "norm2_q8: width %d, ldq %d", n, ldq);
  k_norm2_q8<<<T, cdiv(n / 8, 32) * 32, 0, s>>>(a, w1, y, b, w2, n, eps, out, sum_out, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
             cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192) qlog::fail("norm", "width %d (multiple of 8, ≤ 8192)", n);
  const int threads = cdiv(n / 8, 32) * 32;
  k_rmsnorm<false><<<T, threads, 0, s>>>(a, b, w, n, eps, out, b ? sum_out : nullptr, nullptr, 0, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_q8(const bf16* a, const bf16* b, const bf16* w, int T, int n, float eps, bf16* out, bf16* sum_out,
                uint8_t* q, int ldq, float* qs, cudaStream_t s) {
  if (T <= 0) return;
  if (n % 8 || n > 8192 || ldq % 8) qlog::fail("norm", "q8: width %d (multiple of 8, ≤ 8192), ldq %d", n, ldq);
  const int threads = cdiv(n / 8, 32) * 32;
  k_rmsnorm<true><<<T, threads, 0, s>>>(a, b, w, n, eps, out, b ? sum_out : nullptr, q, ldq, qs);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy41
