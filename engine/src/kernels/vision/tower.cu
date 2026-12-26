// tower.cu — Hy4.1-flash's vision-tower ops (tower.h has the math and the contracts).
//
// Day-1 checklist (docs/ladder.md):
//   Family: vision tower small ops (patchify, embed + position table, LayerNorm / RMSNorm rows, GELU, the merger's
//   unfold and placement)  Formats: bf16  Regimes: prefill only (one call an image, between steps)
//   - One entry per op, M any; a row's bits never depend on M or the other rows (one warp / thread a row piece).   ✓
//   - The GEMMs are the common kernels/linear lin_forward (bias columns), the attention the common vit::attn.     ✓
//   - Floor: the encode's FLOPs at the bf16 MMA peak, printed by engine/tests/test_vision.py beside its ms.        ✓
//   - v1: one warp a 1152-row (9 pieces of 4 a lane), one thread 8 values elsewhere. No PDL, no graph (an encode
//     is a few hundred launches on one stream).
#include <cmath>
#include <cstring>

#include "core/log.h"
#include "kernels/vision/tower.h"

namespace PLUS_NS {
namespace vis {
namespace {

__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// torch's erf GELU in fp32 (opmath): x · 0.5 · (1 + erf(x · M_SQRT1_2)), left to right, no contraction (Muse Glimmer's
// tower.cu gelu_erf)
__device__ __forceinline__ float gelu_erf(float x) {
  return __fmul_rn(__fmul_rn(x, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(x, 0.70710678118654752440f))));
}
__device__ __forceinline__ float warp_sum(float s) {
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  return s;
}

constexpr int kC4 = kDim / 4 / 32;  // 9 pieces of 4 values a lane: a 1152-row a warp
static_assert(kC4 * 4 * 32 == kDim, "1152 = 9 · 128");
__device__ __forceinline__ int off4(int c, int lane) { return (c * 32 + lane) * 4; }

__device__ __forceinline__ void load4(const bf16* p, float (&v)[4]) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
  for (int e = 0; e < 4; e++) v[e] = __bfloat162float(b[e]);
}
__device__ __forceinline__ void store4(bf16* p, const float (&v)[4]) {  // v already bf16 values (exact)
  bf16 o[4];
#pragma unroll
  for (int e = 0; e < 4; e++) o[e] = __float2bfloat16_rn(v[e]);
  *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(o);
}

// LayerNorm of one row (v: the row's bf16 values in fp32, lane's 9 pieces) → y (a row of kNormLd: 1152 values, 1.0 at
// 1152, zeros to 1216 — the next GEMM's bias column)
__device__ __forceinline__ void ln_row(const float (&v)[kC4][4], const bf16* __restrict__ w, const bf16* __restrict__ b,
                                       bf16* y, int lane) {
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < kC4; c++)
#pragma unroll
    for (int e = 0; e < 4; e++) s += v[c][e];
  const float mean = __fdiv_rn(warp_sum(s), float(kDim));
  float q = 0.f;
#pragma unroll
  for (int c = 0; c < kC4; c++)
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float d = v[c][e] - mean;
      q = fmaf(d, d, q);
    }
  const float rs = rsqrtf(__fdiv_rn(warp_sum(q), float(kDim)) + kEps);
#pragma unroll
  for (int c = 0; c < kC4; c++) {
    float wv[4], bv[4], o[4];
    load4(w + off4(c, lane), wv);
    load4(b + off4(c, lane), bv);
#pragma unroll
    for (int e = 0; e < 4; e++) o[e] = fmaf(wv[e], __fmul_rn(v[c][e] - mean, rs), bv[e]);
    store4(y + off4(c, lane), o);
  }
  // the bias column: 64 values, 2 a lane
  const uint32_t one = lane == 0 ? 0x3f80u : 0u;  // bf16 1.0 in the low half of lane 0's pair
  reinterpret_cast<uint32_t*>(y + kDim)[lane] = one;
}

// ---- kernels --------------------------------------------------------------------------------------------------------
__global__ void k_patchify(const uint8_t* __restrict__ rgb, int gh, int gw, const bf16* __restrict__ table, bf16* x) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-feature piece of a patch row
  constexpr int per = kPatchFeat / 8;
  if (id >= long(gh) * gw * per) return;
  const int p = int(id / per), f0 = int(id % per) * 8;
  const int i = p / gw, j = p % gw, c = f0 / 256, py = (f0 % 256) / 16, px0 = f0 % 16;
  const long W = long(gw) * kPatch;
  const uint8_t* src = rgb + ((long(i) * kPatch + py) * W + long(j) * kPatch + px0) * 3 + c;
  bf16 o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = table[src[3 * e]];
  *reinterpret_cast<uint4*>(x + size_t(p) * kPatchFeat + f0) = *reinterpret_cast<const uint4*>(o);
}

// one warp a patch row p = (i, j): e = bf16(bf16(y + b) + bf16(pos)), r = e, n = LayerNorm(e) (block 0's)
__global__ void k_embed(const bf16* __restrict__ y, const bf16* __restrict__ b, const bf16* __restrict__ tab, int gh,
                        int gw, float rh, float rw, const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b,
                        bf16* r, bf16* n) {
  const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (p >= gh * gw) return;
  const int i = p / gw, j = p % gw;
  // PyTorch upsample_bilinear2d (align_corners False, given scales): area_pixel_compute_source_index's expression
  float h1r = rh * (i + 0.5f) - 0.5f;
  h1r = h1r < 0.f ? 0.f : h1r;
  const int h1 = int(h1r), h1p = h1 < kPosSide - 1 ? 1 : 0;
  const float h1l = h1r - h1, h0l = 1.f - h1l;
  float w1r = rw * (j + 0.5f) - 0.5f;
  w1r = w1r < 0.f ? 0.f : w1r;
  const int w1 = int(w1r), w1p = w1 < kPosSide - 1 ? 1 : 0;
  const float w1l = w1r - w1, w0l = 1.f - w1l;
  const bf16* t00 = tab + size_t(1 + h1 * kPosSide + w1) * kDim;  // weight[1:] as [128][128]
  const bf16* t01 = t00 + size_t(w1p) * kDim;
  const bf16* t10 = t00 + size_t(h1p) * kPosSide * kDim;
  const bf16* t11 = t10 + size_t(w1p) * kDim;
  float v[kC4][4];
#pragma unroll
  for (int c = 0; c < kC4; c++) {
    const int o = off4(c, lane);
    float yv[4], bv[4], a[4], bb[4], cc[4], d[4];
    load4(y + size_t(p) * kDim + o, yv);
    load4(b + o, bv);
    load4(t00 + o, a), load4(t01 + o, bb), load4(t10 + o, cc), load4(t11 + o, d);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float pos = h0l * (w0l * a[e] + w1l * bb[e]) + h1l * (w0l * cc[e] + w1l * d[e]);  // the kernel's expression
      v[c][e] = bf16r(bf16r(yv[e] + bv[e]) + bf16r(pos));
    }
    store4(r + size_t(p) * kDim + o, v[c]);
  }
  ln_row(v, ln_w, ln_b, n + size_t(p) * kNormLd, lane);
}

// one warp a row: r = bf16(r + a), y = LayerNorm(r)
__global__ void k_add_ln(bf16* r, const bf16* __restrict__ a, const bf16* __restrict__ w, const bf16* __restrict__ b,
                         bf16* y, int P) {
  const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (p >= P) return;
  float v[kC4][4];
#pragma unroll
  for (int c = 0; c < kC4; c++) {
    const int o = off4(c, lane);
    load4(r + size_t(p) * kDim + o, v[c]);
    if (a) {
      float av[4];
      load4(a + size_t(p) * kDim + o, av);
#pragma unroll
      for (int e = 0; e < 4; e++) v[c][e] = bf16r(v[c][e] + av[e]);
      store4(r + size_t(p) * kDim + o, v[c]);
    }
  }
  ln_row(v, w, b, y + size_t(p) * kNormLd, lane);
}

// one warp a row: r = bf16(r + a), y = bf16(bf16(r · rsqrt(mean(r²) + eps)) · w)
__global__ void k_add_rms(bf16* r, const bf16* __restrict__ a, const bf16* __restrict__ w, bf16* y, int P) {
  const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (p >= P) return;
  float v[kC4][4], ss = 0.f;
#pragma unroll
  for (int c = 0; c < kC4; c++) {
    const int o = off4(c, lane);
    load4(r + size_t(p) * kDim + o, v[c]);
    if (a) {
      float av[4];
      load4(a + size_t(p) * kDim + o, av);
#pragma unroll
      for (int e = 0; e < 4; e++) v[c][e] = bf16r(v[c][e] + av[e]);
      store4(r + size_t(p) * kDim + o, v[c]);
    }
#pragma unroll
    for (int e = 0; e < 4; e++) ss = fmaf(v[c][e], v[c][e], ss);
  }
  const float rs = rsqrtf(__fdiv_rn(warp_sum(ss), float(kDim)) + kEps);
#pragma unroll
  for (int c = 0; c < kC4; c++) {
    float wv[4], o[4];
    load4(w + off4(c, lane), wv);
#pragma unroll
    for (int e = 0; e < 4; e++) o[e] = __fmul_rn(bf16r(__fmul_rn(v[c][e], rs)), wv[e]);
    store4(y + size_t(p) * kDim + off4(c, lane), o);
  }
}

__global__ void k_bias_col(bf16* x, int rows, int ld, int col) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x, w = ld - col;
  if (id >= long(rows) * w) return;
  const long rr = id / w, cc = id % w;
  x[size_t(rr) * ld + col + cc] = __float2bfloat16_rn(cc == 0 ? 1.f : 0.f);
}

__global__ void k_gelu_col(const bf16* __restrict__ g, bf16* h, int M) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-value piece of an h row
  constexpr int per = kInterLd / 8;
  static_assert(kInter % 8 == 0, "fc1 rows in 8-value pieces");
  if (id >= long(M) * per) return;
  const int m = int(id / per), c0 = int(id % per) * 8;
  bf16 o[8];
  if (c0 < kInter) {
    const uint4 u = *reinterpret_cast<const uint4*>(g + size_t(m) * kInter + c0);
    const bf16* b = reinterpret_cast<const bf16*>(&u);
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __float2bfloat16_rn(gelu_erf(__bfloat162float(b[e])));
  } else {
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = __float2bfloat16_rn(c0 + e == kInter ? 1.f : 0.f);
  }
  *reinterpret_cast<uint4*>(h + size_t(m) * kInterLd + c0) = *reinterpret_cast<const uint4*>(o);
}

__global__ void k_unfold(const bf16* __restrict__ n, int gh, int gw, bf16* u) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;  // one 8-value piece of a u row
  constexpr int per = kMergeK / 8;
  const int cw = gw / 2;
  if (id >= long(gh / 2) * cw * per) return;
  const int l = int(id / per), k0 = int(id % per) * 8;
  const int part = k0 / kDim, c = k0 % kDim, ky = part >> 1, kx = part & 1;
  const int ci = l / cw, cj = l % cw;
  const size_t src = (size_t(2 * ci + ky) * gw + 2 * cj + kx) * kDim + c;
  *reinterpret_cast<uint4*>(u + size_t(l) * kMergeK + k0) = *reinterpret_cast<const uint4*>(n + src);
}

__global__ void k_bias_gelu(const bf16* __restrict__ y, const bf16* __restrict__ b, bf16* g, int L) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr int per = kMergeHid / 8;
  if (id >= long(L) * per) return;
  const int l = int(id / per), c0 = int(id % per) * 8;
  const uint4 yu = *reinterpret_cast<const uint4*>(y + size_t(l) * kMergeHid + c0);
  const uint4 bu = *reinterpret_cast<const uint4*>(b + c0);
  const bf16 *yb = reinterpret_cast<const bf16*>(&yu), *bb = reinterpret_cast<const bf16*>(&bu);
  bf16 o[8];
#pragma unroll
  for (int e = 0; e < 8; e++)
    o[e] = __float2bfloat16_rn(gelu_erf(bf16r(__bfloat162float(yb[e]) + __bfloat162float(bb[e]))));
  *reinterpret_cast<uint4*>(g + size_t(l) * kMergeHid + c0) = *reinterpret_cast<const uint4*>(o);
}

__global__ void k_place(const bf16* __restrict__ y, const bf16* __restrict__ b, const bf16* __restrict__ nl, int rows,
                        int cols, bf16* out) {
  const long id = long(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr int per = kOut / 8;
  if (id >= long(rows) * (cols + 1) * per) return;
  const int o = int(id / per), c0 = int(id % per) * 8;
  const int ci = o / (cols + 1), cj = o % (cols + 1);
  uint4 v;
  if (cj == cols) {
    v = *reinterpret_cast<const uint4*>(nl + c0);
  } else {
    const uint4 yu = *reinterpret_cast<const uint4*>(y + (size_t(ci) * cols + cj) * kOut + c0);
    const uint4 bu = *reinterpret_cast<const uint4*>(b + c0);
    const bf16 *yb = reinterpret_cast<const bf16*>(&yu), *bb = reinterpret_cast<const bf16*>(&bu);
    bf16 ob[8];
#pragma unroll
    for (int e = 0; e < 8; e++) ob[e] = __float2bfloat16_rn(__bfloat162float(yb[e]) + __bfloat162float(bb[e]));
    v = *reinterpret_cast<const uint4*>(ob);
  }
  *reinterpret_cast<uint4*>(out + size_t(o) * kOut + c0) = v;
}

__global__ void k_put_rows(bf16* e, int H, const int* __restrict__ rows, const bf16* __restrict__ src, bool zero) {
  const int i = blockIdx.x, row = rows[i];
  uint4* d = reinterpret_cast<uint4*>(e + size_t(row) * H);
  const uint4* s = reinterpret_cast<const uint4*>(src + size_t(i) * H);
  for (int c = threadIdx.x; c < H / 8; c += blockDim.x) d[c] = zero ? make_uint4(0, 0, 0, 0) : s[c];
}

unsigned grid(long threads) { return unsigned((threads + 255) / 256); }

}  // namespace

// ---- host -----------------------------------------------------------------------------------------------------------
void pixel_table(uint16_t* t) {
  for (int v = 0; v < 256; v++) {
    const float x = (float(v) - 127.5f) / 127.5f;  // IEEE fp32 sub and div (torchvision normalize)
    uint32_t u;
    std::memcpy(&u, &x, 4);
    t[v] = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to nearest even (finite)
  }
}

void patchify(const uint8_t* rgb, int gh, int gw, const bf16* table, bf16* x, cudaStream_t s) {
  const long n = long(gh) * gw * (kPatchFeat / 8);
  k_patchify<<<grid(n), 256, 0, s>>>(rgb, gh, gw, table, x);
}

void embed(const bf16* y, const bf16* b, const bf16* tab, int gh, int gw, const bf16* ln_w, const bf16* ln_b, bf16* r,
           bf16* n, cudaStream_t s) {
  // F.interpolate(scale_factor=((h + 0.1) / 128, (w + 0.1) / 128)): the op's scale = float(1.0 / scale_factor), the
  // factor and the quotient in double (compute_scales_value)
  const float rh = float(1.0 / ((gh + 0.1) / double(kPosSide))), rw = float(1.0 / ((gw + 0.1) / double(kPosSide)));
  k_embed<<<grid(long(gh) * gw * 32), 256, 0, s>>>(y, b, tab, gh, gw, rh, rw, ln_w, ln_b, r, n);
}

void add_ln(bf16* r, const bf16* a, const bf16* w, const bf16* b, bf16* y, int P, cudaStream_t s) {
  k_add_ln<<<grid(long(P) * 32), 256, 0, s>>>(r, a, w, b, y, P);
}

void add_rms(bf16* r, const bf16* a, const bf16* w, bf16* y, int P, cudaStream_t s) {
  k_add_rms<<<grid(long(P) * 32), 256, 0, s>>>(r, a, w, y, P);
}

void bias_col(bf16* x, int rows, int ld, int col, cudaStream_t s) {
  k_bias_col<<<grid(long(rows) * (ld - col)), 256, 0, s>>>(x, rows, ld, col);
}

void gelu_col(const bf16* g, bf16* h, int M, cudaStream_t s) {
  k_gelu_col<<<grid(long(M) * (kInterLd / 8)), 256, 0, s>>>(g, h, M);
}

void unfold(const bf16* n, int gh, int gw, bf16* u, cudaStream_t s) {
  k_unfold<<<grid(long(gh / 2) * (gw / 2) * (kMergeK / 8)), 256, 0, s>>>(n, gh, gw, u);
}

void bias_gelu(const bf16* y, const bf16* b, bf16* g, int L, cudaStream_t s) {
  k_bias_gelu<<<grid(long(L) * (kMergeHid / 8)), 256, 0, s>>>(y, b, g, L);
}

void place(const bf16* y, const bf16* b, const bf16* newline, int rows, int cols, bf16* out, cudaStream_t s) {
  k_place<<<grid(long(rows) * (cols + 1) * (kOut / 8)), 256, 0, s>>>(y, b, newline, rows, cols, out);
}

void put_rows(bf16* e, int H, const int* rows, int n, const bf16* src, bool zero, cudaStream_t s) {
  if (n <= 0) return;
  if (H % 8) qlog::fail("vision", "put_rows: H %d (a multiple of 8)", H);
  k_put_rows<<<n, 256, 0, s>>>(e, H, rows, src, zero);
}

}  // namespace vis
}  // namespace PLUS_NS
