// p2610_moe_route_ps.cuh — P2610 moe_route_ps (included by moe.cu inside its anonymous namespace, after p272): prefill
// router logits (T > 32) as P2604's tiles (32 tokens × 32 experts, warps of 8 tokens × 16 experts, the same staged rows,
// fp32 values and FMAs, the same transposed lane tree) run by persistent CTAs: one CTA an SM takes tiles b, b + G, …
// (tile = token block · 16 + expert block: neighbours share their x rows in L2), its 3-stage cp.async ring running on
// across the tile boundary (the next tile's first stages land under this tile's last steps and its tree / store), and
// one CTA barrier a step (wait → barrier → the next stage's copies → the FMAs) instead of two — so P2604's per-tile ring
// fill and epilogue, 1 CTA an SM, no longer stall the SM. The logit order is moe.h's (lane c's fmaf chain from 0 over
// k = 256i + 8c + j, i = 0..11, j = 0..7, then the xor tree 16 … 1, P2604's transposed form): same bits.
#pragma once

namespace p2610 {

using p272::kTE;
constexpr int TR = p272::kTR, NW = p272::kNW, ST = p272::kST;
using C = p272::Cfg<TR, NW, ST>;

template <class WT>
__global__ void __launch_bounds__(NW * 32, 1) k_logits(const bf16* __restrict__ x, const WT* __restrict__ wr, int T,
                                                        float* __restrict__ logits, int ntiles) {
  constexpr int kTT = C::TT, kStage = C::STAGE, NV = TR * 16, NT = NW * 32;
  constexpr int EB = kExperts / kTE;  // expert blocks a token block
  extern __shared__ __align__(16) uint16_t sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wt = (warp >> 1) * TR, we = (warp & 1) * 16;
  const int G = gridDim.x, mine = (ntiles - int(blockIdx.x) + G - 1) / G;  // this CTA's tiles
  const int nst = mine * kRI;                                              // its steps (12 a tile)
  auto stage = [&](int s, int b) {  // global step s of this CTA → buffer b: ROWS rows × 512 B
    const int tile = int(blockIdx.x) + (s / kRI) * G, i = s % kRI;
    const int t0 = (tile / EB) * kTT, e0 = (tile % EB) * kTE;
    uint16_t* st = sm + b * kStage;
#pragma unroll
    for (int q = 0; q < (C::ROWS * 32 + NT - 1) / NT; ++q) {
      const int p = q * NT + threadIdx.x, row = p >> 5, seg = p & 31;
      if (row < kTT)
        cp16(st + row * kRS + seg * 8, x + size_t(min(t0 + row, T - 1)) * kHidden + i * 256 + seg * 8, true);
      else if (row < C::ROWS)
        cp16(st + row * kRS + seg * 8, wr + size_t(e0 + row - kTT) * kHidden + i * 256 + seg * 8, true);
    }
  };
  float acc[TR][16] = {};
#pragma unroll
  for (int b = 0; b < ST - 1; ++b) {
    if (b < nst) stage(b, b);
    cp_commit();
  }
  for (int s = 0; s < nst; ++s) {
    cp_wait<ST - 2>();
    __syncthreads();  // step s landed for everyone; buffer (s − 1) % ST is free (every warp is past step s − 1)
    if (s + ST - 1 < nst) stage(s + ST - 1, (s + ST - 1) % ST);
    cp_commit();  // possibly empty: keeps the group count uniform
    const uint16_t* st = sm + (s % ST) * kStage;
#pragma unroll
    for (int jh = 0; jh < 2; ++jh) {  // P2604's step: j in two halves, each (r, q) chain j ascending
      float xf[TR][4];
#pragma unroll
      for (int r = 0; r < TR; ++r)
        p272::cvt4(*reinterpret_cast<const uint2*>(st + (wt + r) * kRS + 8 * lane + 4 * jh), xf[r], true);
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        float wf[4];
        p272::cvt4(*reinterpret_cast<const uint2*>(st + (kTT + we + q) * kRS + 8 * lane + 4 * jh), wf, kWBf<WT>);
#pragma unroll
        for (int r = 0; r < TR; ++r)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
      }
    }
    if (s % kRI == kRI - 1) {  // the tile's last step: P2604's transposed tree, the store, a fresh chain
      const int tile = int(blockIdx.x) + (s / kRI) * G;
      const int t0 = (tile / EB) * kTT, e0 = (tile % EB) * kTE;
      float* v = &acc[0][0];  // (in place, as P2604; the chain restarts from 0 after the store)
      int base = 0;
#pragma unroll
      for (int m = 16, n = NV; m > 0; m >>= 1, n >>= 1) {
        const bool hi = lane & m;
#pragma unroll
        for (int a = 0; a < n / 2; ++a) {
          const float send = hi ? v[a] : v[a + n / 2], keep = hi ? v[a + n / 2] : v[a];
          v[a] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, m));
        }
        base += hi ? n / 2 : 0;
      }
      const int r = base >> 4, q = base & 15, t = t0 + wt + r;
      if (t < T) {
        float* o = logits + size_t(t) * kExperts + e0 + we + q;
        if constexpr (NV / 32 == 4) *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
        else *reinterpret_cast<float2*>(o) = make_float2(v[0], v[1]);
      }
#pragma unroll
      for (int r = 0; r < TR; ++r)
#pragma unroll
        for (int q = 0; q < 16; ++q) acc[r][q] = 0.f;
    }
  }
  cp_wait<0>();
}

template <class WT>
inline auto kern() { return k_logits<WT>; }
inline int sms() {
  static int n = 0;
  if (!n) {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  }
  return n;
}
template <class WT>
inline void launch(const bf16* x, const WT* wr, int T, float* logits, cudaStream_t s) {
  const int ntiles = (kExperts / kTE) * cdiv(T, C::TT);
  k_logits<WT><<<std::min(ntiles, pf_sms(sms(), T)), NW * 32, C::SMEM, s>>>(x, wr, T, logits, ntiles);
}

}  // namespace p2610
