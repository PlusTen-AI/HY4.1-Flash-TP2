// moe.cu — Hy4.1 LatentMoE on this rank (contract: moe.h).
//
// Router: HY4's kernels (branch HY4 kernels/moe: k_logits_dec, k_logits_pf, k_topk, P2603 p243, P2604 p272) with
// the router weight type a template parameter — half is HY4's code path (the test's comparison), bf16 is Hy4.1's.
//
// Flow of moe_experts (P = 16·T (token, slot) pairs, pair i = 16·t + k; plan position p = the pair's place in the plan):
//   act      xq, xs = act_tok(xl) [T][1536] (the library's k_act_tok: once a token, not once a pair)
//   plan     moe_common's counting sort (plan_count + plan_place, Check = true): slot s = the s-th used expert (id
//            order), its pairs in pair order (Plan e / off / cnt, prow[p] = token, members[p] = pair); the 64-pair tiles
//            (Tiles slot / p0); info = tiles, used experts, placed pairs. One CTA (PC 1) at P ≤ 512, 64 above.
//            Unused slots [used, 512) get cnt 0 (written by the unused experts: slot 511 − their rank among the unused),
//            tiles past the count point at slot 0 with p0 past every pair (memset 0x01) — fixed grids, no host sync.
//   gate/up  w13 [p][1536] bf16 = gate ‖ up — the library's k_dec<P, true> (T ≤ 32, a warp a pair, one slot a CTA
//            row) or pf::k_pf<P, true> (64-row tiles), unchanged
//   swiglu   hq, sh = act_tok(bf16(bf16(silu(min(g, 10))) · clamp(u, ±10))) per plan row (768 values, the library's
//            quantizer functions in k_act_tok's order: fmax amax, tok_scale, tok_mult, tok_q2)
//   down     o [pair i][1536] = bf16(fl(fl(acc · sh) · w_i)) — this file's k_dn_dec (the library's pair_chain) /
//            k_dn_pf (the library's pf::tile_mma): the library's down chains, only the epilogue multiplies by the
//            routing weight before the one rounding, and stores by pair (o reuses w13's buffer: w13 is dead by then)
//   combine  yl[t] = bf16(Σ_k fp32(o[16t + k])), k ascending (HY4 k_comb)
// Decode (same bits): P2731 moe_dec_fused — T ≤ 8 as one launch (k_fdec).
// Prefill patches (same bits): P2729 moe_pf_fuse — gate/up + SwiGLU + quantizer in one kernel (k_gu_pf; no w13 round
// trip); P2730 moe_pf_pw — both GEMMs warp-specialized, persistent, a pair a warp (k_ws<true> with P2729, k_ws<false>);
// P2732 moe_pf_epi — the gate/up epilogue in the producers' copy loop; P2735 moe_pf_tmaw — the k_ws stages' weights by
// tensor TMA (tmw_map); P2736 moe_pf_silut — the SwiGLU's silu from its exact table (k_silu_tab, swiglu_t).
#include "kernels/moe/moe.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda.h>  // P2735: CUtensorMap (encoded through the runtime's driver entry point)

#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "core/log.h"
#include "kernels/expert/fmt_int4_a8.cuh"
#include "kernels/linear/linear.h"
#include "kernels/latent/dev.cuh"
#include "kernels/moe_common/plan.cuh"
#include "kernels/moe_common/route.cuh"
#include "kernels/moe_common/sync.cuh"
#include "model/patches.h"
#include "model/pf_res.h"  // P4800 pf_res (the persistent prompt grids)

namespace hy41 {

namespace {
namespace cg = cooperative_groups;
namespace x4 = expert::int4a8;
using P41 = x4::Pairs<kLatent, kMoeInterR>;  // gate/up K 1536 × 768 rows (each of gate, up), down 1536 rows × K 768

constexpr int kDecMax = 32;   // T ≤ kDecMax → decode kernels (P ≤ 512: the one-CTA plan)
constexpr int kPlanPC = 64;   // chunks of the plan above 512 pairs (its hist: [64][512])
// p0 of a tile past the count (memset byte 0x01): beyond every pair (P ≤ 131072), so k_pf's nr = off + cnt − p0 < 0,
// and small enough that its nr · 32 stays an int (a 0x3f… p0 overflowed it to a positive count: stray stores)
constexpr int kTileP0None = 0x01010101;
constexpr int kSmemDn = x4::pf::kSmem + x4::pf::kTok * 8;  // + the tile's routing weights and destination pairs

template <class WT>
constexpr bool kWBf = std::is_same<WT, bf16>::value;  // router weights: bf16 (Hy4.1) or half (HY4's code path)

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
#ifdef HY41_MOE_KO
// tests only (KO 16): a work item's [kind, tile, start, end] (globaltimer ns) by CTA, in region 0 (k_ws gate/up)
// or 1 (k_ws down) of g_trace [2][kTraceCtas][kTraceItems][4]
constexpr int kTraceItems = 512, kTraceCtas = 64;
__device__ unsigned long long* g_trace;
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void trace_put(int region, int k, int kind, int tile, unsigned long long t0) {
  if (threadIdx.x != 0 || k >= kTraceItems - 2) return;
  unsigned long long* p = g_trace + ((size_t(region) * kTraceCtas + blockIdx.x) * kTraceItems + k) * 4;
  p[0] = unsigned(kind), p[1] = unsigned(tile), p[2] = t0, p[3] = gtimer();
}
// KO 256: the cycles a thread spent in its mbarrier waits — slot 510 (consumer thread 0: full, gempty, rfull, total) /
// 511 (producer thread 0: empty, gready, rempty, total) of its CTA's trace
__device__ __forceinline__ void waits_put(int region, int slot, const long long (&w)[4], long long c0) {
  unsigned long long* p = g_trace + ((size_t(region) * kTraceCtas + blockIdx.x) * kTraceItems + slot) * 4;
  p[0] = w[0], p[1] = w[1], p[2] = w[2], p[3] = clock64() - c0;
}
#define KOW(i, stmt)                    \
  do {                                  \
    if constexpr ((KO & 256) != 0) {    \
      const long long c0_ = clock64();  \
      stmt;                             \
      kow[i] += clock64() - c0_;        \
    } else {                            \
      stmt;                             \
    }                                   \
  } while (0)
#else
#define KOW(i, stmt) stmt
#endif
__device__ __forceinline__ bool valid_e(int e) { return e >= 0 && e < kExperts; }
__device__ __forceinline__ void cp16(void* smem, const void* g, bool ok) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---- router (HY4's) ---------------------------------------------------------------------------------------------------
// Fixed order (moe.h): lane c of a warp owns k = 256i + 8c + j (i = 0..11, j = 0..7), one fmaf chain from 0 in that
// order; then the 32 lane partials by xor-butterfly 16 … 1. Both kernels below run exactly that per (token, expert).
constexpr int kRI = kHidden / 256;  // 12 steps of 8 values a lane
__device__ __forceinline__ void cvt8(const uint4& u, float (&f)[8], bool bf) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float2 v;
    if (bf) v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]));
    else v = __half22float2(*reinterpret_cast<const half2*>(&w[q]));
    f[2 * q] = v.x, f[2 * q + 1] = v.y;
  }
}
__device__ __forceinline__ float lane_tree(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
// decode / verify: warp = one expert × TT tokens, block = 4 experts
template <int TT, class WT>
__global__ void __launch_bounds__(128) k_logits_dec(const bf16* __restrict__ x, const WT* __restrict__ wr, int T,
                                                    float* __restrict__ logits) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int e = blockIdx.x * 4 + warp, t0 = blockIdx.y * TT;
  const uint4* w = reinterpret_cast<const uint4*>(wr + size_t(e) * kHidden) + lane;
  const uint4* xr[TT];
#pragma unroll
  for (int r = 0; r < TT; ++r) xr[r] = reinterpret_cast<const uint4*>(x + size_t(min(t0 + r, T - 1)) * kHidden) + lane;
  float acc[TT] = {};
  uint4 wv[kRI];
#pragma unroll
  for (int i = 0; i < kRI; ++i) wv[i] = ldg16(w + 32 * i);
#pragma unroll
  for (int i = 0; i < kRI; ++i) {
    float wf[8];
    cvt8(wv[i], wf, kWBf<WT>);
#pragma unroll
    for (int r = 0; r < TT; ++r) {
      float xf[8];
      cvt8(xr[r][32 * i], xf, true);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[r] = fmaf(xf[j], wf[j], acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < TT; ++r) {
    const float v = lane_tree(acc[r]);
    if (lane == 0 && t0 + r < T) logits[size_t(t0 + r) * kExperts + e] = v;
  }
}
// prefill: block = 16 tokens × 32 experts, warp = 8 tokens × 8 experts (lane = k slice), 256-wide k steps in smem
constexpr int kRS = 256;  // smem row stride (halves) of a 256-wide step (a warp reads one row: no conflicts)
template <class WT>
__global__ void __launch_bounds__(256, 1) k_logits_pf(const bf16* __restrict__ x, const WT* __restrict__ wr, int T,
                                                      float* __restrict__ logits) {
  __shared__ __align__(16) uint16_t sx[2][16 * kRS], sw[2][32 * kRS];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.y * 16, e0 = blockIdx.x * 32;
  const int wt = (warp >> 2) * 8, we = (warp & 3) * 8;
  auto stage = [&](int i, int b) {  // x 16 × 512 B, w 32 × 512 B: 48 × 32 16-B pieces, 6 a thread
#pragma unroll
    for (int q = 0; q < 6; ++q) {
      const int s = q * 256 + threadIdx.x, row = s >> 5, seg = s & 31;
      if (row < 16) {
        const int t = t0 + row;
        cp16(&sx[b][row * kRS + seg * 8], x + size_t(min(t, T - 1)) * kHidden + i * 256 + seg * 8, true);
      } else {
        cp16(&sw[b][(row - 16) * kRS + seg * 8], wr + size_t(e0 + row - 16) * kHidden + i * 256 + seg * 8, true);
      }
    }
    cp_commit();
  };
  float acc[8][8] = {};
  stage(0, 0);
  for (int i = 0; i < kRI; ++i) {
    if (i + 1 < kRI) {
      stage(i + 1, (i + 1) & 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();
    const int b = i & 1;
    float xf[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) cvt8(*reinterpret_cast<const uint4*>(&sx[b][(wt + r) * kRS + 8 * lane]), xf[r], true);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float wf[8];
      cvt8(*reinterpret_cast<const uint4*>(&sw[b][(we + q) * kRS + 8 * lane]), wf, kWBf<WT>);
#pragma unroll
      for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][q] = fmaf(xf[r][j], wf[j], acc[r][q]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const float v = lane_tree(acc[r][q]);
      if (lane == 0 && t0 + wt + r < T) logits[size_t(t0 + wt + r) * kExperts + e0 + we + q] = v;
    }
}

using moe_common::okey64;  // vLLM TopKRedType: twiddled value, 65535 − id
// One warp per token: vLLM single_group_topk_block_kernel (sigmoid, + bias, top 16 by moe_common topk_shfl64 — the
// 64-bit (value, 65535 − id) key max, ties → lower id —, renormalize · 3.998)
// PDL (P4896 moe_topk_pdl): launched as a programmatic dependent of the router's logits kernel — waits for it first
template <bool PDL = false>
__global__ void __launch_bounds__(256) k_topk(const float* __restrict__ logits, const float* __restrict__ bias, int T,
                                              int* __restrict__ ids, float* __restrict__ wts) {
  __shared__ float ss[8][kExperts];
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = blockIdx.x * 8 + warp;
  if (t >= T) return;
  uint64_t key[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int e = lane + 32 * j;
    const float l = logits[size_t(t) * kExperts + e], b = bias[e];
    float s = 0.f, sel = -INFINITY;
    if (isfinite(l) && isfinite(b)) {
      s = 0.5f * tanhf(0.5f * l) + 0.5f;
      sel = __fadd_rn(s, b);
      if (sel == 0.f) sel = 0.f;
    }
    ss[warp][e] = s;
    key[j] = okey64(sel, e);
  }
  __syncwarp();
  const uint64_t mine = moe_common::topk_shfl64<16, kTopK>(key, lane);  // lane k < 16: round k's key
  const int e = 65535 - int(mine & 0xFFFF);
  const bool fin = lane < kTopK && uint32_t(mine >> 32) != okey64(-INFINITY, 0) >> 32;
  const float s = fin ? ss[warp][e] : 0.f;
  const unsigned fmask = __ballot_sync(0xffffffffu, fin);
  const float sum = cg::reduce(cg::tiled_partition<32>(cg::this_thread_block()), s, cg::plus<float>());
  if (lane < kTopK) {
    float out = 0.f;
    if (fmask == 0) out = 1.0f / float(kTopK);
    else if (fin) out = s * (kRouteScale / (sum + 1e-20f));
    ids[t * kTopK + lane] = e;
    wts[t * kTopK + lane] = out;
  }
}

// ---- plan -------------------------------------------------------------------------------------------------------------
// moe_common plan_place's outputs: the library's Plan (slot records, prow) and Tiles, the pair of each plan position
// (members: the down epilogue's routing weight and destination) and the totals
struct PlanOut {
  int *e, *off, *cnt, *prow, *members, *tslot, *tp0, *info;
  __device__ __forceinline__ void expert(int ex, int c, int oc, int nt, int on, int oa) const {
    if (c > 0) {
      e[oa] = ex, off[oa] = oc, cnt[oa] = c;
      for (int j = 0; j < nt; ++j) tslot[on + j] = oa, tp0[on + j] = oc + j * x4::pf::kTok;
    } else {  // unused: ex − oa = its rank among the unused experts → slots [used, 512) once each, no pairs
      const int s = kExperts - 1 - (ex - oa);
      e[s] = 0, off[s] = 0, cnt[s] = 0;
    }
  }
  __device__ __forceinline__ void total(int np, int nt, int na) const { info[0] = nt, info[1] = na, info[2] = np; }
  __device__ __forceinline__ void pair(int p, int i) const { members[p] = i, prow[p] = i / kTopK; }
};

// ---- SwiGLU-clamp + the down input quantizer --------------------------------------------------------------------------
// vLLM silu_and_mul_with_clamp (HY4 gu_finish's arithmetic on bf16 g, u): act = bf16(silu(min(g, 10))), silu(x) =
// x / (1 + expf(−x)) in fp32 (IEEE division), h = bf16(act · clamp(u, ±10))
__device__ __forceinline__ float silu_act(float g) {
  const float gg = fminf(g, kSwigluLimit);
  return bf16r(__fdiv_rn(gg, __fadd_rn(1.0f, expf(-gg))));
}
__device__ __forceinline__ float swiglu(float g, float u) {
  const float uu = fmaxf(fminf(u, kSwigluLimit), -kSwigluLimit);
  return bf16r(__fmul_rn(silu_act(g), uu));
}
// P2736 moe_pf_silut: silu_act is a function of the bf16 g's 16 bits — tab[bits] = its bf16 value for every pattern,
// made by silu_act itself (k_silu_tab): the same act, then swiglu's own product and rounding
__device__ __forceinline__ float swiglu_t(uint32_t g16, float u, const uint16_t* __restrict__ tab) {
  const float uu = fmaxf(fminf(u, kSwigluLimit), -kSwigluLimit);
  return bf16r(__fmul_rn(__uint_as_float(uint32_t(__ldg(tab + g16)) << 16), uu));
}
__global__ void k_silu_tab(uint16_t* __restrict__ tab) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 65536) tab[i] = __bfloat16_as_ushort(__float2bfloat16_rn(silu_act(__uint_as_float(uint32_t(i) << 16))));
}
// a warp a plan row p < placed: h of w13[p] (gate 0..767 ‖ up 768..1535) → hq [p][768] e4m3, hs [p] — x4::k_act_tok's
// steps on the bf16 h (lane: k = 2·lane + 64i, fmax amax, warp max, tok_scale / tok_mult / tok_q2). grid ⌈P / 4⌉, 128.
__global__ void __launch_bounds__(128) k_swiglu_q(const bf16* __restrict__ w13, const int* __restrict__ info, int P,
                                                  uint8_t* __restrict__ hq, float* __restrict__ hs) {
  constexpr int NI = kMoeInterR / 64;
  const int lane = threadIdx.x & 31, p = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (p >= P || p >= info[2]) return;
  const bf16* gr = w13 + size_t(p) * (2 * kMoeInterR);
  float h[NI][2];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int k = 2 * lane + 64 * i;
    const float2 g = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + k));
    const float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gr + kMoeInterR + k));
    h[i][0] = swiglu(g.x, u.x), h[i][1] = swiglu(g.y, u.y);
    amax = fmaxf(amax, fmaxf(fabsf(h[i][0]), fabsf(h[i][1])));
  }
  amax = gk::warp_max(amax);
  const float sc = x4::tok_scale(amax), m = x4::tok_mult(sc);
  uint8_t* qr = hq + size_t(p) * kMoeInterR;
#pragma unroll
  for (int i = 0; i < NI; ++i)
    *reinterpret_cast<uint16_t*>(qr + 2 * lane + 64 * i) = uint16_t(x4::tok_q2(h[i][0], h[i][1], m));
  if (lane == 0) hs[p] = sc;
}

// ---- P2730 moe_pf_pw: the prefill expert tiles with a pair a warp, warp-specialized and persistent -----------------
// x4::pf::tile_mma's tile (256 weight rows = 8 pairs × 64 token rows, one 128-k group a stage, the same stage layout:
// 8 pairs × 2112 B + 64 rows × 144 B) in the library's verified warp-specialized form (common gemm_pfmx4.cuh k_pfmx4 /
// gemm_nv4.cuh k_pf4: a producer warpgroup, full / empty mbarriers, setmaxnreg 224 / 56, no CTA barrier in the loop):
//   consumers  warps 0…7, warp w = pair w (both 16-row tiles T) × all 64 token rows (n8 tiles 0…7) — instead of 4 row
//              quarters × 2 token halves, where both halves expand the same pair's INT4 codes (SASS a group: 616 → 387
//              instructions a warp for 64 QMMAs); B by ldmatrix (x4: b0 / b1 of two n8 tiles); wait full, the group's
//              MMAs, arrive empty; the item epilogues (named barrier 1, the 256 consumers)
//   producers  warps 8…11: whole tiles from an integer counter (a tile's 6 items, by 0…5, back to back), the tile's
//              records for both roles (a records ring of 2, its own full / empty mbarriers), then its stages into the
//              3-stage ring once the consumers released each buffer — running ahead into the next tile while the
//              consumers do an epilogue
// One CTA an SM (grid = SMs). Measured on the resident-stage group body (D, 12-26): 194 TFLOPS alone, 160 with a CTA
// barrier a group (the base loop's form). Per (row, token) the base's operands, the group's 4 k32 MMAs into a stage
// from 0 in ascending k, promote = fma(512·bs, stage, acc) in ascending groups, the base epilogues' arithmetic: the same
// bits, whichever CTA takes a tile.
namespace pw {
using namespace x4::pf;
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
// the lane's ldmatrix row in a stage: lane l gives row (l & 7) of matrix l >> 3 = (n8 tile + (l >> 4), k half (l >> 3) & 1)
__device__ __forceinline__ uint32_t x_lane(const uint8_t* smem) {
  const int lane = threadIdx.x & 31;
  return static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + kWB + ((lane >> 4) * 8 + (lane & 7)) * kXS +
         16 * ((lane >> 3) & 1);
}
// one group of stage S (X: the lane's ldmatrix address in it) into acc[T][n][e]: pair w's tile T, rows g (e 0, 1) /
// g + 8 (e 2, 3), token rows 8n + 2t (e 0, 2) / 8n + 2t + 1 (e 1, 3).
// KO (tests only, HY41_MOE_KO builds: timing knockouts, outputs meaningless; 0 = the kernel): 1 no MMA (the operand
// words xor-folded instead), 2 no INT4 decode (the code words as the A fragment)
template <int KO = 0>
__device__ __forceinline__ void group(const uint8_t* S, uint32_t X, float (&acc)[2][8][4]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
  const uint8_t* W = S + warp * x4::kSuperB;
  float st[2][8][4];
  uint32_t fold = 0;
#pragma unroll
  for (int T = 0; T < 2; T++)
#pragma unroll
    for (int n = 0; n < 8; n++) st[T][n][0] = st[T][n][1] = st[T][n][2] = st[T][n][3] = 0.f;
#pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    const uint4 c0 = lds16(W + (2 * kk) * 512 + lane * 16), c1 = lds16(W + (2 * kk + 1) * 512 + lane * 16);
#pragma unroll
    for (int gi = 0; gi < 2; gi++) {
      const int j = 2 * kk + gi;
      x4::AFrag A0, A1;
      if constexpr ((KO & 2) != 0) {
        A0 = x4::AFrag{{gi ? c0.z : c0.x, gi ? c0.w : c0.y, gi ? c0.z : c0.x, gi ? c0.w : c0.y}};
        A1 = x4::AFrag{{gi ? c1.z : c1.x, gi ? c1.w : c1.y, gi ? c1.z : c1.x, gi ? c1.w : c1.y}};
      } else {
        A0 = x4::a_frag(c0, gi), A1 = x4::a_frag(c1, gi);
      }
#pragma unroll
      for (int np = 0; np < 4; np++) {
        uint32_t b[4];
        ldsm4(b, X + 16 * np * kXS + 32 * j);
        if constexpr ((KO & 1) != 0) {
          fold ^= (b[0] ^ b[1] ^ b[2] ^ b[3]) + (A0.a[0] ^ A0.a[1] ^ A0.a[2] ^ A0.a[3] ^ A1.a[0] ^ A1.a[1] ^ A1.a[2] ^ A1.a[3]);
        } else {
          x4::mma(st[0][2 * np], A0, b[0], b[1]);
          x4::mma(st[1][2 * np], A1, b[0], b[1]);
          x4::mma(st[0][2 * np + 1], A0, b[2], b[3]);
          x4::mma(st[1][2 * np + 1], A1, b[2], b[3]);
        }
      }
    }
  }
  if constexpr ((KO & 1) != 0) st[0][0][0] = __uint_as_float(fold & 0x007fffffu);
  const uint2 sc = *reinterpret_cast<const uint2*>(W + x4::kCodeB + 8 * g);
#pragma unroll
  for (int n = 0; n < 8; n++) {
    x4::promote(acc[0][n], st[0][n], gk::bf16_lo(sc.x), gk::bf16_hi(sc.x));
    x4::promote(acc[1][n], st[1][n], gk::bf16_lo(sc.y), gk::bf16_hi(sc.y));
  }
}
// a copy thread's share of one stage (pt = 0 … NPT − 1): the item's 8 pairs at group grp (wbase: its first pair; 132
// 16-B pieces a pair: thread pt takes pair pt / (NPT / 8), pieces pt % (NPT / 8) + (NPT / 8)·i), its 64 token rows'
// 128-k pieces (piece pt & 7 of rows pt / 8 + (NPT / 8)·i) — no division a piece
template <int NPT, bool NOCP = false>  // NOCP: tests only (KO 4, no operand copies)
__device__ __forceinline__ void issue(uint8_t* S, const uint8_t* wbase, size_t pairB, const uint8_t* const* rows, int grp,
                                      int pt) {
  constexpr int TPP = NPT / kPairs, PP = x4::kSuperB / 16;  // threads a pair, pieces a pair (132)
  static_assert(NPT % kPairs == 0 && kTok % (NPT / 8) == 0, "copy jobs");
  if constexpr (NOCP) return;
  const int q = pt / TPP, l = pt % TPP;
  const uint8_t* wg = wbase + size_t(q) * pairB + size_t(grp) * x4::kSuperB + 16 * l;
  uint8_t* sw = S + q * x4::kSuperB + 16 * l;
#pragma unroll 4
  for (int i = 0; i < (PP + TPP - 1) / TPP; i++)
    if (l + TPP * i < PP) gk::cp16(sw + 16 * TPP * i, wg + 16 * TPP * i, true);
  const int xo = 16 * (pt & 7), r0 = pt >> 3;
#pragma unroll 4
  for (int i = 0; i < kTok / (NPT / 8); i++) {
    const int r = r0 + (NPT / 8) * i;
    const uint8_t* p = rows[r];
    gk::cp16(S + kWB + r * kXS + xo, p ? p + 128 * grp + xo : wbase, p != nullptr);
  }
}
// P2735 moe_pf_tmaw: issue's token-row part only (the weights come by tensor TMA, tma_w); zsrc: any mapped address
template <int NPT>
__device__ __forceinline__ void issue_x(uint8_t* S, const uint8_t* const* rows, int grp, int pt, const uint8_t* zsrc) {
  const int xo = 16 * (pt & 7), r0 = pt >> 3;
#pragma unroll 4
  for (int i = 0; i < kTok / (NPT / 8); i++) {
    const int r = r0 + (NPT / 8) * i;
    const uint8_t* p = rows[r];
    gk::cp16(S + kWB + r * kXS + xo, p ? p + 128 * grp + xo : zsrc, p != nullptr);
  }
}
// P2735: a stage's 8 pairs × one 128-k group (8 × 2112 B, the stage's weight layout) as one tensor-TMA box of the
// matrix's 4-D map [expert][pair][half super-chunk][132 × 8 B] (tmw_map) → S, complete_tx on bar (the caller's
// expect_tx of kWB first). grp: the group, pair0: the item's first pair, e: the expert.
__device__ __forceinline__ void tma_w(uint8_t* S, const CUtensorMap* tm, int grp, int pair0, int e, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n" ::
          "r"(uint32_t(__cvta_generic_to_shared(S))),
      "l"(reinterpret_cast<uint64_t>(tm)), "r"(0), "r"(2 * grp), "r"(pair0), "r"(e),
      "r"(uint32_t(__cvta_generic_to_shared(bar)))
      : "memory");
}
}  // namespace pw

// ---- P2729 moe_pf_fuse: the prefill gate/up tile with the SwiGLU-clamp and the down input quantizer in its epilogue ----
// x4::pf::k_pf<P41, true>'s tile (the same rows, weights, chains; with P2730 its warp-specialized pair-a-warp form, k_ws),
// then per (row, token) of the item's 128 h columns [128·by, 128·by + 128): g, u = bf16(acc · s_tok) (the library's
// out_bf16 — w13's values), h = swiglu(g, u) (k_swiglu_q's function) → h bf16 [plan row][768] (in w13's buffer) and the
// token's partial amax over the 128 (fmaxf of |h| ≥ 0: exact in any order) → amx [tile][by][64]; the tile's 6th item to
// finish (integer ticket after a fence) takes the max of the 6 partials (= k_swiglu_q's amax over the 768), tok_scale /
// tok_mult, quantizes the 64 rows with tok_q2 on the same (k, k + 1) pairs → hq, hs (k_swiglu_q's bytes, without w13
// written and read back) and drops the dead h lines from L2 (discard: no write-back). Tiles past the count (≥ info[0])
// are never run (the base gate/up runs them on zero rows). k_gu_pf: grid (6, max tiles), 256 threads, kSmemGu bytes.
constexpr int kGuBy = 2 * kMoeInterR / x4::pf::kRows;  // 6 items a tile, 128 h columns each
constexpr int kHS = 2 * 128 + 16;                      // h / half-row staging stride (bytes)
constexpr int kStgB = x4::pf::kTok * kHS;              // 17,408
constexpr int kSmemGu = x4::pf::kSmem + 8 * x4::pf::kTok * 4 + x4::pf::kTok * 4 + 16;  // + warp amax, multipliers, flag
static_assert(kStgB <= x4::pf::kST * x4::pf::kStageB, "h staging fits in the pipeline stages");
static_assert(kGuBy * 128 == kMoeInterR && kLatent / x4::pf::kRows == kGuBy, "6 items a tile in both GEMMs");
// h of one (row, token): g, u accumulators → staging (bf16, exact) and the token's running amax
__device__ __forceinline__ void h_put(uint8_t* stg, int tok, int col, float ag, float au, float s, float& mx) {
  const float h = swiglu(__bfloat162float(x4::out_bf16(ag, s)), __bfloat162float(x4::out_bf16(au, s)));
  reinterpret_cast<bf16*>(stg + tok * kHS)[col] = __float2bfloat16_rn(h);
  mx = fmaxf(mx, fabsf(h));
}
// after h staged (stg [64][kHS]) and the warps' token amax in am [8][64] (a barrier before): the item's partial amax
// and h rows out, the ticket, and the tile's last item's quantization. Returns with every thread past its barriers.
__device__ __forceinline__ void gu_tail(const uint8_t* stg, const float* am, float* mt, int* flag, int tile, int by,
                                        int p0, int nr, bf16* __restrict__ hb, float* __restrict__ amx,
                                        unsigned* __restrict__ tick, uint8_t* __restrict__ hq, float* __restrict__ hs) {
  constexpr int kTok = x4::pf::kTok;
  const int tid = threadIdx.x;
  if (tid < kTok) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) a = fmaxf(a, am[w * kTok + tid]);
    amx[(size_t(tile) * kGuBy + by) * kTok + tid] = a;
  }
  for (int c = tid; c < nr * 16; c += 256) {  // a row's 128 h = 256 B: 16 pieces
    const int r = c >> 4, o = c & 15;
    *reinterpret_cast<uint4*>(hb + size_t(p0 + r) * kMoeInterR + 128 * by + 8 * o) =
        *reinterpret_cast<const uint4*>(stg + r * kHS + 16 * o);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) flag[0] = atomicAdd(&tick[tile], 1u) == unsigned(kGuBy - 1);
  __syncthreads();
  if (!flag[0]) return;
  __threadfence();
  // the tile's last item: token scales (k_swiglu_q's amax = the max of the 6 partials), then the quantized rows
  if (tid < kTok) {
    float a = 0.f;
#pragma unroll
    for (int b = 0; b < kGuBy; b++) a = fmaxf(a, __ldcg(amx + (size_t(tile) * kGuBy + b) * kTok + tid));
    const float sc = x4::tok_scale(a);
    mt[tid] = x4::tok_mult(sc);
    if (tid < nr) hs[p0 + tid] = sc;
    if (tid == 0) tick[tile] = 0u;  // all 6 counted: ready for the next call
  }
  __syncthreads();
  constexpr int NP = kMoeInterR / 8;  // 8 h a 16-B piece: 96 a row
  const int np = nr * NP;
  for (int c0 = tid; c0 < np; c0 += 256 * 8) {  // 8 pieces a thread in flight
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int c = c0 + 256 * u;
      if (c < np) v[u] = __ldcg(reinterpret_cast<const uint4*>(hb + size_t(p0 + c / NP) * kMoeInterR + 8 * (c % NP)));
    }
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int c = c0 + 256 * u;
      if (c < np) {
        const float m = mt[c / NP];
        const uint32_t w[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
        uint32_t q[2];
#pragma unroll
        for (int i = 0; i < 2; i++)
          q[i] = x4::tok_q2(gk::bf16_lo(w[2 * i]), gk::bf16_hi(w[2 * i]), m) |
                 x4::tok_q2(gk::bf16_lo(w[2 * i + 1]), gk::bf16_hi(w[2 * i + 1]), m) << 16;
        *reinterpret_cast<uint2*>(hq + size_t(p0 + c / NP) * kMoeInterR + 8 * (c % NP)) = make_uint2(q[0], q[1]);
      }
    }
  }
  __syncthreads();  // the h lines are dead: dropped from L2 without a write-back
  for (int c = tid; c < nr * (2 * kMoeInterR / 128); c += 256) {
    const int r = c / (2 * kMoeInterR / 128), o = c % (2 * kMoeInterR / 128);
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(hb + size_t(p0 + r) * kMoeInterR + 64 * o) : "memory");
  }
  __syncthreads();
}
__global__ void __launch_bounds__(256, 1) k_gu_pf(const uint8_t* __restrict__ experts, x4::Plan pl, x4::pf::Tiles tl,
                                                  const int* __restrict__ info, x4::ActRows x, bf16* __restrict__ hb,
                                                  float* __restrict__ amx, unsigned* __restrict__ tick,
                                                  uint8_t* __restrict__ hq, float* __restrict__ hs) {
  using namespace x4::pf;
  extern __shared__ __align__(16) uint8_t smem[];
  const int tile = blockIdx.y;
  if (tile >= info[0]) return;
  const uint8_t** rows = reinterpret_cast<const uint8_t**>(smem + kST * kStageB);
  float* ss = reinterpret_cast<float*>(smem + kST * kStageB + kTok * 8);
  float* am = ss + kTok;      // [8 warp slices][64 tokens] partial amax
  float* mt = am + 8 * kTok;  // [64] token multipliers (the last CTA)
  int* flag = reinterpret_cast<int*>(mt + kTok);
  const int tid = threadIdx.x, slot = tl.slot[tile], p0 = tl.p0[tile], by = blockIdx.x;
  const int e = pl.e[slot], off = pl.off[slot], nr = min(kTok, off + pl.cnt[slot] - p0);
  for (int r = tid; r < kTok; r += 256) {
    const int src = r < nr ? pl.prow[p0 + r] : 0;
    rows[r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
    ss[r] = r < nr ? x.s[src] : 0.f;
  }
  for (int i = tid; i < 8 * kTok; i += 256) am[i] = 0.f;
  __syncthreads();
  const uint8_t* wbase = experts + size_t(e) * P41::kExpertBytes + size_t(by) * kPairs * P41::kUpPairB;
  const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int n = 0; n < 4; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
  tile_mma(smem, wbase, P41::kUpPairB, kPairs, rows, P41::kUpSC, acc);
  // pair 2rq + j: gate acc[2j], up acc[2j + 1]; h columns 16(2rq + j) + g (+ 8); tokens 32th + 8n + 2t + c
  const int rq = warp & 3, th = warp >> 2;
#pragma unroll
  for (int n = 0; n < 4; n++)
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int tok = 32 * th + 8 * n + 2 * t + c;
      const float s = ss[tok];
      float mx = 0.f;
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int col = 16 * (2 * rq + j) + g;
        h_put(smem, tok, col, acc[2 * j][n][c], acc[2 * j + 1][n][c], s, mx);
        h_put(smem, tok, col + 8, acc[2 * j][n][2 + c], acc[2 * j + 1][n][2 + c], s, mx);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      if (g == 0) am[rq * kTok + tok] = mx;  // slices 4…7 stay 0
    }
  __syncthreads();
  gu_tail(smem, am, mt, flag, tile, by, p0, nr, hb, amx, tick, hq, hs);
}

// ---- down with the routing weight (the library's chains, this epilogue) -----------------------------------------------
__device__ __forceinline__ bf16 out_w(float acc, float s, float wk) {
  return __float2bfloat16_rn(x4::mul_ftz(x4::mul_ftz(acc, s), wk));
}
// decode: x4::k_dec<P41, false> with o[members[p]] = bf16(fl(fl(acc · s) · w)); grid (48 / 4, slots), 128 threads
__global__ void __launch_bounds__(128) k_dn_dec(const uint8_t* __restrict__ experts, x4::Plan pl, x4::ActRows x,
                                                const int* __restrict__ members, const float* __restrict__ wts,
                                                bf16* __restrict__ o) {
  const int lane = threadIdx.x & 31, pair = blockIdx.x * 4 + (threadIdx.x >> 5), slot = blockIdx.y;
  if (pair >= P41::kDnPairs) return;
  const int e = pl.e[slot], off = pl.off[slot], cnt = pl.cnt[slot], g = lane >> 2, t = lane & 3;
  const uint8_t* W = experts + size_t(e) * P41::kExpertBytes + P41::kUpBytes + size_t(pair) * P41::kDnPairB;
  for (int n0 = 0; n0 < cnt; n0 += 8) {
    const int r = n0 + g;
    const uint8_t* row = nullptr;
    if (r < cnt) row = x.q + size_t(off + r) * x.ld;
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    x4::pair_chain(W, P41::kDnSC, row, lane, acc);
#pragma unroll
    for (int c = 0; c < 2; c++) {
      const int rr = n0 + 2 * t + c;
      if (rr >= cnt) continue;
      const int p = off + rr, i = members[p];
      const float s = x.s[p], wk = wts[i];
      bf16* yr = o + size_t(i) * kLatent;
#pragma unroll
      for (int T = 0; T < 2; T++) {
        yr[x4::out_col<false>(pair, T, g, P41::kI)] = out_w(acc[T][c], s, wk);
        yr[x4::out_col<false>(pair, T, g + 8, P41::kI)] = out_w(acc[T][2 + c], s, wk);
      }
    }
  }
}
// x4::pf::tile_out with the routing weight: [64 token rows][256 local features] bf16 in shared memory
__device__ __forceinline__ void tile_out_w(uint8_t* smem, const float* ss, const float* ws, const float (&acc)[4][4][4]) {
  using namespace x4::pf;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, rq = warp & 3, th = warp >> 2, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < 4; a++) {
    const int f = 32 * (2 * rq + (a >> 1)) + 16 * (a & 1) + g;
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int tok = 32 * th + 8 * n + 2 * t + c;
        bf16* yr = reinterpret_cast<bf16*>(smem + tok * kYS);
        yr[f] = out_w(acc[a][n][c], ss[tok], ws[tok]);
        yr[f + 8] = out_w(acc[a][n][2 + c], ss[tok], ws[tok]);
      }
  }
}
// prefill: x4::pf::k_pf<P41, false> with the weight epilogue, rows stored at o[members[p]]; tiles past info[0] exit.
// grid (1536 / 256, max tiles), 256 threads, kSmemDn bytes
__global__ void __launch_bounds__(256, 1) k_dn_pf(const uint8_t* __restrict__ experts, x4::Plan pl, x4::pf::Tiles tl,
                                                  const int* __restrict__ info, x4::ActRows x,
                                                  const int* __restrict__ members, const float* __restrict__ wts,
                                                  bf16* __restrict__ o) {
  using namespace x4::pf;
  extern __shared__ __align__(16) uint8_t smem[];
  if (int(blockIdx.y) >= info[0]) return;
  const uint8_t** rows = reinterpret_cast<const uint8_t**>(smem + kST * kStageB);
  float* ss = reinterpret_cast<float*>(smem + kST * kStageB + kTok * 8);
  float* ws = ss + kTok;
  int* di = reinterpret_cast<int*>(ws + kTok);
  const int slot = tl.slot[blockIdx.y], p0 = tl.p0[blockIdx.y], by = blockIdx.x;
  const int e = pl.e[slot], off = pl.off[slot], nr = min(kTok, off + pl.cnt[slot] - p0);
  for (int r = threadIdx.x; r < kTok; r += 256) {
    const int src = r < nr ? p0 + r : 0, i = r < nr ? members[src] : 0;
    rows[r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
    ss[r] = r < nr ? x.s[src] : 0.f;
    ws[r] = r < nr ? wts[i] : 0.f;
    di[r] = i;
  }
  __syncthreads();
  const uint8_t* wbase = experts + size_t(e) * P41::kExpertBytes + P41::kUpBytes + size_t(by) * kPairs * P41::kDnPairB;
  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int n = 0; n < 4; n++) acc[a][n][0] = acc[a][n][1] = acc[a][n][2] = acc[a][n][3] = 0.f;
  tile_mma(smem, wbase, P41::kDnPairB, kPairs, rows, P41::kDnSC, acc);
  tile_out_w(smem, ss, ws, acc);
  __syncthreads();
  for (int c = threadIdx.x; c < nr * 32; c += 256) {
    const int r = c >> 5, q = c & 31;  // 16-B piece q: local features 8q … 8q + 7 (= output rows 256·by + 8q …)
    const uint4 v = *reinterpret_cast<const uint4*>(smem + r * kYS + 16 * q);
    *reinterpret_cast<uint4*>(o + size_t(di[r]) * kLatent + kRows * by + 8 * q) = v;
  }
}

// ---- P2730 the warp-specialized kernel: k_ws<true> = P2729's gate/up, k_ws<false> = the down ------------------------
// Roles (warps 0…7 consumers; warps 8…11 the producer warpgroup):
//   down     the 4 producer warps issue every stage (records, ring); the consumers' item epilogue: bf16(fl(fl(acc · s) ·
//            w)) into the staging in two halves of 128 outputs, rows stored at o[members[p]] (each warp through its own
//            staging, no CTA barrier: measured the same, 12-26 drun7)
//   gate/up  (P2732 moe_pf_epi, setmaxnreg 216 / 72) the consumers' item epilogue is only g, u = bf16(acc · s) (the
//            library's out_bf16 — w13's values) stored by plan row into gu [P][1536] (w13's layout: gate ‖ u; through each
//            warp's 2 KB of the staging: whole-sector 16-B stores), an arrive a warp; the 4 producer warps issue every
//            stage and, between those copies on a fixed schedule, run the epilogue of the item two back: stages 0 … 3
//            its g / u back (CTA-scope mbarrier, plain loads issued before the stage's empty wait, the math after its
//            copies), h = swiglu(g, u) (k_swiglu_q's function) → h in place of g (L2 evict_last) and the tokens' running
//            amax (fmaxf of |h| ≥ 0: an integer atomicMax of its bits in shared memory, order-free); stage 4 the u lines
//            dropped from L2 and the item released; after a tile's 6th item, at the next tile's second item: stage 5 the
//            token scales (tok_scale / tok_mult → hs), stages 6 … 11 its 768 h a row quantized (tok_q2 → hq), the h lines
//            dropped. Before 12-26 (6f): 2 copy warps + 2 epilogue warps (uniform gate/up 5.64 → 5.38 ms with this form).
//            Off: the consumers' own item epilogue (h staged, amax, h rows, the tile's quantization after its 6th item),
//            setmaxnreg 224 / 56.
// Shared memory: ring (3 stages) | records ring (2 tiles) | mbarriers | staging [64][kHS] | gate/up token amax.
// Same bits, whichever CTA or warp takes a tile.
namespace ws {
constexpr int NC = 256, NP = 128, NTH = NC + NP;
constexpr int RC = 224, RP = 56, RC2 = 216, RP2 = 72;     // setmaxnreg: 2 · 224 + 56 = 2 · 216 + 72 = 3 · 168
static_assert(2 * RC + RP == 3 * ((65536 / NTH) / 8 * 8) && 2 * RC2 + RP2 == 2 * RC + RP, "k_pfmx4's register split");
struct Rec {
  const uint8_t* rows[2][64];
  const uint8_t* wb[2];  // the tile's expert, first pair of the matrix
  float ss[2][64], wt[2][64];
  int di[2][64];
  int p0[2], nr[2], tile[2];
  unsigned tm[2][64];  // split gate/up epilogue: the tile's token amax (bits of a float ≥ 0), then its multipliers
};
constexpr int kRecOff = x4::pf::kST * x4::pf::kStageB, kBarOff = kRecOff + int(sizeof(Rec) + 15) / 16 * 16;
constexpr int kStgOff = kBarOff + 16 * 8, kAmOff = kStgOff + kStgB;
constexpr int kSmem = kAmOff + 8 * x4::pf::kTok * 4 + x4::pf::kTok * 4;
static_assert(kSmem <= 101376 && 8 * 2048 <= kStgB, "GB10: 101,376 B a block; split g / u staging 2 KB a warp");
}  // namespace ws
__device__ __forceinline__ uint4 ld_g16(const void* p) {  // a plain (L1-coherent) load of another warp's stores
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// tests only (KO 8, no epilogue): the accumulators kept alive without storing them (a sum is never this bit pattern)
__device__ __forceinline__ void keep_alive(const float (&acc)[2][8][4], uint8_t* stg) {
  uint32_t x = 0;
#pragma unroll
  for (int T = 0; T < 2; T++)
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
      for (int e = 0; e < 4; e++) x ^= __float_as_uint(acc[T][n][e]);
  if (x == 0x7fbadbadu) stg[threadIdx.x] = 1;
}
__device__ __forceinline__ void st_last(void* p, const uint4& v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w), "l"(pol)
               : "memory");
}
// SPLIT (gate/up only): the epilogue warps' form above (warps 8, 9 copy, warps 10, 11 the epilogue)
// SPLIT (gate/up, P2732): the epilogue interleaved in the producers' copy loop. KO (tests only,
// HY41_MOE_KO builds, timing knockouts): pw::group's 1 / 2, 4 no operand copies (the stages left as they are), 8 no
// epilogue work (the handshakes kept: no staging, no math, no stores)
// TW: P2735 (the stages' weights by tensor TMA through tmw, the matrix's map; unused otherwise)
// TW P2735, LUT P2736
template <bool GU, bool SPLIT = false, int KO = 0, bool TW = false, bool LUT = false>
__global__ void __launch_bounds__(ws::NTH, 1) k_ws(const uint8_t* __restrict__ experts, x4::Plan pl, x4::pf::Tiles tl,
                                                   const int* __restrict__ info, x4::ActRows x, int* __restrict__ ctr,
                                                   bf16* __restrict__ hb, uint8_t* __restrict__ hq,
                                                   float* __restrict__ hs, const int* __restrict__ members,
                                                   const float* __restrict__ wts, bf16* __restrict__ o,
                                                   const __grid_constant__ CUtensorMap tmw,
                                                   const uint16_t* __restrict__ stab) {
  using namespace x4::pf;
  using namespace ws;

  static_assert(GU || !SPLIT, "the split epilogue is the gate/up's");
  extern __shared__ __align__(16) uint8_t smem[];
  Rec& R = *reinterpret_cast<Rec*>(smem + kRecOff);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + kBarOff);  // [3] the copies landed
  uint64_t* empty = full + kST;                                   // [3] consumers done with the buffer (8 warps)
  uint64_t* rfull = empty + kST;                                  // [2] a tile's records written
  uint64_t* rempty = rfull + 2;                                   // [2] a tile done with
  uint64_t* gready = rempty + 2;                                  // [2] split: an item's g / u stored (8 warps)
  uint64_t* gempty = gready + 2;                                  // [2] split: an item's g / u taken (3 warps)
  uint8_t* stg = smem + kStgOff;
  float* am = reinterpret_cast<float*>(smem + kAmOff);  // [8][64]
  float* tm = am + 8 * kTok;                            // [64]
  constexpr int NG = GU ? P41::kUpSC : P41::kDnSC, NQ = kGuBy * NG;  // groups an item, a tile
  constexpr int NCP = NP;  // copy threads: the 4 producer warps
#ifdef HY41_MOE_KO
  long long kow[4] = {0, 0, 0, 0};
  const long long kc0 = clock64();
#endif
  constexpr size_t PairB = GU ? P41::kUpPairB : P41::kDnPairB, ByB = size_t(kPairs) * PairB;
  bf16* gu = reinterpret_cast<bf16*>(o);  // split: g ‖ u by plan row (w13's buffer)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int ntiles = info[0];
  if (tid == 0) {
    for (int i = 0; i < kST; i++) latent::mb_init(&full[i], NCP + (TW ? 1 : 0)), latent::mb_init(&empty[i], NC / 32);
    for (int i = 0; i < 2; i++) {
      latent::mb_init(&rfull[i], NCP), latent::mb_init(&rempty[i], NC / 32);
      latent::mb_init(&gready[i], NC / 32), latent::mb_init(&gempty[i], NP / 32);
    }
    latent::mb_fence_init();
  }
  __syncthreads();

  if (warp >= NC / 32) {  // ================= producers =================
    if constexpr (SPLIT) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP2));
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(RP));
    const int pt = tid - NC;
    if constexpr (SPLIT) {  // ---- all 4 warps: copies, and the epilogue of the item two back between them
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
      uint4 buf[8];
      // the epilogue step of item e = qq − 2 at its item qq's stage j (all 128 threads, uniform): pre before the stage's
      // empty wait (the loads), post after its copies (the compute, stores and the steps' barriers)
      auto epi = [&](int qq, int j, bool pre) {
        const int e = qq - 2;
        if (e < 0) return;
        const int bye = e % kGuBy, rbe = (e / kGuBy) & 1, p0 = R.p0[rbe], nr = R.nr[rbe];
        if (j < 4) {  // pieces 2j, 2j + 1 of the item's nr · 16 (8 h a piece: row c >> 4, columns 128·bye + 8·(c & 15) …)
          if (pre && j == 0) KOW(1, latent::mb_wait(&gready[e & 1], (e >> 1) & 1));
#pragma unroll
          for (int h = 0; h < 2; h++) {
            const int c = pt + NP * (2 * j + h);
            if ((KO & 8) || c >= nr * 16) continue;
            bf16* gr = gu + size_t(p0 + (c >> 4)) * (2 * kMoeInterR) + 128 * bye + 8 * (c & 15);
            if (pre) {
              buf[2 * h] = ld_g16(gr), buf[2 * h + 1] = ld_g16(gr + kMoeInterR);
              continue;
            }
            const uint32_t gw[4] = {buf[2 * h].x, buf[2 * h].y, buf[2 * h].z, buf[2 * h].w};
            const uint32_t uw[4] = {buf[2 * h + 1].x, buf[2 * h + 1].y, buf[2 * h + 1].z, buf[2 * h + 1].w};
            uint32_t hw[4];
            float mx = 0.f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              const float h0 = LUT ? swiglu_t(gw[i] & 0xffffu, gk::bf16_lo(uw[i]), stab)
                                   : swiglu(gk::bf16_lo(gw[i]), gk::bf16_lo(uw[i]));
              const float h1 = LUT ? swiglu_t(gw[i] >> 16, gk::bf16_hi(uw[i]), stab)
                                   : swiglu(gk::bf16_hi(gw[i]), gk::bf16_hi(uw[i]));
              mx = fmaxf(mx, fmaxf(fabsf(h0), fabsf(h1)));
              hw[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(h0))) |
                      uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(h1))) << 16;
            }
            st_last(gr, make_uint4(hw[0], hw[1], hw[2], hw[3]), pol);  // h in place of the g just read
            atomicMax(&R.tm[rbe][c >> 4], __float_as_uint(mx));
          }
        } else if (j == 4) {  // the item's g / u taken: its u lines dropped, released to the consumers
          if (pre) return;
          latent::bar_sync(2, NP);
          for (int c = pt; c < ((KO & 8) ? 0 : nr * 2); c += NP)
            asm volatile("discard.global.L2 [%0], 128;" ::"l"(gu + size_t(p0 + (c >> 1)) * (2 * kMoeInterR) + kMoeInterR +
                                                              128 * bye + 64 * (c & 1))
                         : "memory");
          if (lane == 0) latent::mb_arrive(&gempty[e & 1]);
        } else if (bye == kGuBy - 1 && j == 5) {  // the tile's token scales (every item's h stored: the barrier)
          if (pre) return;
          latent::bar_sync(2, NP);
          if (pt < kTok) {
            const float sc = x4::tok_scale(__uint_as_float(R.tm[rbe][pt]));
            R.tm[rbe][pt] = __float_as_uint(x4::tok_mult(sc));
            if (pt < nr) hs[p0 + pt] = sc;
          }
          latent::bar_sync(2, NP);
        } else if (bye == kGuBy - 1) {  // stages 6 … 11: 8 of the thread's 48 quantization pieces each
          constexpr int NPc = kMoeInterR / 8;  // 96 a row
#pragma unroll
          for (int u = 0; u < 8; u++) {
            const int c = pt + NP * (8 * (j - 6) + u);
            if ((KO & 8) || c >= nr * NPc) continue;
            const bf16* hp = gu + size_t(p0 + c / NPc) * (2 * kMoeInterR) + 8 * (c % NPc);
            if (pre) {
              buf[u] = ld_g16(hp);
              continue;
            }
            const float m = __uint_as_float(R.tm[rbe][c / NPc]);
            const uint32_t w[4] = {buf[u].x, buf[u].y, buf[u].z, buf[u].w};
            uint32_t qv[2];
#pragma unroll
            for (int i = 0; i < 2; i++)
              qv[i] = x4::tok_q2(gk::bf16_lo(w[2 * i]), gk::bf16_hi(w[2 * i]), m) |
                      x4::tok_q2(gk::bf16_lo(w[2 * i + 1]), gk::bf16_hi(w[2 * i + 1]), m) << 16;
            *reinterpret_cast<uint2*>(hq + size_t(p0 + c / NPc) * kMoeInterR + 8 * (c % NPc)) = make_uint2(qv[0], qv[1]);
          }
          if (!pre && j == NG - 1) {  // every piece quantized: the tile's h lines dropped
            latent::bar_sync(2, NP);
            for (int c = pt; c < ((KO & 8) ? 0 : nr * (2 * kMoeInterR / 128)); c += NP)
              asm volatile("discard.global.L2 [%0], 128;" ::"l"(gu + size_t(p0 + c / 12) * (2 * kMoeInterR) + 64 * (c % 12))
                           : "memory");
          }
        }
      };
      static_assert(NG == 12 && 6 * 8 * NP == kTok * (kMoeInterR / 8), "the interleave's schedule: 12 stages an item");
      int s = 0, q = 0;  // stages, items issued
      for (int k = 0;; k++) {
        const int rb = k & 1;
        if (k >= 2) KOW(2, latent::mb_wait(&rempty[rb], ((k >> 1) - 1) & 1));  // tile k − 2 released (its epilogue: done at item
                                                                       // 6(k − 2) + 7, before this tile's first)
        if (pt == 0) R.tile[rb] = atomicAdd(ctr, 1);
        latent::bar_sync(2, NP);
        const int tile = R.tile[rb];
        if (tile < ntiles) {
          const int slot = tl.slot[tile], p0 = tl.p0[tile];
          const int e = pl.e[slot], off = pl.off[slot], nr = min(kTok, off + pl.cnt[slot] - p0);
          if (pt < kTok) {
            const int r = pt, src = r < nr ? pl.prow[p0 + r] : 0;
            R.rows[rb][r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
            R.ss[rb][r] = r < nr ? x.s[src] : 0.f;
            R.tm[rb][r] = 0u;
          }
          if (pt == 0) R.wb[rb] = experts + size_t(e) * P41::kExpertBytes, R.p0[rb] = p0, R.nr[rb] = nr;
        }
        latent::bar_sync(2, NP);
        latent::mb_arrive(&rfull[rb]);
        if (tile >= ntiles) break;
        const uint8_t* wb = R.wb[rb];
        const int ex = TW ? int((wb - experts) / P41::kExpertBytes) : 0;  // P2735: the tile's expert
        for (int by = 0; by < kGuBy; by++, q++)
          for (int j = 0; j < NG; j++, s++) {
            epi(q, j, true);
            const int b = s % kST;
            if (s >= kST) KOW(0, latent::mb_wait(&empty[b], ((s / kST) - 1) & 1));
            if constexpr (TW) {
              if (pt == 0) latent::mb_expect(&full[b], kWB), pw::tma_w(smem + b * kStageB, &tmw, j, kPairs * by, ex, &full[b]);
              pw::issue_x<NP>(smem + b * kStageB, R.rows[rb], j, pt, experts);
            } else {
              pw::issue<NP, (KO & 4) != 0>(smem + b * kStageB, wb + by * ByB, PairB, R.rows[rb], j, pt);
            }
            latent::cp_arrive(&full[b]);
            epi(q, j, false);
          }
      }
      for (int qq = q; qq < q + 2; qq++)  // the last two items' epilogues (no stages left)
        for (int j = 0; j < NG; j++) epi(qq, j, true), epi(qq, j, false);
      latent::cp_wait<0>();
#ifdef HY41_MOE_KO
      if constexpr ((KO & 256) != 0)
        if (pt == 0) waits_put(0, kTraceItems - 1, kow, kc0);
#endif
      return;
    }
    if (pt < NCP) {  // ---- copies: records and stages
      int s = 0;     // stages issued
      for (int k = 0;; k++) {
        const int rb = k & 1;
        if (k >= 2) KOW(2, latent::mb_wait(&rempty[rb], ((k >> 1) - 1) & 1));  // tile k − 2 released
        if (pt == 0) R.tile[rb] = atomicAdd(ctr, 1);
        if constexpr (NCP == 32) __syncwarp();
        else latent::bar_sync(2, NCP);
        const int tile = R.tile[rb];
        if (tile < ntiles) {
          const int slot = tl.slot[tile], p0 = tl.p0[tile];
          const int e = pl.e[slot], off = pl.off[slot], nr = min(kTok, off + pl.cnt[slot] - p0);
          for (int r = pt; r < kTok; r += NCP) {
            if constexpr (GU) {
              const int src = r < nr ? pl.prow[p0 + r] : 0;
              R.rows[rb][r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
              R.ss[rb][r] = r < nr ? x.s[src] : 0.f;
              R.tm[rb][r] = 0u;
            } else {
              const int src = r < nr ? p0 + r : 0, i = r < nr ? members[src] : 0;
              R.rows[rb][r] = r < nr ? x.q + size_t(src) * x.ld : nullptr;
              R.ss[rb][r] = r < nr ? x.s[src] : 0.f;
              R.wt[rb][r] = r < nr ? wts[i] : 0.f;
              R.di[rb][r] = i;
            }
          }
          if (pt == 0) {
            R.wb[rb] = experts + size_t(e) * P41::kExpertBytes + (GU ? 0 : P41::kUpBytes);
            R.p0[rb] = p0, R.nr[rb] = nr;
          }
        }
        if constexpr (NCP == 32) __syncwarp();
        else latent::bar_sync(2, NCP);  // the records visible to every copy thread
        latent::mb_arrive(&rfull[rb]);
        if (tile >= ntiles) break;
        const uint8_t* wb = R.wb[rb];
        const int ex = TW ? int((wb - experts - (GU ? 0 : P41::kUpBytes)) / P41::kExpertBytes) : 0;  // P2735
        for (int q = 0; q < NQ; q++, s++) {
          const int b = s % kST;
          if (s >= kST) KOW(0, latent::mb_wait(&empty[b], ((s / kST) - 1) & 1));  // the consumers' release of stage s − 3
          if constexpr (TW) {
            if (pt == 0)
              latent::mb_expect(&full[b], kWB), pw::tma_w(smem + b * kStageB, &tmw, q % NG, kPairs * (q / NG), ex, &full[b]);
            pw::issue_x<NCP>(smem + b * kStageB, R.rows[rb], q % NG, pt, experts);
          } else {
            pw::issue<NCP, (KO & 4) != 0>(smem + b * kStageB, wb + (q / NG) * ByB, PairB, R.rows[rb], q % NG, pt);
          }
          latent::cp_arrive(&full[b]);
        }
      }
      latent::cp_wait<0>();
#ifdef HY41_MOE_KO
      if constexpr ((KO & 256) != 0)
        if (pt == 0) waits_put(GU ? 0 : 1, kTraceItems - 1, kow, kc0);
#endif
      return;
    }
  }

  // ================= consumers =================
  if constexpr (SPLIT) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC2));
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int g = lane >> 2, t = lane & 3;
  const uint32_t xa = pw::x_lane(smem);
  uint64_t pol = 0;
  if constexpr (GU && !SPLIT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  int s = 0, qc = 0;  // stages consumed, gate/up items done (split)
  for (int k = 0;; k++) {
    const int rb = k & 1;
    KOW(2, latent::mb_wait(&rfull[rb], (k >> 1) & 1));
    if (R.tile[rb] >= ntiles) break;
    const int p0 = R.p0[rb], nr = R.nr[rb];
#ifdef HY41_MOE_KO
    const unsigned long long t0 = (KO & 16) ? gtimer() : 0ull;
#endif
#pragma unroll 1
    for (int by = 0; by < kGuBy; by++) {
      float acc[2][8][4];
#pragma unroll
      for (int T = 0; T < 2; T++)
#pragma unroll
        for (int n = 0; n < 8; n++) acc[T][n][0] = acc[T][n][1] = acc[T][n][2] = acc[T][n][3] = 0.f;
#pragma unroll 1
      for (int gq = 0; gq < NG; gq++, s++) {
        const int b = s % kST;
        KOW(0, latent::mb_wait(&full[b], (s / kST) & 1));
        pw::group<KO>(smem + b * kStageB, xa + b * kStageB, acc);
        __syncwarp();
        if (lane == 0) latent::mb_arrive(&empty[b]);
      }
      if constexpr (SPLIT) {
        // g ‖ u of pair w (acc[0] gate, acc[1] up; rows 16w + g (+ 8)) by plan row, tokens 8n + 2t + c — through this
        // warp's 2 KB of the staging, 32 tokens a round: [32 rows][4 chunks of 16 B: gate cols 0–7, 8–15, up 0–7, 8–15],
        // chunk q of row lr at q ^ ((lr >> 1) & 3) (the 4 t lanes' rows on different banks), then 16-B stores (whole
        // 32-B sectors: a row's 16 gate columns, its 16 up columns)
        uint8_t* wsg = stg + warp * 2048;
        if constexpr ((KO & 8) != 0) keep_alive(acc, stg);
#pragma unroll
        for (int rd = 0; rd < ((KO & 8) ? 0 : 2); rd++) {
#pragma unroll
          for (int n4 = 0; n4 < 4; n4++)
#pragma unroll
            for (int c = 0; c < 2; c++) {
              const int lr = 8 * n4 + 2 * t + c, n = 4 * rd + n4;
              const float sv = R.ss[rb][32 * rd + lr];
              const int sw = (lr >> 1) & 3;
#pragma unroll
              for (int hf = 0; hf < 2; hf++) {
                *reinterpret_cast<bf16*>(wsg + lr * 64 + 16 * (hf ^ sw) + 2 * g) = x4::out_bf16(acc[0][n][2 * hf + c], sv);
                *reinterpret_cast<bf16*>(wsg + lr * 64 + 16 * ((2 + hf) ^ sw) + 2 * g) =
                    x4::out_bf16(acc[1][n][2 * hf + c], sv);
              }
            }
          __syncwarp();
#pragma unroll
          for (int u = 0; u < 4; u++) {  // 128 pieces: row lr = pc >> 2, chunk q = pc & 3
            const int pc = lane + 32 * u, lr = pc >> 2, q = pc & 3, tok = 32 * rd + lr;
            if (tok < nr)
              *reinterpret_cast<uint4*>(gu + size_t(p0 + tok) * (2 * kMoeInterR) + (q >> 1) * kMoeInterR + 128 * by +
                                        16 * warp + 8 * (q & 1)) =
                  *reinterpret_cast<const uint4*>(wsg + lr * 64 + 16 * (q ^ ((lr >> 1) & 3)));
          }
          __syncwarp();
        }
        __syncwarp();
        if (lane == 0) {
          if (qc >= 2) KOW(1, latent::mb_wait(&gempty[qc & 1], ((qc >> 1) - 1) & 1));  // item qc − 2 taken (no phase overrun)
          latent::mb_arrive(&gready[qc & 1]);
        }
        __syncwarp();  // converged before the next MMAs
        qc++;
        continue;
      }
      if constexpr (GU) {
        latent::bar_sync(1, NC);  // the previous item's staging stores done
        // h of pair w (gate acc[0], up acc[1]) — columns 16w + g (+ 8), tokens 8n + 2t + c
#pragma unroll
        for (int n = 0; n < 8; n++)
#pragma unroll
          for (int c = 0; c < 2; c++) {
            const int tok = 8 * n + 2 * t + c;
            const float sv = R.ss[rb][tok];
            float mx = 0.f;
            h_put(stg, tok, 16 * warp + g, acc[0][n][c], acc[1][n][c], sv, mx);
            h_put(stg, tok, 16 * warp + g + 8, acc[0][n][2 + c], acc[1][n][2 + c], sv, mx);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            if (g == 0) am[warp * kTok + tok] = mx;
          }
        latent::bar_sync(1, NC);
        if (tid < kTok) {
          float a = by ? tm[tid] : 0.f;
#pragma unroll
          for (int w = 0; w < 8; w++) a = fmaxf(a, am[w * kTok + tid]);
          tm[tid] = a;
        }
        for (int c = tid; c < nr * 16; c += NC) {  // a row's 128 h = 256 B: 16 pieces
          const int r = c >> 4, oo = c & 15;
          st_last(hb + size_t(p0 + r) * kMoeInterR + 128 * by + 8 * oo,
                  *reinterpret_cast<const uint4*>(stg + r * kHS + 16 * oo), pol);
        }
      } else {
        latent::bar_sync(1, NC);  // the previous item's staging stores done
        // two halves of the 256 output rows: warps 4h … 4h + 3 (local features 32w + 16T + g (+ 8) − 128h)
        if constexpr ((KO & 8) != 0) keep_alive(acc, stg);
#pragma unroll
        for (int h = 0; h < ((KO & 8) ? 0 : 2); h++) {
          if (h) latent::bar_sync(1, NC);
          if ((warp >> 2) == h) {
#pragma unroll
            for (int T = 0; T < 2; T++) {
              const int f = 32 * (warp & 3) + 16 * T + g;
#pragma unroll
              for (int n = 0; n < 8; n++)
#pragma unroll
                for (int c = 0; c < 2; c++) {
                  const int tok = 8 * n + 2 * t + c;
                  bf16* yr = reinterpret_cast<bf16*>(stg + tok * kHS);
                  yr[f] = out_w(acc[T][n][c], R.ss[rb][tok], R.wt[rb][tok]);
                  yr[f + 8] = out_w(acc[T][n][2 + c], R.ss[rb][tok], R.wt[rb][tok]);
                }
            }
          }
          latent::bar_sync(1, NC);
          for (int c = tid; c < nr * 16; c += NC) {  // a row's half: 128 outputs = 256 B
            const int r = c >> 4, q = c & 15;
            *reinterpret_cast<uint4*>(o + size_t(R.di[rb][r]) * kLatent + kRows * by + 128 * h + 8 * q) =
                *reinterpret_cast<const uint4*>(stg + r * kHS + 16 * q);
          }
        }
      }
    }
    if constexpr (GU && !SPLIT) {
      // the tile's token scales, then its rows quantized from h (this CTA's stores) and the h lines dropped from L2
      latent::bar_sync(1, NC);
      if (tid < kTok) {
        const float sc = x4::tok_scale(tm[tid]);
        tm[tid] = x4::tok_mult(sc);
        if (tid < nr) hs[p0 + tid] = sc;
      }
      latent::bar_sync(1, NC);
      constexpr int NPc = kMoeInterR / 8;  // 8 h a 16-B piece: 96 a row
      const int np = nr * NPc;
      for (int c0 = tid; c0 < np; c0 += NC * 8) {  // 8 pieces a thread in flight
        uint4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) {
          const int c = c0 + NC * u;
          if (c < np) v[u] = __ldcg(reinterpret_cast<const uint4*>(hb + size_t(p0 + c / NPc) * kMoeInterR + 8 * (c % NPc)));
        }
#pragma unroll
        for (int u = 0; u < 8; u++) {
          const int c = c0 + NC * u;
          if (c < np) {
            const float m = tm[c / NPc];
            const uint32_t w[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
            uint32_t qv[2];
#pragma unroll
            for (int i = 0; i < 2; i++)
              qv[i] = x4::tok_q2(gk::bf16_lo(w[2 * i]), gk::bf16_hi(w[2 * i]), m) |
                      x4::tok_q2(gk::bf16_lo(w[2 * i + 1]), gk::bf16_hi(w[2 * i + 1]), m) << 16;
            *reinterpret_cast<uint2*>(hq + size_t(p0 + c / NPc) * kMoeInterR + 8 * (c % NPc)) = make_uint2(qv[0], qv[1]);
          }
        }
      }
      latent::bar_sync(1, NC);
      for (int c = tid; c < nr * (2 * kMoeInterR / 128); c += NC) {
        const int r = c / (2 * kMoeInterR / 128), oo = c % (2 * kMoeInterR / 128);
        asm volatile("discard.global.L2 [%0], 128;" ::"l"(hb + size_t(p0 + r) * kMoeInterR + 64 * oo) : "memory");
      }
    }
    if constexpr (!SPLIT) latent::bar_sync(1, NC);  // every consumer done with the tile's records and staging
#ifdef HY41_MOE_KO
    if constexpr ((KO & 16) != 0) trace_put(GU ? 0 : 1, k, GU ? 0 : 1, R.tile[rb], t0);
#endif
    __syncwarp();
    if (lane == 0) latent::mb_arrive(&rempty[rb]);
  }
#ifdef HY41_MOE_KO
  if constexpr ((KO & 256) != 0)
    if (tid == 0) waits_put(GU ? 0 : 1, kTraceItems - 2, kow, kc0);
#endif
}

using WsK = decltype(&k_ws<true, true>);
#ifdef HY41_MOE_KO
// tests only (engine/tests/bind/moe_ko.cu): timing knockouts of k_ws (gate/up with P2732, down), HY41_MOE_KO=<k> in the
// environment at each call — 1 no MMA, 2 no INT4 decode, 4 no operand copies, 8 no epilogue work, sums of those
constexpr int kKoList[] = {1, 2, 4, 8, 11, 12, 13, 272, 1272};
template <bool GU>
WsK ko_pick(int ko) {
  constexpr bool S = GU;  // the gate/up's split form (P2732), the down's own
  switch (ko) {
    case 1: return k_ws<GU, S, 1>;
    case 2: return k_ws<GU, S, 2>;
    case 4: return k_ws<GU, S, 4>;
    case 8: return k_ws<GU, S, 8>;
    case 11: return k_ws<GU, S, 11>;
    case 12: return k_ws<GU, S, 12>;
    case 13: return k_ws<GU, S, 13>;
    case 272: return k_ws<GU, S, 272>;
    case 1272: return k_ws<GU, S, 272, true, GU>;  // the trace of P2735 + P2736
    default: qlog::fail("moe", "HY41_MOE_KO=%d: one of 1 2 4 8 11 12 13 272 1272", ko);
  }
  return nullptr;
}
WsK ko_gu(int ko) { return ko_pick<true>(ko); }
WsK ko_dn(int ko) { return ko_pick<false>(ko); }
int ko_now() {
  const char* v = getenv("HY41_MOE_KO");
  return v ? atoi(v) : 0;
}
#else
WsK ko_gu(int) { return nullptr; }  // (the engine: no knockouts; ko is 0)
WsK ko_dn(int) { return nullptr; }
#endif

// the gate/up k_ws instance of P2735 (tw) / P2736 (lut)
WsK gu_kern(bool tw, bool lut) {
  return tw ? (lut ? k_ws<true, true, 0, true, true> : k_ws<true, true, 0, true>)
            : (lut ? k_ws<true, true, 0, false, true> : k_ws<true, true>);
}

// ---- combine ----------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(kLatent / 4) k_comb(const bf16* __restrict__ o, const int* __restrict__ ids,
                                                      bf16* __restrict__ yl) {
  const int t = blockIdx.x, c = 4 * threadIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < kTopK; ++k) {
    const int p = t * kTopK + k;
    if (!valid_e(ids[p])) continue;
    const uint2 u = *reinterpret_cast<const uint2*>(o + size_t(p) * kLatent + c);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    acc[0] = __fadd_rn(acc[0], a.x), acc[1] = __fadd_rn(acc[1], a.y);
    acc[2] = __fadd_rn(acc[2], b.x), acc[3] = __fadd_rn(acc[3], b.y);
  }
  const __nv_bfloat162 lo = __floats2bfloat162_rn(acc[0], acc[1]), hi = __floats2bfloat162_rn(acc[2], acc[3]);
  *reinterpret_cast<uint2*>(yl + size_t(t) * kLatent + c) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

// ---- P2731 moe_dec_fused: a decode / verify experts call (T ≤ 8 rows) as one launch -----------------------------------
// ERNIE P2703's shape (p066_moe_fused.cuh: one persistent launch, items from one ticket, an item waits only on items
// taken before it, the last finisher of a block combines it) on this file's decode arithmetic — instead of act_tok,
// plan_count, plan_place, k_dec, k_swiglu_q, k_dn_dec and k_comb (7 launches):
//   prologue (every CTA): the plan of the call's ≤ 128 pairs in shared memory (moe_common's: experts in id order, an
//            expert's pairs in pair order; ids outside [0, 512) left out) and the ≤ 8 token rows quantized (k_act_tok's
//            arithmetic) into shared memory
//   items    (8 warps = 8 pairs of one expert a CTA item, from one ticket): first every (expert, 8 gate/up pairs) —
//            k_dec's chain (x4::pair_chain's operands and order, B from shared memory), g, u = bf16(acc · s_tok), h =
//            swiglu(g, u) (k_swiglu_q's function) → h bf16 by plan row; then every (expert, 8 down pairs): once its
//            expert's 6 gate/up items are counted, the expert's h rows quantized (k_swiglu_q's amax, tok_scale /
//            tok_mult / tok_q2) into shared memory, k_dn_dec's chain and epilogue (bf16(fl(fl(acc · s) · w))) → o by
//            pair; the last down item of each 256-column block combines it (k_comb's slot-order fp32 sum)
//   The last CTA out zeroes the counters for the next call. Grid 2 × SMs, 256 threads.
// Every value the base's: same bits.
namespace fd {
constexpr int kMaxT = 8, kMaxP = kMaxT * kTopK, kGrp = 6;  // rows, pairs; 8-pair groups of a matrix (48 pairs)
static_assert(P41::kUpPairs == 8 * kGrp && P41::kDnPairs == 8 * kGrp && kLatent == 256 * kGrp, "6 groups of 8 pairs");
struct Cnt {  // zero between calls
  int tick, exit;
  int up[kMaxP];  // per slot: gate/up items done (6 = done)
  int blk[kGrp];  // per 256-column block: down items done (slots)
};
}  // namespace fd
// x4::pair_chain with the B rows in shared memory (the same operands, MMAs and promotes)
__device__ __forceinline__ void ldb_s(x4::BRow& d, const uint8_t* row, int sc, int t) {
#pragma unroll
  for (int j = 0; j < 4; j++) {
    d.b[j][0] = row ? *reinterpret_cast<const uint32_t*>(row + 128 * sc + 32 * j + 4 * t) : 0u;
    d.b[j][1] = row ? *reinterpret_cast<const uint32_t*>(row + 128 * sc + 32 * j + 16 + 4 * t) : 0u;
  }
}
__device__ __forceinline__ void chain_s(const uint8_t* W, int nsc, const uint8_t* row, int lane, float (&acc)[2][4]) {
  const int t = lane & 3;
  x4::Sc c0, c1;
  x4::BRow b0, b1;
  x4::sc_load(c0, W, lane);
  ldb_s(b0, row, 0, t);
  if (nsc > 1) {
    x4::sc_load(c1, W + x4::kSuperB, lane);
    ldb_s(b1, row, 1, t);
  }
#pragma unroll 1
  for (int sc = 0; sc < nsc; sc += 2) {
    x4::sc_mma(c0, b0, acc);
    if (sc + 2 < nsc) {
      x4::sc_load(c0, W + size_t(sc + 2) * x4::kSuperB, lane);
      ldb_s(b0, row, sc + 2, t);
    }
    if (sc + 1 < nsc) {
      x4::sc_mma(c1, b1, acc);
      if (sc + 3 < nsc) {
        x4::sc_load(c1, W + size_t(sc + 3) * x4::kSuperB, lane);
        ldb_s(b1, row, sc + 3, t);
      }
    }
  }
}
__global__ void __launch_bounds__(256) k_fdec(const uint8_t* __restrict__ experts, const bf16* __restrict__ xl,
                                              const int* __restrict__ ids, const float* __restrict__ wts, int T,
                                              bf16* __restrict__ hb, bf16* __restrict__ o, bf16* __restrict__ yl,
                                              fd::Cnt* __restrict__ cnt) {
  constexpr int XS = kLatent + 16, HS = kMoeInterR + 16;  // shared row strides
  __shared__ __align__(16) uint8_t xq[fd::kMaxT * XS];
  __shared__ __align__(16) uint8_t hq[fd::kMaxT * HS];
  __shared__ float xs[fd::kMaxT], hs[fd::kMaxT];
  __shared__ int sid[fd::kMaxP], s_e[fd::kMaxP], s_off[fd::kMaxP], s_cnt[fd::kMaxP], pl_i[fd::kMaxP];
  __shared__ uint32_t mask[16];
  __shared__ int pre[16], nsl, item, flag;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, P = T * kTopK;
  // ---- the plan
  if (tid < 16) mask[tid] = 0;
  if (tid < fd::kMaxP) {
    const int e = tid < P ? ids[tid] : -1;
    sid[tid] = valid_e(e) ? e : -1;
  }
  __syncthreads();
  if (tid < P && sid[tid] >= 0) atomicOr(&mask[sid[tid] >> 5], 1u << (sid[tid] & 31));
  __syncthreads();
  if (tid < 32) {
    const int c = tid < 16 ? __popc(mask[tid]) : 0;
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    if (tid < 16) pre[tid] = incl - c;
    if (tid == 31) nsl = incl;
  }
  __syncthreads();
  for (int e = tid; e < kExperts; e += 256)  // slot records: the expert, its pair count
    if (mask[e >> 5] >> (e & 31) & 1u) {
      const int sl = pre[e >> 5] + __popc(mask[e >> 5] & ((1u << (e & 31)) - 1u));
      int c = 0;
      for (int j = 0; j < P; j++) c += sid[j] == e;
      s_e[sl] = e, s_cnt[sl] = c;
    }
  __syncthreads();
  if (tid < 32) {  // slot offsets: exclusive scan of the counts (≤ 128 slots, 4 a lane)
    int c[4], sum = 0;
#pragma unroll
    for (int u = 0; u < 4; u++) c[u] = 4 * tid + u < nsl ? s_cnt[4 * tid + u] : 0, sum += c[u];
    int incl = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (tid >= d) incl += v;
    }
    int run = incl - sum;
#pragma unroll
    for (int u = 0; u < 4; u++)
      if (4 * tid + u < nsl) s_off[4 * tid + u] = run, run += c[u];
  }
  __syncthreads();
  if (tid < P && sid[tid] >= 0) {  // pair → plan row: its slot's offset + the earlier pairs of the same expert
    const int e = sid[tid], sl = pre[e >> 5] + __popc(mask[e >> 5] & ((1u << (e & 31)) - 1u));
    int rk = 0;
    for (int j = 0; j < tid; j++) rk += sid[j] == e;
    pl_i[s_off[sl] + rk] = tid;
  }
  // ---- the token rows quantized (k_act_tok's arithmetic, a warp a row: the amax is order-free and each (k, k + 1) pair
  // is quantized alone, so lane l takes the 48 values [48l, 48l + 48) — its 6 16-B loads in flight at once)
  static_assert(kLatent == 32 * 48, "48 values a lane");
  if (warp < T) {
    const uint4* xr = reinterpret_cast<const uint4*>(xl + size_t(warp) * kLatent + 48 * lane);
    uint4 v[6];
#pragma unroll
    for (int i = 0; i < 6; i++) v[i] = __ldg(xr + i);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 6; i++) {
      const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
      for (int j = 0; j < 4; j++) amax = fmaxf(amax, fmaxf(fabsf(gk::bf16_lo(u[j])), fabsf(gk::bf16_hi(u[j]))));
    }
    amax = gk::warp_max(amax);
    const float sc = x4::tok_scale(amax), m = x4::tok_mult(sc);
#pragma unroll
    for (int i = 0; i < 6; i++) {
      const uint32_t u[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
      uint32_t q[2];
#pragma unroll
      for (int j = 0; j < 2; j++)
        q[j] = x4::tok_q2(gk::bf16_lo(u[2 * j]), gk::bf16_hi(u[2 * j]), m) |
               x4::tok_q2(gk::bf16_lo(u[2 * j + 1]), gk::bf16_hi(u[2 * j + 1]), m) << 16;
      *reinterpret_cast<uint2*>(xq + warp * XS + 48 * lane + 8 * i) = make_uint2(q[0], q[1]);
    }
    if (lane == 0) xs[warp] = sc;
  }
  __syncthreads();
  const int nup = nsl * fd::kGrp, nall = 2 * nup;
  for (;;) {
    if (tid == 0) item = atomicAdd(&cnt->tick, 1);
    __syncthreads();
    const int it = item;
    __syncthreads();
    if (it >= nall) break;
    const bool up = it < nup;
    const int sl = (up ? it : it - nup) / fd::kGrp, G = (up ? it : it - nup) % fd::kGrp;
    const int e = s_e[sl], off = s_off[sl], c = s_cnt[sl];
    if (up) {  // gate/up pair 8G + warp: k_dec's chain, then h
      const int pair = 8 * G + warp;
      const uint8_t* W = experts + size_t(e) * P41::kExpertBytes + size_t(pair) * P41::kUpPairB;
      const uint8_t* row = g < c ? xq + (pl_i[off + g] / kTopK) * XS : nullptr;
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      chain_s(W, P41::kUpSC, row, lane, acc);
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int rr = 2 * t + cc;
        if (rr >= c) continue;
        const int pp = off + rr;
        const float sv = xs[pl_i[pp] / kTopK];
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float gv = __bfloat162float(x4::out_bf16(acc[0][2 * hf + cc], sv));
          const float uv = __bfloat162float(x4::out_bf16(acc[1][2 * hf + cc], sv));
          hb[size_t(pp) * kMoeInterR + 16 * pair + g + 8 * hf] = __float2bfloat16_rn(swiglu(gv, uv));
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) atomicAdd(&cnt->up[sl], 1);
    } else {  // down pair 8G + warp, once the expert's h rows are complete
      if (tid == 0)
        while (int(moe_common::ld_acquire(&cnt->up[sl])) < fd::kGrp) __nanosleep(64);
      __syncthreads();
      if (warp < c) {  // k_swiglu_q's quantizer on plan row off + warp
        const bf16* hr = hb + size_t(off + warp) * kMoeInterR;
        float h[kMoeInterR / 64][2], amax = 0.f;
#pragma unroll
        for (int i = 0; i < kMoeInterR / 64; i++) {
          const uint32_t v = __ldcg(reinterpret_cast<const unsigned int*>(hr + 2 * lane + 64 * i));
          h[i][0] = gk::bf16_lo(v), h[i][1] = gk::bf16_hi(v);
          amax = fmaxf(amax, fmaxf(fabsf(h[i][0]), fabsf(h[i][1])));
        }
        amax = gk::warp_max(amax);
        const float sc = x4::tok_scale(amax), m = x4::tok_mult(sc);
#pragma unroll
        for (int i = 0; i < kMoeInterR / 64; i++)
          *reinterpret_cast<uint16_t*>(hq + warp * HS + 2 * lane + 64 * i) = uint16_t(x4::tok_q2(h[i][0], h[i][1], m));
        if (lane == 0) hs[warp] = sc;
      }
      __syncthreads();
      const int pair = 8 * G + warp;
      const uint8_t* W = experts + size_t(e) * P41::kExpertBytes + P41::kUpBytes + size_t(pair) * P41::kDnPairB;
      const uint8_t* row = g < c ? hq + g * HS : nullptr;
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      chain_s(W, P41::kDnSC, row, lane, acc);
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int rr = 2 * t + cc;
        if (rr >= c) continue;
        const int i = pl_i[off + rr];
        const float sv = hs[rr], wk = wts[i];
        bf16* yr = o + size_t(i) * kLatent;
#pragma unroll
        for (int T2 = 0; T2 < 2; T2++) {
          yr[x4::out_col<false>(pair, T2, g, P41::kI)] = out_w(acc[T2][cc], sv, wk);
          yr[x4::out_col<false>(pair, T2, g + 8, P41::kI)] = out_w(acc[T2][2 + cc], sv, wk);
        }
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) flag = atomicAdd(&cnt->blk[G], 1) == nsl - 1;
      __syncthreads();
      if (flag) {  // the block's last down item: k_comb on columns 256G … 256G + 255
        __threadfence();
        const int col = 256 * G + tid;
        for (int r = 0; r < T; r++) {  // the row's 16 slot values requested at once, then summed in slot order
          float v[kTopK];
#pragma unroll
          for (int k = 0; k < kTopK; ++k) {
            const int p = r * kTopK + k;
            v[k] = sid[p] >= 0 ? __bfloat162float(__ldcg(o + size_t(p) * kLatent + col)) : 0.f;
          }
          float a = 0.f;
#pragma unroll
          for (int k = 0; k < kTopK; ++k)
            if (sid[r * kTopK + k] >= 0) a = __fadd_rn(a, v[k]);
          yl[size_t(r) * kLatent + col] = __float2bfloat16_rn(a);
        }
      }
    }
  }
  if (tid == 0 && atomicAdd(&cnt->exit, 1) == int(gridDim.x) - 1) {  // the last CTA out: counters for the next call
    cnt->tick = 0, cnt->exit = 0;
    for (int i = 0; i < fd::kMaxP; i++) cnt->up[i] = 0;
    for (int i = 0; i < fd::kGrp; i++) cnt->blk[i] = 0;
  }
}

// ---- tests ------------------------------------------------------------------------------------------------------------
__global__ void k_silu(const bf16* __restrict__ g, bf16* __restrict__ a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = __float2bfloat16_rn(silu_act(__bfloat162float(g[i])));
}

// ---- patches (patches.def) --------------------------------------------------------------------------------------------
const patch::Id kP2603 = patch::moe_route_topk, kP2604 = patch::moe_route_pf, kP2610 = patch::moe_route_ps,
                kP2729 = patch::moe_pf_fuse, kP2730 = patch::moe_pf_pw, kP2731 = patch::moe_dec_fused,
                kP2732 = patch::moe_pf_epi, kP2616 = patch::moe_route_seq, kP4896 = patch::moe_topk_pdl,
                kP2735 = patch::moe_pf_tmaw, kP2736 = patch::moe_pf_silut;
}  // namespace
}  // namespace hy41

namespace hy41 {
namespace {
#include "kernels/moe/p243_moe_route_topk.cuh"
#include "kernels/moe/p272_moe_route_pf.cuh"
#include "kernels/moe/p2610_moe_route_ps.cuh"

// HY4 moe_route with the weight type a parameter
template <class WT>
void route_t(const WT* wr, const float* bias, float* logits, unsigned* ticket, const bf16* x, int T, int* ids, float* w,
             cudaStream_t s) {
  if (T <= kDecMax && patch::on(kP2603)) {
    p243::route<WT>(x, wr, T, logits, bias, ids, w, ticket, s);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (T > kDecMax && patch::on(kP2610)) p2610::launch<WT>(x, wr, T, logits, s);
  else if (T > kDecMax && patch::on(kP2604))
    p272::kern<WT>()<<<dim3(kExperts / p272::kTE, cdiv(T, p272::kC::TT)), p272::kNW * 32, p272::kC::SMEM, s>>>(x, wr, T,
                                                                                                             logits);
  else if (T > kDecMax) k_logits_pf<WT><<<dim3(kExperts / 32, cdiv(T, 16)), 256, 0, s>>>(x, wr, T, logits);
  else if (T == 1) k_logits_dec<1, WT><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits);
  else if (T == 2) k_logits_dec<2, WT><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits);
  else if (T <= 4) k_logits_dec<4, WT><<<dim3(kExperts / 4, 1), 128, 0, s>>>(x, wr, T, logits);
  else k_logits_dec<8, WT><<<dim3(kExperts / 4, cdiv(T, 8)), 128, 0, s>>>(x, wr, T, logits);
  k_topk<><<<cdiv(T, 8), 256, 0, s>>>(logits, bias, T, ids, w);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace

// ---- host -------------------------------------------------------------------------------------------------------------
struct MoeScratch {
  int max_rows = 0;
  // router (its own region: the router may run on a side stream)
  float* logits = nullptr;     // [T][512]
  unsigned* ticket = nullptr;  // P2603: last-CTA ticket (0 between calls)
  // experts
  uint8_t* xq = nullptr;       // [T][1536] e4m3
  float* xs = nullptr;         // [T]
  int* hist = nullptr;         // [64][512]
  int *pe = nullptr, *poff = nullptr, *pcnt = nullptr;  // [512] slot records
  int *prow = nullptr, *members = nullptr;              // [P]
  int *tslot = nullptr, *tp0 = nullptr;                 // [max tiles]
  int* info = nullptr;         // [4]: tiles, used experts, placed pairs
  bf16* w13 = nullptr;         // [P][1536] gate ‖ up by plan row; then the slot outputs o [P][1536] by pair
  uint8_t* hq = nullptr;       // [P][768] e4m3
  float* hs = nullptr;         // [P]
  float* amx = nullptr;        // P2729: [max tiles][6][64] partial token amax
  unsigned* tick = nullptr;    // P2729: [max tiles] tickets (0 between calls)
  int* ctr = nullptr;          // P2730: the persistent kernels' tile counters [2] (zeroed before each call)
  int nsm = 0;                 // P2730 / P2731: SMs (the persistent grids)
  fd::Cnt* fcnt = nullptr;     // P2731: counters (zero between calls)
  unsigned long long* trace = nullptr;  // tests only (HY41_MOE_KO builds): KO 16's item trace
  uint16_t* stab = nullptr;    // P2736: silu_act's bf16 bits for every bf16 g (65,536 · 2 B)
};

namespace {
int max_tiles(int P) { return (P + (x4::pf::kTok - 1) * std::min(P, kExperts)) / x4::pf::kTok; }  // ≥ Σ_e ⌈c_e / 64⌉
}  // namespace

size_t moe_layer_bytes() { return size_t(kExperts) * P41::kExpertBytes; }

void moe_pack_layer(const uint8_t* gu_codes, const uint16_t* gu_scale, const uint8_t* dn_codes, const uint16_t* dn_scale,
                    uint8_t* dst, cudaStream_t s) {
  constexpr int H = kLatent, I = kMoeInterR;
  for (int e = 0; e < kExperts; ++e) {
    const uint8_t* gw = gu_codes + size_t(e) * 2 * I * (H / 2);
    const uint16_t* gs = gu_scale + size_t(e) * 2 * I * (H / 128);
    const x4::Src g{gw, gs, H / 2, H / 128};
    const x4::Src u{gw + size_t(I) * (H / 2), gs + size_t(I) * (H / 128), H / 2, H / 128};
    const x4::Src d{dn_codes + size_t(e) * H * (I / 2), dn_scale + size_t(e) * H * (I / 128), I / 2, I / 128};
    x4::pack_expert<P41>(g, u, d, dst + size_t(e) * P41::kExpertBytes, s);
  }
  CUDA_CHECK(cudaGetLastError());
}

MoeScratch* moe_scratch(int max_rows) {
  if (max_rows < 1 || size_t(max_rows) * kTopK > size_t(kPlanPC) * 65535)  // the plan's chunks: ≤ 65535 pairs each
    qlog::fail("moe", "scratch: %d rows (1 … %d)", max_rows, kPlanPC * 65535 / kTopK);
  auto* s = new MoeScratch;
  s->max_rows = max_rows;
  const size_t T = size_t(max_rows), P = T * kTopK, NT = size_t(max_tiles(int(P)));
  CUDA_CHECK(cudaMalloc(&s->logits, T * kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->ticket, 4));
  CUDA_CHECK(cudaMemset(s->ticket, 0, 4));
  CUDA_CHECK(cudaMalloc(&s->xq, T * kLatent));
  CUDA_CHECK(cudaMalloc(&s->xs, T * 4));
  CUDA_CHECK(cudaMalloc(&s->hist, size_t(kPlanPC) * kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->pe, kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->poff, kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->pcnt, kExperts * 4));
  CUDA_CHECK(cudaMalloc(&s->prow, P * 4));
  CUDA_CHECK(cudaMalloc(&s->members, P * 4));
  CUDA_CHECK(cudaMalloc(&s->tslot, NT * 4));
  CUDA_CHECK(cudaMalloc(&s->tp0, NT * 4));
  CUDA_CHECK(cudaMalloc(&s->info, 16));
  CUDA_CHECK(cudaMalloc(&s->w13, P * 2 * kMoeInterR * 2));
  CUDA_CHECK(cudaMalloc(&s->hq, P * kMoeInterR));
  CUDA_CHECK(cudaMalloc(&s->hs, P * 4));
  CUDA_CHECK(cudaMalloc(&s->amx, NT * kGuBy * x4::pf::kTok * 4));
  CUDA_CHECK(cudaMalloc(&s->tick, NT * 4));
  CUDA_CHECK(cudaMemset(s->tick, 0, NT * 4));
  CUDA_CHECK(cudaMalloc(&s->ctr, 8));
  CUDA_CHECK(cudaMalloc(&s->fcnt, sizeof(fd::Cnt)));
  CUDA_CHECK(cudaMemset(s->fcnt, 0, sizeof(fd::Cnt)));
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&s->nsm, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaMalloc(&s->stab, 65536 * 2));
  k_silu_tab<<<256, 256>>>(s->stab);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
#ifdef HY41_MOE_KO
  {
    unsigned long long* tr = nullptr;
    if (s->nsm > kTraceCtas) qlog::fail("moe", "trace: %d SMs > %d", s->nsm, kTraceCtas);
    CUDA_CHECK(cudaMalloc(&tr, size_t(2) * kTraceCtas * kTraceItems * 32));
    CUDA_CHECK(cudaMemset(tr, 0, size_t(2) * kTraceCtas * kTraceItems * 32));
    CUDA_CHECK(cudaMemcpyToSymbol(g_trace, &tr, sizeof(tr)));
    s->trace = tr;
  }
#endif
  static bool attr = false;
  if (!attr) {
    const auto gu = x4::pf::k_pf<P41, true>;
    CUDA_CHECK(cudaFuncSetAttribute(gu, cudaFuncAttributeMaxDynamicSharedMemorySize, x4::pf::kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_gu_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemGu));
    CUDA_CHECK(cudaFuncSetAttribute(k_dn_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemDn));
    CUDA_CHECK(cudaFuncSetAttribute(k_ws<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_ws<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(k_ws<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
    for (auto k : {k_ws<true, true, 0, true>, k_ws<true, true, 0, false, true>, k_ws<true, true, 0, true, true>,
                   k_ws<false, false, 0, true>})
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
#ifdef HY41_MOE_KO
    for (int ko : kKoList) {
      CUDA_CHECK(cudaFuncSetAttribute(ko_gu(ko), cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
      CUDA_CHECK(cudaFuncSetAttribute(ko_dn(ko), cudaFuncAttributeMaxDynamicSharedMemorySize, ws::kSmem));
    }
#endif
    CUDA_CHECK(cudaFuncSetAttribute(p272::kern<bf16>(), cudaFuncAttributeMaxDynamicSharedMemorySize, p272::kC::SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(p272::kern<half>(), cudaFuncAttributeMaxDynamicSharedMemorySize, p272::kC::SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(p2610::kern<bf16>(), cudaFuncAttributeMaxDynamicSharedMemorySize, p2610::C::SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(p2610::kern<half>(), cudaFuncAttributeMaxDynamicSharedMemorySize, p2610::C::SMEM));
    attr = true;
  }
  return s;
}

void moe_scratch_free(MoeScratch* s) {
  if (!s) return;
  for (void* p : {(void*)s->logits, (void*)s->ticket, (void*)s->xq, (void*)s->xs, (void*)s->hist, (void*)s->pe,
                  (void*)s->poff, (void*)s->pcnt, (void*)s->prow, (void*)s->members, (void*)s->tslot, (void*)s->tp0,
                  (void*)s->info, (void*)s->w13, (void*)s->hq, (void*)s->hs, (void*)s->amx, (void*)s->tick, (void*)s->ctr,
                  (void*)s->fcnt, (void*)s->trace, (void*)s->stab})
    cudaFree(p);
  delete s;
}

const float* moe_logits(const MoeScratch* sc) { return sc->logits; }
float* moe_logits_rw(MoeScratch* sc) { return sc->logits; }
void moe_topk(const MoeW& W, MoeScratch* sc, int T, int* ids, float* w, cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "topk: %d rows > scratch %d", T, sc->max_rows);
  k_topk<><<<cdiv(T, 8), 256, 0, s>>>(sc->logits, W.bias, T, ids, w);
  CUDA_CHECK(cudaGetLastError());
}

void moe_route(const MoeW& W, MoeScratch* sc, const bf16* x, int T, int* ids, float* w, cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "route: %d rows > scratch %d", T, sc->max_rows);
  if (patch::on(kP2616)) {  // the new base order: the common linear's (moe.h), then the selection
    if (!W.rlin) qlog::fail("moe", "route: P2616 without the router Lin");
    lin_forward_f32(*W.rlin, x, sc->logits, T, s);
    if (T <= kDecMax && patch::on(kP4896)) {  // P4896: the selection's CTAs launched under the logits kernel
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(cdiv(T, 8)), cfg.blockDim = dim3(256), cfg.stream = s;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = at, cfg.numAttrs = 1;
      CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_topk<true>, (const float*)sc->logits, (const float*)W.bias, T, ids, w));
      return;
    }
    k_topk<><<<cdiv(T, 8), 256, 0, s>>>(sc->logits, W.bias, T, ids, w);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (!W.router) qlog::fail("moe", "route: P2616 off at run time — the old order's copy is loaded only when off at load");
  route_t<bf16>(W.router, W.bias, sc->logits, sc->ticket, x, T, ids, w, s);
}

void moe_route_f16(const half* router, const float* bias, MoeScratch* sc, const bf16* x, int T, int* ids, float* w,
                   cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "route: %d rows > scratch %d", T, sc->max_rows);
  route_t<half>(router, bias, sc->logits, sc->ticket, x, T, ids, w, s);
}

namespace {
// P2735: the 4-D tensor map of one expert matrix of a layer (base: the first expert's matrix; ng groups a pair, pairB
// bytes a pair): [512 experts, stride kExpertBytes][48 pairs, stride pairB][2·ng half super-chunks, 1056 B][132 × 8 B],
// box {132, 2, 8, 1} = one stage's 8 pairs × one group (16,896 B, the stage layout: pair q at q · 2112) —
// cuTensorMapEncodeTiled through the runtime's driver entry point (as DSV4.1's P4975)
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
CUtensorMap tmw_map(const uint8_t* base, int ng, size_t pairB) {
  static EncodeTiled enc = nullptr;
  if (!enc) {
    void* f = nullptr;
    cudaDriverEntryPointQueryResult qr{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &qr) != cudaSuccess ||
        qr != cudaDriverEntryPointSuccess || !f)
      qlog::fail("moe", "P2735: cuTensorMapEncodeTiled not found");
    enc = reinterpret_cast<EncodeTiled>(f);
  }
  static_assert(x4::kSuperB == 2 * 1056 && P41::kUpPairs == 48 && P41::kDnPairs == 48 && x4::pf::kWB == 8 * 2112,
                "the map's box is a stage's weights");
  CUtensorMap tm;
  const cuuint64_t dim[4] = {132, cuuint64_t(2 * ng), 48, cuuint64_t(kExperts)};
  const cuuint64_t str[3] = {1056, cuuint64_t(pairB), cuuint64_t(P41::kExpertBytes)};
  const cuuint32_t bx[4] = {132, 2, 8, 1}, es[4] = {1, 1, 1, 1};
  const CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT64, 4, const_cast<uint8_t*>(base), dim, str, bx, es,
                         CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) qlog::fail("moe", "P2735: tensor map (ng %d): CUresult %d", ng, int(r));
  return tm;
}
// moe_experts; tests: ev (7 events) marks the stage ends — act, plan, gate/up, SwiGLU + quantizer, down, combine;
// exact (base prefill only) launches the gate/up on the counted tiles (host read of info[0]) instead of the fixed grid
void experts_impl(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                  cudaStream_t s, cudaEvent_t* ev, bool exact) {
  auto mark = [&](int i) {
    if (ev) CUDA_CHECK(cudaEventRecord(ev[i], s));
  };
  const int P = T * kTopK;
  const bool dec = T <= kDecMax, fuse = !dec && patch::on(kP2729), pw = !dec && patch::on(kP2730);
  mark(0);
  if (T <= fd::kMaxT && patch::on(kP2731)) {  // h by plan row in hq's buffer (P ≤ 128: 192 KB), o in w13's
    k_fdec<<<2 * sc->nsm, 256, 0, s>>>(W.experts, xl, ids, w, T, reinterpret_cast<bf16*>(sc->hq), sc->w13, yl, sc->fcnt);
    for (int i = 1; i <= 6; i++) mark(i);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  x4::act_tok(xl, kLatent, T, kLatent, sc->xq, kLatent, sc->xs, s);
  mark(1);
  const PlanOut po{sc->pe, sc->poff, sc->pcnt, sc->prow, sc->members, sc->tslot, sc->tp0, sc->info};
  const int ntmax = max_tiles(P);
  if (!dec) {
    CUDA_CHECK(cudaMemsetAsync(sc->tslot, 0, size_t(ntmax) * 4, s));   // tiles past the count: slot 0,
    CUDA_CHECK(cudaMemsetAsync(sc->tp0, 0x01, size_t(ntmax) * 4, s));  // p0 kTileP0None (no rows)
    if (pw) CUDA_CHECK(cudaMemsetAsync(sc->ctr, 0, 8, s));             // P2730's tile counters
  }
  if (P <= 512) {
    moe_common::plan_count<kExperts, 1, true><<<1, 256, 0, s>>>(ids, P, sc->hist);
    moe_common::plan_place<kExperts, x4::pf::kTok, 1, true, PlanOut><<<1, kExperts, 0, s>>>(ids, P, sc->hist, po);
  } else {
    moe_common::plan_count<kExperts, kPlanPC, true><<<kPlanPC, 256, 0, s>>>(ids, P, sc->hist);
    moe_common::plan_place<kExperts, x4::pf::kTok, kPlanPC, true, PlanOut><<<kPlanPC, kExperts, 0, s>>>(ids, P, sc->hist,
                                                                                                         po);
  }
  static_assert(kTileP0None == 0x01010101 && kTileP0None > kTopK * 8192 && kTileP0None < (1 << 26), "memset byte 0x01");
  const x4::Plan pl{sc->pe, sc->poff, sc->pcnt, sc->prow};
  const x4::pf::Tiles tl{sc->tslot, sc->tp0};
  const x4::ActRows ax{sc->xq, sc->xs, kLatent}, ah{sc->hq, sc->hs, kMoeInterR};
  const int nslots = std::min(P, kExperts);
  mark(2);
  const bool split = fuse && pw && patch::on(kP2732);
  const bool tmw = pw && patch::on(kP2735);  // P2735: the k_ws stages' weights by tensor TMA
  const bool lut = split && patch::on(kP2736);          // P2736: the SwiGLU's silu from the table
#ifdef HY41_MOE_KO
  const int ko = ko_now();
#else
  constexpr int ko = 0;
#endif
  CUtensorMap tm_gu{}, tm_dn{};
  if (tmw || ko >= 1000) {  // (tests: KO 1272 is P2735 + P2736 traced)
    tm_gu = tmw_map(W.experts, P41::kUpSC, P41::kUpPairB);
    tm_dn = tmw_map(W.experts + P41::kUpBytes, P41::kDnSC, P41::kDnPairB);
  }
  bf16* o = sc->w13;  // w13 (P2729: h) consumed: the slot outputs take its place
  if (dec) x4::k_dec<P41, true><<<dim3(P41::kUpPairs / 4, nslots), 128, 0, s>>>(W.experts, pl, ax, sc->w13, 2 * kMoeInterR);
  else if (fuse && pw)
    if (patch::on(kP2732))  // g ‖ u, then h in place, in w13's buffer
      (ko ? ko_gu(ko) : gu_kern(tmw, lut))<<<pf_sms(sc->nsm, T), ws::NTH, ws::kSmem, s>>>(W.experts, pl, tl, sc->info, ax, sc->ctr,
                                                                                 nullptr, sc->hq, sc->hs, nullptr, nullptr,
                                                                                 sc->w13, tm_gu, sc->stab);
    else
      k_ws<true><<<pf_sms(sc->nsm, T), ws::NTH, ws::kSmem, s>>>(W.experts, pl, tl, sc->info, ax, sc->ctr, sc->w13, sc->hq, sc->hs,
                                                     nullptr, nullptr, nullptr, CUtensorMap{}, nullptr);
  else if (fuse)
    k_gu_pf<<<dim3(kGuBy, ntmax), 256, kSmemGu, s>>>(W.experts, pl, tl, sc->info, ax, sc->w13, sc->amx, sc->tick, sc->hq,
                                                      sc->hs);
  else {
    int nt = ntmax;
    if (exact) {
      CUDA_CHECK(cudaMemcpyAsync(&nt, sc->info, 4, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
    if (nt > 0)
      x4::pf::k_pf<P41, true><<<dim3(2 * kMoeInterR / x4::pf::kRows, nt), 256, x4::pf::kSmem, s>>>(
          W.experts, pl, tl, ax, sc->w13, 2 * kMoeInterR);
  }
  mark(3);
  if (!fuse) k_swiglu_q<<<cdiv(P, 4), 128, 0, s>>>(sc->w13, sc->info, P, sc->hq, sc->hs);
  mark(4);
  if (dec) k_dn_dec<<<dim3(P41::kDnPairs / 4, nslots), 128, 0, s>>>(W.experts, pl, ah, sc->members, w, o);
  else if (pw)
    (ko ? ko_dn(ko) : (tmw ? k_ws<false, false, 0, true> : k_ws<false>))
        <<<pf_sms(sc->nsm, T), ws::NTH, ws::kSmem, s>>>(W.experts, pl, tl, sc->info, ah, sc->ctr + 1, nullptr, nullptr,
                                                       nullptr, sc->members, w, o, tm_dn, nullptr);
  else
    k_dn_pf<<<dim3(kLatent / x4::pf::kRows, ntmax), 256, kSmemDn, s>>>(W.experts, pl, tl, sc->info, ah, sc->members, w,
                                                                        o);
  mark(5);
  k_comb<<<T, kLatent / 4, 0, s>>>(o, ids, yl);
  mark(6);
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace

void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                 cudaStream_t s) {
  if (T <= 0) return;
  if (T > sc->max_rows) qlog::fail("moe", "experts: %d rows > scratch %d", T, sc->max_rows);
  experts_impl(W, sc, xl, ids, w, T, yl, s, nullptr, false);
}

void moe_test_prof(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                   int iters, bool exact, float* ms, cudaStream_t s) {
  if (T <= 0 || T > sc->max_rows) qlog::fail("moe", "prof: %d rows (1 … %d)", T, sc->max_rows);
  cudaEvent_t ev[7];
  for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < 6; i++) ms[i] = 0.f;
  experts_impl(W, sc, xl, ids, w, T, yl, s, nullptr, exact);  // warm
  for (int it = 0; it < iters; it++) {
    experts_impl(W, sc, xl, ids, w, T, yl, s, ev, exact);
    CUDA_CHECK(cudaEventSynchronize(ev[6]));
    for (int i = 0; i < 6; i++) {
      float x = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&x, ev[i], ev[i + 1]));
      ms[i] += x / iters;
    }
  }
  for (auto& e : ev) CUDA_CHECK(cudaEventDestroy(e));
}
// L2 flush by reading (clean lines: no write-backs land in the timed call, as a memset's dirty 24 MB would)
__global__ void k_flush_rd(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ sink) {
  uint32_t a = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = __ldcg(p + i);
    a ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (a == 0x9E3779B9u) sink[0] = a;
}
// one call's time from a CUDA graph (the engine's decode form), L2 flushed (read) before each launch: nr routings
// (ids / w [nr][T·16]) in turn, reps rounds → mean ms
float moe_test_graph_ms(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids_all, const float* w_all, int T, int nr,
                        int reps, bf16* yl) {
  cudaStream_t cs;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  const size_t P = size_t(T) * kTopK, fb = size_t(64) << 20;
  int* ids = nullptr;
  float* w = nullptr;
  void* flush = nullptr;
  CUDA_CHECK(cudaMalloc(&ids, P * 4));
  CUDA_CHECK(cudaMalloc(&w, P * 4));
  CUDA_CHECK(cudaMalloc(&flush, fb));
  CUDA_CHECK(cudaMemsetAsync(flush, 0x5a, fb, cs));
  CUDA_CHECK(cudaMemcpyAsync(ids, ids_all, P * 4, cudaMemcpyDeviceToDevice, cs));
  CUDA_CHECK(cudaMemcpyAsync(w, w_all, P * 4, cudaMemcpyDeviceToDevice, cs));
  moe_experts(W, sc, xl, ids, w, T, yl, cs);  // warm (attributes, first launches)
  cudaGraph_t gr;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  moe_experts(W, sc, xl, ids, w, T, yl, cs);
  CUDA_CHECK(cudaStreamEndCapture(cs, &gr));
  CUDA_CHECK(cudaGraphInstantiate(&ge, gr, 0));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  double sum = 0.0;
  for (int k = 0; k < reps * nr; k++) {
    const int r = k % nr;
    CUDA_CHECK(cudaMemcpyAsync(ids, ids_all + size_t(r) * P, P * 4, cudaMemcpyDeviceToDevice, cs));
    CUDA_CHECK(cudaMemcpyAsync(w, w_all + size_t(r) * P, P * 4, cudaMemcpyDeviceToDevice, cs));
    k_flush_rd<<<2 * sc->nsm, 512, 0, cs>>>(static_cast<const uint4*>(flush), fb / 16, reinterpret_cast<unsigned*>(w));
    CUDA_CHECK(cudaEventRecord(e0, cs));
    CUDA_CHECK(cudaGraphLaunch(ge, cs));
    CUDA_CHECK(cudaEventRecord(e1, cs));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    sum += ms;
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaGraphExecDestroy(ge));
  CUDA_CHECK(cudaGraphDestroy(gr));
  CUDA_CHECK(cudaFree(ids));
  CUDA_CHECK(cudaFree(w));
  CUDA_CHECK(cudaFree(flush));
  CUDA_CHECK(cudaStreamDestroy(cs));
  return float(sum / (reps * nr));
}
#ifdef HY41_MOE_KO
void moe_test_trace(MoeScratch* sc, unsigned long long* dst, bool clear, cudaStream_t s) {
  const size_t n = size_t(2) * kTraceCtas * kTraceItems * 32;
  if (dst) CUDA_CHECK(cudaMemcpyAsync(dst, sc->trace, n, cudaMemcpyDeviceToDevice, s));
  if (clear) CUDA_CHECK(cudaMemsetAsync(sc->trace, 0, n, s));
}
#endif
void moe_test_inter(const MoeScratch* sc, int P, uint8_t* hq, float* hs, int* info, cudaStream_t s) {
  CUDA_CHECK(cudaMemcpyAsync(hq, sc->hq, size_t(P) * kMoeInterR, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(hs, sc->hs, size_t(P) * 4, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(info, sc->info, 16, cudaMemcpyDeviceToDevice, s));
}

void moe_scratch_poison(MoeScratch* sc, cudaStream_t s) {
  const size_t T = size_t(sc->max_rows), P = T * kTopK;
  CUDA_CHECK(cudaMemsetAsync(sc->xq, 0xff, T * kLatent, s));
  CUDA_CHECK(cudaMemsetAsync(sc->xs, 0xff, T * 4, s));
  CUDA_CHECK(cudaMemsetAsync(sc->w13, 0xff, P * 2 * kMoeInterR * 2, s));
  CUDA_CHECK(cudaMemsetAsync(sc->hq, 0xff, P * kMoeInterR, s));
  CUDA_CHECK(cudaMemsetAsync(sc->hs, 0xff, P * 4, s));
}

void moe_test_silu(const bf16* g, bf16* act, int n, cudaStream_t s) {
  if (n > 0) k_silu<<<cdiv(n, 256), 256, 0, s>>>(g, act, n);
  CUDA_CHECK(cudaGetLastError());
}
void moe_test_act(const bf16* x, int M, int K, uint8_t* q, float* sc, cudaStream_t s) {
  x4::act_tok(x, K, M, K, q, K, sc, s);
  CUDA_CHECK(cudaGetLastError());
}
void moe_test_ref(const uint8_t* aq, const float* as, int R, const uint8_t* w, const uint16_t* sc, int N, int K, float* y,
                  cudaStream_t s) {
  if (R > 0) x4::k_ref<<<dim3(N / 16, (R + 7) / 8), 32, 0, s>>>(aq, as, R, w, sc, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy41
