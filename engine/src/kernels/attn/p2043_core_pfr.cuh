// p2043_core_pfr.cuh — P2043 attn_pf_rows: the prefill attn_core of SWA calls (P2025's prefill rule; under it, in place
// of P2037's k_pfp) with three rows of one 16-head set in a CTA, every key tile brought into shared memory once for
// the three. Included by attn.cu inside its anonymous namespace (CoreP, LatPol, key_ptr).
//
// Bits: k_pfp's (= k_pf's) — every output element the same. A row's keys are its window st … st + nk − 1 cut into tiles
// of 16 from st (the last one partial), one online softmax over them from m = −inf: the same QK chains (dims quarters
// of 144, 9 k16 steps each, summed ((q0 + q1) + (q2 + q3)) · 1/16), the same tile max / ref / p / sum tree (k_pfp's
// 32-lane form: 2 keys a lane, xor 1, 2, 4), the same bf16(p)·V chain per (head, dim) (exact_p: + (p − bf16(p))·V)
// and the same end (LatPol::pf_head / pf_out2). Only which rows share a CTA changes:
//   - an item = (rows a, a + 16, a + 32 of a 48-row block, 16-head set hs): rows 16 apart of one sequence have windows
//     whose starts differ by a multiple of 16 (st = pos − 511 past the first 511 positions, 0 before), so each row's
//     tiles are tiles of one stream — the union window from the first row's st in steps of 16. A tile carries, for each
//     row, its valid keys in it (16, the row's last partial count, or 0: not one of the row's tiles); the key rows past
//     the union's end are zero (as k_pf's last tile). Rows that do not line up (another sequence, or st = 0 against
//     st > 0 around position 511) get their own stream in the same item (a segment each, the segments' tiles round
//     robin); a row past M is absent.
//   - keys the union has but a row does not (its partial last tile, the other rows' keys) enter that row's QK as real
//     key rows instead of k_pf's zero rows; their scores are masked to −inf (k_pf's own mask: key index ≥ n) and their
//     p is exactly 0, so the P·V products are ±0: the same sums.
// Schedule (no effect on the bits): one CTA an SM over items blockIdx.x, + gridDim.x, … (hs fastest: the two head
// sets of a triple on neighbouring CTAs, their keys from L2 for the second); 512 threads = 4 warpgroups (a sub-partition
// holds one warp of each: its 16,384 registers a lane split by setmaxnreg as 3 × 152 + 56):
//   - 12 consumer warps = 3 row groups × k_pfp's 4 warp roles (QK warp = dims quarter × 16 keys × 16 heads, P·V warp =
//     128 dims × 16 heads; o 64 + q 36 registers a thread), free-running: no tensor-core turns — the three groups'
//     MMA, softmax and waits interleave on the sub-partitions; a group's own named barrier orders scores → softmax → P·V;
//   - the producer warpgroup: every item's tiles into 4 buffers, warp w bringing rows w, w + 4, w + 8, w + 12 of each
//     tile by bulk copies (.shared::cta, L2 evict_last; the tile's full mbarrier takes the 4 warps' expect_tx, warp 0's
//     after the per-row counts), the next item's q rows into L2 when it starts an item.
// Measured (test_attn_pf, A, 8192 rows, interleaved with P2037's k_pfp, 12-26): one copy warp issued a tile's
// cp.async pieces in ~3,600 cycles and bound the kernel (7.0 ms, +12 %); four warps 5.29 ms; bulk rows 4.92 ms. A turns
// ring for the three groups (k_pfp's G0 QK, G1 QK, G2 QK, G0 P·V, …) was 15 % slower than k_pfp; every row its own
// segment (no sharing: 3× the tiles) 6.32 ms = k_pfp — the gain is the shared tiles (key bytes a row-tile 0.35× k_pfp's).
#pragma once

namespace p2043 {

using latent::bar_sync;
using latent::ldsm_x4;
using latent::ldsm_x4_t;
using latent::mb_arrive;
using latent::mb_fence_init;
using latent::mb_init;
using latent::mb_wait;
using latent::mma_bf16;
using latent::pack2;
using latent::pdl_launch;
using latent::pdl_wait;
using latent::pol_last;
using latent::rbf;

constexpr int KT = 16, NB = 4, NG = 3, NC = 4 * NG, kThr = 32 * (NC + 4);  // 3 consumer warpgroups + the producer's
constexpr int kBlk = 16 * NG;                                               // rows a block: triples (a, a + 16, a + 32)
constexpr int QQ = kKvRow / 4, KS = QQ / 16;                                // QK: dims quarter 144, 9 k16 steps
constexpr int VW = kKvLora / 4, NJ = kKvLora / 32, NJJ = VW / 16;          // P·V: 128 dims a warp, 16 n8 tiles
constexpr int kRS2 = kKvRow + 8;                                            // smem key row (bf16): 1168 B
constexpr int kPc = kKvRow * 2 / 16;                                        // 16-byte pieces a key row (72)
// registers: a sub-partition's file holds 16,384 a lane-slot set — one warp of each warpgroup on it: 3 consumer warps
// × RC + the producer warpgroup's warp × RP (setmaxnreg, warpgroup-wide); launched at 128 a thread (512 threads)
template <int RC>
constexpr int reg_prod() { return 512 - 3 * RC; }

template <bool XP>
struct Smem {
  bf16 k[NB][KT][kRS2];        // the tile's key rows in buffer b
  float s[NG][4][16][KT + 4];  // [row group][dims quarter][head][key]
  bf16 p[NG][16][KT + 8];
  bf16 pl[NG][16][XP ? KT + 8 : 1];  // exact_p: p − bf16(p)
  float f[NG][16];                   // the tile's ex(ref' − ref) per head
  float fin[NG][16];                 // the final scale per head
  int nr[NB][4];                     // valid keys of group g's row in buffer b (0: not its tile); [3] 1: the item's end
  uint64_t full[NB], empty[NB];
};

// item it → its 16-head set and the rows of its three groups (−1: past M)
__device__ __forceinline__ void item_rows(int it, int nhs, int M, int& hs, int (&r)[NG]) {
  hs = it % nhs;
  const int j = it / nhs, i = j % 16, b = j / 16;
#pragma unroll
  for (int k = 0; k < NG; k++) {
    const int x = kBlk * b + i + 16 * k;
    r[k] = x < M ? x : -1;
  }
}

// grid min(items, SMs), kThr threads, sizeof(Smem<XP>) bytes; items = ⌈M / 48⌉ · 16 · nhs
template <bool XP, int RC>
__global__ void __launch_bounds__(kThr, 1) k_pfr(CoreP P, int items) {
  static_assert(reg_prod<RC>() >= 24 && reg_prod<RC>() % 8 == 0 && RC % 8 == 0, "setmaxnreg values");
  using E = LatPol::Exp;
  extern __shared__ __align__(128) uint8_t smraw[];
  Smem<XP>& S = *reinterpret_cast<Smem<XP>*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nhs = P.nhs, M = P.M;
  const int i0 = blockIdx.x, di = gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mb_init(&S.full[b], 4), mb_init(&S.empty[b], NC);  // full: the 4 warps' expect_tx
    mb_fence_init();
  }
  pdl_wait();
  __syncthreads();

  if (warp >= NC) {  // ---- producer warpgroup: every item's tiles (segments), then its end tile; tile ti → buffer
                     // ti % NB; warp NC + w brings rows w, w + 4, w + 8, w + 12 of each tile (one bulk copy each, by
                     // its lanes 0 … 3), warp NC also publishes the per-row counts
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(reg_prod<RC>()));
    const int pw = warp - NC;
    const uint64_t pol = pol_last();
    int ti = 0;
    for (int it = i0; it < items; it += di) {
      int hs, rr[NG];
      item_rows(it, nhs, M, hs, rr);
      if (pw == 0 && it + di < items) {  // the next item's q rows (its three rows × 16 heads) → L2
        int hn, rn[NG];
        item_rows(it + di, nhs, M, hn, rn);
        constexpr int LPH = kKvRow * 2 / 128;  // 9 lines a head
        for (int x = lane; x < NG * 16 * LPH; x += 32) {
          const int k = x / (16 * LPH), y = x % (16 * LPH);
          if (rn[k] >= 0)
            latent::pfp::l2_prefetch(reinterpret_cast<const uint8_t*>(LatPol::q(P, rn[k], 16 * hn + y / LPH)) +
                                     128 * (y % LPH));
        }
      }
      AttnRow rw[NG];
      int st[NG], en[NG], cls[NG];
#pragma unroll
      for (int k = 0; k < NG; k++) {
        st[k] = 0, en[k] = 0, cls[k] = -1;
        if (rr[k] >= 0) {
          rw[k] = LatPol::row(P, rr[k]);
          int nk;
          LatPol::window(P, rw[k], st[k], nk);
          en[k] = st[k] + nk;
          cls[k] = k;
#pragma unroll
          for (int j = 0; j < k; j++)  // the first earlier lead of the same key source with a window start ≡ mod 16
            if (cls[k] == k && cls[j] == j && rw[j].slot == rw[k].slot && rw[j].r0 == rw[k].r0 &&
                ((st[k] - st[j]) & 15) == 0)
              cls[k] = j;
        }
      }
      int cur[NG], sen[NG];  // segments (one a lead): next tile start, end — streamed round robin, tile by tile
#pragma unroll
      for (int j = 0; j < NG; j++) {
        cur[j] = st[j], sen[j] = cls[j] == j ? en[j] : st[j];
#pragma unroll
        for (int k = j + 1; k < NG; k++)
          if (cls[j] == j && cls[k] == j) sen[j] = max(sen[j], en[k]);
      }
      for (;;) {
        bool any = false;
#pragma unroll
        for (int j = 0; j < NG; j++) {
          if (cur[j] >= sen[j]) continue;
          any = true;
          const int ks = cur[j], b = ti % NB, nu = min(KT, sen[j] - ks);
          cur[j] += KT;
          if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
          const bf16* mine = lane < nu ? static_cast<const bf16*>(LatPol::key(P, rw[j], ks + lane)) : P.q;
          const int kk = pw + 4 * (lane & 3), nmine = nu > pw ? (nu - pw + 3) / 4 : 0;
          if (pw == 0 && lane == 0) {
#pragma unroll
            for (int k = 0; k < NG; k++)
              S.nr[b][k] = cls[k] == j && ks >= st[k] && ks < en[k] ? min(KT, en[k] - ks) : 0;
            S.nr[b][3] = 0;
          }
          if (nu < KT) {  // rows past the union's keys: zero (read by the MMAs, p = 0 there), by generic stores
                          // ordered before the async proxy's later writes to the buffer
            for (int i = lane; i < 4 * kPc; i += 32) {
              const int z = pw + 4 * (i / kPc), part = i % kPc;
              if (z >= nu) *reinterpret_cast<uint4*>(&S.k[b][z][part * 8]) = make_uint4(0, 0, 0, 0);
            }
            latent::fence_async_smem();
          }
          const bf16* src =
              reinterpret_cast<const bf16*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(mine), kk));
          __syncwarp();
          if (lane == 0) latent::mb_expect(&S.full[b], uint32_t(nmine) * (kKvRow * 2));  // release: counts, zeros
          __syncwarp();
          if (lane < 4 && kk < nu) latent::bulk_row_cta<kKvRow * 2>(&S.k[b][kk][0], src, &S.full[b], pol);
          ti++;
        }
        if (!any) break;
      }
      {  // the item's end
        const int b = ti % NB;
        if (ti >= NB) mb_wait(&S.empty[b], ((ti / NB) - 1) & 1);
        if (pw == 0 && lane == 0) S.nr[b][0] = S.nr[b][1] = S.nr[b][2] = 0, S.nr[b][3] = 1;
        __syncwarp();
        if (lane == 0) latent::mb_expect(&S.full[b], 0);
        ti++;
      }
    }
    return;
  }

  // ---- consumers
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(RC));
  const int grp = warp >> 2, wg = warp & 3, kq = wg;  // QK: dims QQ·kq …; P·V: dims VW·wg …
  // softmax: head sh, keys 2·kg, 2·kg + 1 — all 32 lanes, 8 a head (k_pfp's form)
  const int sh = 4 * wg + (lane >> 3), kg = lane & 7;
  const int bg = 1 + grp;  // the group's named barrier
  int ti = 0;
  for (int it = i0; it < items; it += di) {
    const int hs = it % nhs, hb = 16 * hs;
    int r = kBlk * (it / nhs / 16) + (it / nhs) % 16 + 16 * grp;  // the group's row (item_rows' row grp)
    if (r >= M) r = -1;
    uint32_t qb[2][KS][2];
    if (r >= 0) {
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const bf16* q0 = LatPol::q(P, r, hb + g + 8 * nt) + QQ * kq + 2 * t;
#pragma unroll
        for (int kk = 0; kk < KS; kk++)
          qb[nt][kk][0] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk)),
          qb[nt][kk][1] = __ldcs(reinterpret_cast<const uint32_t*>(q0 + 16 * kk + 8));
      }
    }
    float o[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    float m = -INFINITY, l = 0.f, rp = -INFINITY;

    for (;; ti++) {
      const int b = ti % NB;
      mb_wait(&S.full[b], (ti / NB) & 1);
      const int n = S.nr[b][grp], end = S.nr[b][3];
      if (end) {
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[b]);
        ti++;
        break;
      }
      if (n > 0) {
        {  // QK: the group's Sᵀ partial (dims QQ·kq …) of the tile's keys; K fragments two k16 steps ahead
          float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          const bf16* kr = &S.k[b][lane & 15][QQ * kq + (lane >> 4) * 8];
          uint32_t a[3][4];
          ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
          ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
#pragma unroll
          for (int i = 0; i < KS; i++) {
            if (i + 2 < KS) {
              uint32_t* an = a[(i + 2) % 3];
              ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (i + 2));
            }
            const uint32_t* ak = a[i % 3];
            mma_bf16(acc[0], ak[0], ak[1], ak[2], ak[3], qb[0][i][0], qb[0][i][1]);
            mma_bf16(acc[1], ak[0], ak[1], ak[2], ak[3], qb[1][i][0], qb[1][i][1]);
          }
#pragma unroll
          for (int nt = 0; nt < 2; nt++) {
            const int hh = 8 * nt + 2 * t;
            S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
            S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
          }
        }
      }
      if (n > 0) {
        bar_sync(bg, 128);  // the group's scores complete
        {                   // online softmax of the tile, head sh of the group (k_pfp's arithmetic)
          float sc[2], p[2];
          {
            const float2 a0 = *reinterpret_cast<const float2*>(&S.s[grp][0][sh][2 * kg]);
            const float2 a1 = *reinterpret_cast<const float2*>(&S.s[grp][1][sh][2 * kg]);
            const float2 a2 = *reinterpret_cast<const float2*>(&S.s[grp][2][sh][2 * kg]);
            const float2 a3 = *reinterpret_cast<const float2*>(&S.s[grp][3][sh][2 * kg]);
            sc[0] = 2 * kg < n ? __fmul_rn(__fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x)), LatPol::kScale)
                               : -INFINITY;
            sc[1] = 2 * kg + 1 < n ? __fmul_rn(__fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y)), LatPol::kScale)
                                   : -INFINITY;
          }
          float mt = fmaxf(sc[0], sc[1]);
          mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
          mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
          mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
          const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
          p[0] = E::ex(__fsub_rn(sc[0], ref)), p[1] = E::ex(__fsub_rn(sc[1], ref));
          const float up = E::ex(__fsub_rn(rp, ref)), dn = E::ex(__fsub_rn(ref, mn)), fac = E::ex(__fsub_rn(m, mn));
          float sum = __fadd_rn(p[0], p[1]);
          sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
          sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
          sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
          l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
          m = mn, rp = ref;
          *reinterpret_cast<uint32_t*>(&S.p[grp][sh][2 * kg]) = pack2(p[0], p[1]);
          if constexpr (XP)
            *reinterpret_cast<uint32_t*>(&S.pl[grp][sh][2 * kg]) =
                pack2(__fsub_rn(p[0], rbf(p[0])), __fsub_rn(p[1], rbf(p[1])));
          if (kg == 0) S.f[grp][sh] = up;
        }
      }
      if (n > 0) bar_sync(bg, 128);  // the group's P complete
      if (n > 0) {
        {  // o = o·f + bf16(P)·V (exact_p: + (p − bf16(p))·V); V fragments two steps ahead
          const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
          for (int j = 0; j < NJ; j++)
            o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
            o[j][3] = __fmul_rn(o[j][3], f1);
          uint32_t pa[4], pq[4], v[3][4];
          ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
          if constexpr (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
          const bf16* vr = &S.k[b][lane & 15][VW * wg + (lane >> 4) * 8];
          ldsm_x4_t(v[0][0], v[0][1], v[0][2], v[0][3], vr);
          ldsm_x4_t(v[1][0], v[1][1], v[1][2], v[1][3], vr + 16);
#pragma unroll
          for (int i = 0; i < NJJ; i++) {
            if (i + 2 < NJJ) {
              uint32_t* vn = v[(i + 2) % 3];
              ldsm_x4_t(vn[0], vn[1], vn[2], vn[3], vr + 16 * (i + 2));
            }
            const uint32_t* vc = v[i % 3];
            mma_bf16(o[2 * i], pa[0], pa[1], pa[2], pa[3], vc[0], vc[1]);
            mma_bf16(o[2 * i + 1], pa[0], pa[1], pa[2], pa[3], vc[2], vc[3]);
            if constexpr (XP) {
              mma_bf16(o[2 * i], pq[0], pq[1], pq[2], pq[3], vc[0], vc[1]);
              mma_bf16(o[2 * i + 1], pq[0], pq[1], pq[2], pq[3], vc[2], vc[3]);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
    }

    if (r >= 0) {  // the row's end: the model's scale c a head (from m, l, ref), then o·c
      if (kg == 0) S.fin[grp][sh] = LatPol::pf_head(P, r, hs, sh, m, l, rp);
      bar_sync(bg, 128);
      const float c0 = S.fin[grp][g], c1 = S.fin[grp][g + 8];
#pragma unroll
      for (int j = 0; j < NJ; j++) {
        const int d = VW * wg + 8 * j + 2 * t;
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float c = hf ? c1 : c0;
          LatPol::pf_out2(P, r, hs, g + 8 * hf, d, __fmul_rn(o[j][2 * hf], c), __fmul_rn(o[j][2 * hf + 1], c));
        }
      }
    }
  }
}

constexpr int kRC = 152;  // consumer registers (the producer's 56)
template <bool XP>
inline void launch(const CoreP& P, cudaStream_t s) {
  constexpr int smem = int(sizeof(Smem<XP>));
  static int nsm = 0;
  if (!nsm) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(k_pfr<XP, kRC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  const int items = cdiv(P.M, kBlk) * 16 * P.nhs;
  k_pfr<XP, kRC><<<std::min(items, nsm), kThr, smem, s>>>(P, items);
}

// false: not taken (listed calls — DSA —, shared memory short): the next path runs
inline bool run(const CoreP& P, bool exact_p, cudaStream_t s) {
  if (P.list) return false;
  static int ok = -1;
  if (ok < 0) ok = int(sizeof(Smem<true>)) <= smem_max();
  if (!ok) return false;
  if (exact_p) launch<true>(P, s);
  else launch<false>(P, s);
  return true;
}

}  // namespace p2043
