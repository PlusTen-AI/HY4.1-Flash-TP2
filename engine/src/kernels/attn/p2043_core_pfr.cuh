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
// SP (P2049 attn_pf_rows_sp): each group's worked tiles software-pipelined — the QK of the group's next worked tile
// issued inside tile u's softmax (one basic block: the softmax's shuffles / exps and the MMAs fill each other's
// latency), its scores stored after the group's P barrier (every softmax read of tile u's scores is done by then), then
// tile u's P·V. The next worked tile is looked for only up to tile u + NB − 1 (skipped tiles released on the way):
// the producer fills tile u + NB only after this warp releases u, so a group whose next tile is farther (its segment
// ended before the others') takes tile u alone and looks on after releasing it. The same bits (the same operations on
// every value). Measured (test_attn_pf, B 12-28, 8192 rows, interleaved): @0 4.965 → 4.850 ms, @128K 5.109 → 4.969,
// exact_p 6.970 → 6.429 / 6.969 → 6.634 — less than the 6g trace's softmax share suggested: the key rows' bulk copies
// bind too (probe, consumers only waiting / releasing: 2.88 of 4.88 ms — ~100 cycles a 1,152-byte row an SM).
// VAR (no effect on the bits: the same operations on every value, only when a buffer is given back / how rows arrive):
//   kVR (P2080 attn_hs_vr): a P·V warp loads all its V fragments of the tile (8 ldmatrix.x4.trans, 32 registers) right
//     after the group's P barrier, gives the buffer back (fence.proxy.async + its empty arrival), then issues the
//     MMAs from registers — the buffer is held through QK and the softmax only, not through P·V;
//   kUPF (P2085 attn_hs_upf, LIST): producer warp 1 prefetches the next item's union record (k_union's output, in DRAM:
//     67 MB a chunk) into L2 when it starts an item, as warp 0 does the next item's q rows — the per-tile list reads
//     (one tile ahead) and the item's count then hit L2.
//   Retired 12-30 (same bits, slower; records in patches.def): P2081 L1-staged copies, P2082 / P2083 cp.async .ca / .cg
//   pieces, P2084 V right after QK, P2087 mbarrier group sync, P2088 a three-stage SP form.
// HY41_PFPROBE builds (probe only, outputs not the base's): KO knockouts of the consumers (1 no QK, 2 no softmax math,
// 4 no P·V, 16 consumers only wait / release; 32 producer: the union's rows replaced by consecutive chunk rows; SP form:
// 64 no o·f rescale, 256 no group barriers) and NBV
// buffers (5: copies-only layout without the score / P arrays).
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

template <int I>
using IC = std::integral_constant<int, I>;
// f(IC<L>{}), f(IC<L + 1>{}), … f(IC<H − 1>{}) (SP's QK steps: compile-time indices into the fragment registers)
template <int L, int H, class F>
__device__ __forceinline__ void for_c(F&& f) {
  if constexpr (L < H) {
    f(IC<L>{});
    for_c<L + 1, H>(f);
  }
}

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
constexpr int kVR = 1, kUPF = 32;  // VAR bits (above)

template <bool XP, int NBV = NB, bool SLIM = false>  // (SLIM: probe copies-only layout, no score / P arrays)
struct Smem {
  bf16 k[NBV][KT][kRS2];                  // the tile's key rows in buffer b
  float s[SLIM ? 1 : NG][4][16][KT + 4];  // [row group][dims quarter][head][key]
  bf16 p[SLIM ? 1 : NG][16][KT + 8];
  bf16 pl[SLIM ? 1 : NG][16][XP ? KT + 8 : 1];  // exact_p: p − bf16(p)
  float f[NG][16];                              // the tile's ex(ref' − ref) per head
  float fin[NG][16];                            // the final scale per head
  int nr[NBV][4];  // valid keys of group g's row in buffer b (0: not its tile); [3] 1: the item's end
  uint64_t full[NBV], empty[NBV];
};

// LIST: the key test of a tile's word n (a mask) — else n is a count
template <bool LIST>
__device__ __forceinline__ bool key_in(int n, int i) {
  if constexpr (LIST) return (n >> i) & 1;
  else return i < n;
}
// LIST: item it's row k — P4898 hs_pairs (P.items): the item table's pair (rows of two positions 2j, 2j + 1 of one
// sequence in the call, or one row alone; group 2 idle), else three adjacent rows 3·it … (−1: none)
__device__ __forceinline__ int hs_row(const CoreP& P, int it, int k, int M) {
  if (P.items) return k < 2 ? __ldg(P.items + 2 * it + k) : -1;
  return 3 * it + k < M ? 3 * it + k : -1;
}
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
// LIST (P4803 dsa_hsplit, attn_core_hs): a DSA prompt chunk's rows over their whole lists, one 16-head set — an item =
// three adjacent rows 3·it … 3·it + 2 (neighbouring rows' lists are mostly the same keys) and one stream: the union of
// their lists (attn.cu k_union: ascending positions, each entry with its rows' mask in bits 29 … 31) in tiles of 16,
// every tile in shared memory once for the three; a row's keys in a tile are a mask (S.nr: bit i = key i is the row's)
// instead of a count, the other keys' scores −inf (p = 0: the same as not listed).
template <bool XP, int RC, bool SP = false, bool LIST = false, int VAR = 0, int KO = 0, int NBV = NB>
__global__ void __launch_bounds__(kThr, 1) k_pfr(CoreP P, int items) {
  static_assert(reg_prod<RC>() >= 24 && reg_prod<RC>() % 8 == 0 && RC % 8 == 0, "setmaxnreg values");
  using E = LatPol::Exp;
  constexpr int NBk = NBV;
  constexpr bool VR = VAR & kVR, UPF = LIST && (VAR & kUPF);
  using Sm = Smem<XP, NBV, (KO == 16 && NBV > NB)>;
  extern __shared__ __align__(128) uint8_t smraw[];
  Sm& S = *reinterpret_cast<Sm*>(smraw);
  pdl_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nhs = P.nhs, M = P.M;
  const int i0 = blockIdx.x, di = gridDim.x;
  // LIST, P4968 hs_rows (P.cnt given): each of the item's three rows its own segment — its own list's entries in
  // tiles of 16 from its first (P.list [M][P.ld], P.cnt [M] the valid entries), no union: a row's tiles, softmax and
  // bits follow its own list only, whatever rows share its item or its call (any split of a prompt the same)
  const bool PR = LIST && P.cnt != nullptr;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NBk; b++) mb_init(&S.full[b], 4), mb_init(&S.empty[b], NC);  // full: the 4 warps' expect_tx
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
      if constexpr (LIST) {
        hs = 0;
#pragma unroll
        for (int k = 0; k < NG; k++) rr[k] = hs_row(P, it, k, M);
      }
      if constexpr (UPF) {  // P2085: the next item's union record → L2
        if (!PR && pw == 1 && it + di < items) {
          const uint8_t* un = reinterpret_cast<const uint8_t*>(P.list + (size_t)(it + di) * kUniRec);
          for (int x = lane; x < kUniRec * 4 / 128; x += 32) latent::pfp::l2_prefetch(un + 128 * x);
        }
      }
      if (pw == 0 && it + di < items) {  // the next item's q rows (its three rows × 16 heads) → L2
        int hn, rn[NG];
        item_rows(it + di, nhs, M, hn, rn);
        if constexpr (LIST) {
          hn = 0;
#pragma unroll
          for (int k = 0; k < NG; k++) rn[k] = hs_row(P, it + di, k, M);
        }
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
          if constexpr (LIST) st[k] = 0, nk = PR ? __ldg(P.cnt + rr[k]) : __ldg(P.list + (size_t)it * kUniRec + kUniLd);
          else LatPol::window(P, rw[k], st[k], nk);  // (LIST: the row's own count, or the union's length)
          en[k] = st[k] + nk;
          cls[k] = LIST && !PR ? 0 : k;
          if constexpr (!LIST) {
#pragma unroll
            for (int j = 0; j < k; j++)  // the first earlier lead of the same key source with a window start ≡ mod 16
              if (cls[k] == k && cls[j] == j && rw[j].slot == rw[k].slot && rw[j].r0 == rw[k].r0 &&
                  ((st[k] - st[j]) & 15) == 0)
                cls[k] = j;
          }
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
      const int* ul = P.list + (size_t)it * kUniRec;  // LIST: the item's union
      int pre = 0;  // LIST: lane l's entry of the next tile (loaded a tile ahead: the read's latency under the copies)
      if constexpr (LIST) pre = !PR && lane < KT && lane < sen[0] ? __ldg(ul + lane) : 0;
      for (;;) {
        bool any = false;
#pragma unroll
        for (int j = 0; j < NG; j++) {
          if (cur[j] >= sen[j]) continue;
          any = true;
          const int ks = cur[j], b = ti % NBk, nu = min(KT, sen[j] - ks);
          cur[j] += KT;
          int tc = 0;
          if constexpr (LIST) {
            if (PR) {  // (P4968: segment j's row's own entries, its mask bit only)
              tc = lane < nu ? (__ldg(P.list + (size_t)rr[j] * P.ld + ks + lane) | (1 << (29 + j))) : 0;
            } else {
              tc = pre;
              pre = lane < KT && cur[j] + lane < sen[j] ? __ldg(ul + cur[j] + lane) : 0;
            }
          }
          if (ti >= NBk) mb_wait(&S.empty[b], ((ti / NBk) - 1) & 1);
          const bf16* mine = lane >= nu ? P.q
                             : (KO & 32)  ? P.krow + (size_t)((3 * it + ks + lane) % M) * kKvRow  // (probe)
                             : LIST       ? hs_ptr(P, rw[PR ? j : 0], tc & kUniPos)
                                          : static_cast<const bf16*>(LatPol::key(P, rw[j], ks + lane));
          const int kk = pw + 4 * (lane & 3), nmine = nu > pw ? (nu - pw + 3) / 4 : 0;
          if constexpr (LIST) {  // each row's keys in the tile as a mask (bit i: key i)
            unsigned mk[NG];
#pragma unroll
            for (int k = 0; k < NG; k++)
              mk[k] = __ballot_sync(0xffffffffu, lane < nu && ((unsigned(tc) >> (29 + k)) & 1)) & 0xffffu;
            if (pw == 0 && lane == 0) {
#pragma unroll
              for (int k = 0; k < NG; k++) S.nr[b][k] = rr[k] >= 0 ? int(mk[k]) : 0;
              S.nr[b][3] = 0;
            }
          } else if (pw == 0 && lane == 0) {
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
        const int b = ti % NBk;
        if (ti >= NBk) mb_wait(&S.empty[b], ((ti / NBk) - 1) & 1);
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
  if constexpr (KO & 16) {  // (probe) consumers only wait / release: the producer and the copies alone
    int tk = 0;
    for (int it = i0; it < items; it += di)
      for (;; tk++) {
        const int b = tk % NBk;
        mb_wait(&S.full[b], (tk / NBk) & 1);
        const int end = S.nr[b][3];
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[b]);
        if (end) {
          tk++;
          break;
        }
      }
    return;
  }
  const int grp = warp >> 2, wg = warp & 3, kq = wg;  // QK: dims QQ·kq …; P·V: dims VW·wg …
  // softmax: head sh, keys 2·kg, 2·kg + 1 — all 32 lanes, 8 a head (k_pfp's form)
  const int sh = 4 * wg + (lane >> 3), kg = lane & 7;
  const int bg = 1 + grp;  // the group's named barrier
  int ti = 0;
  for (int it = i0; it < items; it += di) {
    const int hs = it % nhs, hb = 16 * hs;
    int r = LIST ? hs_row(P, it, grp, M) : kBlk * (it / nhs / 16) + (it / nhs) % 16 + 16 * grp;  // (item_rows' row grp)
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

    if constexpr (SP) {
      const auto rel = [&](int bb) {  // this warp is done with buffer bb
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[bb]);
      };
      // from tile tt, before tile lim: the group's next worked tile or the item's end (skipped tiles released on the
      // way) — its index (lim: none before lim), n the group's valid keys in it, e 1 at the item's end
      const auto scan = [&](int tt, int lim, int& n, int& e) {
        n = 0, e = 0;
        for (; tt < lim; tt++) {
          const int bb = tt % NBk;
          mb_wait(&S.full[bb], (tt / NBk) & 1);
          n = S.nr[bb][grp], e = S.nr[bb][3];
          if (e || n > 0) break;
          rel(bb);
        }
        return tt;
      };
      const auto qk = [&](int bb, float (&acc)[2][4]) {  // the base's QK of buffer bb
        if constexpr (KO & 1) return;
        const bf16* kr = &S.k[bb][lane & 15][QQ * kq + (lane >> 4) * 8];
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
      };
      const auto store_s = [&](const float (&acc)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; nt++) {
          const int hh = 8 * nt + 2 * t;
          S.s[grp][kq][hh][g] = acc[nt][0], S.s[grp][kq][hh + 1][g] = acc[nt][1];
          S.s[grp][kq][hh][g + 8] = acc[nt][2], S.s[grp][kq][hh + 1][g + 8] = acc[nt][3];
        }
      };
      // the base's softmax (the P / f stores before the sum's shuffles), hook(IC<s>{}) at stages 0 … 6
      const auto softmax_h = [&](int n, auto hook) {
        if constexpr (KO & 2) {
          hook(IC<0>{}), hook(IC<1>{}), hook(IC<2>{}), hook(IC<3>{}), hook(IC<4>{}), hook(IC<5>{}), hook(IC<6>{});
          return;
        }
        float sc[2], p[2];
        const float2 a0 = *reinterpret_cast<const float2*>(&S.s[grp][0][sh][2 * kg]);
        const float2 a1 = *reinterpret_cast<const float2*>(&S.s[grp][1][sh][2 * kg]);
        const float2 a2 = *reinterpret_cast<const float2*>(&S.s[grp][2][sh][2 * kg]);
        const float2 a3 = *reinterpret_cast<const float2*>(&S.s[grp][3][sh][2 * kg]);
        hook(IC<0>{});
        sc[0] = key_in<LIST>(n, 2 * kg) ? __fmul_rn(__fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x)), LatPol::kScale)
                           : -INFINITY;
        sc[1] = key_in<LIST>(n, 2 * kg + 1) ? __fmul_rn(__fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y)), LatPol::kScale)
                               : -INFINITY;
        float mt = fmaxf(sc[0], sc[1]);
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        hook(IC<1>{});
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 4));
        hook(IC<2>{});
        const float mn = fmaxf(m, mt), ref = __fsub_rn(m, mt) > 64.f ? mn : mt;
        p[0] = E::ex(__fsub_rn(sc[0], ref)), p[1] = E::ex(__fsub_rn(sc[1], ref));
        const float up = E::ex(__fsub_rn(rp, ref));
        hook(IC<3>{});
        *reinterpret_cast<uint32_t*>(&S.p[grp][sh][2 * kg]) = pack2(p[0], p[1]);
        if constexpr (XP)
          *reinterpret_cast<uint32_t*>(&S.pl[grp][sh][2 * kg]) =
              pack2(__fsub_rn(p[0], rbf(p[0])), __fsub_rn(p[1], rbf(p[1])));
        if (kg == 0) S.f[grp][sh] = up;
        const float dn = E::ex(__fsub_rn(ref, mn)), fac = E::ex(__fsub_rn(m, mn));
        hook(IC<4>{});
        float sum = __fadd_rn(p[0], p[1]);
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
        hook(IC<5>{});
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
        hook(IC<6>{});
        l = __fadd_rn(__fmul_rn(l, fac), __fmul_rn(sum, dn));
        m = mn, rp = ref;
      };
      // the base's o = o·f + bf16(P)·V (exact_p: + (p − bf16(p))·V) of buffer bb, then buffer bb given back (VR:
      // before the MMAs, after its V fragments are in registers)
      const auto pv = [&](int bb) {
        if constexpr (KO & 4) {
          rel(bb);
          return;
        }
        const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
        if constexpr (!(KO & 64)) {
#pragma unroll
          for (int j = 0; j < NJ; j++)
            o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
            o[j][3] = __fmul_rn(o[j][3], f1);
        }
        uint32_t pa[4], pq[4];
        ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
        if constexpr (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
        const bf16* vr = &S.k[bb][lane & 15][VW * wg + (lane >> 4) * 8];
        if constexpr (VR) {
          uint32_t v[NJJ][4];
#pragma unroll
          for (int i = 0; i < NJJ; i++) ldsm_x4_t(v[i][0], v[i][1], v[i][2], v[i][3], vr + 16 * i);
          latent::fence_async_smem();  // (the reads before the buffer's next writes, any proxy)
          rel(bb);
#pragma unroll
          for (int i = 0; i < NJJ; i++) {
            mma_bf16(o[2 * i], pa[0], pa[1], pa[2], pa[3], v[i][0], v[i][1]);
            mma_bf16(o[2 * i + 1], pa[0], pa[1], pa[2], pa[3], v[i][2], v[i][3]);
            if constexpr (XP) {
              mma_bf16(o[2 * i], pq[0], pq[1], pq[2], pq[3], v[i][0], v[i][1]);
              mma_bf16(o[2 * i + 1], pq[0], pq[1], pq[2], pq[3], v[i][2], v[i][3]);
            }
          }
          return;
        }
        uint32_t v[3][4];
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
        rel(bb);
      };

      int n, e, u = scan(ti, 1 << 30, n, e);
      while (!e) {  // u: a worked tile of the group (n > 0)
        {
          float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          qk(u % NBk, acc);
          store_s(acc);
        }
        for (;;) {
          int nn, en;
          const int w = scan(u + 1, u + NBk, nn, en);  // (before the barrier: its waits under the group's)
          if constexpr (!(KO & 256)) bar_sync(bg, 128);  // the group's scores of tile u complete
          float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          if (nn > 0) {  // tile u's softmax with tile w's QK (the base's steps: K fragments two k16 steps ahead)
            uint32_t a[3][4];
            const bf16* kr = &S.k[w % NBk][lane & 15][QQ * kq + (lane >> 4) * 8];
            softmax_h(n, [&](auto st) {
              constexpr int s = decltype(st)::value;
              if constexpr (KO & 1) return;
              if constexpr (s == 0) {
                ldsm_x4(a[0][0], a[0][1], a[0][2], a[0][3], kr);
                ldsm_x4(a[1][0], a[1][1], a[1][2], a[1][3], kr + 16);
              }
              for_c<s * KS / 7, (s + 1) * KS / 7>([&](auto ii) {
                constexpr int i = decltype(ii)::value;
                if constexpr (i + 2 < KS) {
                  uint32_t* an = a[(i + 2) % 3];
                  ldsm_x4(an[0], an[1], an[2], an[3], kr + 16 * (i + 2));
                }
                const uint32_t* ak = a[i % 3];
                mma_bf16(acc[0], ak[0], ak[1], ak[2], ak[3], qb[0][i][0], qb[0][i][1]);
                mma_bf16(acc[1], ak[0], ak[1], ak[2], ak[3], qb[1][i][0], qb[1][i][1]);
              });
            });
          } else {
            softmax_h(n, [](auto) {});
          }
          if constexpr (!(KO & 256)) bar_sync(bg, 128);  // the group's P complete (and every softmax read of the scores done)
          if (nn > 0) store_s(acc);
          pv(u % NBk);
          if (nn > 0) {
            u = w, n = nn;
            continue;
          }
          if (en) u = w, e = 1;
          else u = scan(w, 1 << 30, n, e);  // none before u + NB: look on (tile u released)
          break;
        }
      }
      rel(u % NBk);  // the item's end
      ti = u + 1;
    } else
    for (;; ti++) {
      const int b = ti % NBk;
      mb_wait(&S.full[b], (ti / NBk) & 1);
      const int n = S.nr[b][grp], end = S.nr[b][3];
      bool given = false;  // VR: buffer b given back before the P·V MMAs
      if (end) {
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[b]);
        ti++;
        break;
      }
      if (n > 0) {
        {  // QK: the group's Sᵀ partial (dims QQ·kq …) of the tile's keys; K fragments two k16 steps ahead
          float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
          if constexpr (!(KO & 1)) {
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
        if constexpr (!(KO & 2)) {  // online softmax of the tile, head sh of the group (k_pfp's arithmetic)
          float sc[2], p[2];
          {
            const float2 a0 = *reinterpret_cast<const float2*>(&S.s[grp][0][sh][2 * kg]);
            const float2 a1 = *reinterpret_cast<const float2*>(&S.s[grp][1][sh][2 * kg]);
            const float2 a2 = *reinterpret_cast<const float2*>(&S.s[grp][2][sh][2 * kg]);
            const float2 a3 = *reinterpret_cast<const float2*>(&S.s[grp][3][sh][2 * kg]);
            sc[0] = key_in<LIST>(n, 2 * kg) ? __fmul_rn(__fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x)), LatPol::kScale)
                               : -INFINITY;
            sc[1] = key_in<LIST>(n, 2 * kg + 1) ? __fmul_rn(__fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y)), LatPol::kScale)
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
      if (n > 0 && !(KO & 4)) {
        if constexpr (VR) {  // P2080: the warp's V fragments into registers, buffer b given back, then the MMAs
          const float f0 = S.f[grp][g], f1 = S.f[grp][g + 8];
#pragma unroll
          for (int j = 0; j < NJ; j++)
            o[j][0] = __fmul_rn(o[j][0], f0), o[j][1] = __fmul_rn(o[j][1], f0), o[j][2] = __fmul_rn(o[j][2], f1),
            o[j][3] = __fmul_rn(o[j][3], f1);
          uint32_t pa[4], pq[4], v[NJJ][4];
          ldsm_x4(pa[0], pa[1], pa[2], pa[3], &S.p[grp][lane & 15][(lane >> 4) * 8]);
          if constexpr (XP) ldsm_x4(pq[0], pq[1], pq[2], pq[3], &S.pl[grp][lane & 15][(lane >> 4) * 8]);
          const bf16* vr = &S.k[b][lane & 15][VW * wg + (lane >> 4) * 8];
#pragma unroll
          for (int i = 0; i < NJJ; i++) ldsm_x4_t(v[i][0], v[i][1], v[i][2], v[i][3], vr + 16 * i);
          latent::fence_async_smem();
          __syncwarp();
          if (lane == 0) mb_arrive(&S.empty[b]);
          given = true;
#pragma unroll
          for (int i = 0; i < NJJ; i++) {
            mma_bf16(o[2 * i], pa[0], pa[1], pa[2], pa[3], v[i][0], v[i][1]);
            mma_bf16(o[2 * i + 1], pa[0], pa[1], pa[2], pa[3], v[i][2], v[i][3]);
            if constexpr (XP) {
              mma_bf16(o[2 * i], pq[0], pq[1], pq[2], pq[3], v[i][0], v[i][1]);
              mma_bf16(o[2 * i + 1], pq[0], pq[1], pq[2], pq[3], v[i][2], v[i][3]);
            }
          }
        } else {  // o = o·f + bf16(P)·V (exact_p: + (p − bf16(p))·V); V fragments two steps ahead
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
      if (!given) {
        __syncwarp();
        if (lane == 0) mb_arrive(&S.empty[b]);  // this warp is done with buffer b
      }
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
template <bool XP, bool SP, bool LIST = false, int VAR = 0, int KO = 0, int NBV = NB>
inline void launch(const CoreP& P, cudaStream_t s) {
  constexpr int smem = int(sizeof(Smem<XP, NBV, (KO == 16 && NBV > NB)>));
  static_assert(smem <= 101376, "one CTA an SM");
  static int nsm = 0;
  if (!nsm) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(k_pfr<XP, kRC, SP, LIST, VAR, KO, NBV>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  const int items = LIST ? (P.items ? P.nitems : cdiv(P.M, 3)) : cdiv(P.M, kBlk) * 16 * P.nhs;
  k_pfr<XP, kRC, SP, LIST, VAR, KO, NBV><<<std::min(items, pf_sms(nsm, P.M)), kThr, smem, s>>>(P, items);  // (P4800)
}

#ifdef HY41_PFPROBE
// (probe builds) HY41_PFPROBE_ARM: a timing-only form of the call, else the patches' form — SWA 1 KO16 (bulk copies
// only), 2 / 3 / 4 KO16 at 2 / 3 / 5 buffers, 8 no o·f, 10 no group barriers; LIST 15 KO16, 19 KO16 with
// consecutive rows, 21 KO16 + P2085's prefetch (18, k_union alone: attn_core_hs) — all SP, no exact_p
inline int probe_arm() {
  const char* e = getenv("HY41_PFPROBE_ARM");
  return e ? atoi(e) : 0;
}
inline bool probe(const CoreP& P, bool LIST, cudaStream_t s) {
  const int a = probe_arm();
  if (!a) return false;
  if (!LIST) switch (a) {
      case 1: launch<false, true, false, 0, 16>(P, s); return true;
      case 2: launch<false, true, false, 0, 16, 2>(P, s); return true;
      case 3: launch<false, true, false, 0, 16, 3>(P, s); return true;
      case 4: launch<false, true, false, 0, 16, 5>(P, s); return true;
      case 8: launch<false, true, false, 0, 64>(P, s); return true;
      case 10: launch<false, true, false, 0, 256>(P, s); return true;
      default: return false;
    }
  switch (a) {
    case 15: launch<false, true, true, 0, 16>(P, s); return true;
    case 19: launch<false, true, true, 0, 16 | 32>(P, s); return true;
    case 21: launch<false, true, true, kUPF, 16>(P, s); return true;
    default: return false;
  }
}
#endif

// the patches' form of a call (exact_p: the base forms only): SWA P2049 SP; LIST (attn_core_hs) P2080 the VR form
// without SP (+ P2085), else P2049
template <bool LIST>
inline void dispatch(const CoreP& P, bool exact_p, cudaStream_t s) {
  const bool sp = patch::on(patch::attn_pf_rows_sp);  // P2049
  if (exact_p) {
    sp ? launch<true, true, LIST>(P, s) : launch<true, false, LIST>(P, s);
    return;
  }
  if constexpr (LIST) {
    if (patch::on(patch::attn_hs_vr)) {  // P2080 (P2085)
      patch::on(patch::attn_hs_upf) ? launch<false, false, LIST, kVR | kUPF>(P, s) : launch<false, false, LIST, kVR>(P, s);
      return;
    }
  }
  sp ? launch<false, true, LIST>(P, s) : launch<false, false, LIST>(P, s);
}

// false: not taken (listed calls — DSA —, shared memory short): the next path runs
inline bool run(const CoreP& P, bool exact_p, cudaStream_t s) {
  if (P.list) return false;
  static int ok = -1;
  if (ok < 0) ok = int(sizeof(Smem<true>)) <= smem_max();
  if (!ok) return false;
#ifdef HY41_PFPROBE
  if (!exact_p && probe(P, false, s)) return true;
#endif
  dispatch<false>(P, exact_p, s);
  return true;
}

// P4803 dsa_hsplit (attn_core_hs): a listed call, one head set; false: shared memory short
inline bool run_hs(const CoreP& P, bool exact_p, cudaStream_t s) {
  static int ok = -1;
  if (ok < 0) ok = int(sizeof(Smem<true>)) <= smem_max();
  if (!ok || !P.list || P.nhs != 1) return false;
#ifdef HY41_PFPROBE
  if (!exact_p && probe(P, true, s)) return true;
#endif
  dispatch<true>(P, exact_p, s);
  return true;
}

}  // namespace p2043
