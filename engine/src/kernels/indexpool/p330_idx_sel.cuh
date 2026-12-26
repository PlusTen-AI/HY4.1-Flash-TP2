// p330_idx_sel.cuh — P2114 idx_pf_sel: prefill idx_select by a sampled lower bound, and the keys-as-A score kernel
// that P2116 (idx_score_pf) also uses in the base path (included by indexpool.cu inside its anonymous namespace; the
// order key, the sample's index maps and stride and the selection kernels k_t0 / k_csel: kernels/idxsel).
//
// Per row (local groups n = ul, K = min(511, n)), in passes of the rows the workspace holds (n·8 B a row of candidate
// room: every group could be one, so no count can overflow):
//   1. sample: the scores of the groups on local pages lp ≡ 0 (mod st) → okeys at sample index j = (lp / st)·64 + lg & 63
//   2. T0 = the 511th largest key64 of the sample (0 when the sample has ≤ 511): the row's 511th key over all groups is
//      ≥ T0, so every group of the exact top K has key64 ≥ T0
//   3. every group scored again; (okey, g) with key64 ≥ T0 appended to the row's candidates (order: any; one atomic a
//      warp and row, its result used a row later)
//   4. the top K candidates by key64 (radix_kth: unique keys, one set whatever the order), sorted by g → the base's
//      list (the merge tree's input / output format)
// Scores: keys as the MMA A operand (16 groups × 32 of k), queries as B (8 heads), the same k split per MMA step as the
// base (step kk: dims 32t + 8kk … + 7), the same per-head terms w_h · relu(d_h) and the same head-sum tree
// ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)), s_h = a_h + a_{h+8}, × s_g — the base's bits (test_indexpool).
namespace p330 {

constexpr int kCG = 256;     // groups per CTA: 8 warps × 2 tiles of 16
constexpr int kCR = 64;      // rows per CTA (one sequence)
constexpr int kMinN = 12288;  // the path runs when the last row has ≥ this many local groups (below: the base wins)

using idxsel::sample_count;  // sample groups below a local count, and the j-th of them (kernels/idxsel)
using idxsel::sample_lg;

// kMode 0: fp32 scores at local index (as idx_score); 1: okeys at sample index; 2: candidates (key64 ≥ T0) appended.
// Block = 256 groups (warp w: tiles of 16 at 32w, 32w + 16) × ≤ 64 rows of one sequence; the rows' bounds in shared
// memory; per row the next row's queries loaded under this row's 16 MMAs.
template <int kMode>
__global__ void __launch_bounds__(256, 2) k_score2(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                   const IdxSeq* __restrict__ seqs, int B, int r0, int nrows, IdxCache c,
                                                   int st, float* __restrict__ L, uint32_t* __restrict__ Lk, int ldl,
                                                   const uint64_t* __restrict__ T0, int* __restrict__ cnt,
                                                   uint32_t* __restrict__ ck, int* __restrict__ cg, long cand_ld) {
  __shared__ int sul[kCR];
  int t = blockIdx.y, si = -1, tr0 = 0, tn = 0;
  for (int i = 0; i < B; i++) {
    const int a = max(seqs[i].row0, r0), b = min(seqs[i].row0 + seqs[i].n, r0 + nrows);
    const int nt = b > a ? (b - a + kCR - 1) / kCR : 0;
    if (t < nt) {
      si = i, tr0 = a + kCR * t, tn = min(kCR, b - tr0);
      break;
    }
    t -= nt;
  }
  if (si < 0) return;
  const IdxSeq q = seqs[si];
  const int ulmax = idx_local_groups((q.pos0 + tr0 + tn - 1 - q.row0) / 4, c.rank, c.nrank);
  const int imax = kMode == 1 ? sample_count(ulmax, st) : ulmax;  // index space: sample or local
  if (blockIdx.x * kCG >= imax) return;
  if (threadIdx.x < tn) {
    const int ul = idx_local_groups((q.pos0 + tr0 + int(threadIdx.x) - q.row0) / 4, c.rank, c.nrank);
    sul[threadIdx.x] = kMode == 1 ? sample_count(ul, st) : ul;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int i0 = blockIdx.x * kCG + 32 * w;
  if (i0 >= imax) return;
  // the warp's 2 × 16 groups: A fragments (rows g, g + 8 of each tile), scales, global groups
  const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
  uint32_t ka[2][8], kb[2][8];
  float sa[2], sb[2];
  int ga[2], gb[2];
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int ia = i0 + 16 * u + g, ib = ia + 8;
    const int la = kMode == 1 ? sample_lg(ia, st) : ia, lb = kMode == 1 ? sample_lg(ib, st) : ib;
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
    sa[u] = sb[u] = 0.f;
    if (ia < imax) {
      const uint8_t* pg = base + (size_t)(la >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * 128 + 32 * t4);
      v0 = __ldg(p), v1 = __ldg(p + 1);
      sa[u] = reinterpret_cast<const float*>(pg + 64 * 128)[la & 63];
    }
    if (ib < imax) {
      const uint8_t* pg = base + (size_t)(lb >> 6) * kIdxPage;
      const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * 128 + 32 * t4);
      v2 = __ldg(p), v3 = __ldg(p + 1);
      sb[u] = reinterpret_cast<const float*>(pg + 64 * 128)[lb & 63];
    }
    ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
    ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
    kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
    kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
    ga[u] = idx_global(la, c.rank, c.nrank), gb[u] = idx_global(lb, c.rank, c.nrank);
  }
  int rs = 0;  // rows ascend in bound: skip those that see none of the warp's groups
  while (rs < tn && sul[rs] <= i0) rs++;
  if (rs >= tn) return;
  auto ldq = [&](int r, uint4 (&x)[4], float2 (&wv)[2]) {
    const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g) * kIdxDim + 32 * t4);
    const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g + 8) * kIdxDim + 32 * t4);
    x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
    wv[0] = *reinterpret_cast<const float2*>(wq + r * kIdxHeads + 2 * t4);
    wv[1] = *reinterpret_cast<const float2*>(wq + r * kIdxHeads + 8 + 2 * t4);
  };
  uint4 xq[4];
  float2 wv[2];
  ldq(tr0 + rs, xq, wv);
  uint64_t tq = kMode == 2 ? T0[tr0 + rs - r0] : 0;
  // mode 2: the previous row's appends wait for its slot (the atomic issued a row earlier, its latency under this
  // row's MMAs)
  int pat = 0;
  unsigned pm0 = 0, pm1 = 0;
  uint32_t pk[2] = {0, 0};
  int pg[2] = {0, 0};
  size_t prow = 0;
  auto flush = [&]() {
    if (pm0 | pm1) {
      const int at = __shfl_sync(kFull, pat, 0);
      const size_t o = prow + at;
      const unsigned lt = (1u << lane) - 1;
      if (pm0 >> lane & 1) ck[o + __popc(pm0 & lt)] = pk[0], cg[o + __popc(pm0 & lt)] = pg[0];
      if (pm1 >> lane & 1) ck[o + __popc(pm0) + __popc(pm1 & lt)] = pk[1], cg[o + __popc(pm0) + __popc(pm1 & lt)] = pg[1];
    }
  };
  for (int rr = rs; rr < tn; rr++) {
    const int r = tr0 + rr, bound = sul[rr];
    const uint32_t b0[8] = {xq[0].x, xq[0].y, xq[0].z, xq[0].w, xq[1].x, xq[1].y, xq[1].z, xq[1].w};
    const uint32_t b1[8] = {xq[2].x, xq[2].y, xq[2].z, xq[2].w, xq[3].x, xq[3].y, xq[3].z, xq[3].w};
    const float2 w0 = wv[0], w1 = wv[1];
    const uint64_t t0r = tq;
    if (rr + 1 < tn) {
      ldq(r + 1, xq, wv);
      if (kMode == 2) tq = T0[r + 1 - r0];
    }
    float d[2][2][4];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < 4; j++) d[u][h][j] = 0.f;
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int u = 0; u < 2; u++) {
        mma_e4m3(d[u][0], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b0[2 * kk], b0[2 * kk + 1]);
        mma_e4m3(d[u][1], ka[u][2 * kk], kb[u][2 * kk], ka[u][2 * kk + 1], kb[u][2 * kk + 1], b1[2 * kk], b1[2 * kk + 1]);
      }
    // lane (g, t4) of tile u: heads 2t4, 2t4 + 1 (d[u][0]) and 2t4 + 8, 2t4 + 9 (d[u][1]) of groups g (j = 0, 1) and
    // g + 8 (j = 2, 3); after the two xor folds every lane holds both groups' scores
    float res[2][2];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float e0 = __fadd_rn(__fmul_rn(w0.x, fmaxf(d[u][0][2 * h], 0.f)), __fmul_rn(w1.x, fmaxf(d[u][1][2 * h], 0.f)));
        const float e1 =
            __fadd_rn(__fmul_rn(w0.y, fmaxf(d[u][0][2 * h + 1], 0.f)), __fmul_rn(w1.y, fmaxf(d[u][1][2 * h + 1], 0.f)));
        float sum = __fadd_rn(e0, e1);
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 1));
        sum = __fadd_rn(sum, __shfl_xor_sync(kFull, sum, 2));
        res[u][h] = __fmul_rn(sum, h ? sb[u] : sa[u]);
      }
    // lane t4 = 0 stores group g, t4 = 1 group g + 8 (of each tile)
    const bool mine = t4 < 2;
    bool keep[2];
    uint32_t kv[2];
    int gv[2];
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int ix = i0 + 16 * u + g + 8 * t4;
      const bool ok = mine && ix < bound;  // (bound ≤ imax)
      const float v = t4 ? res[u][1] : res[u][0];
      kv[u] = okey(v), gv[u] = t4 ? gb[u] : ga[u];
      if (kMode == 0) {
        if (ok) L[(size_t)(r - r0) * ldl + ix] = v;
      } else if (kMode == 1) {
        if (ok) Lk[(size_t)(r - r0) * ldl + ix] = kv[u];
      }
      keep[u] = kMode == 2 && ok && key64(kv[u], gv[u]) >= t0r;
    }
    if (kMode == 2) {
      flush();
      pm0 = __ballot_sync(kFull, keep[0]), pm1 = __ballot_sync(kFull, keep[1]);
      pk[0] = kv[0], pk[1] = kv[1], pg[0] = gv[0], pg[1] = gv[1], prow = (size_t)(r - r0) * cand_ld;
      if ((pm0 | pm1) && lane == 0) pat = atomicAdd(cnt + (r - r0), __popc(pm0) + __popc(pm1));
    }
  }
  if (kMode == 2) flush();
}

}  // namespace p330
#include "kernels/indexpool/p421_idx_score.cuh"  // P2117 idx_score3
#include "kernels/indexpool/p2126_idx_tight.cuh"  // P2126 idx_tight
namespace p330 {

// the score kernel of mode kMode: k_score2, or P2117's k_score3 (same bits)
template <int kMode>
inline void score(dim3 grid, cudaStream_t s, const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int r0,
                  int nrows, IdxCache c, int st, float* L, uint32_t* Lk, int ldl, const uint64_t* T0, int* cnt,
                  uint32_t* ck, int* cg, long cand_ld) {
  if constexpr (kMode == 3)  // P2110's pass (k_score3 only: select takes it with P2117 on)
    p421::k_score3<3><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, nrows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
  else if (patch::on(patch::idx_score3))
    p421::k_score3<kMode><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, nrows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
  else
    k_score2<kMode><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, nrows, c, st, L, Lk, ldl, T0, cnt, ck, cg, cand_ld);
}

// T0 and the top K (kernels/idxsel): sample keys Lk [rows][ldl] → T0 (0 when the sample has ≤ 511); app (P2110): the
// sample's keys ≥ T0 appended to the candidates (cnt = their number), else cnt = 0. hist (P2113 idx_pf_hist): k_t0s /
// k_csels (exact 11-bit prefix counts, 512 threads a row; T0 the threshold prefix's lower edge: a few more candidates)
// instead of k_t0 / k_csel (the radix over 8-bit key64 digits straight over the global arrays, 256 threads a row) —
// the candidates' exact top K by key64 sorted by g either way: the same lists
inline void t0(int rows, cudaStream_t s, const uint32_t* Lk, int ldk, const IdxSeq* seqs, int B, int r0, IdxCache c,
               int st, uint64_t* T0, int* cnt, uint32_t* ck, int* cg, long cand_ld, bool app, bool hist) {
  if (hist)
    idxsel::k_t0s<IdxRule><<<rows, idxsel::kLvThreads, 0, s>>>(Lk, ldk, seqs, B, r0, c.rank, c.nrank, st, T0, cnt, ck,
                                                               cg, cand_ld, app ? 1 : 0);
  else
    idxsel::k_t0<IdxRule><<<rows, 256, 0, s>>>(Lk, ldk, seqs, B, r0, c.rank, c.nrank, st, T0, cnt, ck, cg, cand_ld,
                                               app ? 1 : 0);
}
// candidates ck / cg [rows][ld] (cnt each) → the top K by key64, sorted by g → cand list [row][512]
// P2124 idx_csel_map: the candidates' exact top K sorted by g, k_csel / k_csels' list — a row's candidates staged in
// shared memory (≤ kMapCap; more: the radix straight over the global arrays, as k_csel), T = the radix's K-th key64
// over them (idxsel::radix_kth: unique keys, the same set as k_csel / k_csels), then the selected placed by g without a
// sort: one bit a selected group at its local index (local order = g order on a rank), a block scan of the words'
// counts, a selected group's slot = the bits before it. 256 threads; dynamic shared memory map_smem(nmax).
// Why (12-26 cycle trace of k_csels, ~2,000 candidates a row at 128K): ~55–60K cycles a row — levels 6–15K, collect
// 12–18K (shared counter atomics), member radix 4–8K, the 512-entry bitonic sort ~17K (45 phases, a barrier each).
// What is left (trace of this kernel): the candidates' read (16 KB a row, 16-byte pieces all requested together) and
// the radix; an 11-bit-digit radix halved the radix's cycles but not the stage's time (the read bounds it).
constexpr int kMapCap = 3072;
inline size_t map_smem(int nmax) { return size_t(2 * kMapCap + 2 * ((nmax + 31) / 32 + 1)) * 4; }
template <class R>
__global__ void __launch_bounds__(256) k_cselm(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long ld,
                                               const int* __restrict__ cnt, const IdxSeq* __restrict__ seqs, int B,
                                               int r0, int rank, int nrank, IdxCand* __restrict__ out) {
  idxsel::check_rule<R>();
  constexpr int L = idxsel::list_len<R>();
  extern __shared__ __align__(16) uint32_t msm[];
  uint32_t* sk = msm;                                          // [kMapCap] keys
  int* sg = reinterpret_cast<int*>(msm + kMapCap);             // [kMapCap] groups
  __shared__ idxsel::RadixSh rsh;
  __shared__ int wsum[8];
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int ul = idxsel::row_ul<R>(seqs, B, r, rank, nrank);
  const int K = min(R::kTop, ul), cn = cnt[blockIdx.x];
  const int nw = (ul + 31) / 32;
  uint32_t* bm = msm + 2 * kMapCap;                     // [nw] the selected groups' bits at their local index
  int* pw = reinterpret_cast<int*>(bm + nw + 1);        // [nw] the selected before each word
  const uint32_t* kr = ck + (size_t)blockIdx.x * ld;
  const int* gr = cg + (size_t)blockIdx.x * ld;
  const bool held = cn <= kMapCap;
  if (held) {  // 16-byte pieces (the rows 16-byte aligned: ld % 4 == 0), every thread's pieces requested together
    constexpr int PT = kMapCap / 4 / 256;  // pieces a thread at most
    const int n4 = (cn + 3) >> 2;
    uint4 xk[PT];
    int4 xg[PT];
#pragma unroll
    for (int j = 0; j < PT; j++) {
      const int v = tid + 256 * j;
      if (v < n4) xk[j] = __ldg(reinterpret_cast<const uint4*>(kr) + v), xg[j] = __ldg(reinterpret_cast<const int4*>(gr) + v);
    }
#pragma unroll
    for (int j = 0; j < PT; j++) {
      const int v = tid + 256 * j;
      if (v < n4) reinterpret_cast<uint4*>(sk)[v] = xk[j], reinterpret_cast<int4*>(sg)[v] = xg[j];
    }
  }
  for (int i = tid; i < nw; i += 256) bm[i] = 0u;
  __syncthreads();
  uint64_t T = 0;
  if (cn > K) {
    if (held) {
      auto kof = [&](int i) { return sk[i]; };
      auto gof = [&](int i) { return sg[i]; };
      T = idxsel::radix_kth(kof, cn, gof, K, rsh);
    } else {
      auto kof = [=](int i) { return __ldg(kr + i); };
      auto gof = [=](int i) { return __ldg(gr + i); };
      T = idxsel::radix_kth(kof, cn, gof, K, rsh);
    }
  }
  auto key_at = [&](int i) { return held ? sk[i] : __ldg(kr + i); };
  auto g_at = [&](int i) { return held ? sg[i] : __ldg(gr + i); };
  for (int i = tid; i < cn; i += 256) {
    const int g = g_at(i);
    if (idxsel::key64(key_at(i), g) >= T) {
      const int lg = idxsel::local<R>(g, nrank);
      atomicOr(&bm[lg >> 5], 1u << (lg & 31));
    }
  }
  __syncthreads();
  {  // exclusive scan of the words' counts (each thread ⌈nw / 256⌉ consecutive words)
    const int per = (nw + 255) / 256, w0 = tid * per;
    int c = 0;
    for (int j = 0; j < per; j++)
      if (w0 + j < nw) c += __popc(bm[w0 + j]);
    int x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, x, o);
      if (lane >= o) x += u;
    }
    if (lane == 31) wsum[tid >> 5] = x;
    __syncthreads();
    int base = x - c;
    for (int j = 0; j < (tid >> 5); j++) base += wsum[j];
    for (int j = 0; j < per; j++)
      if (w0 + j < nw) pw[w0 + j] = base, base += __popc(bm[w0 + j]);
  }
  __syncthreads();
  IdxCand* o = out + (size_t)blockIdx.x * L;
  for (int i = tid; i < cn; i += 256) {
    const uint32_t k = key_at(i);
    const int g = g_at(i);
    if (idxsel::key64(k, g) >= T) {
      const int lg = idxsel::local<R>(g, nrank);
      o[pw[lg >> 5] + __popc(bm[lg >> 5] & ((1u << (lg & 31)) - 1))] = {k, g};
    }
  }
  for (int i = min(cn, K) + tid; i < K; i += 256) o[i] = {0u, INT_MAX};  // (fewer candidates than K: k_csels' pads)
  idxsel::list_tail<R>(o, K);
}

// candidates ck / cg [rows][ld] (cnt each) → the top K by key64, sorted by g → cand list [row][512]; map (P2124):
// k_cselm (nmax: the pass's largest local count), else hist (P2113): k_csels, else k_csel
inline void csel(int rows, cudaStream_t s, const uint32_t* ck, const int* cg, long ld, const int* cnt,
                 const IdxSeq* seqs, int B, int r0, IdxCache c, IdxCand* out, bool hist, bool map, int nmax) {
  if (map) {
    const size_t sm = map_smem(nmax);
    static size_t set = 0;
    if (sm > set) {
      CUDA_CHECK(cudaFuncSetAttribute(k_cselm<IdxRule>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm)));
      set = sm;
    }
    k_cselm<IdxRule><<<rows, 256, sm, s>>>(ck, cg, ld, cnt, seqs, B, r0, c.rank, c.nrank, out);
  } else if (hist) {
    idxsel::k_csels<IdxRule><<<rows, idxsel::kLvThreads, 0, s>>>(ck, cg, ld, cnt, seqs, B, r0, c.rank, c.nrank, out);
  } else {
    idxsel::k_csel<IdxRule><<<rows, 256, 0, s>>>(ck, cg, ld, cnt, seqs, B, r0, c.rank, c.nrank, out);
  }
}
// the path's switches: P2110 (the sample scored once: needs P2117's kernel and a stride > 1), P2113, P2124, P2126
// (with P2110 and P2113: the tight bound, the fixed room, k_cselt / k_rowfix in place of P2124 / k_csels)
struct Sw {
  bool app, hist, map, tight;
};
inline Sw switches(int st) {
  // P2124 where a row's candidates (≈ 511 · st, iid scores) fit kMapCap: st ≤ 4 (≲ 270K context); with more its
  // fallback (the radix over the global arrays) measured slower than k_csels (st 16: select 4.53 → 5.55 ms)
  const bool app = patch::on(patch::idx_sample_once) && patch::on(patch::idx_score3) && st > 1;
  const bool hist = patch::on(patch::idx_pf_hist);
  return {app, hist, patch::on(patch::idx_csel_map) && kIdxGroups * st <= kMapCap * 3 / 4,
          app && hist && patch::on(patch::idx_tight)};
}

inline int g_st = 0;    // tests: the sample stride (0: idxsel::sample_stride)
inline int g_rows = 0;  // tests: at most this many rows a pass (0: what the workspace holds)
inline int g_minn = 0;  // tests: the path from this many local groups (0: kMinN)

struct Plan {
  int st, nmax, ldk, ldc;
  size_t per_row;
  bool tight;
};
// tight (P2126, with the stride's switches): the room is p2126::tight_c() a row instead of every group, and the
// fallback list takes 4 B a row
inline Plan plan(int max_pos, int rank, int nrank) {
  Plan p;
  p.nmax = std::max(1, idx_local_groups(max_pos / 4, rank, nrank));
  p.st = g_st ? g_st : idxsel::sample_stride(p.nmax);
  p.ldk = round_up(sample_count(p.nmax, p.st), 4);
  p.tight = switches(p.st).tight;
  p.ldc = p.tight ? p2126::tight_c() : round_up(p.nmax, 4);  // (16-byte candidate rows: k_csels' uint4 loads)
  p.per_row = size_t(p.ldk) * 4 + size_t(p.ldc) * sizeof(IdxCand) + 16 + (p.tight ? 4 : 0);
  return p;
}
// the workspace: T0 [P] u64 · cnt [P] i32 (+ P × 4 B spare) · tight: the fallback list [2 + P] i32 (16-byte padded) ·
// ck [P][ldc] · cg [P][ldc] · Lk [P][ldk]
struct Ws {
  uint64_t* T0;
  int *cnt, *fl;
  uint32_t* ck;
  int* cg;
  uint32_t* Lk;
};
inline Ws carve(void* ws, int P, const Plan& p) {
  char* w = static_cast<char*>(ws);
  Ws x;
  x.T0 = reinterpret_cast<uint64_t*>(w);
  x.cnt = reinterpret_cast<int*>(w + size_t(P) * 8);
  size_t o = size_t(P) * 16;
  x.fl = nullptr;
  if (p.tight) x.fl = reinterpret_cast<int*>(w + o), o += (size_t(P) * 4 + 8 + 15) / 16 * 16;
  x.ck = reinterpret_cast<uint32_t*>(w + o);
  x.cg = reinterpret_cast<int*>(x.ck + size_t(P) * p.ldc);
  x.Lk = reinterpret_cast<uint32_t*>(x.cg + size_t(P) * p.ldc);
  return x;
}
// P2126's stages of a pass (after the sample score): T0, the main score, the selection (k_cselt + k_rowfix)
inline void tight_t0(int rows, cudaStream_t s, const Ws& x, const Plan& p, const IdxSeq* seqs, int B, int r0,
                     IdxCache c) {
  p2126::k_t0t<IdxRule><<<rows, idxsel::kLvThreads, 0, s>>>(x.Lk, p.ldk, seqs, B, r0, c.rank, c.nrank, p.st,
                                                            p2126::tight_r(p.st), x.T0, x.cnt, x.ck, x.cg, p.ldc, x.fl);
}
inline void tight_main(dim3 grid, cudaStream_t s, const Ws& x, const Plan& p, const uint8_t* q8, const float* wq,
                       const IdxSeq* seqs, int B, int r0, int rows, IdxCache c, const uint64_t* T0) {
  p421::k_score3<3, true><<<grid, 256, 0, s>>>(q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, x.cnt,
                                               x.ck, x.cg, p.ldc);
}
inline void tight_sel(int rows, cudaStream_t s, const Ws& x, const Plan& p, const uint8_t* q8, const float* wq,
                      const IdxSeq* seqs, int B, int r0, IdxCache c, IdxCand* out) {
  p2126::k_cselt<IdxRule><<<rows, 256, 0, s>>>(x.ck, x.cg, p.ldc, x.cnt, seqs, B, r0, c.rank, c.nrank, out, x.fl);
  p2126::k_rowfix<IdxRule><<<p2126::kFixGrid, 256, 0, s>>>(q8, wq, seqs, B, r0, c, out, x.fl);
}

// true: done (the patch ran); false: the caller runs the base
inline bool select(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                   IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s) {
  const Plan p = plan(max_pos, c.rank, c.nrank);
  if (M <= 64 || p.nmax < (g_minn ? g_minn : kMinN)) return false;
  int P = int(std::min<size_t>(M, (ws_bytes - (p.tight ? 32 : 0)) / p.per_row));
  if (P < std::min(M, 64)) return false;
  if (p.tight) P = std::min(P, p2126::kTightRows);
  if (g_rows) P = std::min(P, g_rows);
  const Ws x = carve(ws, P, p);
  uint64_t* T0 = x.T0;
  int* cnt = x.cnt;
  uint32_t *ck = x.ck, *Lk = x.Lk;
  int* cg = x.cg;
  const int ns = sample_count(p.nmax, p.st);
  const Sw sw = switches(p.st);
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    const int ty = cdiv(rows, kCR) + B;
    score<1>(dim3(cdiv(ns, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr,
             nullptr, nullptr, 0);
    if (p.tight) {  // P2126
      tight_t0(rows, s, x, p, seqs, B, r0, c);
      tight_main(dim3(cdiv(idxsel::ns_count(p.nmax, p.st), kCG), ty), s, x, p, q8, wq, seqs, B, r0, rows, c, T0);
      tight_sel(rows, s, x, p, q8, wq, seqs, B, r0, c, cand + (size_t)r0 * kIdxList);
      continue;
    }
    t0(rows, s, Lk, p.ldk, seqs, B, r0, c, p.st, T0, cnt, ck, cg, p.ldc, sw.app, sw.hist);
    if (sw.app)
      score<3>(dim3(cdiv(idxsel::ns_count(p.nmax, p.st), kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr,
               nullptr, 0, T0, cnt, ck, cg, p.ldc);
    else
      score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
               p.ldc);
    csel(rows, s, ck, cg, p.ldc, cnt, seqs, B, r0, c, cand + (size_t)r0 * kIdxList, sw.hist, sw.map, p.nmax);
  }
  return true;
}

// tests: select() stage by stage, ms summed over passes: [sample score, T0, main score, select, main score with no
// candidate kept (T0 = max: the scores alone)]
__global__ void k_tmax(uint64_t* T0, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) T0[i] = ~0ull;
}
inline void profile(const uint8_t* q8, const float* wq, const IdxSeq* seqs, int B, int M, int max_pos, IdxCache c,
                    IdxCand* cand, void* ws, size_t ws_bytes, cudaStream_t s, float* ms) {
  const Plan p = plan(max_pos, c.rank, c.nrank);
  int P = int(std::min<size_t>(M, (ws_bytes - (p.tight ? 32 : 0)) / p.per_row));
  if (p.tight) P = std::min(P, p2126::kTightRows);
  if (g_rows) P = std::min(P, g_rows);
  if (P < 1) qlog::fail("indexpool", "p330 profile: workspace %zu B < one row (%zu B)", ws_bytes, p.per_row);
  const Ws x = carve(ws, P, p);
  uint64_t* T0 = x.T0;
  int* cnt = x.cnt;
  uint32_t *ck = x.ck, *Lk = x.Lk;
  int* cg = x.cg;
  const int ns = sample_count(p.nmax, p.st);
  const Sw sw = switches(p.st);
  cudaEvent_t e[7];  // the stages' bounds: e[4] → e[5] is k_tmax (not counted), e[5] → e[6] the bare main score
  for (auto& x : e) CUDA_CHECK(cudaEventCreate(&x));
  for (int i = 0; i < 5; i++) ms[i] = 0.f;
  for (int r0 = 0; r0 < M; r0 += P) {
    const int rows = std::min(P, M - r0);
    const int ty = cdiv(rows, kCR) + B;
    CUDA_CHECK(cudaEventRecord(e[0], s));
    score<1>(dim3(cdiv(ns, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, Lk, p.ldk, nullptr, nullptr,
             nullptr, nullptr, 0);
    CUDA_CHECK(cudaEventRecord(e[1], s));
    const dim3 g3(cdiv(idxsel::ns_count(p.nmax, p.st), kCG), ty);
    if (p.tight) {  // P2126's stages
      tight_t0(rows, s, x, p, seqs, B, r0, c);
      CUDA_CHECK(cudaEventRecord(e[2], s));
      tight_main(g3, s, x, p, q8, wq, seqs, B, r0, rows, c, T0);
      CUDA_CHECK(cudaEventRecord(e[3], s));
      tight_sel(rows, s, x, p, q8, wq, seqs, B, r0, c, cand + (size_t)r0 * kIdxList);
      CUDA_CHECK(cudaEventRecord(e[4], s));
      k_tmax<<<cdiv(rows, 256), 256, 0, s>>>(T0, rows);
      CUDA_CHECK(cudaEventRecord(e[5], s));
      tight_main(g3, s, x, p, q8, wq, seqs, B, r0, rows, c, T0);
      CUDA_CHECK(cudaEventRecord(e[6], s));
    } else {
    t0(rows, s, Lk, p.ldk, seqs, B, r0, c, p.st, T0, cnt, ck, cg, p.ldc, sw.app, sw.hist);
    CUDA_CHECK(cudaEventRecord(e[2], s));
    if (sw.app)
      score<3>(dim3(cdiv(idxsel::ns_count(p.nmax, p.st), kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr,
               nullptr, 0, T0, cnt, ck, cg, p.ldc);
    else
      score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
               p.ldc);
    CUDA_CHECK(cudaEventRecord(e[3], s));
    csel(rows, s, ck, cg, p.ldc, cnt, seqs, B, r0, c, cand + (size_t)r0 * kIdxList, sw.hist, sw.map, p.nmax);
    CUDA_CHECK(cudaEventRecord(e[4], s));
    k_tmax<<<cdiv(rows, 256), 256, 0, s>>>(T0, rows);
    CUDA_CHECK(cudaEventRecord(e[5], s));
    if (sw.app)
      score<3>(dim3(cdiv(idxsel::ns_count(p.nmax, p.st), kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr,
               nullptr, 0, T0, cnt, ck, cg, p.ldc);
    else
      score<2>(dim3(cdiv(p.nmax, kCG), ty), s, q8, wq, seqs, B, r0, rows, c, p.st, nullptr, nullptr, 0, T0, cnt, ck, cg,
               p.ldc);
    CUDA_CHECK(cudaEventRecord(e[6], s));
    }
    CUDA_CHECK(cudaEventSynchronize(e[6]));
    float t;
    for (int i = 0; i < 4; i++) {
      CUDA_CHECK(cudaEventElapsedTime(&t, e[i], e[i + 1]));
      ms[i] += t;
    }
    CUDA_CHECK(cudaEventElapsedTime(&t, e[5], e[6]));
    ms[4] += t;
  }
  for (auto& x : e) CUDA_CHECK(cudaEventDestroy(x));
}

}  // namespace p330
