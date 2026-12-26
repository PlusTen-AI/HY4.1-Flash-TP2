// p2126_idx_tight.cuh — P2126 idx_tight: P2114's sampled-bound selection with a tight bound, a fixed candidate room and
// an exact per-row fallback (included by p330_idx_sel.cuh after P2117's k_score3, inside indexpool.cu's anonymous
// namespace; with P2110 + P2113 + P2117 on).
//
// P2114's T0 is the sample's K-th key (K = 511): the row's K-th over all groups is ≥ it for any data, so the candidates
// (every group ≥ T0, about K · st a row: ~2,000 at st 4, ~8,200 at st 16) can be stored without a check — but only in a
// room of every group a row (n · 8 B: 1 MB a row at 1M), so a pass holds few rows (the engine's workspace at a 139K cap:
// 141 rows a pass at 128K), and above st 4 the candidates outgrow P2124's shared-memory selection.
// Here (per row; K = min(511, local groups n)):
//   T0     the lower edge of the 11-bit-prefix level (P2113's levels, ≤ 32 members) of the sample's r-th key, r =
//          ⌈3K / st⌉ (kTightE): about 3K candidates expected whatever the stride (k_t0t; the sample's keys ≥ T0
//          appended, P2110)
//   room   C = kTightC slots a row (the main pass, k_score3<3, kCap>, and k_t0t store an append only below C; the
//          count goes on)
//   check  every group ≥ T0 was stored (count ≤ C) and they are ≥ K (count ≥ K: then the row's K-th key is ≥ T0, so
//          its top K are all among them) → their exact top K by key64, sorted by g (k_cselt: P2124's staging,
//          radix_kth and bitmap at the local index, the bitmap laid over the staging once the K are collected: 30 KB
//          of shared memory at any context); else the row goes to a device list
//   fix    k_rowfix: a CTA a listed row scores all its groups again (k_score3's fragments, MMA chains, terms and sum
//          tree: the same scores) and keeps its exact top K by streaming (keys above the running K-th key appended to
//          a shared buffer; full → radix_kth, keep K), then writes the list as k_cselt — the rare rows only (a fixed
//          grid that leaves at once when the list is empty)
// The lists are the exact top K by the unique key64 in every case: the base's / P2114's lists, the same bits, any
// order of the appends (deterministic output; which rows take the fallback depends only on the data and, for an
// overflow, nothing else either: count > C is decided by the count, not by which appends were kept).
namespace p2126 {

constexpr int kTightC = 3072;  // candidate room a row (= P2124's kMapCap: k_cselt stages a whole room)
constexpr int kTightE = 3;     // expected candidates ≈ kTightE · K (r = ⌈kTightE · K / st⌉ sample keys above T0)
constexpr int kFixBuf = 2048;  // k_rowfix's streaming buffer (entries)
constexpr int kFixGrid = 96;   // k_rowfix CTAs (2 an SM)
constexpr int kTightRows = 1024;  // rows a pass at most: the sample's keys and the candidates of a pass stay mostly in
                                  // L2 between the kernels that write and read them (run 1: 3,644 rows a pass at 128K
                                  // lost 0.1 / 0.2 ms in T0 / the selection against 977)
inline int g_r = 0, g_c = 0;   // tests: r and the room (0: the rule above) — to send rows down the fallback

inline int tight_r(int st) { return g_r ? g_r : (kTightE * kIdxGroups + st - 1) / st; }
inline int tight_c() { return g_c ? g_c : kTightC; }

// sample keys Lk [rows][ldl] → T0 [rows] = lo << 32, lo the lower edge of the r-th key's level (0 when the sample
// has ≤ r keys); the sample's keys ≥ T0 appended below the room (cnt = all of them). Block 0 zeroes the fallback list.
template <class R>
__global__ void __launch_bounds__(idxsel::kLvThreads) k_t0t(const uint32_t* __restrict__ Lk, int ldl,
                                                            const IdxSeq* __restrict__ seqs, int B, int r0, int rank,
                                                            int nrank, int st, int rk, uint64_t* __restrict__ T0,
                                                            int* __restrict__ cnt, uint32_t* __restrict__ ck,
                                                            int* __restrict__ cg, long room, int* __restrict__ fl) {
  constexpr int kNT = idxsel::kLvThreads;
  __shared__ idxsel::LvSh sh;
  __shared__ int nap;
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  if (blockIdx.x == 0 && tid < 2) fl[tid] = 0;  // [0] listed rows, [1] k_rowfix's claims
  const int n = idxsel::sample_count(idxsel::row_ul<R>(seqs, B, r, rank, nrank), st);
  const uint32_t* kr = Lk + (size_t)blockIdx.x * ldl;
  uint32_t lo = 0;
  if (n > rk) {
    uint32_t P;
    int hb, need, dcnt;
    idxsel::levels(kr, n, rk, idxsel::kT0Cap, sh, P, hb, need, dcnt);
    lo = hb == 32 ? P : P << (32 - hb);
  }
  if (tid == 0) T0[blockIdx.x] = uint64_t(lo) << 32, nap = 0;
  __syncthreads();
  uint32_t* ko = ck + (size_t)blockIdx.x * room;
  int* go = cg + (size_t)blockIdx.x * room;
  for (int b0 = 0; b0 < n; b0 += kNT) {
    const int i = b0 + tid;
    const uint32_t k = i < n ? kr[i] : 0u;
    const bool keep = i < n && k >= lo;
    const unsigned bal = __ballot_sync(kFull, keep);
    int at = 0;
    if (lane == 0 && bal) at = atomicAdd(&nap, __popc(bal));
    at = __shfl_sync(kFull, at, 0);
    const int o = at + __popc(bal & ((1u << lane) - 1));
    if (keep && o < room) ko[o] = k, go[o] = idxsel::global<R>(idxsel::sample_lg(i, st), rank, nrank);
  }
  __syncthreads();
  if (tid == 0) cnt[blockIdx.x] = nap;
}

// the K entries sk / sg [0, K) (any order) → o[0, K) sorted by g (each entry's place = the entries with a smaller g;
// the g are distinct), then the list's tail
template <class R>
__device__ __forceinline__ void place_by_g(const uint32_t* sk, const int* sg, int K, IdxCand* o) {
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const int gi = sg[i];
    int pos = 0, j = 0;
    for (; j + 4 <= K; j += 4)
      pos += (sg[j] < gi) + (sg[j + 1] < gi) + (sg[j + 2] < gi) + (sg[j + 3] < gi);
    for (; j < K; j++) pos += sg[j] < gi;
    o[pos] = {sk[i], gi};
  }
  idxsel::list_tail<R>(o, K);
}

// candidates ck / cg [rows][room] (cnt each, all stored when cnt ≤ room) → the exact top K sorted by g → out; a row
// with cnt < K or cnt > room goes to the list fl[2 …] (fl[0] its length) for k_rowfix. 256 threads; P2124's k_cselm
// (candidates staged in shared memory, radix_kth, one bit a selected group at its local index) with the K selected
// collected first and the bitmap laid over the staging (whose candidates are no longer read), the words' counts summed
// a thread's range at a time (tp: the selected before each thread's ⌈nw / 256⌉ words) — 30 KB of shared memory at any
// context (3 CTAs an SM; run 2: a separate 16 KB bitmap at 1M, 2 CTAs an SM, was slower than counting smaller g).
// Rows whose bitmap does not fit the staging (> 182K local groups) place by counting the smaller g.
template <class R>
__global__ void __launch_bounds__(256) k_cselt(const uint32_t* __restrict__ ck, const int* __restrict__ cg, long room,
                                               const int* __restrict__ cnt, const IdxSeq* __restrict__ seqs, int B,
                                               int r0, int rank, int nrank, IdxCand* __restrict__ out,
                                               int* __restrict__ fl) {
  idxsel::check_rule<R>();
  constexpr int L = idxsel::list_len<R>();
  __shared__ __align__(16) uint32_t stg[2 * kTightC];   // the staged keys, then groups; later the bitmap + tp
  __shared__ uint32_t ok[L];
  __shared__ int og[L];
  __shared__ idxsel::RadixSh rsh;
  __shared__ int wsum[8];
  __shared__ int nsel;
  uint32_t* sk = stg;
  int* sg = reinterpret_cast<int*>(stg + kTightC);
  const int r = r0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31;
  const int ul = idxsel::row_ul<R>(seqs, B, r, rank, nrank);
  const int K = min(R::kTop, ul), cn = cnt[blockIdx.x];
  if (cn < K || cn > room) {  // T0 above the row's K-th, or more candidates than the room: the fallback
    if (tid == 0) fl[2 + atomicAdd(&fl[0], 1)] = blockIdx.x;
    return;
  }
  const uint32_t* kr = ck + (size_t)blockIdx.x * room;
  const int* gr = cg + (size_t)blockIdx.x * room;
  {  // 16-byte pieces (room % 4 == 0), every thread's pieces requested together
    constexpr int PT = kTightC / 4 / 256;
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
  if (tid == 0) nsel = 0;
  __syncthreads();
  uint64_t T = 0;
  if (cn > K) {
    auto kof = [&](int i) { return sk[i]; };
    auto gof = [&](int i) { return sg[i]; };
    T = idxsel::radix_kth(kof, cn, gof, K, rsh);
  }
  for (int i = tid; i < cn; i += 256)
    if (idxsel::key64(sk[i], sg[i]) >= T) {
      const int at = atomicAdd(&nsel, 1);
      ok[at] = sk[i], og[at] = sg[i];
    }
  __syncthreads();  // (nsel = K; the staging is free)
  IdxCand* o = out + (size_t)blockIdx.x * L;
  const int nw = (ul + 31) / 32, per = (nw + 255) / 256;
  if (nw + 1 + 256 > 2 * kTightC) {  // (no room for the bitmap)
    place_by_g<R>(ok, og, K, o);
    return;
  }
  uint32_t* bm = stg;                               // [nw] the selected groups' bits at their local index
  int* tp = reinterpret_cast<int*>(stg + nw + 1);   // [256] the selected before thread t's words
  for (int i = tid; i < nw; i += 256) bm[i] = 0u;
  __syncthreads();
  for (int i = tid; i < K; i += 256) {
    const int lg = idxsel::local<R>(og[i], nrank);
    atomicOr(&bm[lg >> 5], 1u << (lg & 31));
  }
  __syncthreads();
  {  // exclusive scan of the threads' word ranges (thread t: words t · per … t · per + per − 1)
    const int w0 = tid * per;
    int c = 0;
    for (int j = 0; j < per; j++)
      if (w0 + j < nw) c += __popc(bm[w0 + j]);
    int x = c;
#pragma unroll
    for (int of = 1; of < 32; of <<= 1) {
      const int u = __shfl_up_sync(kFull, x, of);
      if (lane >= of) x += u;
    }
    if (lane == 31) wsum[tid >> 5] = x;
    __syncthreads();
    int base = x - c;
    for (int j = 0; j < (tid >> 5); j++) base += wsum[j];
    tp[tid] = base;
  }
  __syncthreads();
  for (int i = tid; i < K; i += 256) {
    const int g = og[i], lg = idxsel::local<R>(g, nrank), wd = lg >> 5, t = wd / per;
    int pos = tp[t] + __popc(bm[wd] & ((1u << (lg & 31)) - 1));
    for (int j = t * per; j < wd; j++) pos += __popc(bm[j]);
    o[pos] = {ok[i], g};
  }
  idxsel::list_tail<R>(o, K);
}

// the listed rows (fl[2 …], fl[0] of them; claims in fl[1]) → their exact top K sorted by g → out. A CTA a row: its
// groups 0 … n − 1 in chunks of 256 (warp w: groups 32w … 32w + 31 of the chunk, 2 tiles of 16 as k_score3's A
// fragments, the row's queries as B; k_score3's MMA chains, terms and transposed sum tree: the same score of every
// group), the keys above the running K-th key appended to a shared buffer, kept to the top K when it fills.
template <class R>
__global__ void __launch_bounds__(256) k_rowfix(const uint8_t* __restrict__ q8, const float* __restrict__ wq,
                                                const IdxSeq* __restrict__ seqs, int B, int r0, IdxCache c,
                                                IdxCand* __restrict__ out, int* __restrict__ fl) {
  constexpr int L = idxsel::list_len<R>();
  __shared__ uint32_t bk[kFixBuf];
  __shared__ int bg[kFixBuf];
  __shared__ idxsel::RadixSh rsh;
  __shared__ int srow, nb;
  __shared__ uint64_t th;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int odd = t4 & 1, hi = t4 >> 1;
  const unsigned lt = (1u << lane) - 1;
  for (;;) {
    if (tid == 0) {
      const int i = atomicAdd(&fl[1], 1);
      srow = i < *reinterpret_cast<volatile int*>(fl) ? fl[2 + i] : -1;
      nb = 0, th = 0;
    }
    __syncthreads();
    const int bx = srow;
    if (bx < 0) return;
    const int r = r0 + bx;
    const IdxSeq q = seqs[idxsel::find_seq(seqs, B, r)];
    const int ul = idx_local_groups((q.pos0 + r - q.row0) / 4, c.rank, c.nrank);
    const int K = min(R::kTop, ul);
    const uint8_t* base = c.pool + (size_t)q.slot * c.slot_pages * kIdxPage;
    // the row's query fragments and head weights (k_score3's ldx / ldw)
    uint4 x[4];
    float2 wv[2];
    {
      const uint4* qa = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g) * kIdxDim + 32 * t4);
      const uint4* qb = reinterpret_cast<const uint4*>(q8 + ((size_t)r * kIdxHeads + g + 8) * kIdxDim + 32 * t4);
      x[0] = __ldg(qa), x[1] = __ldg(qa + 1), x[2] = __ldg(qb), x[3] = __ldg(qb + 1);
      wv[0] = __ldg(reinterpret_cast<const float2*>(wq + r * kIdxHeads + 2 * t4));
      wv[1] = __ldg(reinterpret_cast<const float2*>(wq + r * kIdxHeads + 8 + 2 * t4));
    }
    const uint32_t b0[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
    const uint32_t b1[8] = {x[2].x, x[2].y, x[2].z, x[2].w, x[3].x, x[3].y, x[3].z, x[3].w};
    for (int c0 = 0; c0 < ul; c0 += 256) {
      const int i0 = c0 + 32 * w;
      uint32_t ka[2][8], kb[2][8];
      float sown = 0.f;
      int gown = 0;
      const int iown = i0 + 16 * hi + g + 8 * odd;
#pragma unroll
      for (int u = 0; u < 2; u++) {
        const int la = i0 + 16 * u + g, lb = la + 8;
        uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0, v2 = v0, v3 = v0;
        float sa = 0.f, sb = 0.f;
        if (la < ul) {
          const uint8_t* pg = base + (size_t)(la >> 6) * kIdxPage;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (la & 63) * 128 + 32 * t4);
          v0 = __ldg(p), v1 = __ldg(p + 1);
          sa = reinterpret_cast<const float*>(pg + 64 * 128)[la & 63];
        }
        if (lb < ul) {
          const uint8_t* pg = base + (size_t)(lb >> 6) * kIdxPage;
          const uint4* p = reinterpret_cast<const uint4*>(pg + (lb & 63) * 128 + 32 * t4);
          v2 = __ldg(p), v3 = __ldg(p + 1);
          sb = reinterpret_cast<const float*>(pg + 64 * 128)[lb & 63];
        }
        ka[u][0] = v0.x, ka[u][1] = v0.y, ka[u][2] = v0.z, ka[u][3] = v0.w;
        ka[u][4] = v1.x, ka[u][5] = v1.y, ka[u][6] = v1.z, ka[u][7] = v1.w;
        kb[u][0] = v2.x, kb[u][1] = v2.y, kb[u][2] = v2.z, kb[u][3] = v2.w;
        kb[u][4] = v3.x, kb[u][5] = v3.y, kb[u][6] = v3.z, kb[u][7] = v3.w;
        if (u == hi) {
          sown = odd ? sb : sa;
          gown = idx_global(odd ? lb : la, c.rank, c.nrank);
        }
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
      float P[4];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const float e0 = __fadd_rn(__fmul_rn(wv[0].x, fmaxf(d[u][0][2 * h], 0.f)),
                                     __fmul_rn(wv[1].x, fmaxf(d[u][1][2 * h], 0.f)));
          const float e1 = __fadd_rn(__fmul_rn(wv[0].y, fmaxf(d[u][0][2 * h + 1], 0.f)),
                                     __fmul_rn(wv[1].y, fmaxf(d[u][1][2 * h + 1], 0.f)));
          P[2 * u + h] = __fadd_rn(e0, e1);
        }
      const float r0v = __shfl_xor_sync(kFull, odd ? P[0] : P[1], 1);
      const float r1v = __shfl_xor_sync(kFull, odd ? P[2] : P[3], 1);
      const float q0 = __fadd_rn(odd ? P[1] : P[0], r0v), q1 = __fadd_rn(odd ? P[3] : P[2], r1v);
      const float rv = __shfl_xor_sync(kFull, hi ? q0 : q1, 2);
      const float v = __fmul_rn(__fadd_rn(hi ? q1 : q0, rv), sown);
      const uint32_t kv = okey(v);
      const bool keep = iown < ul && key64(kv, gown) > th;
      const unsigned bal = __ballot_sync(kFull, keep);
      int at = 0;
      if (lane == 0 && bal) at = atomicAdd(&nb, __popc(bal));
      at = __shfl_sync(kFull, at, 0);
      if (keep) bk[at + __popc(bal & lt)] = kv, bg[at + __popc(bal & lt)] = gown;
      __syncthreads();
      const int n = nb;
      const bool cmp = n > kFixBuf - 256 || (c0 + 256 >= ul && n > K);
      __syncthreads();  // (every thread has read nb before the next chunk's appends)
      if (cmp) {  // full (or the last chunk): keep the top K
        auto kof = [&](int i) { return bk[i]; };
        auto gof = [&](int i) { return bg[i]; };
        const uint64_t T = idxsel::radix_kth(kof, n, gof, K, rsh);
        uint32_t xk[kFixBuf / 256];
        int xg[kFixBuf / 256];
#pragma unroll
        for (int j = 0; j < kFixBuf / 256; j++) {
          const int i = tid + 256 * j;
          xk[j] = i < n ? bk[i] : 0u, xg[j] = i < n ? bg[i] : 0;
        }
        __syncthreads();
        if (tid == 0) nb = 0, th = T > 0 ? T - 1 : 0;  // keep key64 ≥ T: the filter is key64 > T − 1
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kFixBuf / 256; j++) {
          const int i = tid + 256 * j;
          const bool kp = i < n && key64(xk[j], xg[j]) >= T;
          const unsigned bb = __ballot_sync(kFull, kp);
          int a2 = 0;
          if (lane == 0 && bb) a2 = atomicAdd(&nb, __popc(bb));
          a2 = __shfl_sync(kFull, a2, 0);
          if (kp) bk[a2 + __popc(bb & lt)] = xk[j], bg[a2 + __popc(bb & lt)] = xg[j];
        }
        __syncthreads();
      }
    }
    // nb = K entries (the row's exact top K): placed by g
    place_by_g<R>(bk, bg, K, out + (size_t)bx * L);
    __syncthreads();
  }
}

}  // namespace p2126
