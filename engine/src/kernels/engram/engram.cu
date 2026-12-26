// engram.cu — embedding, n-gram hash, Engram lookup + head norm, gated update (contract: engram.h).
#include "kernels/engram/engram.h"

#include <type_traits>
#include <vector>

#include "core/log.h"

namespace hy41 {
namespace {

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float fold32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ void unpack8(const uint4& u, float (&f)[8]) {  // 8 bf16 → fp32 (exact, subnormals too)
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ void unpack8h(const uint4& u, float (&f)[8]) {  // 8 fp16 → fp32
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 p = __half22float2(*reinterpret_cast<const half2*>(&w[i]));
    f[2 * i] = p.x, f[2 * i + 1] = p.y;
  }
}
template <typename W>
__device__ __forceinline__ void unpackw(const uint4& u, float (&f)[8]) {
  if constexpr (std::is_same<W, half>::value) unpack8h(u, f);
  else unpack8(u, f);
}
__device__ __forceinline__ uint4 pack8(const float (&f)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; i++)
    w[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i]))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(f[2 * i + 1]))) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// ---- embedding: grid T, 384 threads (8 bf16 each) ----
__global__ void __launch_bounds__(384) k_embed(const bf16* __restrict__ table, const int* __restrict__ ids,
                                               bf16* __restrict__ R) {
  const int t = blockIdx.x, h = threadIdx.x * 8;
  const uint4 v = *reinterpret_cast<const uint4*>(table + size_t(ids[t]) * kHidden + h);
#pragma unroll
  for (int j = 0; j < 4; j++) *reinterpret_cast<uint4*>(R + (size_t(t) * 4 + j) * kHidden + h) = v;
}

// ---- hash: one thread a (token, layer, column); the int64 modulo is the cost (HY4's kernel) ----
__global__ void k_hash(const int* __restrict__ tm, const int64_t* __restrict__ par, int pad_c,
                       const int* __restrict__ ids, int T, const int* __restrict__ starts, int nreq,
                       const int* __restrict__ look, int* __restrict__ out) {
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= T * 64) return;
  const int t = gid >> 6, l = (gid >> 4) & 3, k = gid & 15;
  int lo = 0, hi = nreq - 1;  // last request with starts[r] <= t
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (starts[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  const int r = lo, i = t - starts[r];
  const int own = ids[t];
  int* dst = out + (size_t(l) * T + t) * 16 + k;
  if (own < 0 || own >= kVocab || own == kPad || own == kImagePad) {  // (vLLM engram.py skip_ids: pad, image pad)
    *dst = -1;
    return;
  }
  const int64_t* m = par + l * 3;
  const int ns = k < 8 ? 2 : 3;
  int64_t hsh = 0;
  bool blocked = false;
  for (int s = 0; s < ns; s++) {
    const int id = i - s >= 0 ? ids[t - s] : look[r * 2 + (s - i - 1)];
    blocked |= id < 0 || id >= kVocab;
    hsh ^= (blocked ? int64_t(pad_c) : int64_t(tm[id])) * m[s];
  }
  const int64_t p = par[12 + l * 16 + k];
  int64_t bk = hsh % p;
  if (bk < 0) bk += p;
  *dst = int(bk + par[76 + l * 16 + k]);
}

// ---- lookup + head norm: grid T, 8 warps (one head each) ----
template <int FORM>
__global__ void __launch_bounds__(256) k_lookup(const void* __restrict__ rows, const bf16* __restrict__ scale,
                                                int64_t row0, int64_t row1, const bf16* __restrict__ hn,
                                                const int* __restrict__ hashes, int rank, bf16* __restrict__ X) {
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = rank * 8 + warp;
  const int64_t bk = hashes[t * 16 + k];
  const bool found = bk >= row0 && bk < row1;
  const size_t r = found ? size_t(bk - row0) : 0;
  const float sc = FORM == kEngramFp8 && found ? __bfloat162float(scale[r]) : 0.f;
  float x[3], sq = 0.f;
#pragma unroll
  for (int u = 0; u < 3; u++) {
    const int i = lane + 32 * u;
    x[u] = 0.f;
    if (found) {
      if constexpr (FORM == kEngramFp8)
        x[u] = __fmul_rn(e4m3_to_float(static_cast<const uint8_t*>(rows)[r * kEngramDim + i]), sc);
      else
        x[u] = __bfloat162float(static_cast<const bf16*>(rows)[r * kEngramDim + i]);
    }
    sq = fmaf(x[u], x[u], sq);
  }
  sq = fold32(sq);
  const float rs = rsqrtf(__fadd_rn(__fdiv_rn(sq, 96.f), kEngramEps));
#pragma unroll
  for (int u = 0; u < 3; u++) {
    const int i = lane + 32 * u;
    X[size_t(t) * kEngramRankK + warp * kEngramDim + i] =
        __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[u], rs), __bfloat162float(hn[warp * kEngramDim + i])));
  }
}

// ---- gated update: one 384-thread CTA a token ----
template <int N>
__device__ __forceinline__ void block_sum(float (&v)[N], float (*red)[12]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int n = 0; n < N; n++) v[n] = fold32(v[n]);
  __syncthreads();  // red may still be read from the previous call
  if (lane == 0) {
#pragma unroll
    for (int n = 0; n < N; n++) red[n][warp] = v[n];
  }
  __syncthreads();
#pragma unroll
  for (int n = 0; n < N; n++) {
    float s = red[n][0];
#pragma unroll
    for (int w = 1; w < 12; w++) s = __fadd_rn(s, red[n][w]);
    v[n] = s;
  }
}

// W: the weight type of norm_key / norm_query / per-hc scales — bf16 (Hy4.1, as stored) or half (HY4's instance).
// POST (P2802 engram_post): the previous FFN's iHC post step on the loaded rows first — R'_c = bf16(fmaf(post_c, y, R_c))
// (kernels/mhc ihc_lib post_elems' operations), y [T][3072], post [T][4]: plain pointers (written by earlier kernels)
template <typename W, bool POST = false>
__global__ void __launch_bounds__(384) k_update(const W* __restrict__ nk, const W* __restrict__ nq,
                                                const W* __restrict__ bs, const bf16* __restrict__ gamma,
                                                bf16* __restrict__ R, const bf16* __restrict__ P,
                                                const int* __restrict__ hashes, const bf16* y = nullptr,
                                                const float* post = nullptr) {
  const int t = blockIdx.x, h = threadIdx.x * 8;
  __shared__ float red[9][12];
  __shared__ int live_s;
  if (threadIdx.x == 0) {
    int l = 0;
    for (int k = 0; k < 16; k++) l |= hashes[t * 16 + k] >= 0;
    live_s = l;
  }
  const bf16* pt = P + size_t(t) * kEngramProjN;
  bf16* rt = R + size_t(t) * kHcDim;
  float v[8], k[4][8], q[4][8];
  unpack8(*reinterpret_cast<const uint4*>(pt + 4 * kHidden + h), v);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    unpack8(*reinterpret_cast<const uint4*>(pt + c * kHidden + h), k[c]);
    unpack8(*reinterpret_cast<const uint4*>(rt + c * kHidden + h), q[c]);
  }
  if constexpr (POST) {
    float yy[8];
    unpack8(*reinterpret_cast<const uint4*>(y + size_t(t) * kHidden + h), yy);
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const float p = post[t * 4 + c];
#pragma unroll
      for (int e = 0; e < 8; e++) q[c][e] = rbf(fmaf(p, yy[e], q[c][e]));
    }
  }
  float ss[9];
#pragma unroll
  for (int n = 0; n < 9; n++) ss[n] = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
      ss[c] = fmaf(k[c][e], k[c][e], ss[c]);
      ss[4 + c] = fmaf(q[c][e], q[c][e], ss[4 + c]);
    }
    ss[8] = fmaf(v[e], v[e], ss[8]);
  }
  block_sum<9>(ss, red);
  float rs[9];
#pragma unroll
  for (int n = 0; n < 9; n++) rs[n] = rsqrtf(__fadd_rn(__fdiv_rn(ss[n], float(kHidden)), kEngramEps));
  float d[4];
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float wk[8], wq[8];
    unpackw<W>(*reinterpret_cast<const uint4*>(nk + c * kHidden + h), wk);
    unpackw<W>(*reinterpret_cast<const uint4*>(nq + c * kHidden + h), wq);
    d[c] = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float kn = rbf(__fmul_rn(__fmul_rn(k[c][e], rs[c]), wk[e]));
      const float qn = rbf(__fmul_rn(__fmul_rn(q[c][e], rs[4 + c]), wq[e]));
      d[c] = __fadd_rn(d[c], rbf(__fmul_rn(kn, qn)));
    }
  }
  block_sum<4>(d, red);
  float gm[8];
  unpack8(*reinterpret_cast<const uint4*>(gamma + h), gm);
  const float inv = 0.018042195912175804f;  // fp32(1/√3072)
  const bool live = live_s;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float dot = rbf(d[c]);
    dot = rbf(__fmul_rn(dot, inv));
    const float mag = rbf(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    const float sg = dot > 0.f ? 1.f : (dot < 0.f ? -1.f : 0.f);
    const float g = rbf(__fdiv_rn(1.f, __fadd_rn(1.f, expf(-__fmul_rn(sg, mag)))));
    float sc[8], o[8];
    unpackw<W>(*reinterpret_cast<const uint4*>(bs + c * kHidden + h), sc);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float sig = __fmul_rn(__fmul_rn(gm[e], v[e]), rs[8]);
      const float upd = rbf(__fmul_rn(__fadd_rn(g, sc[e]), sig));
      o[e] = live ? __fadd_rn(q[c][e], upd) : q[c][e];
    }
    *reinterpret_cast<uint4*>(rt + c * kHidden + h) = pack8(o);
  }
}

}  // namespace

void embed(const bf16* table, const int* ids, int T, bf16* R, cudaStream_t s) {
  if (T <= 0) return;
  k_embed<<<T, 384, 0, s>>>(table, ids, R);
  CUDA_CHECK(cudaGetLastError());
}

EngramHash engram_hash_make(const int32_t* lookup, const int64_t (*mult)[3], const int64_t (*prime)[16],
                            const int64_t (*off)[16], int n_lookup) {
  if (n_lookup <= kPad || n_lookup > kVocab) qlog::fail("engram", "hash: lookup of %d ids (V %d)", n_lookup, kVocab);
  EngramHash h;
  int64_t par[12 + 64 + 64];
  for (int l = 0; l < 4; l++) {
    for (int i = 0; i < 3; i++) par[l * 3 + i] = mult[l][i];
    for (int k = 0; k < 16; k++) par[12 + l * 16 + k] = prime[l][k], par[76 + l * 16 + k] = off[l][k];
  }
  std::vector<int32_t> tm(lookup, lookup + n_lookup);
  tm.resize(kVocab, lookup[kPad]);  // padded-vocab ids hash as pad (vLLM FlashEngramLayout)
  CUDA_CHECK(cudaMalloc(&h.token_map, sizeof(int) * kVocab));
  CUDA_CHECK(cudaMalloc(&h.par, sizeof par));
  CUDA_CHECK(cudaMemcpy(h.token_map, tm.data(), sizeof(int) * kVocab, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(h.par, par, sizeof par, cudaMemcpyHostToDevice));
  h.pad_c = lookup[kPad];
  return h;
}
void engram_hash_free(EngramHash& h) {
  cudaFree(h.token_map), cudaFree(h.par);
  h = EngramHash{};
}
void engram_hash(const EngramHash& h, const int* ids, int T, const int* starts, int nreq, const int* look, int* out,
                 cudaStream_t s) {
  if (T <= 0) return;
  k_hash<<<cdiv(T * 64, 256), 256, 0, s>>>(h.token_map, h.par, h.pad_c, ids, T, starts, nreq, look, out);
  CUDA_CHECK(cudaGetLastError());
}

void engram_lookup(const EngramTable& tab, const bf16* head_norm, const int* hashes, int rank, int T, bf16* X,
                   cudaStream_t s) {
  if (T <= 0) return;
  if (tab.form == kEngramFp8)
    k_lookup<kEngramFp8><<<T, 256, 0, s>>>(tab.rows, tab.scale, tab.row0, tab.row1, head_norm, hashes, rank, X);
  else
    k_lookup<kEngramBf16><<<T, 256, 0, s>>>(tab.rows, nullptr, tab.row0, tab.row1, head_norm, hashes, rank, X);
  CUDA_CHECK(cudaGetLastError());
}

EngramGate engram_gate_make(const uint16_t* nk, const uint16_t* nq, const uint16_t* bs, const uint16_t* gamma) {
  EngramGate g;
  const size_t n = size_t(4) * kHidden * 2;
  CUDA_CHECK(cudaMalloc(&g.nk, n));
  CUDA_CHECK(cudaMalloc(&g.nq, n));
  CUDA_CHECK(cudaMalloc(&g.bs, n));
  CUDA_CHECK(cudaMalloc(&g.gamma, kHidden * 2));
  CUDA_CHECK(cudaMemcpy(g.nk, nk, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.nq, nq, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.bs, bs, n, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(g.gamma, gamma, kHidden * 2, cudaMemcpyHostToDevice));
  return g;
}
void engram_gate_free(EngramGate& g) {
  cudaFree(g.nk), cudaFree(g.nq), cudaFree(g.bs), cudaFree(g.gamma);
  g = EngramGate{};
}
void engram_update(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, int T, cudaStream_t s) {
  if (T <= 0) return;
  k_update<bf16><<<T, 384, 0, s>>>(g.nk, g.nq, g.bs, g.gamma, R, P, hashes);
  CUDA_CHECK(cudaGetLastError());
}
void engram_update_post(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, const bf16* y,
                        const float* post, int T, cudaStream_t s) {
  if (T <= 0) return;
  k_update<bf16, true><<<T, 384, 0, s>>>(g.nk, g.nq, g.bs, g.gamma, R, P, hashes, y, post);
  CUDA_CHECK(cudaGetLastError());
}
void engram_update_fp16(const half* nk, const half* nq, const half* bs, const bf16* gamma, bf16* R, const bf16* P,
                        const int* hashes, int T, cudaStream_t s) {
  if (T <= 0) return;
  k_update<half><<<T, 384, 0, s>>>(nk, nq, bs, gamma, R, P, hashes);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy41
