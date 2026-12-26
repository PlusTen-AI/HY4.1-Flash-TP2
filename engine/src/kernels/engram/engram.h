// engram.h — the token embedding and the Engram layers (docs/model.md "Engram") with the rounding points of vLLM's
// Triton kernels (vllm/models/hy_v4_flash/common/engram_ops.py, c5b74da) and the answer key tools/ref/hy41_ref.py
// (EngramTables, fp8_rows, engram). Ported from HY4's family (branch HY4): the hash and the update keep HY4's verified
// arithmetic; the EXL3 ring codecs are gone (Hy4.1's embedding and Engram rows are BF16 as stored); the projection runs
// on the common BF16 linear in the caller (P = bf16(P_0 + P_1) after the all-reduce, bias on rank 0).
//
// Embedding (replicated, no vocab split): R[t, j] = table[id_t] for the 4 streams (a copy; the rows are bf16).
// Hash (all 4 Engram layers in one launch, on device): c_s = token_map[tok_{t−s}] (s = 0, 1, 2; before the sequence
//   start, or an id outside [0, V) and everything older: c = token_map[pad]); h2 = c0·m0 ^ c1·m1, h3 = h2 ^ c2·m2
//   (int64); bucket[k] = (k < 8 ? h2 % p[k] : h3 % p[k]) + off[k]; own token pad / outside [0, V) → all 16 = −1.
//   token_map = lookup_table I32 [120818] padded with lookup[pad] up to V (vLLM FlashEngramLayout).
//   History comes from the batch (same request) or `look` [req, 2] (ids before the chunk, nearest first, −1 = before
//   the sequence start).
// Table (one layer, one rank = hash heads 8r … 8r+7 = global rows [row0, row1), vLLM head_range at TP2), two forms:
//   bf16 (the base, lossless): the rows as stored, 192 B a row.
//   fp8 (served default, design decision 5; stage3-contract §4): converted on the GPU at load, per 96-value row
//     s = bf16(fp32(max(amax, bf16(1e-12))) / 448)    (amax of the bf16 values, exact; IEEE division, RNE to bf16)
//     q_i = e4m3_rne(clamp(bf16(x_i / s), ±448))       (IEEE fp32 division of the two bf16 values, RNE to bf16)
//   — bit-exact with hy41_ref.fp8_rows (transformers #50903 _fp8_round_trip); q [n][96] and s [n] in separate arrays
//   (a row's 96 B stay 32-B aligned), 98 B a row.
// Lookup (one layer, one rank; warp per (token, head)): x_i = the row of the bucket read as fp32 (bf16: the value; fp8:
//   fp32(q_i) · fp32(s), one multiply — vLLM's FP8 table read), 0 where the bucket is not in this rank's rows (hash
//   −1: the caller masks the token); Σx² lane l over i = l, l+32, l+64 (fmaf chain from 0) and the warp xor fold;
//   X[t, 96j + i] = bf16((x · rsqrtf(Σx² / 96 + eps32)) · head_norm[j][i]), j = head − 8r.
// Update (replicated; one 384-thread CTA a token, thread i owns h = 8i … 8i+7; sums: chain over v from 0, warp xor
//   fold, warps 0 … 11 in order; Σx² chains use fmaf, the dot sums plain adds of the bf16 products):
//   kn = bf16((k_c · rsqrtf(Σk²/3072 + eps32)) · norm_key_c), qn likewise from R_c with norm_query_c
//   d = bf16(Σ bf16(kn · qn)); d = bf16(d · fp32(1/√3072)); mag = bf16(sqrtf(max(|d|, 1e-6))); g = bf16(σ(sign(d)·mag))
//   sig = (gamma · v) · rsqrtf(Σv²/3072 + eps32)  (fp32, not rounded); upd = bf16((g + per_hc_scale_c) · sig)
//   R_c = bf16(R_c + upd) if any of the token's 16 buckets ≥ 0, else unchanged.   σ(x) = 1 / (1 + expf(−x)).
//   The weights are BF16 as stored (norm_key / norm_query / unified_per_hc_scales hold values below fp16's range, bf16
//   subnormals among them: read exactly, no flush); HY4's fp16-weight instance of the same kernel stays for the tests.
#pragma once
#include <string>

#include "core/common.h"

namespace hy41 {

constexpr int kEngramProjN = 5 * kHidden;     // 15360 (key 0..3 ‖ value): the caller's projection width
constexpr int kEngramRankK = 8 * kEngramDim;  // 768 input columns a rank
constexpr int kEngramRowB = kEngramDim * 2;   // 192 B: a stored (bf16) row

// ---- embedding ----
// table bf16 [V, 3072] (device, rows 16-B aligned; replicated, as stored); ids int32 [T] in [0, V) → R bf16 [T, 4, 3072]
void embed(const bf16* table, const int* ids, int T, bf16* R, cudaStream_t s);

// ---- hash ----
struct EngramHash {
  int* token_map = nullptr;  // device int32 [V] (lookup_table padded with lookup[pad])
  int64_t* par = nullptr;    // device int64: mult [4][3], prime [4][16], off [4][16]
  int pad_c = 0;             // token_map[pad]
};
// lookup int32 [n_lookup] (n_lookup ≤ V; the ids from n_lookup to V get lookup[pad]); mult / prime / off per layer
EngramHash engram_hash_make(const int32_t* lookup, const int64_t (*mult)[3], const int64_t (*prime)[16],
                            const int64_t (*off)[16], int n_lookup = kVocab);
void engram_hash_free(EngramHash& h);
// ids [T] int32; starts [nreq + 1] (row offsets of each request in the batch); look [nreq, 2]; out int32 [4, T, 16]
// (global row ids = bucket + head offset, −1 for a token that gets no update)
void engram_hash(const EngramHash& h, const int* ids, int T, const int* starts, int nreq, const int* look, int* out,
                 cudaStream_t s);

// ---- table (one layer, this rank's 8 heads) ----
enum EngramForm : int { kEngramBf16 = 0, kEngramFp8 = 1 };
struct EngramTable {
  int form = kEngramFp8;
  const void* rows = nullptr;      // device-visible: bf16 [n][96] (form bf16) or e4m3 [n][96] (form fp8)
  const bf16* scale = nullptr;     // form fp8: bf16 [n], one per row
  int64_t row0 = 0, row1 = 0;      // global rows this rank holds (n = row1 − row0)
  void* alloc = nullptr;           // what to free
  double load_s = 0;               // wall time of the read (+ conversion)
  bool direct = false;             // read with O_DIRECT (no page cache)
};
// Rows [row0, row1) of the BF16 table whose row 0 starts at byte `data_off` (even) of `path` (the checkpoint shard as
// the engine sees it), streamed in pieces of whole rows on 8 threads through pinned staging buffers (~30 MiB each,
// ~240 MiB in all) into cudaMallocManaged memory (preferred location + accessed by this GPU: random row gathers from
// large cudaMalloc buffers hit GB10's address-translation cliff); form fp8 converts each piece on the GPU straight from
// its staging buffer. Reads: local pread with O_DIRECT (4 KiB-widened spans; buffered pread + POSIX_FADV_DONTNEED when
// the file system refuses it), or — core/weights.h weights_from_link() (no checkpoint on this node) — weights_read over
// the link, in the same pieces.
EngramTable engram_table_load(const std::string& path, uint64_t data_off, int64_t row0, int64_t row1, int form);
void engram_table_free(EngramTable& t);
// tests only: rows a load piece (0 = the default, 163,840 rows = 30 MiB)
void engram_table_piece_rows(int64_t rows);

// head_norm bf16 [8][96] (this rank's heads' lookup_per_head_norms, device); hashes int32 [T, 16] (this layer);
// X bf16 [T, 768]
void engram_lookup(const EngramTable& tab, const bf16* head_norm, const int* hashes, int rank, int T, bf16* X,
                   cudaStream_t s);

// ---- gated update ----
struct EngramGate {
  bf16 *nk = nullptr, *nq = nullptr, *bs = nullptr, *gamma = nullptr;  // norm_key, norm_query, unified_per_hc_scales
};                                                                      // [4, 3072] each; unified_pre_gamma [3072]
EngramGate engram_gate_make(const uint16_t* nk, const uint16_t* nq, const uint16_t* bs, const uint16_t* gamma);  // host bf16 bits
void engram_gate_free(EngramGate& g);
// R bf16 [T, 4, 3072] in place; P bf16 [T, 15360] (all-reduced); hashes int32 [T, 16] (this layer)
void engram_update(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, int T, cudaStream_t s);
// P2802 engram_post: the previous FFN's iHC post step (R'_c = bf16(fmaf(post[t][c], y[t], R_c)), ihc_post's operations)
// on the rows as engram_update loads them, then the update — one read and write of R instead of two: the same bits
void engram_update_post(const EngramGate& g, bf16* R, const bf16* P, const int* hashes, const bf16* y,
                        const float* post, int T, cudaStream_t s);
// tests only: HY4's fp16-weight instance of the same kernel (nk, nq, bs fp16 [4, 3072], gamma bf16 [3072], device)
void engram_update_fp16(const half* nk, const half* nq, const half* bs, const bf16* gamma, bf16* R, const bf16* P,
                        const int* hashes, int T, cudaStream_t s);

}  // namespace hy41
