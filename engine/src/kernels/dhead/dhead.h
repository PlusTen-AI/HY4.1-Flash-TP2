// dhead.h — DFly2.1 drafting kernels (model/dfly.cc; math: dfly21.md §1, vLLM c5b74da hy_v4/nvidia/dfly.py,
// common/dfly_speculator.py): the block's key lists, the logit correction's slot scale and logit add, the confidence
// head, the drawn drafts' q rows, the drafter's INT4 linears (the common gemm_i4 dense form behind host calls — its
// kernels live in a .cuh) and the load-time RTN conversion of the drafter's FP8-block / BF16 linears to INT4.
// Every output element is one fixed chain of operations on its own inputs (the confidence head: one fixed fp32 order a
// row): deterministic and batch-invariant.
#pragma once
#include <cstdint>

#include "core/common.h"

namespace PLUS_NS {

// DFly2.1's shape (the checkpoint's config.json dfly_*): 5 layers over target layers 25 / 29 / 33 / 37 / 41, a block of
// kDfQ rows (sample_from_anchor: row j predicts draft j + 1; kDfQ = the logit correction's slot_scale entries = the
// drafts a round at most), key lists of the target's top-2048 + the block's causal rows (vLLM: round_up(2048 + Q, 128))
constexpr int kDfLayers = 5, kDfQ = 7, kDfSel = 2048, kDfLd = 2176, kDfInter = 9216;
constexpr int kDfTarget[kDfLayers] = {25, 29, 33, 37, 41};
constexpr int kLcRank = 128, kLcInter = 3072, kConfIn = 3072 + kLcRank;

// Key lists of B blocks of Q rows: row Q·b + j = the source row's selection of draft layer `layer` (sel + (slot[b]·nsel +
// layer)·kDfSel; entries ≥ anchor[b] → −1: vLLM keeps i < anchor) then anchor[b] + i for i ≤ j, −1 up to ld (ld ≥
// kDfSel + Q). slot, anchor: device [B]
void dhead_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int Q, int* list,
                 int ld, cudaStream_t s);

// P3216 dfly_fuse2: dhead_lists of layers 0 … nl − 1 in one launch (layer l's lists at list + l · B·Q · ld)
void dhead_lists_all(const int* sel, int nsel, int nl, const int* slot, const int* anchor, int B, int Q, int* list,
                     int ld, cudaStream_t s);
// P3216: kernels/misc gate_add's op on rows 0, 1, 2 of M blocks (row j of block m at x + j·n + m·ldx, gate g_j, f
// row m) in one launch — the same bits as the three gate_add calls
void dhead_gate_add3(bf16* x, long ldx, const bf16* g0, const bf16* g1, const bf16* g2, const bf16* f, long ldf, int M,
                     int n, cudaStream_t s);

// y[i] = bf16(x[i] · scale[0]) (fp32 product, one rounding: torch bf16 `low * slot_scale[s]`); scale: device bf16
void dhead_scale(const bf16* x, size_t n, const bf16* scale, bf16* y, cudaStream_t s);

// out[b·ldo + v] = fp32(bf16(L[b·V + v] + D[b·V + v])) (bf16 + bf16 → one rounding: torch `logits + delta`, both bf16;
// the corrected bf16 logit widened exactly). V % 4 == 0, ldo % 4 == 0
void dhead_lcadd(const bf16* L, const bf16* D, int B, int V, float* out, long ldo, cudaStream_t s);

// The confidence head on [H_s ; low_s] (vLLM HYV4DFlyConfidenceHead with lc: nn.Linear(3200, 1) in bf16): out[r] =
// fp32(bf16(Σ_i x_i · w_i + bias)) with x = [H row hrow[r] (kHidden… 3072) ; low row r (kLcRank)] — the products and sums
// fp32 in one fixed order (lane l: i = l, l + 32, … as an fma chain; then a xor tree over the warp), the bias added in
// fp32, one rounding (cuBLAS' bias epilogue). A logit: σ is the reader's. hrow: device [R]; w [kConfIn], bias [1] bf16
void dhead_conf(const bf16* H, const int* hrow, const bf16* low, const bf16* w, const bf16* bias, int R, float* out,
                cudaStream_t s);

// Drawn drafts: qs[(slot[b] · nd + step) · V …] = lg[b · V …] for b < B (a drafting step's fp32 rows into each slot's q
// rows, kept until that slot's verify; a plain copy). V % 4 == 0, 16-B aligned rows; slot: device [B]
void dhead_qrows(const float* lg, int B, int V, const int* slot, int step, int nd, float* qs, cudaStream_t s);

// ---- INT4 g128 W4A8 linears: kernels/gemm/gemm_i4.cuh (the official W4A8 arithmetic of kernels/expert/fmt_int4_a8.cuh
// on a dense matrix; per-token FP8 activations over the call's K) behind host calls -----------------------------------
struct DLin {
  int n = 0, k = 0, npairs = 0, nsc = 0;
  uint8_t* w = nullptr;  // device, gemm_i4's packed form
};
// codes [n][k/2] (offset binary u = q + 8, the even k in the low nibble), scales bf16 bits [n][k/128] — device; the
// sources may be freed after s reaches the pack. n % 32 == 0, k % 128 == 0
DLin dlin_make(const uint8_t* codes, const uint16_t* scales, int n, int k, cudaStream_t s);
void dlin_free(DLin& L);
// x bf16 [M][ldx] (first k) → q [M][ldq] e4m3, sc [M] (the official per-token rule); pdl (P3212): a copy of the same
// kernel with a PDL trigger at entry (a programmatic dependent GEMM behind it requests its weights) — the same bytes
void dlin_act(const bf16* x, int ldx, int M, int k, uint8_t* q, int ldq, float* sc, cudaStream_t s, bool pdl = false);
// P3211 dfly_actq — producers that quantize their output rows by dlin_act's rule (the bytes of producer + dlin_act; a
// PDL trigger at entry): silu(g) ⊙ u of M rows of n (kernels/misc silu_mul's ops) → q [M][ldq], qs [M] only (the bf16
// product is not stored); y = bf16(x · scale[0]) of B rows of n ≤ 256 (dhead_scale's op) → y and q / qs
void dhead_silu_q8(const bf16* g, const bf16* u, int M, int n, uint8_t* q, int ldq, float* qs, cudaStream_t s);
void dhead_scale_q8(const bf16* x, int B, int n, const bf16* scale, bf16* y, uint8_t* q, int ldq, float* qs,
                    cudaStream_t s);
// y [M][ldy] bf16 = bf16(acc · s_tok) — the decode kind for M ≤ 128, else the prefill kind (bitwise the same per row);
// dec2 (P3210 dfly_i4dec, M ≤ 128): gemm_i4's small-M schedule (gemm_dec2, its rule) — the decode kind's bits; pdl
// (P3212 dfly_pdl, with dec2, above 16 rows): a programmatic dependent launch (weights before griddepcontrol.wait)
void dlin_gemm(const DLin& L, const uint8_t* q, const float* sc, int ldq, int M, bf16* y, int ldy, cudaStream_t s,
               bool dec2 = false, bool pdl = false);
// two linears of one k on one activation (the MLP's and the correction's gate and up): with dec2 at M ≤ 128 one launch
// (their pairs one grid), else dlin_gemm each — the same bits either way
void dlin_gemm2(const DLin& A, const DLin& B, const uint8_t* q, const float* sc, int ldq, int M, bf16* ya, int lda,
                bf16* yb, int ldb, cudaStream_t s, bool dec2, bool pdl = false);
// two linears on their own activations (any k each — q_b on c_q, the attention gate on the layer input, P3215): with
// dec2 at M ≤ 128 one launch (dec2 / dec3 on both matrices' pairs), else dlin_gemm each — the same bits either way
void dlin_gemm2x(const DLin& A, const uint8_t* qa, const float* sa, int ldqa, const DLin& B, const uint8_t* qb,
                 const float* sb, int ldqb, int M, bf16* ya, int lda, bf16* yb, int ldb, cudaStream_t s, bool dec2,
                 bool pdl = false);
// tests (P3210): one schedule — S < 0: the decode kind (B, if any, a second call), else dec2 with split S, depth D and
// NT token tiles a CTA (gemm_i4 Dec2; 0: the rule's)
void dlin_gemm_at(const DLin& A, const DLin* B, const uint8_t* q, const float* sc, int ldq, int M, bf16* ya, int lda,
                  bf16* yb, int ldb, int S, int D, int NT, cudaStream_t s, bool pdl = false);
// rows [r0, r0 + n) of L (pairs of 32 rows: r0, n multiples of 32) as a DLin of its own — the same packed bytes (a
// view: never dlin_free'd)
DLin dlin_rows(const DLin& L, int r0, int n);

// P3217 dfly_lclocal — one logit-correction step's tail over the whole vocabulary on one rank, in one launch: low =
// bf16(lowp · scale[0]) of B rows of kLcRank (k_scale_q8's op; stored to low by CTA 0: the confidence head's input),
// its per-token FP8 rows (dlin_act's rule, in each CTA's shared memory), D = out_proj(low) — lco's W4A8 decode chain
// (fmt_int4_a8 pair_chain's operations: the bits of every gemm_i4 schedule), bf16 — then out[b·ldo + v] =
// fp32(bf16(L[b·ldl + v] + D)) (dhead_lcadd's op) for v < lco.n, and (qs non-null) the same value at qs[(slot[b]·nd +
// step)·lco.n + v] (dhead_qrows' copy). The bytes of dhead_scale_q8 + dlin_gemm + dhead_lcadd + dhead_qrows on full
// rows; pdl: a programmatic dependent (each CTA's weights requested before griddepcontrol.wait). lco.k == kLcRank,
// B ≤ 64
void dhead_lco(const bf16* lowp, int B, const bf16* scale, bf16* low, const DLin& lco, const bf16* L, long ldl,
               float* out, long ldo, const int* slot, int step, int nd, float* qs, cudaStream_t s, bool pdl = false);

// ---- load: RTN INT4 g128 symmetric of the drafter's linears (host; our 4-bit drafter rule — drafts never change the
// output). Per row, per 128-k group of the source values w (exact in fp32): s = bf16_rn(amax / 7.5) (compressed-tensors'
// symmetric rule: amax over (q_max − q_min) / 2), q = clamp(rint(w / fp32(s)), −8, 7) (IEEE division, ties to even);
// amax 0 → s 0, q 0. Codes / scales as dlin_make takes them. threads ≤ 0: load_threads()-like (hardware, ≤ 16).
// fp8: e4m3 bytes [n][k] + its 128 × 128 block scales bf16 bits [⌈n/128⌉][k/128] (w = e4m3 · scale, exact in fp32)
void dhead_rtn_fp8(const uint8_t* w, const uint16_t* bs, int n, int k, uint8_t* codes, uint16_t* sc, int threads = 0);
// bf16: values [n][k]
void dhead_rtn_bf16(const uint16_t* w, int n, int k, uint8_t* codes, uint16_t* sc, int threads = 0);

}  // namespace PLUS_NS
