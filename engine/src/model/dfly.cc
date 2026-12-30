// dfly.cc — DFly2.1 speculative decoding of Hy4.1 flash (contract: model.h's DFly section; math: docs/model.md, the
// run record results/runs/2026-12-25-hy41/dfly21.md; vLLM main c5b74da hy_v4/nvidia/dfly.py + common/dfly_speculator.py;
// the reference tools/ref/dfly21_ref.py).
//
// One drafting (per sequence; vLLM sample_from_anchor): the block of kDfQ = 7 rows [bonus, mask × 6] at anchor … anchor
// + 6 (anchor = the bonus token's position) → the target's embedding rows → fuse012 (f = eh_proj([RMS_enorm(E_0) ;
// RMS_hnorm(h_src)]), E_j = bf16(E_j + bf16(gate_j · f)) for j = 0, 1, 2; h_src = the target's final hidden of the row
// that produced the bonus) → 5 plain pre-norm layers (iHC off): MLA over the target layer 25 / 29 / 33 / 37 / 41's
// position-split DSA cache at that layer's IndexPool selection of the source row (entries < anchor) plus the block's own
// causal rows (written into the target's cache at anchor + j: the next verify overwrites them), σ(linear_gate) ⊙ MLA →
// o_proj → post_proj_norm, dense SwiGLU 9216 → final_norm → H. Row s of the block predicts draft s + 1: the private
// head's logits L_s on H_s (one GEMM over the 7 · B rows, bf16, this rank's vocabulary half), then 7 sequential logit
// corrections — z = [RMS_hidden(H_s) ; RMS_embed(embed(prev_s))] (prev_0 = the bonus, then the drafts), low_s =
// bf16(down(silu(gate z) ⊙ up z) · slot_scale[s]), L'_s = bf16(L_s + out_proj(low_s)) — and the draft: argmax of L'_s
// (greedy, the official default) or, P3201 prob_draft (the official `probabilistic` option), a draw from softmax(L'_s /
// T) at the sequence's temperature only (no truncation: vLLM's draft draw), its fp32 q rows kept for the accept.
// Confidence (the checkpoint's head WITH its LC input, dfly21.md §1): conf_s = proj([H_s ; low_s]) + bias (a logit,
// SpecSeq::conf) — it reads drafts < s only (low_s depends on prev_s), so a verify length chosen from conf_0 … conf_s
// is a stopping time of the drafts.
// Verification: one target step over [last, d_0 … d_{k−1}] (core/spec.h: standard speculative sampling — greedy drafts
// with one-hot q, drawn drafts with their q rows; P016 per the template). How many drafts a round verifies (rules ①–③,
// docs/claude/new-engine.md): target().lengths — capped at 7 and, for a greedy sequence, at cap − 1; with a round cost
// table (spec_round_cost: ms of a round of B sequences and R verify rows) the round's rows are added one at a time,
// each the largest next value Π_{i ≤ j} σ(conf_i) of any sequence, while it raises expected tokens / ms(B, R); without
// one each sequence verifies draft j while Π_{i ≤ j} σ(conf_i) ≥ XX_DFLY_GATE (0.25: HY4's P803 value). The same rule
// at every temperature (②); the tokens are the target's whatever the lengths.
//
// Formats (design-table.md B: drafter weights 4-bit — drafts never change the output): q_a ‖ kv_a and kv_b BF16 as
// stored (the common bf16 linear; kv_b absorbed into W_UK / W_UV), q_b / linear_gate / o_proj / MLP gate, up, down, the
// fusion's eh_proj and the private lm_head converted at load to INT4 g128 symmetric (RTN, kernels/dhead dhead_rtn_*:
// s = bf16(amax / 7.5), q = clamp(rint(w / s), −8, 7) of the FP8-block weights dequantized exactly, or of the BF16
// values) and run W4A8 (common kernels/gemm/gemm_i4.cuh: per-token FP8 activations over the call's K, bf16 out); the
// logit correction's gate / up / down / out_proj are INT4 W4A8 in the checkpoint (as stored), the same kernels. P3210
// dfly_i4dec: gemm_i4's small-M schedule (gemm_dec2 — each super-chunk once for all the call's token tiles, K split
// over warps at ≤ 16 rows, dec3 above; the MLP's and the correction's gate + up one launch each) — the decode kind's
// bits. P751 draft_graph: a drafting's device work as one CUDA graph per (B, drawn rows, patches). P3214 dfly_prepq:
// attn_prep quantizes q_b's input rows. P3215 dfly_qbgate (with P3210, P3211): q_b and the attention gate (two
// activations) in one launch. P3216 dfly_fuse2 (with P3211): the fusion's and every correction's input norms + their
// FP8 rows one kernel each, the 3 gated adds one, every layer's key lists at the start, post_proj_norm + residual +
// post_attention_layernorm + the MLP's FP8 rows one — the same bits, 45 launches fewer a drafting.
// P3211 dfly_actq: the input norm, the post-attention norm, the SiLU products and the slot scale quantize their
// output rows themselves (the gate's, the MLP's, the downs', out_proj's inputs) — dlin_act's bytes, 29 launches fewer a
// drafting. P3212 dfly_pdl (with P3210): the INT4 GEMMs as programmatic dependents, their weights requested before
// griddepcontrol.wait, the activation producers triggering at entry — launches only.
// P3217 dfly_lclocal (with P3211): each correction's tail on the whole vocabulary on each rank — the head's bf16 logit
// halves gathered a step ahead, out_proj whole, one kernel (dhead_lco) for scale + out_proj + bf16(L + D) + the q rows,
// the draw on the local full row: no per-step fp32 row all-gather. P3218 dfly_fuse3 (with P3216): the last layer's
// final norm + the head front one kernel (rmsnorm_head_q8), merge2 + W_UV one (attn_out_merge, ≤ 16 rows). Same bits.
// P3219 dfly_l2pf: the weights read next prefetched into L2 on a side stream (core/step.h L2Prefetch) right before each
// layer's attention core and each all-reduce, joined at the drafting's end. Loads only: same bits.
// P3240 dfly_lcmid (with P3211, ≤ 16 sequences): a correction step's SiLU, FP8 rows and down one launch. P3241
// dfly_lcfront (with P3216 and P3210, one sequence): its input rows made inside its gate + up launch. P3242 dfly_lcl2
// (with P3217): the loop's weights evict_last in L2 (out_proj; gate / up with P3241), its rows evict_first, the lines
// back to normal after the loop. Same bits. P3243 dfly_qkvsplit / P3244 dfly_qsplit / P3245 dfly_ehsplit (TP2): the
// replicated q_a ‖ kv_a (rows 800 + 800), q_b + W_UK (heads 16 + 16) and eh_proj (rows 1536 + 1536) split, each part
// all-gathered as whole rows (bf16: the values themselves; each output the same chain): same bits. P3247 dfly_lcpk (with
// P3217, P3216, P3210, ≤ 4 sequences, not while stages synchronize): each correction step's tail, its draw and the next
// step's front up to the all-reduce as one persistent launch (dhead_lcpk: grid barriers between the phases). P3246
// dfly_mlppk (with P3216, P3211, P3210, ≤ 8 rows): each layer's post-attention norms and MLP up to its all-reduce as one
// persistent launch (dhead_mlppk). Same bits.
// TP2 = vLLM TP2's layout: q_a ‖ kv_a, q_b, eh_proj, the norms, the confidence head replicated; kv_b all heads (W_UK of
// 32, W_UV of this rank's 16); linear_gate rows of this rank's 16 heads, o_proj their input columns (bf16 partials →
// all-reduce); MLP gate / up rows 4608 + 4608, down input columns (all-reduce); lm_head and LC out_proj by vocabulary
// (60,416 a rank; logits all-gathered — P3217: the head's, and out_proj whole on each rank); LC gate / up rows 1536 +
// 1536, down input columns (bf16 partials → all-reduce: the down's token scale over the rank's 1536). Every DFly tensor
// is read whole (Weights::raw) and sliced here: the tensor table only has to list them.
//
// Engine members this file reads (the target's, as HY4's): c_, s_, comm_, w_, hist_, toks_, src_h_ / src_sel_ /
// src_pos_ (the draft sources), dkv_ / drows_ / dsa_of_ (DSA caches), emb_ (bf16 [kVocab][kHidden]), lg_ / last_rows_,
// verify_, kt_keep_ / kt_st_ / ic_ (P168 long copy rounds), kv_ensure, step, keep_source; kernels attn_* (kernels/attn),
// rmsnorm (kernels/ihc), exact_p().
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "core/log.h"
#include "kernels/attn/attn.h"
#include "kernels/dhead/dhead.h"
#include "kernels/ihc/ihc.h"  // rmsnorm
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "kernels/sample/sample.h"
#include "model/dfly_len.h"
#include "model/layer.h"
#include "model/model.h"
#include "model/patches.h"

namespace PLUS_NS {

#define CHK(what) chk_stage(s_, what, 2048 + __LINE__)  // (model.cc: its lines; core/program: kStageProg + — stage.h)

namespace {
constexpr int kMlpR = kDfInter / 2;     // MLP intermediate a rank
constexpr int kLcR = kLcInter / 2;      // LC intermediate a rank
constexpr int kQkv = kQLora + kKvRow;   // q_a ‖ kv_a outputs (1600)
constexpr int kHq = 32, kHo = 16;       // heads attended a rank (all, position split) / heads after the merge

// the no-table gate on Π σ(conf) (XX_DFLY_GATE, read at dfly_init)
float env_gate() {
  const char* e = std::getenv(PLUS_ENV("DFLY_GATE"));
  return e && *e ? float(std::atof(e)) : 0.25f;
}

uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }

// P3219 dfly_l2pf: a weight's bytes as its decode kernel reads them (layer.cc mat's for a Lin; a DLin's packed
// super-chunks: npairs · nsc · 2112 B from w; W_UK / W_UV hi and lo)
void pf_add(std::vector<L2Range>& v, const Lin& l) {
  if (l.pk) v.push_back(L2Range{l.pk, size_t(l.npad / 16) * (l.k / 32) * 768});
  else if (l.w) v.push_back(L2Range{l.w, size_t(l.npad) * l.k * 2});
}
void pf_add(std::vector<L2Range>& v, const DLin& l) {
  if (l.w) v.push_back(L2Range{l.w, size_t(l.npairs) * l.nsc * 2112});
}
void pf_uk(std::vector<L2Range>& v, const AttnWkvb& u) {
  if (u.uk12.lo && patch::on(patch::attn_kvb12)) {  // P2023: the 12-bit copy the absorb reads
    v.push_back(L2Range{u.uk12.lo, size_t(u.heads) * (kKvLora / 64) * (kNope / 64) * 6144});
    return;
  }
  const size_t n = size_t(u.heads) * kKvLora * kNope * 2;
  if (u.uk_hi) v.push_back(L2Range{u.uk_hi, n});
  if (u.uk_lo) v.push_back(L2Range{u.uk_lo, n});
}
void pf_uv(std::vector<L2Range>& v, const AttnWkvb& u) {
  if (u.uv12.lo && patch::on(patch::attn_uv12)) {  // P2060: the 12-bit copy attn_out / attn_out_merge read
    v.push_back(L2Range{u.uv12.lo, size_t(u.heads) * (kVDim / 64) * (kKvLora / 64) * 6144});
    return;
  }
  const size_t n = size_t(u.heads) * kVDim * kKvLora * 2;
  if (u.uv_hi) v.push_back(L2Range{u.uv_hi, n});
  if (u.uv_lo) v.push_back(L2Range{u.uv_lo, n});
}
}  // namespace

struct DflyLayer {
  bf16 *in_ln = nullptr, *post_ln = nullptr, *qan = nullptr, *kvan = nullptr, *ppn = nullptr;
  float* sink = nullptr;  // [32] (bf16 in the checkpoint, widened exactly: vLLM's fp32 sink)
  Lin qkva;               // q_a ‖ kv_a, BF16 [1600, 3072]
  Lin qkvh;               // P3243: this rank's 800 of those rows (rows 800·rank …; qkva's K split: the same chains)
  AttnWkvb uk, uv;        // kv_b: W_UK of all 32 heads, W_UV of this rank's 16
  AttnWkvb ukh;           // P3244: W_UK of this rank's 16 heads (a view of uk)
  DLin qb, gate, o, mg, mu, md;
  DLin qbh;               // P3244: q_b's rows of this rank's 16 heads (a view of qb)
};

struct Engine::Dfly {
  DflyLayer L[kDfLayers];
  DLin eh, head, lcg, lcu, lcd, lco;
  DLin lcoF;  // the LC out_proj whole (every vocabulary row; P3217) — lco is this rank's half of it (dlin_rows: a view)
  DLin ehh;   // P3245: eh_proj's rows 1536·rank … (a view of eh)
  bf16 *enorm = nullptr, *hnorm = nullptr, *fnorm = nullptr, *lch = nullptr, *lce = nullptr;
  bf16 *g0 = nullptr, *g1 = nullptr, *g2 = nullptr, *sscale = nullptr, *cw = nullptr, *cb = nullptr;
  std::vector<void*> own;  // device allocations (freed with the drafter)
  size_t wbytes = 0;       // the drafter's device weight bytes (log)
  // drafting buffers (MD = kDfQ · slots rows; S = slots)
  bf16 *E, *X1, *X2, *A, *Y, *D, *H, *qkv, *cq, *q, *q576, *o, *g, *y, *zb, *mg, *mu, *ma;
  bf16 *hs, *zt, *z0, *fz, *Hs, *zh, *Lh, *eb, *z, *lg_g, *lg_u, *lg_a, *lowp, *low, *Dd;
  bf16* Lf;  // P3217: the head's logits of both ranks, [MD][kVocab] (each step's rows gathered from Lh)
  bf16 *qkvh, *q576h, *fzh;  // P3243 / P3244 / P3245: this rank's parts before their all-gathers
  float *part, *recv, *qsc, *qscg, *lgh, *dlg, *prob, *conf;
  uint8_t *q8, *q8g;  // the INT4 linears' e4m3 rows; q8g: the attention gate's (P3211: from the layer's input norm)
  void* aws;
  AttnRow* arow;
  int *tok, *slot, *anchor, *r0, *hrow, *list, *bonus, *drafts;
  float *temp0, *topp1, *p_temp, *p_topp, *p_minp;
  int *topk0, *p_topk;
  uint64_t *seed0, *ctr0, *p_seed, *p_ctr;
  bf16* tail_snap;  // P168 long copies: each long sequence's IndexPool tail rings before the step [slots][12][16][128]
  int last_B = 0;
  float gate = 0.25f;           // the no-table gate (XX_DFLY_GATE)
  DfCalib cal;                  // spec_calib: the confidence's calibration (empty: the identity)
  std::vector<float> rcost;     // spec_round_cost: [B][rmax + 1] ms (rank 0's on both ranks)
  int rmax = 0;
  GraphCache graphs;            // P751 draft_graph: one graph per (B, drawn rows, patches)
  // P3219 dfly_l2pf: the side stream (forked from s_ at each window, joined once at the drafting's end) and its windows
  // (MiB): 0 the attention core, 1 the o_proj all-reduce, 2 the MLP all-reduce, 3 a correction's all-reduce; delay µs,
  // GB/s (HY41_DFLY_L2PF)
  Sides sd;
  cudaStream_t pfs = nullptr;
  L2Prefetch l2;
};

void Engine::dfly_delete(Dfly* d) {
  if (!d) return;
  for (DflyLayer& y : d->L) {
    lin_free(y.qkva), lin_free(y.qkvh);
    for (DLin* m : {&y.qb, &y.gate, &y.o, &y.mg, &y.mu, &y.md}) dlin_free(*m);
  }
  for (DLin* m : {&d->eh, &d->head, &d->lcg, &d->lcu, &d->lcd, &d->lcoF}) dlin_free(*m);  // (lco: a view of lcoF)
  for (void* p : d->own)
    if (p) cudaFree(p);
  d->l2.destroy(), d->sd.destroy();
  if (d->pfs) cudaStreamDestroy(d->pfs);
  delete d;
}

void Engine::dfly_init() {
  if (dfl_) return;
  Dfly* d = new Dfly();
  dfl_.reset(d);
  const std::string P = "model.dfly_layers.";
  const int rk = c_.rank;
  auto dalloc = [&](size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
    CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(bytes, 16)));
    d->own.push_back(p);
    return p;
  };
  auto upload = [&](const void* src, size_t bytes) {
    void* p = dalloc(bytes);
    CUDA_CHECK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice));
    d->wbytes += bytes;
    return p;
  };
  // a whole tensor, its dtype and shape checked
  auto raw = [&](const std::string& name, const char* dtype, std::vector<int64_t> shape) {
    if (!w_->has(name)) qlog::fail("dfly", "no tensor %s in the table", name.c_str());
    const TensorInfo& t = w_->info(name);
    if (t.dtype != dtype || t.shape != shape) qlog::fail("dfly", "%s: %s, want %s", name.c_str(), t.dtype.c_str(), dtype);
    return w_->raw(name);
  };
  auto vec = [&](const std::string& name, int n) {
    const auto b = raw(name, "BF16", {n});
    return static_cast<bf16*>(upload(b.data(), b.size()));
  };
  // codes / scales (host, this rank's slice) → a DLin
  auto to_dlin = [&](const std::vector<uint8_t>& codes, const std::vector<uint16_t>& sc, int n, int k) {
    void *dc = nullptr, *ds = nullptr;
    CUDA_CHECK(cudaMalloc(&dc, codes.size()));
    CUDA_CHECK(cudaMalloc(&ds, sc.size() * 2));
    CUDA_CHECK(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    DLin L = dlin_make(static_cast<uint8_t*>(dc), static_cast<uint16_t*>(ds), n, k, s_);
    CUDA_CHECK(cudaStreamSynchronize(s_));
    cudaFree(dc), cudaFree(ds);
    d->wbytes += size_t(L.npairs) * L.nsc * 2112;
    return L;
  };
  // split: 0 replicated, 1 output rows (d0), 2 input columns (d1) — this rank's half
  auto part = [&](int N, int K, int split, int& n, int& k, int& r0, int& c0) {
    n = split == 1 ? N / 2 : N, k = split == 2 ? K / 2 : K;
    r0 = split == 1 ? rk * n : 0, c0 = split == 2 ? rk * k : 0;
  };
  // FP8 128×128-block linear [N, K] → INT4 (RTN of the exact dequantized values)
  auto fp8_i4 = [&](const std::string& p, int N, int K, int split) {
    const auto w = raw(p + ".weight", "F8_E4M3", {N, K});
    const int NB = cdiv(N, 128), KB = K / 128;
    const auto sb = raw(p + ".weight_scale", "BF16", {NB, KB});
    int n, k, r0, c0;
    part(N, K, split, n, k, r0, c0);
    if (r0 % 128 || c0 % 128 || k % 128 || n % 32) qlog::fail("dfly", "%s: slice %d×%d at %d,%d", p.c_str(), n, k, r0, c0);
    std::vector<uint8_t> ws(size_t(n) * k);
    for (int i = 0; i < n; i++) std::memcpy(ws.data() + size_t(i) * k, w.data() + size_t(r0 + i) * K + c0, k);
    const int nb = cdiv(n, 128), kb = k / 128;
    std::vector<uint16_t> ss(size_t(nb) * kb);
    for (int bi = 0; bi < nb; bi++)
      for (int bj = 0; bj < kb; bj++) ss[size_t(bi) * kb + bj] = rd16(sb.data() + 2 * (size_t(r0 / 128 + bi) * KB + c0 / 128 + bj));
    std::vector<uint8_t> codes(size_t(n) * k / 2);
    std::vector<uint16_t> sc(size_t(n) * (k / 128));
    dhead_rtn_fp8(ws.data(), ss.data(), n, k, codes.data(), sc.data());
    return to_dlin(codes, sc, n, k);
  };
  // BF16 linear [N, K] → INT4 (RTN)
  auto bf16_i4 = [&](const std::string& p, int N, int K, int split) {
    const auto w = raw(p + ".weight", "BF16", {N, K});
    int n, k, r0, c0;
    part(N, K, split, n, k, r0, c0);
    std::vector<uint16_t> ws(size_t(n) * k);
    for (int i = 0; i < n; i++) std::memcpy(ws.data() + size_t(i) * k, w.data() + (size_t(r0 + i) * K + c0) * 2, size_t(k) * 2);
    std::vector<uint8_t> codes(size_t(n) * k / 2);
    std::vector<uint16_t> sc(size_t(n) * (k / 128));
    dhead_rtn_bf16(ws.data(), n, k, codes.data(), sc.data());
    return to_dlin(codes, sc, n, k);
  };
  // INT4 g128 as stored (compressed-tensors pack-quantized: weight_packed I32 [N, K/8] = bytes [N, K/2], weight_scale
  // BF16 [N, K/128])
  auto i4_stored = [&](const std::string& p, int N, int K, int split) {
    const auto w = raw(p + ".weight_packed", "I32", {N, K / 8});
    const auto sb = raw(p + ".weight_scale", "BF16", {N, K / 128});
    int n, k, r0, c0;
    part(N, K, split, n, k, r0, c0);
    if (c0 % 128) qlog::fail("dfly", "%s: column slice at %d", p.c_str(), c0);
    std::vector<uint8_t> codes(size_t(n) * k / 2);
    std::vector<uint16_t> sc(size_t(n) * (k / 128));
    for (int i = 0; i < n; i++) {
      std::memcpy(codes.data() + size_t(i) * (k / 2), w.data() + size_t(r0 + i) * (K / 2) + c0 / 2, k / 2);
      std::memcpy(sc.data() + size_t(i) * (k / 128), sb.data() + (size_t(r0 + i) * (K / 128) + c0 / 128) * 2, (k / 128) * 2);
    }
    return to_dlin(codes, sc, n, k);
  };
  for (int l = 0; l < kDfLayers; l++) {
    DflyLayer& y = d->L[l];
    const std::string p = P + std::to_string(l) + ".", q = p + "self_attn.";
    y.in_ln = vec(p + "input_layernorm.weight", kHidden);
    y.post_ln = vec(p + "post_attention_layernorm.weight", kHidden);
    y.qan = vec(q + "q_a_layernorm.weight", kQLora);
    y.kvan = vec(q + "kv_a_layernorm.weight", kKvLora);
    y.ppn = vec(q + "post_proj_norm.weight", kHidden);
    {
      const auto sb = raw(q + "learnable_sink_param", "BF16", {kHq});
      std::vector<float> f(kHq);
      for (int h = 0; h < kHq; h++) {
        const uint32_t u = uint32_t(rd16(sb.data() + 2 * h)) << 16;
        std::memcpy(&f[h], &u, 4);
      }
      y.sink = static_cast<float*>(upload(f.data(), f.size() * 4));
    }
    {
      auto qa = raw(q + "q_a_proj.weight", "BF16", {kQLora, kHidden});
      const auto kva = raw(q + "kv_a_proj_with_mqa.weight", "BF16", {kKvRow, kHidden});
      qa.insert(qa.end(), kva.begin(), kva.end());  // [q_a ; kv_a] along N (vLLM's fused_qkv_a_proj)
      y.qkva = lin_make(WMat::BF16, kQkv, kHidden, qa.data(), nullptr);
      d->wbytes += qa.size();
      // P3243: this rank's half of the rows, at the whole matrix's K split (each output the same chain)
      y.qkvh = lin_make(WMat::BF16, kQkv / 2, kHidden, qa.data() + size_t(rk) * (kQkv / 2) * kHidden * 2, nullptr,
                        y.qkva.split);
      d->wbytes += qa.size() / 2;
    }
    {  // kv_b [32 · 448, 512] (per head W_UK 192 rows | W_UV 256 rows) → uk [32][512][192], uv [32][256][512]
      const auto kb = raw(q + "kv_b_proj.weight", "BF16", {int64_t(kHq) * 448, kKvLora});
      std::vector<uint16_t> uk(size_t(kHq) * kKvLora * kNope), uv(size_t(kHq) * kVDim * kKvLora);
      for (int h = 0; h < kHq; h++)
        for (int r = 0; r < 448; r++)
          for (int n = 0; n < kKvLora; n++) {
            const uint16_t v = rd16(kb.data() + 2 * ((size_t(h) * 448 + r) * kKvLora + n));
            if (r < kNope) uk[(size_t(h) * kKvLora + n) * kNope + r] = v;
            else uv[(size_t(h) * kVDim + (r - kNope)) * kKvLora + n] = v;
          }
      const bf16* duk = static_cast<bf16*>(upload(uk.data(), uk.size() * 2));
      const bf16* duv = static_cast<bf16*>(upload(uv.data(), uv.size() * 2));
      y.uk = AttnWkvb{};
      y.uk.uk_hi = duk, y.uk.uv_hi = duv, y.uk.heads = kHq;
      y.uv = y.uk;
      y.uv.uv_hi = duv + size_t(kHo) * rk * kVDim * kKvLora, y.uv.heads = kHo;
      const bool k12 = patch::on(patch::attn_kvb12), v12 = patch::on(patch::attn_uv12);
      if (k12 || v12) {  // P2023 / P2060: the 12-bit copies (W_UK of all heads, W_UV of this rank's) — the same bits
        std::function<void*(size_t)> af = [&](size_t n) { return dalloc(n); };
        AttnWkvb t;
        if (attn_wkvb_pack12_bf16(reinterpret_cast<const uint16_t*>(kb.data()), kHq, k12, kHo * rk, v12 ? kHo : 0, t,
                                  [](void* c, size_t n) { return (*static_cast<std::function<void*(size_t)>*>(c))(n); },
                                  &af))
          y.uk.uk12 = t.uk12, y.uv.uv12 = t.uv12;
      }
      y.ukh = y.uk;  // (P3244)
      y.ukh.uk_hi = duk + size_t(kHo) * rk * kKvLora * kNope, y.ukh.heads = kHo;
      if (y.uk.uk12.lo) y.ukh.uk12 = attn_w12_heads(y.uk.uk12, kHo * rk, kKvLora, kNope);  // (P2023 with P3244)
    }
    y.qb = fp8_i4(q + "q_b_proj", kHq * kQkDim, kQLora, 0);
    y.qbh = dlin_rows(y.qb, rk * kHo * kQkDim, kHo * kQkDim);  // (P3244)
    y.gate = fp8_i4(q + "linear_gate", kHq * kVDim, kHidden, 1);
    y.o = fp8_i4(q + "o_proj", kHidden, kHq * kVDim, 2);
    y.mg = fp8_i4(p + "mlp.gate_proj", kDfInter, kHidden, 1);
    y.mu = fp8_i4(p + "mlp.up_proj", kDfInter, kHidden, 1);
    y.md = fp8_i4(p + "mlp.down_proj", kHidden, kDfInter, 2);
  }
  d->eh = bf16_i4(P + "mtp_fusion.eh_proj", kHidden, 2 * kHidden, 0);
  d->ehh = dlin_rows(d->eh, rk * (kHidden / 2), kHidden / 2);  // (P3245)
  d->head = fp8_i4(P + "lm_head", kVocab, kHidden, 1);
  d->lcg = i4_stored(P + "logit_correction.gate_proj", kLcInter, 2 * kHidden, 1);
  d->lcu = i4_stored(P + "logit_correction.up_proj", kLcInter, 2 * kHidden, 1);
  d->lcd = i4_stored(P + "logit_correction.down_proj", kLcRank, kLcInter, 2);
  d->lcoF = i4_stored(P + "logit_correction.out_proj", kVocab, kLcRank, 0);  // whole (P3217); the base reads its half
  d->lco = dlin_rows(d->lcoF, rk * kVocabHalf, kVocabHalf);
  d->enorm = vec(P + "mtp_fusion.enorm.weight", kHidden);
  d->hnorm = vec(P + "mtp_fusion.hnorm.weight", kHidden);
  d->fnorm = vec(P + "final_norm.weight", kHidden);
  d->lch = vec(P + "logit_correction.hidden_norm.weight", kHidden);
  d->lce = vec(P + "logit_correction.embed_norm.weight", kHidden);
  d->g0 = vec(P + "mtp_fusion.gate", kHidden);
  d->g1 = vec(P + "mtp_fusion.gate1", kHidden);
  d->g2 = vec(P + "mtp_fusion.gate2", kHidden);
  d->sscale = vec(P + "logit_correction.slot_scale", kDfQ);
  {
    const auto w = raw(P + "confidence_head.proj.weight", "BF16", {1, kConfIn});
    const auto b = raw(P + "confidence_head.proj.bias", "BF16", {1});
    d->cw = static_cast<bf16*>(upload(w.data(), w.size()));
    d->cb = static_cast<bf16*>(upload(b.data(), b.size()));
  }
  w_->drop_cache();
  d->gate = env_gate();

  const int S = c_.slots, MD = kDfQ * S, LR = c_.logit_rows;
  auto bfb = [&](size_t n) { return static_cast<bf16*>(dalloc(n * 2)); };
  auto f32 = [&](size_t n) { return static_cast<float*>(dalloc(n * 4)); };
  auto i32 = [&](size_t n) { return static_cast<int*>(dalloc(n * 4)); };
  auto u64 = [&](size_t n) { return static_cast<uint64_t*>(dalloc(n * 8)); };
  for (bf16** b : {&d->E, &d->X1, &d->X2, &d->A, &d->Y, &d->D, &d->H, &d->zb}) *b = bfb(size_t(MD) * kHidden);
  d->qkv = bfb(size_t(MD) * kQkv), d->cq = bfb(size_t(MD) * kQLora), d->q = bfb(size_t(MD) * kHq * kQkDim);
  d->q576 = bfb(size_t(MD) * kHq * kKvRow), d->o = bfb(size_t(MD) * kHo * kKvLora);
  d->g = bfb(size_t(MD) * kHo * kVDim), d->y = bfb(size_t(MD) * kHo * kVDim);
  d->mg = bfb(size_t(MD) * kMlpR), d->mu = bfb(size_t(MD) * kMlpR), d->ma = bfb(size_t(MD) * kMlpR);
  d->hs = bfb(size_t(S) * kHidden), d->zt = bfb(size_t(S) * kHidden), d->z0 = bfb(size_t(S) * 2 * kHidden);
  d->fz = bfb(size_t(S) * kHidden), d->Hs = bfb(size_t(MD) * kHidden), d->zh = bfb(size_t(MD) * kHidden);
  d->Lh = bfb(size_t(MD) * kVocabHalf), d->eb = bfb(size_t(S) * kHidden), d->z = bfb(size_t(S) * 2 * kHidden);
  d->lg_g = bfb(size_t(S) * kLcR), d->lg_u = bfb(size_t(S) * kLcR), d->lg_a = bfb(size_t(S) * kLcR);
  d->lowp = bfb(size_t(S) * kLcRank), d->low = bfb(size_t(MD) * kLcRank), d->Dd = bfb(size_t(S) * kVocabHalf);
  d->part = f32(size_t(2) * MD * kAttnSlab), d->recv = f32(size_t(2) * MD * kAttnSlab);
  d->q8 = static_cast<uint8_t*>(dalloc(size_t(MD) * 2 * kHidden)), d->qsc = f32(MD);
  d->q8g = static_cast<uint8_t*>(dalloc(size_t(MD) * kHidden)), d->qscg = f32(MD);
  // attn_core's workspace, zeroed once (its counters return to zero after every call), sized at the longest list:
  // P2026 attn_mrow keeps its area at that offset whatever the call's list width
  d->aws = dalloc(attn_core_ws_bytes(MD, kHq, std::max(kDfLd, kAttnMaxList)));
  d->lgh = f32(size_t(S) * kVocabHalf), d->dlg = f32(size_t(MD) * kVocab), d->prob = f32(S), d->conf = f32(MD);
  d->Lf = bfb(size_t(MD) * kVocab);
  d->qkvh = bfb(size_t(MD) * (kQkv / 2)), d->q576h = bfb(size_t(MD) * kHo * kKvRow), d->fzh = bfb(size_t(S) * kHidden / 2);
  d->arow = static_cast<AttnRow*>(dalloc(size_t(MD) * sizeof(AttnRow)));
  d->tok = i32(MD), d->slot = i32(S), d->anchor = i32(S), d->r0 = i32(S), d->hrow = i32(MD);
  d->list = i32(size_t(kDfLayers) * MD * kDfLd), d->bonus = i32(S), d->drafts = i32(MD);
  d->temp0 = f32(S), d->topp1 = f32(S), d->topk0 = i32(S), d->seed0 = u64(S), d->ctr0 = u64(S);
  d->p_temp = f32(S), d->p_topp = f32(S), d->p_minp = f32(S), d->p_topk = i32(S), d->p_seed = u64(S);
  d->p_ctr = u64(MD);
  d->tail_snap = bfb(size_t(S) * 12 * kIdxRing * kIdxDim);
  {
    const std::vector<float> one(S, 1.f);
    CUDA_CHECK(cudaMemcpy(d->topp1, one.data(), S * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d->p_topp, one.data(), S * 4, cudaMemcpyHostToDevice));
  }
  spec_ = std::make_unique<Spec>(S, LR, kDfQ, kVocab, s_);  // the rounds: verify, accept (core/spec.h)
  spec_->agree = patch::on(patch::spec_agree);  // P816: rank 0's verify counts / drafts on every rank
  CUDA_CHECK(cudaStreamCreateWithFlags(&d->pfs, cudaStreamNonBlocking));  // P3219 (core/program's prefetch stream form)
  d->sd.init(s_, 0);
  d->l2.init(&d->sd, d->pfs, {12, 6, 10, 12, 3, 230});
  CUDA_CHECK(cudaDeviceSynchronize());
  qlog::ok("dfly", "rank%d · DFly2.1 drafter · 5 layers over target layers 25 … 41 · block %d · INT4 W4A8 (RTN of the "
           "FP8 / BF16 linears, LC as stored) · %.0f MB weights", rk, kDfQ, double(d->wbytes) / 1e6);
}

// ---- the draft forward ---------------------------------------------------------------------------------------------
void Engine::dfly_forward(const std::vector<SpecSeq*>& seqs) {
  Dfly& d = *dfl_;
  const int B = int(seqs.size()), Q = kDfQ, M = Q * B, R = Q * B, rk = c_.rank;
  // a drafting is a decode-kind step (model.cc step()): decode-bit kernels at any B (drafts batch-invariant)
  attn_dec_step(true);
  chk_begin(s_);
  // P3201 prob_draft: a sampling sequence's drafts drawn from softmax(L' / T) (else argmax)
  const bool pon = patch::on(patch::prob_draft);
  std::vector<char> pr(B);
  bool any = false;
  for (int b = 0; b < B; b++) pr[b] = pon && seqs[b]->temp > 0.f, any |= bool(pr[b]);
  std::vector<AttnRow> ar(M);
  std::vector<int> tok(M), sl(B), an(B), r0(B), hr(R), b0(B);
  for (int b = 0; b < B; b++) {
    const SpecSeq& q = *seqs[b];
    sl[b] = q.slot, an[b] = q.pos, r0[b] = Q * b, b0[b] = q.last;
    for (int j = 0; j < Q; j++) {
      tok[Q * b + j] = j ? kMask : q.last;
      ar[Q * b + j] = AttnRow{q.pos + j, q.slot, Q * b, q.pos, q.pos + Q - 1};
    }
    for (int s = 0; s < Q; s++) hr[s * B + b] = Q * b + s;  // step-major rows s·B + b ← block row Q·b + s
  }
  CUDA_CHECK(cudaMemcpyAsync(d.arow, ar.data(), M * sizeof(AttnRow), cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.tok, tok.data(), M * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.slot, sl.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.anchor, an.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.r0, r0.data(), B * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.hrow, hr.data(), R * 4, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(d.bonus, b0.data(), B * 4, cudaMemcpyHostToDevice, s_));
  Spec& sp = *spec_;
  if (any) {  // P3201: per row its temperature (0: argmax) and the draws' counters 2^63 | anchor · 8 | draft
    sp.qs_alloc();
    std::vector<float> t(B);
    std::vector<uint64_t> sd(B), ct(static_cast<size_t>(R));
    for (int b = 0; b < B; b++) {
      const SpecSeq& q = *seqs[b];
      t[b] = pr[b] ? q.temp : 0.f, sd[b] = q.seed;
      for (int s = 0; s < Q; s++) ct[size_t(s) * B + b] = 1ull << 63 | uint64_t(q.pos) << 3 | uint64_t(s);
    }
    CUDA_CHECK(cudaMemcpyAsync(d.p_temp, t.data(), B * 4, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_seed, sd.data(), B * 8, cudaMemcpyHostToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(d.p_ctr, ct.data(), ct.size() * 8, cudaMemcpyHostToDevice, s_));
  }
  for (int b = 0; b < B; b++)  // how each slot's drafts were drawn (the accept's q): temperature only
    sp.qd[sl[b]] = pr[b] ? Spec::QDraw{true, seqs[b]->temp, 1.f, 0.f, 0} : Spec::QDraw{};
  const size_t HB = size_t(kHidden) * 2;
  const bool i4d = patch::on(patch::dfly_i4dec);  // P3210: gemm_i4's small-M schedule (the same bits)
  const bool aq = patch::on(patch::dfly_actq);     // P3211: producers quantize the INT4 linears' input rows
  const bool pdl = i4d && patch::on(patch::dfly_pdl);  // P3212: the INT4 GEMMs as programmatic dependents
  const bool pq = patch::on(patch::dfly_prepq);         // P3214: attn_prep quantizes q_b's input rows
  const bool qbg = aq && i4d && patch::on(patch::dfly_qbgate);  // P3215: q_b + the attention gate, one launch
  const bool fu2 = aq && patch::on(patch::dfly_fuse2);  // P3216: fewer launches (fused producers, all layers' lists)
  const bool lcl = aq && patch::on(patch::dfly_lclocal);  // P3217: each correction's tail on the whole vocabulary here
  const bool fu3 = fu2 && patch::on(patch::dfly_fuse3);   // P3218: the head front one kernel, merge2 + W_UV one (≤ 16)
  const bool lcm = aq && B <= 16 && patch::on(patch::dfly_lcmid);  // P3240: SiLU + FP8 rows + down, one launch
  // P3241: input rows + gate / up, one launch — at one sequence (U2 12-29: B 4 slower than the two launches)
  const bool lcf = fu2 && i4d && B == 1 && patch::on(patch::dfly_lcfront);
  const bool lc2 = lcl && patch::on(patch::dfly_lcl2);  // P3242: the correction's weights evict_last in L2 over the loop
  // P3247: each correction step's tail + draw + the next step's front as one persistent launch (its own L2 policies)
  const bool lpk = lcl && fu2 && i4d && B <= 4 && patch::on(patch::dfly_lcpk) && !sync_mode();
  // P3246: each layer's norms + MLP between its two all-reduces as one persistent launch
  // (U3 12-29: M 7 0.1182 → 0.1160 ms, M 28 0.1059 → 0.2298: one token tile only)
  const bool mpk = fu2 && aq && i4d && M <= 8 && patch::on(patch::dfly_mlppk) && !sync_mode();
  // P3243 / P3244 / P3245 (TP2): the replicated q_a ‖ kv_a, q_b + W_UK, eh_proj split by rows / heads, all-gathered
  const bool qkvs = comm_->world() == 2 && patch::on(patch::dfly_qkvsplit);
  const bool qhs = comm_->world() == 2 && patch::on(patch::dfly_qsplit);
  const bool ehs = comm_->world() == 2 && fu2 && patch::on(patch::dfly_ehsplit);
  // rank r's part of each row lands at + r · bytes (AgPiece: rows [rows], src ld, dst ld)
  auto gather_half = [&](const bf16* src, int w, bf16* dst, int ld, int rows) {
    const AgPiece pc{src, dst, (long long)w * 2, (long long)ld * 2, 0, (long long)w * 2, w * 2};
    comm_->all_gather_rows(&pc, 1, rows, s_);
  };
  // P3219 dfly_l2pf (not while stages synchronize): the weights read next prefetched into L2 on the side stream while
  // DRAM idles — issued on s_ right before the attention core and each all-reduce, in their kernels' order
  const bool pf = patch::on(patch::dfly_l2pf) && !sync_mode();
  if (pf) d.l2.configure(std::getenv(PLUS_ENV("DFLY_L2PF")));  // "core,ar1,ar2,lc MiB[,delay µs[,GB/s]]"
  std::vector<L2Range> pv;
  auto pf_issue = [&](int w) {
    if (pf && !pv.empty() && d.l2.budget(w) > 0) d.l2.issue(pv.data(), int(pv.size()), w);
    pv.clear();
  };
  auto i4 = [&](const DLin& L, const bf16* x, int ldx, int rows, bf16* out, int ldy) {  // W4A8: activation + GEMM
    dlin_act(x, ldx, rows, L.k, d.q8, L.k, d.qsc, s_, pdl);
    dlin_gemm(L, d.q8, d.qsc, L.k, rows, out, ldy, s_, i4d, pdl);
  };
  auto i4q = [&](const DLin& L, const uint8_t* q, const float* qs, int rows, bf16* out, int ldy) {  // (rows quantized)
    dlin_gemm(L, q, qs, L.k, rows, out, ldy, s_, i4d, pdl);
  };

  auto work = [&]() {  // the device work (its inputs copied above, the drafts read below) — the same in a graph
    // embeddings (the target's BF16 rows) and fuse012 with the source row's final hidden
    gather_rows(emb_, long(HB), d.tok, M, d.E, long(HB), int(HB), s_);
    if (fu2) {  // P3216: [RMS_enorm(E row r0) ; RMS_hnorm(source row)] quantized by one kernel; the 3 gated adds one
      rmsnorm_pair_q8(d.E, kHidden, d.r0, d.enorm, src_h_, kHidden, d.slot, d.hnorm, B, kHidden, kEps, d.q8,
                      2 * kHidden, d.qsc, s_);
      if (ehs) {  // P3245: this rank's 1536 rows, all-gathered
        i4q(d.ehh, d.q8, d.qsc, B, d.fzh, kHidden / 2);
        gather_half(d.fzh, kHidden / 2, d.fz, kHidden, B);
      } else {
        i4q(d.eh, d.q8, d.qsc, B, d.fz, kHidden);
      }
      dhead_gate_add3(d.E, long(Q) * kHidden, d.g0, d.g1, d.g2, d.fz, kHidden, B, kHidden, s_);
    } else {
      gather_rows(d.E, long(HB), d.r0, B, d.hs, long(HB), int(HB), s_);
      rmsnorm(d.hs, nullptr, d.enorm, B, kHidden, kEps, d.zt, nullptr, s_);
      CUDA_CHECK(cudaMemcpy2DAsync(d.z0, 2 * HB, d.zt, HB, HB, B, cudaMemcpyDeviceToDevice, s_));
      gather_rows(src_h_, long(HB), d.slot, B, d.hs, long(HB), int(HB), s_);
      rmsnorm(d.hs, nullptr, d.hnorm, B, kHidden, kEps, d.zt, nullptr, s_);
      CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d.z0) + HB, 2 * HB, d.zt, HB, HB, B,
                                   cudaMemcpyDeviceToDevice, s_));
      i4(d.eh, d.z0, 2 * kHidden, B, d.fz, kHidden);
      gate_add(d.E, long(Q) * kHidden, d.g0, d.fz, kHidden, B, kHidden, s_);
      gate_add(d.E + kHidden, long(Q) * kHidden, d.g1, d.fz, kHidden, B, kHidden, s_);
      gate_add(d.E + 2 * kHidden, long(Q) * kHidden, d.g2, d.fz, kHidden, B, kHidden, s_);
    }
    CHK("dfly embed + fusion");

    // 5 layers: x_l → a = RMS_in(x_l) → attention y → x' = bf16(y + x_l), m = RMS_post(x') → MLP →
    // x_{l+1} = bf16(mlp + x')
    bf16* xin = d.E;
    if (fu2) dhead_lists_all(src_sel_, kDfLayers, kDfLayers, d.slot, d.anchor, B, Q, d.list, kDfLd, s_);  // (P3216)
    if (aq) rmsnorm_q8(d.E, nullptr, d.L[0].in_ln, M, kHidden, kEps, d.A, nullptr, d.q8g, kHidden, d.qscg, s_);
    else rmsnorm(d.E, nullptr, d.L[0].in_ln, M, kHidden, kEps, d.A, nullptr, s_);
    for (int l = 0; l < kDfLayers; l++) {
      DflyLayer& y = d.L[l];
      const int dd = dsa_of_[kDfTarget[l]];
      const AttnCache c{dkv_[dd], drows_, 0, 2, rk};
      if (qkvs) {  // P3243: this rank's 800 outputs, all-gathered into the whole rows
        lin_forward(y.qkvh, d.A, d.qkvh, M, s_);
        gather_half(d.qkvh, kQkv / 2, d.qkv, kQkv, M);
      } else {
        lin_forward(y.qkva, d.A, d.qkv, M, s_);
      }
      if (pq) {  // P3214: attn_prep quantizes the normed c_q itself (q_b's input)
        attn_prep_q8(d.qkv, kQkv, y.qan, d.cq, kQLora, d.qkv + kQLora, kQkv, y.kvan, d.arow, M, kDsaTheta, c, nullptr,
                     d.q8, kQLora, d.qsc, s_);
      } else {
        attn_prep(d.qkv, kQkv, y.qan, d.cq, kQLora, d.qkv + kQLora, kQkv, y.kvan, d.arow, M, kDsaTheta, c, nullptr, s_);
        if (qbg) dlin_act(d.cq, kQLora, M, kQLora, d.q8, kQLora, d.qsc, s_, pdl);
      }
      const DLin& qbx = qhs ? y.qbh : y.qb;  // (P3244: this rank's 16 heads' rows)
      const int nqh = qhs ? kHo : kHq;
      if (qbg)  // P3215: q_b and the attention gate (its rows from the layer's input norm, P3211) in one launch
        dlin_gemm2x(qbx, d.q8, d.qsc, kQLora, y.gate, d.q8g, d.qscg, kHidden, M, d.q, nqh * kQkDim, d.g, kHo * kVDim,
                    s_, i4d, pdl);
      else if (pq)
        i4q(qbx, d.q8, d.qsc, M, d.q, nqh * kQkDim);
      else
        i4(qbx, d.cq, kQLora, M, d.q, nqh * kQkDim);
      if (qhs) {  // P3244: this rank's 16 heads absorbed, the 32 heads' q576 rows all-gathered (heads 16·rank … at + rank)
        attn_q_absorb(d.q, y.ukh, d.arow, M, kDsaTheta, d.q576h, s_);
        gather_half(d.q576h, kHo * kKvRow, d.q576, kHq * kKvRow, M);
      } else {
        attn_q_absorb(d.q, y.uk, d.arow, M, kDsaTheta, d.q576, s_);
      }
      int* lst = fu2 ? d.list + size_t(l) * M * kDfLd : d.list;  // (P3216: every layer's lists made at the start)
      if (!fu2) dhead_lists(src_sel_, kDfLayers, l, d.slot, d.anchor, B, Q, d.list, kDfLd, s_);
      if (pf) pf_uv(pv, y.uv), pf_add(pv, y.o), pf_add(pv, y.mg), pf_add(pv, y.mu), pf_issue(0);  // P3219: under the core
      attn_core(d.q576, kHq, 0, kHq, y.sink, lst, kDfLd, nullptr, d.arow, M, c, nullptr, nullptr, d.part, d.aws, s_,
                exact_p());
      CHK("dfly attn core");
      comm_->all_gather_f32(d.part + size_t(1 - rk) * M * kAttnSlab, d.recv, size_t(M) * kAttnSlab, s_);
      const bool omg = fu3 && M <= 16;  // P3218: attn_out_merge (P2041's kernel and row rule)
      if (!omg)
        attn_merge2(d.part + size_t(rk) * M * kAttnSlab, d.recv + size_t(1 - rk) * M * kAttnSlab, y.sink + kHo * rk, M,
                    d.o, nullptr, s_);
      if (!qbg) {  // (P3215: computed with q_b)
        if (aq) i4q(y.gate, d.q8g, d.qscg, M, d.g, kHo * kVDim);
        else i4(y.gate, d.A, kHidden, M, d.g, kHo * kVDim);
      }
      if (omg)
        attn_out_merge(d.part + size_t(rk) * M * kAttnSlab, d.recv + size_t(1 - rk) * M * kAttnSlab, y.sink + kHo * rk,
                       y.uv, d.g, kHo * kVDim, M, d.y, kHo * kVDim, s_);
      else
        attn_out(d.o, y.uv, d.g, kHo * kVDim, M, d.y, kHo * kVDim, s_);
      i4(y.o, d.y, kHo * kVDim, M, d.zb, kHidden);
      if (pf) pf_add(pv, y.md), pf_issue(1);  // P3219
      comm_->all_reduce_bf16(d.zb, size_t(M) * kHidden, s_);
      bf16* x2 = xin == d.X1 ? d.X2 : d.X1;
      if (mpk) {  // P3246: the norms + the MLP up to its all-reduce, one persistent launch
        dhead_mlppk(d.zb, y.ppn, xin, y.post_ln, M, kEps, d.A, x2, d.q8, d.qsc, y.mg, y.mu, y.md, d.mg, d.mu, d.D, s_);
        CHK("dfly attn out");
      } else if (fu2) {  // P3216: post_proj_norm, residual add, post_attention_layernorm and the MLP's FP8 rows: one kernel
        rmsnorm2_q8(d.zb, y.ppn, nullptr, xin, y.post_ln, M, kHidden, kEps, d.A, x2, d.q8, kHidden, d.qsc, s_);
        CHK("dfly attn out");
      } else if (aq) {
        rmsnorm(d.zb, nullptr, y.ppn, M, kHidden, kEps, d.Y, nullptr, s_);
        CHK("dfly attn out");
        rmsnorm_q8(d.Y, xin, y.post_ln, M, kHidden, kEps, d.A, x2, d.q8, kHidden, d.qsc, s_);
      } else {
        rmsnorm(d.zb, nullptr, y.ppn, M, kHidden, kEps, d.Y, nullptr, s_);
        CHK("dfly attn out");
        rmsnorm(d.Y, xin, y.post_ln, M, kHidden, kEps, d.A, x2, s_);
        dlin_act(d.A, kHidden, M, kHidden, d.q8, kHidden, d.qsc, s_, pdl);  // (gate and up: one activation)
      }
      if (!mpk) dlin_gemm2(y.mg, y.mu, d.q8, d.qsc, kHidden, M, d.mg, kMlpR, d.mu, kMlpR, s_, i4d, pdl);  // (P3210)
      if (mpk) {
      } else if (aq) {
        dhead_silu_q8(d.mg, d.mu, M, kMlpR, d.q8, kMlpR, d.qsc, s_);
        i4q(y.md, d.q8, d.qsc, M, d.D, kHidden);
      } else {
        silu_mul(d.mg, d.mu, size_t(M) * kMlpR, d.ma, s_);
        i4(y.md, d.ma, kMlpR, M, d.D, kHidden);
      }
      if (pf) {  // P3219: the next layer's front (the last layer: the head)
        if (l + 1 < kDfLayers) {
          const DflyLayer& n = d.L[l + 1];
          pf_add(pv, qkvs ? n.qkvh : n.qkva), pf_add(pv, qhs ? n.qbh : n.qb), pf_add(pv, n.gate),
              pf_uk(pv, qhs ? n.ukh : n.uk);
        } else {
          pf_add(pv, d.head);
        }
        pf_issue(2);
      }
      comm_->all_reduce_bf16(d.D, size_t(M) * kHidden, s_);
      if (l + 1 < kDfLayers) {
        bf16* xn = x2 == d.X1 ? (xin == d.X2 ? d.E : d.X2) : (xin == d.X1 ? d.E : d.X1);
        if (aq) rmsnorm_q8(d.D, x2, d.L[l + 1].in_ln, M, kHidden, kEps, d.A, xn, d.q8g, kHidden, d.qscg, s_);
        else rmsnorm(d.D, x2, d.L[l + 1].in_ln, M, kHidden, kEps, d.A, xn, s_);
        xin = xn;
      } else if (fu3) {  // P3218: final_norm → H, the step-major rows' RMS_hidden → zh, the head's FP8 rows: one kernel
        rmsnorm_head_q8(d.D, x2, d.fnorm, d.hrow, d.lch, R, kHidden, kEps, d.H, d.zh, d.q8, kHidden, d.qsc, s_);
      } else {
        rmsnorm(d.D, x2, d.fnorm, M, kHidden, kEps, d.H, nullptr, s_);
      }
      CHK("dfly layer");
    }

    // the private head on all 7 · B rows (step-major), then 7 sequential logit corrections + the draft
    if (fu3) {
      i4q(d.head, d.q8, d.qsc, R, d.Lh, kVocabHalf);
    } else {
      gather_rows(d.H, long(HB), d.hrow, R, d.Hs, long(HB), int(HB), s_);
      rmsnorm(d.Hs, nullptr, d.lch, R, kHidden, kEps, d.zh, nullptr, s_);
      i4(d.head, d.Hs, kHidden, R, d.Lh, kVocabHalf);
    }
    CHK("dfly head");
    // P3217: step s's head rows of both ranks gathered into Lf (bf16: the values themselves) one step ahead, on the
    // comm stream (P075 ticket) under the previous step's work; joined before this step's tail reads them (the step's
    // all-reduce, issued while the ticket is open, runs on the comm stream behind it: joined before the down instead,
    // the open gather stalled B 4 by 0.08 ms a drafting — results/runs/2026-12-28-hy41-draft t1 / t2-dgraph.log)
    auto lgather = [&](int s) {
      const AgPiece pc{d.Lh + size_t(s) * B * kVocabHalf, d.Lf + size_t(s) * B * kVocab, (long long)kVocabHalf * 2,
                       (long long)kVocab * 2, 0, (long long)kVocabHalf * 2, kVocabHalf * 2};
      return comm_->all_gather_rows_async(&pc, 1, B, s_);
    };
    int ltk = lcl ? lgather(0) : -1;
    for (int s = 0; s < Q; s++) {
      const int* prev = s ? d.drafts + size_t(s - 1) * B : d.bonus;
      if (lpk && s) {  // P3247: this step's front ran in the previous step's persistent launch
      } else if (lcf) {  // P3241: the input rows made by the gate / up launch itself
        dhead_pair_gu(d.zh + size_t(s) * B * kHidden, kHidden, emb_, kHidden, prev, d.lce, B, kEps, d.lcg, d.lcu,
                      d.lg_g, kLcR, d.lg_u, kLcR, s_, pdl, lc2);
      } else if (fu2) {  // P3216: z = [RMS_hidden(H_s) as stored ; RMS_embed(embed(prev))] quantized by one kernel
        rmsnorm_pair_q8(d.zh + size_t(s) * B * kHidden, kHidden, nullptr, nullptr, emb_, kHidden, prev, d.lce, B,
                        kHidden, kEps, d.q8, 2 * kHidden, d.qsc, s_);
      } else {
        gather_rows(emb_, long(HB), prev, B, d.eb, long(HB), int(HB), s_);
        rmsnorm(d.eb, nullptr, d.lce, B, kHidden, kEps, d.zt, nullptr, s_);
        CUDA_CHECK(cudaMemcpy2DAsync(d.z, 2 * HB, d.zh + size_t(s) * B * kHidden, HB, HB, B,
                                     cudaMemcpyDeviceToDevice, s_));
        CUDA_CHECK(cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d.z) + HB, 2 * HB, d.zt, HB, HB, B,
                                     cudaMemcpyDeviceToDevice, s_));
        dlin_act(d.z, 2 * kHidden, B, 2 * kHidden, d.q8, 2 * kHidden, d.qsc, s_, pdl);  // (gate, up: one activation)
      }
      if (!lcf && !(lpk && s))
        dlin_gemm2(d.lcg, d.lcu, d.q8, d.qsc, 2 * kHidden, B, d.lg_g, kLcR, d.lg_u, kLcR, s_, i4d, pdl);
      if (lpk && s) {
      } else if (lcm) {  // P3240
        dhead_silu_down(d.lg_g, d.lg_u, B, d.lcd, d.lowp, kLcRank, s_, pdl);
      } else if (aq) {
        dhead_silu_q8(d.lg_g, d.lg_u, B, kLcR, d.q8, kLcR, d.qsc, s_);
        i4q(d.lcd, d.q8, d.qsc, B, d.lowp, kLcRank);
      } else {
        silu_mul(d.lg_g, d.lg_u, size_t(B) * kLcR, d.lg_a, s_);
        i4(d.lcd, d.lg_a, kLcR, B, d.lowp, kLcRank);
      }
      if (pf && s + 1 < Q) pf_add(pv, d.lcg), pf_add(pv, d.lcu), pf_add(pv, d.lcd), pf_add(pv, lcl ? d.lcoF : d.lco),
                         pf_issue(3);  // P3219: the next correction's weights
      comm_->all_reduce_bf16(d.lowp, size_t(B) * kLcRank, s_);
      bf16* low = d.low + size_t(s) * B * kLcRank;  // (kept: the confidence head reads every step's)
      if (lcl) {  // P3217: slot scale, out_proj over every vocabulary row, + L, the fp32 row (and q row): one launch
        const int nxt = s + 1 < Q ? lgather(s + 1) : -1;  // (queued behind this step's all-reduce)
        comm_->join(ltk, s_);
        ltk = nxt;
        float* lg = d.dlg + size_t(s) * B * kVocab;
        if (lpk) {  // P3247: the tail, the draw and the next step's front up to its all-reduce, one persistent launch
          const bool nx = s + 1 < Q;
          dhead_lcpk(d.lowp, B, d.sscale + s, low, d.lcoF, d.Lf + size_t(s) * B * kVocab, kVocab, lg, kVocab, d.slot,
                     s, kDfQ, any ? sp.qs : nullptr, any ? d.p_temp : d.temp0, any ? d.p_seed : d.seed0,
                     any ? d.p_ctr + size_t(s) * B : d.ctr0, d.drafts + size_t(s) * B, any, nx ? &d.lcg : nullptr,
                     nx ? &d.lcu : nullptr, nx ? &d.lcd : nullptr, d.zh + size_t(nx ? s + 1 : s) * B * kHidden, emb_,
                     d.lce, kEps, d.lg_g, d.lg_u, s_);
          CHK("dfly correction + draft");
          continue;
        }
        dhead_lco(d.lowp, B, d.sscale + s, low, d.lcoF, d.Lf + size_t(s) * B * kVocab, kVocab, lg, kVocab, d.slot, s,
                  kDfQ, any ? sp.qs : nullptr, s_, pdl, lc2);
        int* out = d.drafts + size_t(s) * B;
        if (any)
          sample_rows(lg, B, kVocab, d.p_temp, d.p_topk, d.p_topp, d.p_minp, d.p_seed, d.p_ctr + size_t(s) * B, out,
                      d.prob, s_);
        else
          sample_rows(lg, B, kVocab, d.temp0, d.topk0, d.topp1, d.seed0, d.ctr0, out, d.prob, s_);  // temp 0: argmax
        CHK("dfly correction + draft");
        continue;
      }
      if (aq) {
        dhead_scale_q8(d.lowp, B, kLcRank, d.sscale + s, low, d.q8, kLcRank, d.qsc, s_);
        i4q(d.lco, d.q8, d.qsc, B, d.Dd, kVocabHalf);
      } else {
        dhead_scale(d.lowp, size_t(B) * kLcRank, d.sscale + s, low, s_);
        i4(d.lco, low, kLcRank, B, d.Dd, kVocabHalf);
      }
      dhead_lcadd(d.Lh + size_t(s) * B * kVocabHalf, d.Dd, B, kVocabHalf, d.lgh, kVocabHalf, s_);
      float* lg = d.dlg + size_t(s) * B * kVocab;
      const AgPiece pc{d.lgh, lg, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                       kVocabHalf * 4};
      comm_->all_gather_rows(&pc, 1, B, s_);
      int* out = d.drafts + size_t(s) * B;
      if (any) {  // P3201: each row drawn at its temperature (both ranks the same rows: the same draws), q kept
        sample_rows(lg, B, kVocab, d.p_temp, d.p_topk, d.p_topp, d.p_minp, d.p_seed, d.p_ctr + size_t(s) * B, out,
                    d.prob, s_);
        dhead_qrows(lg, B, kVocab, d.slot, s, kDfQ, sp.qs, s_);
      } else {
        sample_rows(lg, B, kVocab, d.temp0, d.topk0, d.topp1, d.seed0, d.ctr0, out, d.prob, s_);  // temp 0: argmax
      }
      CHK("dfly correction + draft");
    }
    if (lc2 || lpk) {  // P3242 / P3247: the loop's evict_last lines back to the normal priority
      const DLin* rg[3] = {&d.lcoF, &d.lcg, &d.lcu};
      dhead_l2normal(rg, lcf || lpk ? 3 : 1, s_);
    }
    dhead_conf(d.H, d.hrow, d.low, d.cw, d.cb, R, d.conf, s_);  // row s·B + b: [H_s ; low_s] of sequence b
    if (pf) d.l2.join();  // P3219: the side stream back into s_ (a graph's capture ends joined)
  };
  // P751 draft_graph (not while stages synchronize): the work as one CUDA graph per (B, drawn rows, patches) — the
  // first call of a key eagerly, the second captures it (core/step.h GraphCache: the collectives' transport calls
  // counted, P708), later calls replay; the same kernels on the same operands: same bits
  if (patch::on(patch::draft_graph) && !sync_mode()) {
    const long pid = long(std::hash<std::string>{}(patch::active() + (pf ? d.l2.env() : std::string())));  // (P3219)
    const size_t nodes = d.graphs.run({B, long(any), pid}, 1, 16, s_, work, [&](int) { work(); });
    if (nodes)
      qlog::info("graph", "rank%d · draft graph (B %d%s): %zu nodes, %.1f ms", rk, B, any ? ", drawn" : "", nodes,
                 d.graphs.last_ms());
  } else {
    work();
  }
  std::vector<int> dr(R);
  std::vector<float> cf(R);
  CUDA_CHECK(cudaMemcpyAsync(dr.data(), d.drafts, R * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaMemcpyAsync(cf.data(), d.conf, R * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  for (int b = 0; b < B; b++) {
    auto& v = seqs[b]->drafts;
    auto& c = seqs[b]->conf;
    v.resize(Q), c.resize(Q);
    for (int s = 0; s < Q; s++) v[s] = dr[size_t(s) * B + b], c[s] = cf[size_t(s) * B + b];
    seqs[b]->qp.clear();
  }
  d.last_B = B;
}

void Engine::spec_draft(const std::vector<SpecSeq*>& seqs) {
  if (!dfl_) qlog::fail("dfly", "spec_draft before dfly_init");
  std::vector<SpecSeq*> go;
  for (SpecSeq* q : seqs) {
    q->drafts.clear(), q->conf.clear(), q->qp.clear();
    if (hist_.at(q->slot) != q->pos) qlog::fail("dfly", "slot %d: anchor at %d, history %d", q->slot, q->pos,
                                                 hist_[q->slot]);
    if (!q->src_ok || src_pos_[q->slot] != q->pos - 1)
      qlog::fail("dfly", "slot %d: no target row produced its anchor — the drafts cannot start there", q->slot);
    if (q->pos + kDfQ > c_.ctx) continue;  // the block would pass the cache rows: none (vLLM's rule)
    go.push_back(q);
  }
  if (!go.empty()) dfly_forward(go);
}

// ---- first token, rounds (core/spec.h: verify, accept, commit, draft) -----------------------------------------------
int Engine::spec_first(SpecSeq& q, int lrow) {
  if (!dfl_) qlog::fail("dfly", "spec_first before dfly_init");
  if (lrow < 0 || lrow >= last_rows_) qlog::fail("dfly", "spec_first: logits row %d of %d", lrow, last_rows_);
  q.pos = hist_.at(q.slot);
  const int tok = spec_->first(q, lg_ + size_t(lrow) * kVocab);
  q.drafts.clear(), q.conf.clear(), q.qp.clear();
  q.src_ok = src_pos_[q.slot] == q.pos - 1;
  return tok;
}

// keep[b] rows of the last verify step's sequences (rows p0[b] … p0[b] + n[b] − 1): the history, the token history,
// the draft source (row keep − 1) and — a sequence of more than 13 rows (a P168 copy: a copy round's, or a copy in a
// shared round, decode.copy_shared) that rejected some — its IndexPool tail rings (the step wrote its last 16 raw keys
// over positions the kept history still needs)
void Engine::spec_commit(const std::vector<SpecSeq*>& seqs, const std::vector<int>& p0, const std::vector<int>& n,
                         const std::vector<int>& keep) {
  Dfly& d = *dfl_;
  int r = 0;
  for (size_t b = 0; b < seqs.size(); b++) {
    const int s = seqs[b]->slot, q = p0[b] + keep[b];
    if (keep[b] < 1 || keep[b] > n[b]) qlog::fail("dfly", "commit: keep %d of %d rows", keep[b], n[b]);
    hist_[s] = q;
    toks_[s].resize(q);
    keep_source(s, r + keep[b] - 1, r + keep[b] - 1, q - 1);
    if (kt_keep_ && keep[b] < n[b] && n[b] > kIdxRing - 3) {
      const size_t tb = size_t(kIdxRing) * kIdxDim;
      for (size_t dd = 0; dd < ic_.size(); dd++)
        for (int p = std::max(0, q - kIdxRing); p < q; p++) {
          const bf16* src = p >= p0[b] ? kt_st_ + (size_t(dd) * c_.logit_rows + (r + p - p0[b])) * kIdxDim
                                       : d.tail_snap + (size_t(s) * ic_.size() + dd) * tb + size_t(p % kIdxRing) * kIdxDim;
          CUDA_CHECK(cudaMemcpyAsync(ic_[dd].tail + size_t(s) * tb + size_t(p % kIdxRing) * kIdxDim, src, kIdxDim * 2,
                                     cudaMemcpyDeviceToDevice, s_));
        }
    }
    r += n[b];
  }
  kt_keep_ = false;
}

// The round loop's target: cache room (P125), the verify step (a sequence of more than 13 rows — a P168 copy — keeps
// its slot's IndexPool tail rings and the step's raw keys for spec_commit), commit, the DFly drafts, the verify lengths
SpecTarget Engine::target() {
  SpecTarget t;
  t.reserve = [this](const std::vector<int>& sl, const std::vector<long>& end) { kv_ensure(sl, end); };
  t.verify = [this](const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& sl,
                    const std::vector<int>& ss, bool) -> const float* {
    // (rejected rows could overwrite tail keys still needed: a copy round's sequence, or a copy in a shared round —
    // drafter rounds verify ≤ kDfQ + 1 rows a sequence)
    bool longc = false;
    const size_t tb = size_t(kIdxRing) * kIdxDim;
    for (size_t b = 0; b + 1 < ss.size(); b++) {
      if (ss[b + 1] - ss[b] <= kIdxRing - 3) continue;
      longc = true;
      for (size_t dd = 0; dd < ic_.size(); dd++)
        CUDA_CHECK(cudaMemcpyAsync(dfl_->tail_snap + (size_t(sl[b]) * ic_.size() + dd) * tb, ic_[dd].tail + size_t(sl[b]) * tb,
                                   tb * 2, cudaMemcpyDeviceToDevice, s_));
    }
    verify_ = true, kt_keep_ = longc;
    try {
      step(ids, pos, sl, ss, true);
    } catch (...) {
      verify_ = kt_keep_ = false;
      throw;
    }
    verify_ = false;
    return lg_;
  };
  t.commit = [this](const std::vector<SpecSeq*>& q, const std::vector<int>& p0, const std::vector<int>& n,
                    const std::vector<int>& keep) { spec_commit(q, p0, n, keep); };
  t.draft = [this](const std::vector<SpecSeq*>& q) { spec_draft(q); };
  t.lengths = [this](const std::vector<SpecSeq*>& q) {  // rules ①–③ (model/dfly_len.h): host, both ranks alike
    std::vector<DfLenSeq> v(q.size());
    for (size_t b = 0; b < q.size(); b++) {
      const SpecSeq& s = *q[b];
      const Spec::QDraw& w = spec_->qd[s.slot];
      v[b].conf = s.conf.data(), v[b].n = int(std::min(s.drafts.size(), s.conf.size()));
      v[b].cap = s.cap, v[b].prob = w.prob && w.t == s.temp;
      if (s.conf.empty() && !s.drafts.empty())  // (spec_round_copy: copied tokens — DFly drafts carry conf)
        v[b].copy = true, v[b].n = int(s.drafts.size());
    }
    return dfly_lengths(v, dfl_->rcost, dfl_->rmax, dfl_->gate, kDfQ, &dfl_->cal);
  };
  if (patch::on(patch::dist_sample)) {  // P812: the accept from this rank's vocabulary half (the head's lgh_)
    t.part = [this]() {
      return SpecTarget::Part{lgh_, kVocabHalf, c_.rank * kVocabHalf, kVocabHalf};
    };
    t.full = [this]() -> const float* {
      const AgPiece pc{lgh_, lg_, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                       kVocabHalf * 4};
      comm_->all_gather_rows(&pc, 1, NR_, s_);
      return lg_;
    };
    t.xchg = [this](const void* a, void* b, size_t n) {
      comm_->all_gather_f32(static_cast<const float*>(a), static_cast<float*>(b), n / 4, s_);
    };
  }
  if (comm_ && comm_->world() > 1) {  // P816 spec_agree (common core/spec round): rank 0's verify counts and verified
    // drafts on every rank — the round's n ints all-gathered on the main stream (4 bytes a value, the rank order), rank
    // 0's part back; the buffer grows to the largest round (every rank alike: the same n at the same call)
    t.agree = [this](int* v, int n) {
      const int W = comm_->world();
      const size_t need = size_t(W + 1) * size_t(n) * 4;
      if (need > agree_cap_) {
        CUDA_CHECK(cudaStreamSynchronize(s_));
        if (agree_buf_) CUDA_CHECK(cudaFree(agree_buf_));
        CUDA_CHECK(cudaMalloc(&agree_buf_, need));
        agree_cap_ = need;
      }
      int* send = agree_buf_ + size_t(W) * n;
      CUDA_CHECK(cudaMemcpyAsync(send, v, size_t(n) * 4, cudaMemcpyHostToDevice, s_));
      comm_->all_gather_f32(reinterpret_cast<const float*>(send), reinterpret_cast<float*>(agree_buf_), size_t(n), s_);
      CUDA_CHECK(cudaMemcpyAsync(v, agree_buf_, size_t(n) * 4, cudaMemcpyDeviceToHost, s_));  // (rank 0's part)
      CUDA_CHECK(cudaStreamSynchronize(s_));
    };
  }
  return t;
}

std::vector<std::vector<int>> Engine::spec_round(const std::vector<SpecSeq*>& seqs, bool draft_next) {
  if (!dfl_) qlog::fail("dfly", "spec_round before dfly_init");
  for (const SpecSeq* q : seqs)
    if (hist_.at(q->slot) != q->pos) qlog::fail("dfly", "slot %d: last at %d, history %d", q->slot, q->pos, hist_[q->slot]);
  return spec_->round(target(), seqs, draft_next, false, 0.f);  // (the lengths: target().lengths)
}

// P168 copy_draft (server/copy_draft.py): one sequence's round whose drafts are the caller's tokens (core/spec.h copy)
std::vector<int> Engine::spec_copy(SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next) {
  if (!dfl_) qlog::fail("dfly", "spec_copy before dfly_init");
  if (!patch::on(patch::copy_draft)) qlog::fail("dfly", "spec_copy with P168 copy_draft off");
  if (hist_.at(q.slot) != q.pos) qlog::fail("dfly", "slot %d: last at %d, history %d", q.slot, q.pos, hist_[q.slot]);
  return spec_->copy(target(), q, copy, follow, draft_next);
}

std::vector<std::vector<int>> Engine::spec_round_copy(const std::vector<SpecSeq*>& seqs,
                                                      const std::vector<std::vector<int>>& copies, bool draft_next) {
  if (!dfl_) qlog::fail("dfly", "spec_round_copy before dfly_init");
  if (!patch::on(patch::copy_draft)) qlog::fail("dfly", "spec_round_copy with P168 copy_draft off");
  if (copies.size() != seqs.size()) qlog::fail("dfly", "spec_round_copy: %zu copies for %zu sequences", copies.size(), seqs.size());
  const int vmax = std::min(c_.logit_rows, kPenMaxX + 1);  // (a sequence's verify rows: init's facts)
  long rows = 0;
  for (size_t i = 0; i < seqs.size(); i++) {
    SpecSeq& q = *seqs[i];
    if (!copies[i].empty()) {
      const int k = int(copies[i].size());
      if (k > vmax - 1 || (q.cap > 0 && k > q.cap - 1) || q.pos + k >= c_.ctx)
        qlog::fail("dfly", "spec_round_copy: slot %d: %d copied tokens (cap %d, ≤ %d, position %d of %d)", q.slot, k,
                   q.cap, vmax - 1, q.pos, c_.ctx);
      q.drafts = copies[i], q.conf.clear(), q.qp.clear(), q.src_ok = true;
      spec_->qd.at(q.slot) = Spec::QDraw{};  // (one-hot q: not drawn)
    }
    rows += 1 + long(q.drafts.size());
  }
  if (rows > c_.logit_rows) qlog::fail("dfly", "spec_round_copy: %ld rows > logit_rows %d", rows, c_.logit_rows);
  return spec_round(seqs, draft_next);
}

// The round cost table of the verify lengths (rule ③): ms of a round of B = 1 … nb sequences and R = 0 … rmax verify
// rows, flattened [B][rmax + 1] (R < B unused); empty: none (each sequence by the gate — XX_DFLY_GATE read again here,
// so a later draft_init's gate takes effect too). Rank 0's numbers on both ranks (one small all-gather): the lengths
// shape the verify step, so a table that differs in the last bit would part the ranks. A collective: both ranks call it.
void Engine::spec_round_cost(const std::vector<float>& ms, int rmax) {
  if (!dfl_) qlog::fail("dfly", "spec_round_cost before dfly_init");
  Dfly& d = *dfl_;
  d.gate = env_gate();
  if (ms.empty()) {
    d.rcost.clear(), d.rmax = 0;
    return;
  }
  if (rmax < 1 || ms.size() % size_t(rmax + 1))
    qlog::fail("dfly", "spec_round_cost: %zu entries is not B × (rmax %d + 1)", ms.size(), rmax);
  const size_t n = ms.size();
  std::vector<float> t(n);
  float* dv = nullptr;
  CUDA_CHECK(cudaMalloc(&dv, 3 * n * sizeof(float)));
  CUDA_CHECK(cudaMemcpyAsync(dv, ms.data(), n * 4, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(dv, dv + n, n, s_);  // [rank 0 ‖ rank 1]
  CUDA_CHECK(cudaMemcpyAsync(t.data(), dv + n, n * 4, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  cudaFree(dv);
  const int nb = int(n) / (rmax + 1);
  for (int b = 1; b <= nb; b++)
    for (int r = b; r <= rmax; r++)
      if (!(t[size_t(b - 1) * (rmax + 1) + r] > 0.f)) qlog::fail("dfly", "spec_round_cost: ms(B %d, R %d) ≤ 0", b, r);
  d.rcost = t, d.rmax = rmax;
}

// The confidence's calibration of the verify lengths (model/dfly_len.h DfCalib): points x0, y0, x1, y1, … (x increasing
// in [0, 1], y non-decreasing); empty: none. The same values on both ranks (draft_init's args): no collective.
void Engine::spec_calib(const std::vector<float>& xy) {
  if (!dfl_) qlog::fail("dfly", "spec_calib before dfly_init");
  DfCalib c;
  if (xy.size() % 2) qlog::fail("dfly", "spec_calib: %zu values (x, y pairs)", xy.size());
  for (size_t i = 0; i < xy.size(); i += 2) {
    if (!c.x.empty() && (!(xy[i] > c.x.back()) || xy[i + 1] < c.y.back()))
      qlog::fail("dfly", "spec_calib: point %zu (%g, %g) not after (%g, %g)", i / 2, xy[i], xy[i + 1], c.x.back(),
                 c.y.back());
    c.x.push_back(xy[i]), c.y.push_back(xy[i + 1]);
  }
  dfl_->cal = c;
}

const float* Engine::spec_logits(int* rows) const {
  if (rows) *rows = last_rows_;
  return lg_;
}
// the last drafting's corrected draft logits (fp32 of the bf16 L'), step-major [kDfQ][B][kVocab] (tests, the gate)
const float* Engine::draft_logits(int* rows) const {
  if (rows) *rows = dfl_ ? kDfQ * dfl_->last_B : 0;
  return dfl_ ? dfl_->dlg : nullptr;
}
SpecStats Engine::spec_stats(bool reset) {
  if (!spec_) return SpecStats{};
  SpecStats s = spec_->stats;
  if (reset) spec_->stats = SpecStats{};
  return s;
}
const std::vector<int>& Engine::spec_verified() const {
  static const std::vector<int> none;
  return spec_ ? spec_->verified : none;
}

}  // namespace PLUS_NS
