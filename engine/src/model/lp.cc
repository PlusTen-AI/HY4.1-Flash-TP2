// lp.cc — the optional iface call prompt_lp (docs/iface.md §1.2): Hy4.1 flash's hook on the common pass
// (kernels/lp/lp.h). The head is the step's head op's (layer.cc post): the hc_head boundary (ihc_head — the last FFN's
// iHC post folded in, the head mixers, model.norm; one fp32 order at every T, kernels/ihc) on the step's residual R_,
// fout_ and post_f_, then lm_head BF16 through kernels/linear (lin_forward_f32, fp32 logits — every row bitwise the
// decode kernel's at any M). Every prompt step leaves those three for all its rows (each layer runs every row; P261's
// gather before the head makes them whole on each rank), so no prompt_lp_next. The rows go through the head op's own
// buffers (Rg_ ← R_'s rows: ihc_head writes its R in place; hbuf_ the normed rows) in calls of ≤ logit_rows rows; R_,
// the caches, the drafter's sources and the step's logits lg_ are not touched. After a tapped step (gate) the head op
// already applied the post to R_ (r_post_): then no post, as that op. This rank's vocabulary half [60416 · rank,
// +60416) — the records' one row gather puts the halves together in rank order.
#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "model/model.h"

namespace hy41 {

LpOut Engine::prompt_lp(int row0, const std::vector<int>& targets, int top) {
  if (row0 < 0 || row0 + int(targets.size()) > M_) {  // (link.py REQUEST_ERRORS: that request ends, the ranks go on)
    char e[160];
    std::snprintf(e, sizeof e, "request error · prompt_lp: rows %d … %zu of the last step's %d", row0,
                  row0 + targets.size(), M_);
    throw std::runtime_error(e);
  }
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return lp_->run([this](int r0, int n, float* y, cudaStream_t s) {
    const int cap = std::max(1, std::min(c_.logit_rows, kLpTile));  // (Rg_ / hbuf_: logit_rows rows)
    for (int o = 0; o < n; o += cap) {
      const int k = std::min(cap, n - o), r = r0 + o;
      CUDA_CHECK(cudaMemcpyAsync(Rg_, R_ + size_t(r) * kHcDim, size_t(k) * kHcDim * 2, cudaMemcpyDeviceToDevice, s));
      if (r_post_) ihc_head(head_, Rg_, nullptr, nullptr, k, ihc_ws_, hbuf_, s);
      else ihc_head(head_, Rg_, fout_ + size_t(r) * kHidden, post_f_ + size_t(r) * 4, k, ihc_ws_, hbuf_, s);
      lin_forward_f32(lm_, hbuf_, y + size_t(o) * kVocabHalf, k, s);
    }
  }, row0, targets, top, s_);
}

// *opt* logit_bias / tok_lp / tok_lp_out (kernels/lp/tok_lp.h): the logit rows step() leaves — lg_'s full rows (the
// head's halves gathered) or (P812) lgh_'s halves; tail in step(). The DFly drafter's head writes its own rows.
TokLp& Engine::tok_lp() {
  if (!tl_) tl_ = std::make_unique<TokLp>(c_.slots, c_.logit_rows, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return *tl_;
}

LpOut Engine::tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top) {
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  return tok_lp().records(*lp_, rows, targets, top, s_);
}

}  // namespace hy41
