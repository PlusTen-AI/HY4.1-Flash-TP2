// pf_res.h — P4800 pf_res: the persistent prompt grids (one CTA an SM over their items: the q op k_q_fused, the
// attention cores k_pfr / k_pfp, the router logits k_logits, the experts' k_ws) leave kPfRes SMs free on prompt-size
// calls, so the kernels of the collectives a P260 lane leaves running under them (P001 / P131's reduce-scatter adds,
// the gathers' placement) find an SM while they run — Muse Glimmer's P4796 / Flash's P4798 (common FitqModel::pf_res).
// Every one of these kernels walks its items by a static stride of the grid (or by tickets) and computes an item whole
// in one CTA, so the grid's size moves no bits.
#pragma once
#include <algorithm>

#include "model/patches.h"

namespace hy41 {

constexpr int kPfRes = 1;        // SMs left free
constexpr int kPfResMinM = 512;  // from this many rows (a P260 lane is 2,048; decode / verify calls keep every SM)

inline int pf_sms(int nsm, int M) {
  return M >= kPfResMinM && patch::on(patch::pf_res) ? std::max(1, nsm - kPfRes) : nsm;
}

}  // namespace hy41
