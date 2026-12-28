// dfly_len.h — how many of a round's DFly2.1 drafts each sequence verifies (model/dfly.cc target().lengths; rules ①–③
// of docs/claude/new-engine.md), host only — the same on every rank (same inputs); tests/cpu/test_dfly_len.cpp runs it
// on the host with the served round-cost table (server/model.py draft_args).
//   With a round-cost table (the engine's spec_round_cost: ms of a round of B sequences and R verify rows, [B][rmax + 1],
//   rank 0's on every rank): every sequence verifies its last token's row (R = B, E = B expected tokens), then the
//   round's rows are added one at a time, each the largest next value Π_{i ≤ j} σ(conf_i) of any sequence (a prefix of
//   each), while it raises E / ms(B, R) — E adding each pick's calibrated value cal(Π σ) when a calibration is given
//   (DfCalib) — the first pick that does not ends the rows (ERNIE / Ergo / DeepSeek-V4.1's
//   P805 form, models/deepseek-v4.1-flash/engine/src/model/spec_len.h). So the drafts a round verifies follow the
//   sequences in the round (B: a row is dearer in ms but shared by more tokens) and the drafts' confidences.
//   Without a table: each sequence its drafts while Π σ(conf) ≥ gate (XX_DFLY_GATE; HY4's P803 value 0.25).
// The confidence is the checkpoint's head on [H_s ; low_s] (dfly.cc): conf_j reads drafts < j only, so either length is
// a stopping time of the sequence's drafts (the other sequences' drafts are independent of them) — standard
// speculative sampling (and P016) stays exact. One rule at every temperature: the temperature is never read. Caps:
// at most kmax drafts (DFly2.1's 7 slot scales), a greedy sequence at most cap − 1 (prob drafts: core/spec.h cuts the
// emitted tokens instead).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace PLUS_NS {

inline float dfly_sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

// The confidence's calibration (server/model.py DRAFT_CALIB through draft_init): the measured share of rounds whose
// drafts 1 … j were all accepted against Π_{i ≤ j} σ(conf_i) (conc_prof [calib]: one table for every draft index and
// temperature), piecewise linear between its points (x increasing; outside: the end points'); empty: the identity.
struct DfCalib {
  std::vector<float> x, y;
  float operator()(float p) const {
    if (x.empty()) return p;
    if (p <= x.front()) return y.front();
    for (size_t i = 1; i < x.size(); i++)
      if (p <= x[i]) return y[i - 1] + (y[i] - y[i - 1]) * (p - x[i - 1]) / (x[i] - x[i - 1]);
    return y.back();
  }
};

struct DfLenSeq {
  const float* conf = nullptr;  // the drafts' confidence logits (n of them)
  int n = 0, cap = 0;
  bool prob = false;  // drafts drawn from q (P3201): the cap is not applied here
  // a copy in a shared round (P168, decode.copy_shared — the binding's spec_round_copy): its drafts are copied tokens
  // without confidences, verified whole (≤ cap − 1: one-hot drafts at any temperature; not cut at kmax); with a table
  // its rows count in the round (each copied token as one expected token) and the others' rows are picked beside them;
  // without one the others keep their gate
  bool copy = false;
};

// ms: the table [B][rmax + 1] (rmax 0 or too small for B: none — the gate). cal (the table rule only): a pick's
// expected tokens are cal(Π σ) — the rows are still picked in Π σ order (cal is increasing: the same order)
inline std::vector<int> dfly_lengths(const std::vector<DfLenSeq>& q, const std::vector<float>& ms, int rmax, float gate,
                                     int kmax, const DfCalib* cal = nullptr) {
  const int B = int(q.size()), W = rmax + 1;
  std::vector<int> n(B);
  int R = B;
  float E = float(B);  // every sequence emits a token (its first verify row's); a copy's rows whole
  for (int b = 0; b < B; b++) {
    n[b] = std::max(0, q[b].copy ? q[b].n : std::min(q[b].n, kmax));
    if (q[b].cap > 0 && (q[b].copy || !q[b].prob)) n[b] = std::max(0, std::min(n[b], q[b].cap - 1));
    if (q[b].copy) R += n[b], E += float(n[b]);
  }
  if (rmax <= 0 || !B || R > rmax || size_t(B) * W > ms.size()) {  // no table: each sequence by its own gate
    for (int b = 0; b < B; b++) {
      if (q[b].copy) continue;
      int k = 0;
      float p = 1.f;
      while (k < n[b]) {
        p *= dfly_sigm(q[b].conf[k]);
        if (!(p >= gate)) break;
        k++;
      }
      n[b] = k;
    }
    return n;
  }
  const float* t = ms.data() + size_t(B - 1) * W;
  std::vector<float> p(B, 1.f);  // Π σ(conf) of the drafts picked so far
  std::vector<int> k(B, 0), pick;
  float best = E / t[R];
  size_t bm = 0;
  while (R < rmax) {
    int c = -1;
    float g = -1.f;
    for (int b = 0; b < B; b++)
      if (!q[b].copy && k[b] < n[b]) {
        const float v = p[b] * dfly_sigm(q[b].conf[k[b]]);
        if (v > g) g = v, c = b;
      }
    if (c < 0) break;
    const float e = cal ? (*cal)(g) : g;  // (its expected tokens)
    if (!((E + e) / t[R + 1] > best)) break;  // the first pick that does not raise tokens / ms ends the rows
    p[c] = g, k[c]++, R++, E += e;
    pick.push_back(c);
    best = E / t[R], bm = pick.size();
  }
  std::vector<int> out(B, 0);
  for (int b = 0; b < B; b++)
    if (q[b].copy) out[b] = n[b];
  for (size_t i = 0; i < bm; i++) out[pick[i]]++;
  return out;
}

}  // namespace PLUS_NS
