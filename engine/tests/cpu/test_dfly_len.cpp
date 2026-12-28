// test_dfly_len.cpp — model/dfly_len.h (DFly2.1 verify lengths, drafter rule ①) on the host, no GPU. From the tree root
// (an export: server/ holds model.py beside the common server files):
//   c++ -std=c++17 -O2 -DPLUS_NS=hy41 -I engine/src engine/tests/cpu/test_dfly_len.cpp -o /tmp/tdl
//   python3 -c "import sys; sys.path[:0] = ['server']; import model; a = model.draft_args(None, calib=True);
//     print(a['rmax'], len(a['round_cost']), len(a['calib']), *a['round_cost'], *a['calib'])" | /tmp/tdl -
// Cases: the gate (no table: Π σ ≥ gate, the 7-draft cap, a greedy sequence's cap − 1, a prob one's cap not applied),
// the table (free rows → every draft, dear rows → none, one sequence: the stopping point = the best tokens / ms over
// its prefixes, two sequences: the larger next product first and each a prefix, a table too small for B → the gate),
// the calibration (DfCalib: the identity changes nothing, a lower map fewer or as many rows, the pick order kept; the
// interpolation), then with '-' the served table and calibration on stdin (rmax, the counts, [B][rmax + 1] ms, x / y
// pairs — server/model.py draft_args): the table's shape and the rows it gives at B 1 … slots for sequences of one
// constant draft confidence σ, without and with the calibration, beside the gate's (0.25) — rule ①: the length
// follows B.
#include "model/dfly_len.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

using namespace PLUS_NS;
static int bad = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      bad++;                                            \
      std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

static float logit(float p) { return std::log(p / (1 - p)); }
static std::vector<float> confs(std::vector<float> p) {
  for (float& x : p) x = logit(x);
  return p;
}
static DfLenSeq seq(const std::vector<float>& c, int cap = 0, bool prob = false) {
  return DfLenSeq{c.data(), int(c.size()), cap, prob};
}
static std::vector<float> lin(int B, int rmax, float base, float row) {  // ms = base · b + row · max(r, b)
  std::vector<float> t;
  for (int b = 1; b <= B; b++)
    for (int r = 0; r <= rmax; r++) t.push_back(base * b + row * float(std::max(r, b)));
  return t;
}

int main(int argc, char** argv) {
  const auto c1 = confs({.9f, .8f, .7f, .6f, .5f, .5f, .5f});
  const auto c2 = confs({.95f, .95f, .3f, .9f, .9f, .9f, .9f});
  // the gate
  CHECK(dfly_lengths({seq(c1)}, {}, 0, 0.25f, 7)[0] == 4, "gate .25: .9 .72 .504 .302 (.151 stops)");
  CHECK(dfly_lengths({seq(c1)}, {}, 0, 0.f, 7)[0] == 7, "gate 0: every draft");
  CHECK(dfly_lengths({seq(c1)}, {}, 0, 0.f, 5)[0] == 5, "kmax 5");
  CHECK(dfly_lengths({seq(c1, 3)}, {}, 0, 0.f, 7)[0] == 2, "greedy cap 3: 2 drafts");
  CHECK(dfly_lengths({seq(c1, 3, true)}, {}, 0, 0.f, 7)[0] == 7, "prob: the cap not applied here");
  // the table
  {
    const auto t = lin(1, 8, 10.f, 1e-4f);
    CHECK(dfly_lengths({seq(c1)}, t, 8, 0.25f, 7)[0] == 7, "free rows: every draft");
    const auto d = lin(1, 8, 1.f, 100.f);
    CHECK(dfly_lengths({seq(c1)}, d, 8, 0.25f, 7)[0] == 0, "dear rows: none");
    for (float row : {0.5f, 1.f, 2.f, 4.f, 8.f}) {  // one sequence: the best tokens / ms over its prefixes
      const auto u = lin(1, 8, 30.f, row);
      int bk = 0;
      double be = 0, e = 1, p = 1;
      for (int k = 0; k <= 7; k++) {
        if (k) p *= dfly_sigm(c1[k - 1]), e += p;
        const double v = e / u[size_t(k + 1)];
        if (v > be) be = v, bk = k;
      }
      const int got = dfly_lengths({seq(c1)}, u, 8, 0.25f, 7)[0];
      CHECK(got == bk, "row %.1f ms: %d drafts, the best prefix %d", row, got, bk);
    }
    const auto u2 = lin(2, 16, 30.f, 3.f);  // two sequences: the larger next product first, each a prefix
    const auto k2 = dfly_lengths({seq(c1), seq(c2)}, u2, 16, 0.25f, 7);
    CHECK(k2[1] >= 2 && k2[1] <= 2 + (k2[0] >= 4 ? 5 : 0), "c2 stops at its .3 unless c1 goes far: %d %d", k2[0], k2[1]);
    CHECK(k2[0] >= 1, "c1's first draft (.9) beats c2's third (.27): %d", k2[0]);
    CHECK(dfly_lengths({seq(c1), seq(c2)}, lin(1, 8, 10.f, 1.f), 8, 0.25f, 7) ==
              dfly_lengths({seq(c1), seq(c2)}, {}, 0, 0.25f, 7),
          "a table without B 2's row: the gate");
  }
  // the calibration
  {
    const auto u = lin(4, 32, 30.f, 1.f);
    DfCalib id;
    id.x = {0.f, 1.f}, id.y = {0.f, 1.f};
    DfCalib half;
    half.x = {0.f, 1.f}, half.y = {0.f, 0.5f};
    CHECK(std::fabs(half(0.6f) - 0.3f) < 1e-6f && half(-1.f) == 0.f && half(2.f) == 0.5f, "interpolation, ends");
    for (int B : {1, 2, 4}) {
      std::vector<DfLenSeq> q;
      for (int b = 0; b < B; b++) q.push_back(seq(b % 2 ? c2 : c1));
      const auto k0 = dfly_lengths(q, u, 32, 0.25f, 7), ki = dfly_lengths(q, u, 32, 0.25f, 7, &id);
      const auto kh = dfly_lengths(q, u, 32, 0.25f, 7, &half);
      int s0 = 0, sh = 0;
      bool pre = true;
      for (int b = 0; b < B; b++) s0 += k0[b], sh += kh[b], pre &= kh[b] <= k0[b];
      CHECK(k0 == ki, "B %d: the identity calibration changes the rows", B);
      CHECK(sh <= s0 && pre, "B %d: a lower calibration gave more rows (%d vs %d)", B, sh, s0);
    }
  }
  {  // a copy in a shared round (spec_round_copy): copied tokens, no confidences — whole (≤ cap − 1 at any
     // temperature, past kmax), its rows counted in the round; past the table's rows (or none) the others by the gate
    DfLenSeq cp{nullptr, 30, 0, false};
    cp.copy = true;
    DfLenSeq cs = cp;
    cs.cap = 9, cs.prob = true;
    const auto t = lin(2, 64, 30.f, 1.f);
    const auto k = dfly_lengths({seq(c1), cp}, t, 64, 0.25f, 7), k1 = dfly_lengths({seq(c1), seq(c1)}, t, 64, 0.25f, 7);
    CHECK(k[1] == 30, "copy: every copied token (%d)", k[1]);
    CHECK(k[0] <= k1[0] && 2 + k[0] + k[1] <= 64, "copy rows in the round: %d (without %d)", k[0], k1[0]);
    CHECK(dfly_lengths({seq(c1), cs}, t, 64, 0.25f, 7)[1] == 8, "sampled copy at cap 9: 8");
    const auto kn = dfly_lengths({seq(c1), cp}, {}, 0, 0.25f, 7);
    CHECK(kn[1] == 30 && kn[0] == 4, "no table: copy whole, the other by the gate (%d / %d)", kn[1], kn[0]);
    DfLenSeq cl = cp;
    cl.n = 63;
    const auto kl = dfly_lengths({seq(c1), cl}, t, 64, 0.25f, 7);
    CHECK(kl[1] == 63 && kl[0] == 4, "rows past the table: the gate (%d / %d)", kl[0], kl[1]);
  }
  if (argc > 1 && !std::strcmp(argv[1], "-")) {  // the served table and calibration
    int rmax = 0, nt = 0, nc = 0;
    std::vector<float> t, cv;
    std::cin >> rmax >> nt >> nc;
    for (int i = 0; i < nt; i++) {
      float x;
      std::cin >> x;
      t.push_back(x);
    }
    for (int i = 0; i < nc; i++) {
      float x;
      std::cin >> x;
      cv.push_back(x);
    }
    DfCalib cal;
    for (size_t i = 0; i + 1 < cv.size(); i += 2) cal.x.push_back(cv[i]), cal.y.push_back(cv[i + 1]);
    CHECK(cv.size() % 2 == 0 && !cal.x.empty(), "served calibration: %zu values", cv.size());
    bool inc = true;
    for (size_t i = 1; i < cal.x.size(); i++) inc &= cal.x[i] > cal.x[i - 1] && cal.y[i] >= cal.y[i - 1];
    CHECK(inc, "served calibration: x increasing, y non-decreasing");
    const int W = rmax + 1, S = W > 0 ? int(t.size()) / W : 0;
    CHECK(rmax > 0 && S > 0 && size_t(S) * W == t.size(), "served table: %zu values, rmax %d", t.size(), rmax);
    bool mono = true;
    for (int b = 1; b <= S; b++)
      for (int r = b + 1; r <= rmax; r++) mono &= t[size_t(b - 1) * W + r] >= t[size_t(b - 1) * W + r - 1];
    CHECK(mono, "served table: ms rise with the rows");
    if (bad) return 1;
    std::printf("[len] served table: slots %d · rmax %d · ms(B, R) B 1: R 1 %.2f … R 8 %.2f · B %d: R %d %.2f … R %d %.2f\n",
                S, rmax, t[1], t[8], S, S, t[size_t(S - 1) * W + S], rmax, t[size_t(S - 1) * W + rmax]);
    for (float sg : {.5f, .6f, .7f, .8f, .9f, .95f}) {
      const std::vector<float> c(7, logit(sg));
      std::printf("[len] σ %.2f a draft: drafts a sequence verifies (table · table + calibration) —", sg);
      for (int B = 1; B <= S; B++) {
        const std::vector<DfLenSeq> q(size_t(B), seq(c));
        const auto k = dfly_lengths(q, t, rmax, 0.25f, 7), kc = dfly_lengths(q, t, rmax, 0.25f, 7, &cal);
        int sum = 0, sc = 0;
        for (int x : k) sum += x;
        for (int x : kc) sc += x;
        CHECK(sc <= sum, "σ %.2f B %d: the served calibration (all points ≤ the identity) gave more rows", sg, B);
        std::printf(" B %d %.2f · %.2f", B, double(sum) / B, double(sc) / B);
      }
      std::printf(" · the gate 0.25 (any B) %d\n", dfly_lengths({seq(c)}, {}, 0, 0.25f, 7)[0]);
    }
  }
  std::printf("[len] %s\n", bad ? "FAILED" : "all ok");
  return bad ? 1 : 0;
}
