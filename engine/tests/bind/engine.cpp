// Binding of the whole engine (engine/src) — iface 1 (common/docs/iface.md: init(cfg) → facts, fill / step / run by
// kind, draft_init(kind, args), speculative rounds, P125 pool books, P146 checkpoints in one pool all slots share) for
// the common server, plus the model's own test calls (gate taps, draft_at, the pre-iface init / step / fill / run forms
// the model's engine/tests use). Built by the server and the tests (tests/ext.py, family "engine": every source under
// src/). Every rank makes the same calls (the server mirrors rank 0's to the others, positional arguments only); rank
// 0's results are used.
//
// Kind table (iface 1 §1.3) — by row kind (P4979 prompt_pf, 2027-01-01): PROMPT / LAST / INJECT are prompt rows, the
// prefill-rule attention (P2025) at any M and on any path (eager, the decode path's ≤ 64 rows, packed prompts, lanes);
// DECODE and a verify (spec_round / spec_copy / VERIFY) are generated rows, the decode chain at any M (attn_dec_step
// on). The linears, experts, IndexPool and iHC give the same bits at any M. So a prompt row gets one form whatever
// piece it is read in — a prompt's last row as a step of its own (a restore at the P146 point before it), a short
// piece after a restored prefix, a packed prompt (server.prefill_pack, prompts ≤ server/model.py PACK_MAX_POS 64):
// the cold read's bits. The pre-iface forms without a kind (engine/tests) keep the shape rule (one row a sequence =
// generated). The optional fill_ckpt / last_ckpt (server.checkpoint_inside: Engine::ckpt_inside), ckpt_save_at
// (checkpoint_last) and last_save / last_load
// (checkpoint_resend) are bound. A verify step keeps the decode bits at any M (batch-invariant:
// docs/design.md), so spec_round_copy (decode.copy_shared) is: a copy's rows beside the others' leave their bits as
// they are.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "core/iface.h"
#include "core/log.h"
#include "disk_bind.h"
#include "iface_bind.h"
#include "kernels/sample/sample.h"
#include "lp_bind.h"
#include "model/dfly_len.h"
#include "model/model.h"
#include "model/patches.h"
#include "spec_bind.h"

namespace {
std::unique_ptr<hy41::Engine> g_e;

// ---- sampling state (spec_bind.h) --------------------------------------------------------------------------------
hy41::spb::Samp g_s;                // run()'s, sequences per call: logit_rows
hy41::spb::Pens g_pen;              // per slot; cnt == nullptr until the slot's first pen_begin
std::map<int, hy41::SpecSeq> g_sq;  // per slot: its speculative sequence
hy41::lpb::Glp g_glp;               // *opt* tok_lp: each slot's top and its last draw call's records

// ---- calls -----------------------------------------------------------------------------------------------------
// [engram] form: "fp8" (1, the served default) | "bf16" (0); the environment's HY41_ENGRAM_FORM wins (tests)
int engram_form(const std::string& v) {
  const char* e = std::getenv("HY41_ENGRAM_FORM");
  const std::string f = e && *e ? e : v.empty() ? "fp8" : v;
  if (f == "fp8") return 1;
  if (f == "bf16") return 0;
  qlog::fail("init", "engram form %s (fp8 | bf16)", f.c_str());
}

void init(const std::string& model, const std::string& table, int rank, const std::string& head_ip, int slots, int ctx,
          int max_rows, int logit_rows, int port, bool pool_warm, const std::string& eform = "") {
  hy41::EngineCfg c;
  c.model_dir = model, c.table = table, c.rank = rank, c.head_ip = head_ip, c.slots = slots, c.ctx = ctx;
  c.max_rows = std::max(max_rows, logit_rows), c.logit_rows = std::max(logit_rows, slots), c.port = port;
  c.engram_form = engram_form(eform);
  (void)pool_warm;  // (the managed pool needs no warm-up room)
  g_e = std::make_unique<hy41::Engine>(c);
  g_s.init(c.logit_rows);
  g_pen.init(slots, hy41::kVocab);
}
// iface 1 init(cfg) → facts (iface_bind.h). The pool and the drafter are the patches' (P125 kv_pool, draft_init):
// cfg.pool / cfg.draft only checked; world 2 only (the model's TP2 layout); links (world > 2) unused; extra
// "engram_form" (server/model.py init_extra: [engram] form).
py::dict init_cfg(const py::dict& d) {
  const hy41::ifb::Cfg c = hy41::ifb::read_cfg(d);
  if (c.world != 2) qlog::fail("init", "world %d — this engine builds for 2 ranks (server/model.py WORLDS)", c.world);
  if (c.draft && c.draft_kind != "dfly") qlog::fail("init", "drafter %s (this engine: dfly)", c.draft_kind.c_str());
  {
    py::gil_scoped_release nogil;
    init(c.model, c.table, c.rank, c.head_ip, c.slots, int(c.ctx), c.max_rows, c.logit_rows, c.port, c.pool,
         c.get("engram_form"));
  }
  // verify_rows: a copy round's rows of one sequence (the penalty kernels count ≤ kPenMaxX extra tokens a row)
  py::dict f = hy41::ifb::facts(c.world, hy41::kVocab, std::min(g_e->cfg().logit_rows, hy41::kPenMaxX + 1),
                               hy41::kDflyBlock - 1);
  f["drafter"] = "dfly";
  return f;
}

void engine_close() {
  hy41::dkb::shutdown();  // ([prefix]: its threads and pinned buffers before the engine)
  if (g_e) cudaStreamSynchronize(g_e->stream());
  g_sq.clear(), g_glp = hy41::lpb::Glp{};
  g_s.free_all(), g_pen.free_all();
  g_e.reset();
}

torch::Tensor rows_out(const float* lg, int R) { return hy41::spb::rows_out(lg, R, hy41::kVocab, g_e->stream()); }
// *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; lp_bind.h, kernels/lp/tok_lp.h): each draw call's
// records of the tokens it drew for the asking slots (the engine's kept raw rows of the last step: g_glp)
hy41::LpOut glp_rec(const std::vector<int>& rows, const std::vector<int>& t, int top) {
  return g_e->tok_lp_rows(rows, t, top);
}
// after a round / copy round: each emitted token's verify row (core/spec Spec::emit_rows)
void glp_round(const std::vector<hy41::SpecSeq*>& v, const std::vector<std::vector<int>>& out) {
  if (g_glp.on() && g_e->spec_obj()) g_glp.round(glp_rec, *g_e->spec_obj(), v, out);
}

torch::Tensor step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                   const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows) {
  for (int s : slot) g_sq.erase(s);
  const float* lg = g_e->step(ids, pos, slot, seq_start, all_logits, rows);
  return rows_out(lg, g_e->logit_rows_last());
}
// P4979 prompt_pf: the iface kind → the rows' kind for the engine's attention form (Engine::row_kind) while the call
// runs: PROMPT / LAST / INJECT prompt rows, DECODE generated rows (VERIFY: test_verify)
struct RowKind {
  explicit RowKind(int kind) { g_e->row_kind(kind == hy41::kDecode ? 0 : kind == hy41::kVerify ? -1 : 1); }
  ~RowKind() { g_e->row_kind(-1); }
};
// iface 1 step: kind VERIFY = a verify step (test_verify), the others by row kind (P4979; the kind table above)
torch::Tensor step_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  hy41::ifb::check_kind(kind, hy41::ifb::kStepKinds, "step");
  RowKind rk(kind);
  if (kind != hy41::kVerify) return step(ids, pos, slot, ss, all_logits, rows);
  g_e->test_verify(true);
  try {
    torch::Tensor t = step(ids, pos, slot, ss, all_logits, rows);
    g_e->test_verify(false);
    return t;
  } catch (...) {
    g_e->test_verify(false);
    throw;
  }
}

// A step that only fills caches (a prompt chunk before its last): its logits are not used.
void fill(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
          const std::vector<int>& seq_start) {
  for (int s : slot) g_sq.erase(s);
  g_e->step(ids, pos, slot, seq_start, false);
}
// iface 1 fill (PROMPT / INJECT): nxt (the token after the chunk) is not needed — the drafter's source is the last row
// of the step that gives the first token (each sequence's last row of every step is kept as it runs)
void fill_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
            const std::vector<int>& ss, const std::vector<int>& nxt) {
  (void)nxt;
  hy41::ifb::check_kind(kind, hy41::ifb::kFillKinds, "fill");
  RowKind rk(kind);
  fill(ids, pos, slot, ss);
}
std::vector<int> sub(const std::vector<int>& v, int a, int b) { return std::vector<int>(v.begin() + a, v.begin() + b); }
// fill_ckpt / last_ckpt: rows of the first split step when the one step would not give the split steps' bits
// (Engine::ci_merge false: P4803's head split differs between the two, or an odd first piece under P261), else 0 —
// a point outside the rows: 0 too (the one step then saves nothing: −1, buffer empty)
int split_at(bool kind_ok, const std::vector<int>& pos, const std::vector<int>& slot, long at) {
  if (!kind_ok || slot.size() != 1 || pos.empty() || at <= pos[0] || at > pos.back() || !g_e->ckpt_on()) return 0;
  return g_e->ci_merge(pos[0], at, pos.back() + 1) ? 0 : int(at - pos[0]);
}
// *opt* server.checkpoint_inside (docs/iface.md): fill of one sequence (PROMPT) that also saves its state at `at`,
// inside its rows, into checkpoint buffer id (Engine::ckpt_inside: the bytes ckpt_save stores after a fill that ends
// there) → the position saved, or −1 (buffer id empty — also when the fill throws, e.g. KV pool full)
long fill_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& ss, const std::vector<int>& nxt, long at, int id) {
  hy41::ifb::check_kind(kind, hy41::ifb::kFillKinds, "fill_ckpt");
  RowKind rk(kind);
  if (const int n = split_at(kind == hy41::kPrompt, pos, slot, at); n > 0) {  // the split steps themselves
    fill(sub(ids, 0, n), sub(pos, 0, n), slot, {0, n});
    const bool ok = g_e->ckpt_save(slot[0], id);
    fill(sub(ids, n, int(ids.size())), sub(pos, n, int(pos.size())), slot, {0, int(ids.size()) - n});
    return ok ? at : -1;
  }
  g_e->ckpt_inside(slot.size() == 1 && kind == hy41::kPrompt ? slot[0] : -1, at, id);
  try {
    fill_k(kind, ids, pos, slot, ss, nxt);
  } catch (...) {
    g_e->ckpt_inside(-1, 0, -1);  // (a throw before the step took it: no request left for a later one)
    g_e->ckpt_drop(id);
    throw;
  }
  return g_e->ckpt_inside_done();
}
// *opt* server.checkpoint_inside + checkpoint_last (docs/iface.md): a prompt's LAST step of one sequence (step(LAST, …,
// false, {}): its last row's logits and draft source kept for spec_begin) that also saves its state at `at`, inside its
// rows, into checkpoint buffer id — the same Engine::ckpt_inside as fill_ckpt → the position saved, or −1
long last_ckpt(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
               const std::vector<int>& ss, long at, int id) {
  hy41::ifb::check_kind(kind, hy41::ifb::kStepKinds, "last_ckpt");
  RowKind rk(kind);
  if (const int n = split_at(kind == hy41::kLast, pos, slot, at); n > 0) {  // the split steps themselves
    fill(sub(ids, 0, n), sub(pos, 0, n), slot, {0, n});
    const bool ok = g_e->ckpt_save(slot[0], id);
    step(sub(ids, n, int(ids.size())), sub(pos, n, int(pos.size())), slot, {0, int(ids.size()) - n}, false, {});
    return ok ? at : -1;
  }
  g_e->ckpt_inside(slot.size() == 1 && kind == hy41::kLast ? slot[0] : -1, at, id);
  try {
    step(ids, pos, slot, ss, false, {});
  } catch (...) {
    g_e->ckpt_inside(-1, 0, -1);
    g_e->ckpt_drop(id);
    throw;
  }
  return g_e->ckpt_inside_done();
}

// A step, then one token per sequence from its last row. Per sequence b: temp (0 = greedy), top_k (0 = off), top_p,
// min_p, seed and ctr (Philox counter: the new token's position), penalties (rep, freq, pres; (1, 0, 0) = off — a
// penalised sequence needs pen_begin first, its sampled token is counted here). Returns the tokens (host).
std::vector<int> run(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                     const std::vector<int>& seq_start, const std::vector<double>& temp, const std::vector<int>& top_k,
                     const std::vector<double>& top_p, const std::vector<double>& min_p,
                     const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr, const std::vector<double>& rep,
                     const std::vector<double>& freq, const std::vector<double>& pres) {
  const int B = int(slot.size());
  if (B > g_s.cap) qlog::fail("run", "%d sequences > %d", B, g_s.cap);
  cudaStream_t s = g_e->stream();
  for (int x : slot) g_sq.erase(x);
  float* lg = const_cast<float*>(g_e->step(ids, pos, slot, seq_start, false));
  const bool pen = g_s.put(g_pen, slot, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres, s);
  std::vector<int> t = g_s.draw(lg, B, hy41::kVocab, pen, s);
  if (g_glp.on()) {  // (*opt* tok_lp: sequence b's token from logit row b)
    std::vector<std::vector<int>> lr(static_cast<size_t>(B)), tk(static_cast<size_t>(B));
    for (int b = 0; b < B; b++) lr[size_t(b)] = {b}, tk[size_t(b)] = {t[size_t(b)]};
    g_glp.after(glp_rec, slot, lr, tk);
  }
  return t;
}

// iface 1 run (LAST / DECODE): the shape rule, then the sampling as run()
std::vector<int> run_k(int kind, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                       const std::vector<int>& ss, const std::vector<double>& temp, const std::vector<int>& top_k,
                       const std::vector<double>& top_p, const std::vector<double>& min_p,
                       const std::vector<int64_t>& seed, const std::vector<int64_t>& ctr,
                       const std::vector<double>& rep, const std::vector<double>& freq,
                       const std::vector<double>& pres) {
  hy41::ifb::check_kind(kind, hy41::ifb::kRunKinds, "run");
  RowKind rk(kind);
  return run(ids, pos, slot, ss, temp, top_k, top_p, min_p, seed, ctr, rep, freq, pres);
}

// Penalty state of a slot: the prompt's tokens marked, no generated tokens yet.
void pen_begin(int slot, const std::vector<int>& prompt) { g_pen.begin(slot, prompt, g_e->stream()); }
// Generated tokens the server put in itself (a forced </think>, tool_choice's forced call start) count as generated.
void pen_add(int slot, const std::vector<int>& toks) { g_pen.add(slot, toks, g_e->stream()); }

// ---- DFly2 (model/dfly.cc; model.h SpecSeq) ----------------------------------------------------------------------
std::vector<hy41::SpecSeq*> seqs_of(const std::vector<int>& slots) { return hy41::spb::seqs_of(g_sq, slots); }
// the first token from the last step's logits row lrow (counter = its position); draft: the drafts from that row at once
int spec_begin(int slot, double temp, int64_t seed, int lrow, int top_k, double top_p, double min_p, double rep,
               double freq, double pres, bool draft) {
  g_sq[slot] = hy41::spb::seq_of(g_pen, slot, temp, seed, top_k, top_p, min_p, rep, freq, pres, "spec");
  hy41::SpecSeq& r = g_sq[slot];
  const int tok = g_e->spec_first(r, lrow);
  g_glp.after(glp_rec, {slot}, {{lrow}}, {{tok}});  // (*opt* tok_lp: the first token's record)
  if (draft) g_e->spec_draft({&r});
  return tok;
}
void spec_draft(const std::vector<int>& slots) { g_e->spec_draft(seqs_of(slots)); }
std::vector<std::vector<int>> spec_round(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps) {
  auto v = hy41::spb::round_seqs(g_sq, slots, caps, hy41::spb::kCapsKeep);
  auto out = g_e->spec_round(v, draft_next);
  glp_round(v, out);
  return out;
}
// *opt* decode.copy_shared (P168 copy drafts in shared rounds; docs/iface.md): spec_round with copies[i] verified in
// place of sequence i's drafts (model.h Engine::spec_round_copy)
std::vector<std::vector<int>> spec_round_copy(const std::vector<int>& slots, bool draft_next, const std::vector<int>& caps,
                                              const std::vector<std::vector<int>>& copies) {
  auto v = hy41::spb::round_seqs(g_sq, slots, caps, hy41::spb::kCapsKeep);
  auto out = g_e->spec_round_copy(v, copies, draft_next);
  glp_round(v, out);
  return out;
}
std::vector<int> spec_copy(int slot, const std::vector<int>& copy, int cap, int follow, bool draft_next) {
  auto v = seqs_of({slot});
  v[0]->cap = cap;
  auto out = g_e->spec_copy(*v[0], copy, follow, draft_next);
  glp_round(v, {out});
  return out;
}
torch::Tensor spec_logits() {
  int R = 0;
  const float* lg = g_e->spec_logits(&R);
  return rows_out(lg, R);
}
torch::Tensor draft_logits() {  // the last drafting's [drafts · B, V] (draft-major)
  int R = 0;
  const float* lg = g_e->draft_logits(&R);
  return rows_out(lg, R);
}
std::map<std::string, double> spec_stats(bool reset) {
  const hy41::SpecStats s = g_e->spec_stats(reset);
  std::map<std::string, double> m{{"ms_verify", s.ms_verify}, {"ms_accept", s.ms_accept}, {"ms_commit", s.ms_commit},
                                  {"ms_draft", s.ms_draft}, {"rounds", double(s.rounds)}, {"seqs", double(s.seqs)},
                                  {"rows", double(s.rows)}, {"verified", double(s.verified)},
                                  {"accepted", double(s.accepted)}, {"emitted", double(s.emitted)}};
  const hy41::Engine::GraphCtr g = g_e->graph_ctr(reset);  // HY41_GRAPH_CTR (model.h): conc_prof's [graph] line
  if (g.steps) {
    m["g_steps"] = double(g.steps), m["g_eager"] = double(g.eager), m["g_capt"] = double(g.capt);
    m["g_pre_ms"] = g.pre_ms, m["g_run_ms"] = g.run_ms, m["g_gpu_ms"] = g.gpu_ms, m["g_gpu_n"] = double(g.gpu_n);
    for (int k = 0; k < 3; k++) m["g_run" + std::to_string(k)] = g.run_k[k], m["g_gpu" + std::to_string(k)] = g.gpu_k[k];
  }
  return m;
}

void sync_device() {
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) qlog::fail("engine", "sync: %s", cudaGetErrorString(e));
}
std::vector<std::tuple<std::string, int, double, long>> prof() {
  std::vector<std::tuple<std::string, int, double, long>> out;
  for (auto& p : hy41::prof_take()) out.emplace_back(p.what, p.line, p.ms, p.n);
  return out;
}
void reset(int slot) {
  g_sq.erase(slot), g_glp.drop(slot);  // (logit_bias / tok_lp: reset clears them — the engine's side in reset)
  g_e->reset(slot);
}

// ---- P125: the server's paths once each before the pool takes the room left -------------------------------------
// (a prefill chunk of max_rows and prompt_lp over its rows, a 100-row step, decode through run() greedy with penalties
// and sampled, a logit_rows-row all-logits step, every slot together, and with DFly a greedy and a sampled round over
// every slot), then every slot reset. Same calls on every rank.
void warm_up() {
  const hy41::EngineCfg& c = g_e->cfg();
  const int S = c.slots, LR = c.logit_rows, R = std::max(1, std::min(c.max_rows, c.ctx - 2 * LR - 64));
  auto ids = [](int n, int o) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = 1000 + int((long(o + i) * 7919) % 90000);
    return v;
  };
  auto seq = [](int a, int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = a + i;
    return v;
  };
  for (int s = 0; s < S; s++) reset(s), pen_begin(s, {});
  g_pen.put(std::vector<int>(std::max(c.ctx, 4096)), g_e->stream());  // pen_begin's prompt copies (≤ ctx ids)
  const int m = std::min(100, R);
  fill(ids(m, 0), seq(0, m), {0}, {0, m});
  reset(0);
  fill(ids(R, 0), seq(0, R), {0}, {0, R});
  g_e->prompt_lp(0, std::vector<int>(R, -1), hy41::kLpTop);  // (its records for a prompt step's rows: taken now)
  int p = R;
  int t = run({ids(1, p)[0]}, {p}, {0}, {0, 1}, {0.0}, {0}, {1.0}, {0.0}, {1}, {p + 1}, {1.1}, {0.0}, {0.0})[0];
  p++;
  t = run({t}, {p}, {0}, {0, 1}, {1.0}, {0}, {1.0}, {0.0}, {2}, {p + 1}, {1.0}, {0.0}, {0.0})[0];
  p++;
  const int v = std::min(LR, R);
  g_e->step(ids(v, p), seq(p, v), {0}, {0, v}, true);
  p += v;
  std::vector<int> tk(S), ps(S), sl(S), st(S + 1);
  for (int s = 0; s < S; s++) tk[s] = 1000 + s, ps[s] = s ? 0 : p, sl[s] = s, st[s + 1] = s + 1;
  g_e->step(tk, ps, sl, st, false);
  if (g_e->dfly() && LR >= hy41::kDflyBlock * S) {
    for (int s = 0; s < S; s++) spec_begin(s, 0.0, s + 1, s, 0, 1.0, 0.0, 1.0, 0.0, 0.0, true);
    std::vector<int> all(S);
    for (int s = 0; s < S; s++) all[s] = s;
    spec_round(all, true, {});
    for (int s = 0; s < S; s++) g_sq.at(s).temp = 0.8f;
    spec_round(all, false, {});
  }
  for (int s = 0; s < S; s++) reset(s);
  CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
}
size_t kv_pool_init(double reserve_gib, double max_gib, bool warm) {
  if (!g_e->kv_pool()) return 0;
  if (warm) warm_up();
  return g_e->kv_pool_init(reserve_gib, max_gib);
}

// iface 1 draft_init(kind, args) → facts: the DFly2.1 drafter (model.dfly_layers.*) on every rank. args (server/model.py
// draft_args, the same on every rank): "round_cost" + "rmax" (drafter rule ①: ms of a round by B sequences and R verify
// rows, flattened [B][rmax + 1] → spec_round_cost, a collective — model/dfly_len.h picks each round's rows by it; left
// out: none), "calib" (the confidence's calibration, x / y pairs → spec_calib; left out: none), "gate" (the no-table
// threshold on Π σ(conf)) — the engine reads it as HY41_DFLY_GATE (left out: the environment's / the default)
py::dict draft_init(const std::string& kind, const py::dict& args) {
  if (kind != "dfly") qlog::fail("engine", "draft_init: drafter %s (this engine: dfly)", kind.c_str());
  std::vector<float> cost, cal;
  int rmax = 0;
  for (const auto& kv : args) {
    const std::string k = kv.first.cast<std::string>();
    if (k == "gate") setenv("HY41_DFLY_GATE", std::to_string(kv.second.cast<double>()).c_str(), 1);
    else if (k == "round_cost") cost = kv.second.cast<std::vector<float>>();
    else if (k == "rmax") rmax = kv.second.cast<int>();
    else if (k == "calib") cal = kv.second.cast<std::vector<float>>();
    else qlog::fail("engine", "draft_init: unknown argument %s", k.c_str());
  }
  if (!cost.empty() && (rmax < 1 || cost.size() % size_t(rmax + 1)))
    qlog::fail("engine", "draft_init: round_cost of %zu values, not B rows of rmax %d + 1", cost.size(), rmax);
  {
    py::gil_scoped_release nogil;
    g_e->dfly_init();
    g_e->spec_round_cost(cost, rmax);  // (empty: none — both ranks alike)
    g_e->spec_calib(cal);              // (empty: none)
  }
  py::dict f;
  f["drafts"] = hy41::kDflyBlock - 1;
  f["drafter"] = "dfly";
  f["rmax"] = cost.empty() ? 0 : rmax;
  return f;
}

// (resid [Ln, n, 4, H], attn [Ln, n, H], ffn [Ln, n, H], route [Ln, n, 16], engram [4, n, 4, H], sel [12, n, 2048],
// hidden [n, H]) copies of the taps (layers: the listed ones, empty = all 42)
std::vector<torch::Tensor> taps(const std::vector<int>& layers) {
  cudaStreamSynchronize(g_e->stream());
  const long n = g_e->ntaps();
  std::vector<int> ls = layers;
  if (ls.empty())
    for (int i = 0; i < hy41::kLayers; i++) ls.push_back(i);
  const long Ln = long(ls.size());
  auto bf = torch::dtype(torch::kBFloat16).device(torch::kCUDA);
  auto i32 = torch::dtype(torch::kInt32).device(torch::kCUDA);
  auto r = torch::empty({Ln, n, 4, hy41::kHidden}, bf), a = torch::empty({Ln, n, hy41::kHidden}, bf);
  auto f = torch::empty({Ln, n, hy41::kHidden}, bf), rt = torch::empty({Ln, n, hy41::kTopK}, i32);
  const size_t R = size_t(n) * hy41::kHcDim, H = size_t(n) * hy41::kHidden, K = size_t(n) * hy41::kTopK;
  for (long j = 0; j < Ln; j++) {
    const size_t L = size_t(ls[j]);
    cudaMemcpy((hy41::bf16*)r.data_ptr() + j * R, g_e->tap_resid() + L * R, R * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((hy41::bf16*)a.data_ptr() + j * H, g_e->tap_attn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy((hy41::bf16*)f.data_ptr() + j * H, g_e->tap_ffn() + L * H, H * 2, cudaMemcpyDeviceToDevice);
    cudaMemcpy(rt.data_ptr<int>() + j * K, g_e->tap_route() + L * K, K * 4, cudaMemcpyDeviceToDevice);
  }
  auto e = torch::empty({4, n, 4, hy41::kHidden}, bf), sel = torch::empty({12, n, hy41::kIdxTop}, i32);
  auto h = torch::empty({n, hy41::kHidden}, bf);
  cudaMemcpy(e.data_ptr(), g_e->tap_engram(), 4 * R * 2, cudaMemcpyDeviceToDevice);
  cudaMemcpy(sel.data_ptr(), g_e->tap_sel(), size_t(12) * n * hy41::kIdxTop * 4, cudaMemcpyDeviceToDevice);
  cudaMemcpy(h.data_ptr(), g_e->tap_hidden(), H * 2, cudaMemcpyDeviceToDevice);
  return {r, a, f, rt, e, sel, h};
}
}  // namespace

// Engine work runs without the GIL (arguments are converted before, results after), so the server's HTTP threads keep
// reading bodies and streaming while a step, a prompt chunk or the load is in flight. Nothing here calls into Python.
// ---- images (model/vision.h; server/media.py feed / place): every call mirrored (the pixels travel in the call; the
// replicated tower gives the same bits on both ranks) ---------------------------------------------------------------
hy41::Vision& tower() {
  if (!g_e->vision()) qlog::fail("vision", "this engine has no vision tower (the tensor table does not place vit.*)");
  return *g_e->vision();
}
// one picture, uint8 [H, W, 3] on the cpu (server/media.py Item.pixels: H, W multiples of 32) → the tower's rows
// [R][3072] (held until the next encode); returns R
int vision_encode(torch::Tensor px) {
  TORCH_CHECK(px.device().is_cpu() && px.dtype() == torch::kUInt8 && px.dim() == 3 && px.size(2) == 3,
              "vision_encode: pixels uint8 [H, W, 3] on the cpu");
  const torch::Tensor c = px.contiguous();
  hy41::Vision& v = tower();
  py::gil_scoped_release nogil;
  v.encode(c.data_ptr<uint8_t>(), int(c.size(0)), int(c.size(1)));
  return v.out_rows();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using nogil = py::call_guard<py::gil_scoped_release>;
  // ---- iface 1 (common/docs/iface.md §1.2; registered first: the pre-iface forms below are overloads) ----------------
  m.def("init", &init_cfg, py::arg("cfg"));
  m.def("close", &engine_close, nogil());
  m.def("fill", &fill_k, nogil());
  m.def("step", &step_k, py::arg("kind"), py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("ss"),
        py::arg("all_logits"), py::arg("rows") = std::vector<int>{}, nogil());
  m.def("run", &run_k, nogil());
  m.def("reset", &reset, nogil());
  m.def("pen_begin", &pen_begin, nogil());
  m.def("pen_add", &pen_add, nogil());
  m.def("draft_init", &draft_init, py::arg("kind"), py::arg("args"));
  m.def("spec_begin", &spec_begin, py::arg("slot"), py::arg("temp"), py::arg("seed"), py::arg("lrow"),
        py::arg("top_k") = 0, py::arg("top_p") = 1.0, py::arg("min_p") = 0.0, py::arg("rep") = 1.0,
        py::arg("freq") = 0.0, py::arg("pres") = 0.0, py::arg("draft") = true, nogil());
  m.def("spec_round", &spec_round, py::arg("slots"), py::arg("draft_next") = true, py::arg("caps") = std::vector<int>{},
        nogil());
  m.def("spec_copy", &spec_copy, py::arg("slot"), py::arg("copy"), py::arg("cap") = 0, py::arg("follow") = -1,
        py::arg("draft_next") = true, nogil());
  m.def("spec_round_copy", &spec_round_copy, py::arg("slots"), py::arg("draft_next"), py::arg("caps"),
        py::arg("copies"), nogil());  // *opt* decode.copy_shared
  m.def("spec_draft", &spec_draft, nogil());
  // the server put token in place of the last one: no target row produced it — its drafts go, the next round verifies none
  m.def("spec_last", [](int s, int tok) {
    auto& q = g_sq.at(s);
    if (tok != q.last) q.src_ok = false;
    q.last = tok, q.drafts.clear(), q.conf.clear();
  }, py::arg("slot"), py::arg("token"));
  // iface *opt* spec_mask (P808 tool_grammar / response_format, server/grammar.py): the slot's next draw only among
  // the ids whose bit is set (rows of ⌈vocab / 32⌉ little-endian uint32 words; b"" clears) — core/spec gm_set, which
  // the rounds' Spec applies (spec_first's row, a round's verify rows)
  m.def("spec_mask", [](int s, const py::bytes& mask) {
    const std::string v = mask;
    hy41::Spec* sp = const_cast<hy41::Spec*>(g_e->spec_obj());
    if (!sp) qlog::fail("spec_mask", "the rounds' Spec is not made yet (dfly_init)");
    py::gil_scoped_release nogil;
    sp->gm_set(s, v.data(), v.size());
  }, py::arg("slot"), py::arg("mask"));
  m.def("spec_drafts", [](int s) { return g_sq.at(s).drafts; });
  m.def("spec_conf", [](int s) { return g_sq.at(s).conf; });  // per draft: the confidence head's logit (or empty)
  m.def("spec_qp", [](int s) {  // conc_prof [calib]: per pending draft σ(conf) — the verify rule's per-draft estimate
    std::vector<float> v;
    for (float c : g_sq.at(s).conf) v.push_back(hy41::dfly_sigm(c));
    return v;
  });
  m.def("spec_verified", []() { return g_e->spec_verified(); });
  m.def("spec_stats", &spec_stats, py::arg("reset") = true);
  // *opt* prompt_lp(row0, targets, top) → (lp, rank, ids, lps): prompt log-probabilities (model/lp.cc)
  hy41::lpb::def(m, [](int row0, const std::vector<int>& t, int top) { return g_e->prompt_lp(row0, t, top); });
  // *opt* logit_bias(slot, ids, vals) M · tok_lp(slot, top) M (−1 off) · tok_lp_out(slot) P → (lp, rank, ids, lps)
  hy41::lpb::def_tok(m, g_glp, []() -> hy41::TokLp& { return g_e->tok_lp(); });
  // *opt* [prefix] disk_* (tests/bind/disk_bind.h) over this engine's own caches; a load's slot as ckpt_share leaves it
  hy41::dkb::def(m, [] {
    using namespace hy41;
    dkb::Src o;
    Engine* e = g_e.get();
    auto dev = [](const Engine::DiskRange& r) { return dio::Dev{r.tag, r.p, r.bytes}; };
    o.layout = [e] { return e->disk_layout(); };
    o.align = [] { return 512L; };
    o.rows = [e, dev](int slot, long a, long b) {
      std::vector<dio::Dev> v;
      for (const auto& r : e->disk_rows(slot, a, b)) v.push_back(dev(r));
      return v;
    };
    o.rows_below = [e, dev](int slot, long q) {
      std::vector<dio::Dev> v;
      for (const auto& r : e->disk_rows_below(slot, q)) v.push_back(dev(r));
      return v;
    };
    o.ck = [e, dev](int slot, long) {
      std::vector<std::pair<size_t, dio::Dev>> v;
      for (const auto& r : e->disk_ck(slot)) v.push_back({r.off, dev(r)});
      return v;
    };
    o.ck_ptr = [e](int id) { return e->ckpt_buf(id); };
    o.ck_pos = [e](int id) { return e->ckpt_pos(id); };
    o.ck_slot = [e](int id) { return e->ckpt_slot(id); };
    o.reserve = [e](int dst, long q) { e->disk_reserve(dst, q); };
    o.placed = [e](int d, long q, const std::vector<int>& ids) {
      g_sq.erase(d);
      e->disk_placed(d, q, ids);
    };
    o.reset = [](int d) { reset(d); };
    o.guard = [e](std::function<void(int, int, long)> g) { e->disk_guard = std::move(g); };
    o.comm = &e->comm(), o.stream = e->stream(), o.rank = e->cfg().rank, o.world = e->comm().world();
    return o;
  });
  // P146 prefix_ckpt (model.h): n buffers all slots share; a restored or shared slot's speculative sequence starts again
  m.def("ckpt_on", []() { return g_e->ckpt_on(); });
  m.def("ckpt_init", [](int n) { g_e->ckpt_init(n); }, nogil());
  m.def("ckpt_save", [](int s, int id) { return g_e->ckpt_save(s, id); }, nogil());
  m.def("ckpt_restore", [](int s, int id) { g_sq.erase(s); return g_e->ckpt_restore(s, id); }, nogil());
  // *opt* server.checkpoint_last (docs/iface.md): after a prompt's LAST step, the state at q (≤ 12 rows back) — model.h
  m.def("ckpt_save_at", [](int s, int id, long q) { return g_e->ckpt_save_at(s, id, q); }, nogil());
  m.def("fill_ckpt", &fill_ckpt, nogil());  // *opt* server.checkpoint_inside
  m.def("last_ckpt", &last_ckpt, nogil());  // *opt* server.checkpoint_inside + checkpoint_last
  // *opt* server.checkpoint_resend (docs/iface.md): right after a prompt's LAST step (before spec_begin) its state at the
  // prompt's end + the draft source (model.h last_save); last_load restores it with logit row 0 as that step left it —
  // spec_begin(slot, …, lrow 0) next, as after the cold read's step
  m.def("last_save", [](int s, int id) { return g_e->last_save(s, id); }, nogil());
  m.def("last_load", [](int s, int id) {
    const long q = g_e->last_load(s, id);
    if (q >= 0) g_sq.erase(s);
    return q;
  }, nogil());
  m.def("ckpt_share", [](int d, int id) { g_sq.erase(d); return g_e->ckpt_share(d, id); }, nogil());
  m.def("ckpt_drop", [](int id) { g_e->ckpt_drop(id); }, nogil());
  m.def("ckpt_need", [](long pos) { return g_e->ckpt_need(pos); });
  m.def("ckpt_chunks", [](int id) { return g_e->ckpt_chunks(id); });
  m.def("ckpt_pos", [](int id) { return g_e->ckpt_pos(id); });
  m.def("ckpt_slot", [](int id) { return g_e->ckpt_slot(id); });
  // P125 kv_pool: the pool (every rank, the server mirrors it) and its books (rank 0's queries, not mirrored). Nothing
  // is mapped twice here (a share copies the rows): a slot's chunks are all its own
  m.def("kv_pool_init", &kv_pool_init, py::arg("reserve_gib"), py::arg("max_gib") = 0.0, py::arg("warm") = true, nogil());
  m.def("kv_on", []() { return g_e->kv_pool(); });
  m.def("kv_total", []() { return g_e->kv_total(); });
  m.def("kv_free", []() { return g_e->kv_free(); });
  m.def("kv_need", [](long tokens) { return g_e->kv_need(tokens); });
  m.def("kv_held", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_sole", [](int slot) { return g_e->kv_held(slot); });
  m.def("kv_shared", [](long) { return size_t(0); });
  m.def("kv_copies", [](long) { return size_t(0); });
  m.def("mem_free", []() { return g_e->mem_free_gib(); }, nogil());  // [rank0, rank1] MemAvailable GiB (collective)
  m.def("history", [](int s) { return g_e->history(s); });
  m.def("set_history", [](int s, int n) { g_sq.erase(s), g_e->set_history(s, n); });
  m.def("patch", [](const std::string& n, bool on) { hy41::patch::set(n, on); });  // tests: A / B in one process
  m.def("patch_on", [](const std::string& n) { return hy41::patch::on(n); });
  // tests (pf_timeline's patch arms): FNV-1a 64 of the last step's head inputs (R, the FFN output, post weights) of
  // rows 0 … rows − 1, 16 hex digits — the same bits print the same
  m.def("hidden_hash", [](int rows) {
    py::gil_scoped_release rel;
    return g_e->hidden_hash(rows);
  }, py::arg("rows"));
  m.def("sync", &sync_device);
  m.def("sync_mode", [](int x) { hy41::set_sync_mode(x); });
  m.def("prof", &prof);
  m.def("spec_logits", &spec_logits, nogil());
  m.def("spec_pos", [](int s) { return g_sq.at(s).pos; });

  // ---- the model's own tests --------------------------------------------------------------------------------------
  // pre-iface forms (engine/tests: gate, step_prof, conc_prof, …): init(model, table, rank, head_ip, slots, ctx,
  // max_rows, logit_rows, port), step / fill / run without a kind (the shape rule), dfly_init()
  m.def("init", &init, py::arg("model"), py::arg("table"), py::arg("rank"), py::arg("head_ip"), py::arg("slots"),
        py::arg("ctx"), py::arg("max_rows"), py::arg("logit_rows"), py::arg("port"), py::arg("pool_warm") = false,
        py::arg("engram_form") = std::string(), nogil());
  m.def("step", &step, py::arg("ids"), py::arg("pos"), py::arg("slot"), py::arg("seq_start"), py::arg("all_logits"),
        py::arg("rows") = std::vector<int>{}, nogil());
  m.def("fill", &fill, nogil());
  m.def("run", &run, nogil());
  m.def("engram_init", []() { g_e->engram_init(); }, nogil());
  m.def("dfly_init", []() { g_e->dfly_init(); }, nogil());
  m.def("test_verify", [](bool v) { g_e->test_verify(v); });  // tests: step() as a verify step (step kind)
  m.def("ckpt_cap", []() { return g_e->ckpt_cap(); });
  m.def("ckpt_bytes", [](long pos) { return g_e->ckpt_bytes(pos); });
  m.def("ckpt_held", [](int s) { return g_e->ckpt_held(s); });
  // tests (ckpt_inside_check): FNV-1a 64 of buffer id's bytes (every byte ckpt_save copies), 16 hex digits; "" empty
  m.def("ckpt_hash", [](int id) {
    py::gil_scoped_release rel;
    const uint8_t* p = g_e->ckpt_buf(id);
    if (!p) return std::string();
    std::vector<uint8_t> h(g_e->ckpt_bytes(0));
    CUDA_CHECK(cudaStreamSynchronize(g_e->stream()));
    CUDA_CHECK(cudaMemcpy(h.data(), p, h.size(), cudaMemcpyDeviceToHost));
    uint64_t f = 1469598103934665603ull;
    for (uint8_t b : h) f = (f ^ b) * 1099511628211ull;
    char s[17];
    std::snprintf(s, sizeof s, "%016llx", (unsigned long long)f);
    return std::string(s);
  });
  m.def("set_taps", [](const std::vector<int>& rows) { g_e->set_taps(rows); });
  m.def("taps", &taps, py::arg("layers") = std::vector<int>{});
  m.def("dbg_layer", [](int L) { g_e->dbg_layer = L; });
  // gate diagnostics: {name: uint8 [n, bytes a row]} of the last step's layer dbg_layer (this rank's view)
  m.def("dbg", []() {
    cudaStreamSynchronize(g_e->stream());
    std::map<std::string, torch::Tensor> out;
    const long n = g_e->ntaps();
    for (auto& d : g_e->dbg()) {
      auto t = torch::empty({n, d.width}, torch::dtype(torch::kUInt8).device(torch::kCUDA));
      cudaMemcpy(t.data_ptr(), d.p, size_t(n) * d.width, cudaMemcpyDeviceToDevice);
      out[d.name] = t;
    }
    return out;
  });
  m.def("draft_logits", &draft_logits, nogil());
  // images (server/media.py): vision_encode → the tower's rows; vision_stage(r0, n, d0): rows r0 … of them to staging rows
  // d0 …; set_input_embeds(rows): the next step's rows that take the staging rows; set_mrope(slot, pos3, delta)
  m.def("vision_encode", &vision_encode, py::arg("pixels"));
  m.def("vision_stage", [](int r0, int n, int d0) { tower().stage(r0, n, d0); }, py::arg("r0"), py::arg("n"),
        py::arg("d0"), nogil());
  m.def("set_input_embeds", [](const std::vector<int>& rows) { g_e->set_input_embeds(rows); }, py::arg("rows"), nogil());
  m.def("set_mrope", [](int s, const std::vector<int>& pos3, int delta) { g_e->set_mrope(s, pos3, delta); },
        py::arg("slot"), py::arg("pos3"), py::arg("delta"), nogil());
  m.def("vision_rows", [] { return g_e->vision() ? g_e->vision()->out_rows() : 0; });
  // test: greedy drafts at anchor (last, pos) of slot from its kept source (the last row of its last step, position
  // pos − 1) → the drafts
  m.def("draft_at", [](int s, int last, int pos) {
    hy41::SpecSeq q;
    q.slot = s, q.last = last, q.pos = pos, q.src_ok = true;
    g_e->spec_draft({&q});
    return q.drafts;
  }, nogil());
}
