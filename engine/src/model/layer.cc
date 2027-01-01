// layer.cc — the Hy4.1 flash op table on core/program (HY4's, the linears on the checkpoint's formats): per layer kind the kernel calls in forward order (docs/model.md;
// the eager plan is the forward), each with what it reads and writes, its row rule, the collective after it and the
// weights it reads. The derived plans move these calls only (core/program.h) — decode / verify: side streams (each
// side op gated by its patch: P754 attn_side, P755 shared_side, P756 engram_early, P757 route_side, P759 dec_side; the
// streams as hinted: 1 attention pieces and the shared expert, 2 the router, 3 P759, 4 the Engram lookups), P350
// prefetch windows (0 FFN all-reduce, 1 attention o all-reduce, 2 DSA candidates, 3 DSA partials), P383 graph parts;
// one prefill sequence: P260 lanes + P261 sequence parallel (q_a ‖ kv_a, router, latent down; P4782: the iHC boundaries,
// output norms and Engram update too — the o_proj / latent up all-reduces then reduce-scatters) — so each is bitwise the
// eager plan.
//
// Kinds: dsa / swa attention × dense / moe FFN, with or without the Engram update at the layer's start (1, 11, 21, 31;
// its lookups + all-reduce `hoist`ed in a prefill chunk's lanes under the previous FFN front).
// pre: embed + Engram hashes. post: hc_head → model.norm → lm_head (the logit rows) and the vocabulary halves' gather.
// A lane (PCtx::lane ≥ 0) is a sub-step of one prefill sequence: rows r0 … r0 + n − 1 with lane-relative AttnRows
// (step()) and its own IdxSeq (d_lseq_); row-wise calls only offset their rows.
#include <algorithm>
#include <cstring>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace hy41 {

namespace {
POp op(std::string n, std::vector<int> rd, std::vector<int> wr, Rows rows) {
  POp o;
  o.name = std::move(n), o.reads = std::move(rd), o.writes = std::move(wr), o.rows = rows;
  o.sp = false;  // (sequence parallel only where named: P261's projections, P4782's residual path)
  return o;
}
constexpr int kQkvN = kQLora + kKvRow;  // the fused q_a ‖ kv_a output row (c_q 1024 ‖ kv 576)
constexpr int kEngRows = 1024;          // the Engram projection's fp32 scratch rows (model.cc ep32_)
// a weight's bytes for the L2 prefetch windows (P350): the copy its decode kernel reads
void mat(const Lin& l, std::vector<L2Range>& v) {
  if (l.pk) v.push_back(L2Range{l.pk, size_t(l.npad / 16) * (l.k / 32) * 768});
  else if (l.w) v.push_back(L2Range{l.w, size_t(l.npad) * l.k * 2});
}
void mat(const GemmLin& g, std::vector<L2Range>& v) {
  if (g.w) v.push_back(L2Range{g.w, size_t(g.npad) * g.k});
}
void fn(const IhcW& w, std::vector<L2Range>& v) { v.push_back(L2Range{w.fn, size_t(w.nm) * kHcDim * 4}); }
// a launch the side streams' joins treat as a programmatic dependent (cut before it: P1300 EXL3, P380 attention /
// IndexPool, P2411 iHC, P077 collectives)
std::function<bool(int)> pdl() { return [](int) { return true; }; }
POp side(POp o, int stream, patch::Id gate) {
  o.side = true, o.stream = stream, o.gate = gate;
  return o;
}
// P4782 ihc_sp: a row-wise replicated op of the residual path (iHC boundary, output norm, Engram update) sequence
// parallel under P261 — then the all-reduces whose sums only these ops read are reduce-scatters (core/program)
POp sp_ihc(POp o) {
  o.sp = true, o.sp_gate = patch::ihc_sp;
  return o;
}
// all-gather of a flat block of `bytes` a rank (as rows of ≤ 1 MiB), asynchronous: its ticket — the DSA candidates' and
// partials' gathers below. Hy4's own copy of core/lanes' ag_flat_async (Hy4 was its one user; it leaves the common
// frame), the same piece and call: the same bytes
int flat_gather_async(Comm& c, const void* send, void* recv, size_t bytes, cudaStream_t s) {
  size_t w = bytes;
  int m = 1;
  while (w > (size_t(1) << 20) && w % 32 == 0) w /= 2, m *= 2;
  const AgPiece q{send, recv, (long long)w, (long long)w, 0, (long long)bytes, int(w)};
  return c.all_gather_rows_async(&q, 1, m, s);
}
}  // namespace

void Engine::build_program() {
  Bufs& b = b_;
  Program& p = prog_;
  const long H2 = long(kHidden) * 2;
  // ---- buffers ([max_rows] rows; the head's logit rows, the hashes and the caches whole)
  b.R = p.buf("R", R_, long(kHcDim) * 2), b.INP = p.buf("INP", inp_, H2), b.AOUT = p.buf("AOUT", aout_, H2);
  b.FOUT = p.buf("FOUT", fout_, H2), b.ZB = p.buf("ZB", zb_, H2), b.PA = p.buf("PA", post_a_, 16);
  b.PF = p.buf("PF", post_f_, 16), b.QKV = p.buf("QKV", qkv_, kQkvN * 2), b.ZS = p.buf("ZS", zs_, H2);
  b.CQ = p.buf("CQ", cq_, kQLora * 2), b.KROW = p.buf("KROW", krow_, kKvRow * 2);
  b.Q = p.buf("Q", q_, 32 * kQkDim * 2), b.Q576 = p.buf("Q576", q576_, 32 * kKvRow * 2);
  b.O = p.buf("O", o_, 32 * kKvLora * 2), b.G = p.buf("G", g_, 32 * kVDim * 2), b.Y = p.buf("Y", y_, 32 * kVDim * 2);
  b.KT = p.buf("KT", kt_, kIdxDim * 2), b.HW = p.buf("HW", hw_, kIdxHeads * 2);
  b.QI = p.buf("QI", qi_, kIdxHeads * kIdxDim * 2), b.Q8 = p.buf("Q8", q8_, kIdxHeads * kIdxDim);
  b.WQ = p.buf("WQ", wq_, kIdxHeads * 4), b.CAND = p.buf("CAND", cand_, kIdxList * sizeof(IdxCand));
  b.CAND2 = p.buf("CAND2", cand2_, 2 * kIdxList * sizeof(IdxCand)), b.IDX = p.buf("IDX", d_idx_, kIdxTop * 4);
  b.PART = p.buf("PART", part_, 2L * kAttnSlab * 4), b.RECV = p.buf("RECV", recv_, 2L * kAttnSlab * 4);
  b.HASH = p.buf("HASH", d_hash_, 0), b.EP = p.buf("EP", nullptr, long(kEngramProjN) * 2, false, true);
  b.MIDS = p.buf("MIDS", d_mids_, kTopK * 4), b.MW = p.buf("MW", mw_, kTopK * 4), b.XL = p.buf("XL", xl_, kLatent * 2);
  b.YL = p.buf("YL", yl_, kLatent * 2), b.Z32 = p.buf("Z32", z32_, kHidden * 4);
  b.A1 = p.buf("A1", a1_, kDenseInter / 2 * 2), b.HEAD = p.buf("HEAD", lg_, 0);
  b.MLA = p.buf("mla", nullptr, 0, true, true), b.IDXC = p.buf("idxc", nullptr, 0, true, true);
  // the SWA ring: a decode-path step writes its rows (SWAN) where the core does not read (SWAO: the older rows) —
  // 511 + M ≤ ring_ (M ≤ logit_rows); larger steps run the store after the core (the eager order)
  b.SWAN = p.buf("swa.new", nullptr, 0, true, true), b.SWAO = p.buf("swa.old", nullptr, 0, true, true);
  // P4784: the SWA gate input's e8b rows (attn.g8 → attn.gate; 16-byte multiples a row, so the SP row gathers take them)
  b.GQ = p.buf("GQ", gq8_, kGqLd), b.GQS = p.buf("GQS", gqs8_, kGqLd / 128);
  // P4803 dsa_hsplit: the peer's DSA rows before a head-split prompt chunk (gathered by dsa.ctx, read by every lane's
  // dsa.core) — a flat buffer in recv_'s memory (such a step exchanges no partials)
  b.HSP = p.buf("HSP", recv_, 0);

  // ---- step-time views
  auto W = [this](const PCtx& c) -> Layer& { return *L_[c.layer]; };
  auto iseq = [this](const PCtx& c) { return c.lane >= 0 ? d_lseq_ + c.lane : d_iseq_; };
  auto nseq = [this](const PCtx& c) { return c.lane >= 0 ? 1 : B_; };
  auto taps = [this](const PCtx& c) { return !taps_.empty() && c.lane < 0; };
  auto cache = [this](const PCtx& c) {
    const int L = c.layer;
    return is_dsa(L) ? AttnCache{dkv_[dsa_of_[L]], drows_, 0, 2, c_.rank} : AttnCache{skv_[swa_of_[L]], ring_, ring_, 1, 0};
  };
  auto ho = [](const PCtx& c) { return is_dsa(c.layer) ? 16 : 32; };  // heads this rank keeps for W_UV · gate · o
  auto dbg = [this](const PCtx& c, const char* n, const void* src, int w) { dbg_keep(c.layer, n, src, w, c.s); };
  // P4780 out_q8: a prompt chunk's FP8 layer takes o_proj's e8b activation from attn.out's store (not the debug layer
  // of a tapped step: its y dump); q [M][h·256] and qs [M][h·2] in y_'s memory (q from row 0, qs after max_rows rows)
  auto oq8 = [this](const PCtx& c) {
    return L_[c.layer]->a.fp8 && gkind_ == kGemmPrefill && patch::on(patch::out_q8) &&
           !(!taps_.empty() && c.layer == dbg_layer);
  };
  // P4781 q_fuse: a prompt chunk's FP8 layer (not the debug layer of a tapped step: its q dump) — attn.prep writes q_b's
  // e8b activation beside c_q (cq8_ / cqs_), the q op runs q_b + absorb + RoPE in one kernel on it
  auto qf8 = [this](const PCtx& c) {
    const AttnW& a = L_[c.layer]->a;
    return a.fp8 && gkind_ == kGemmPrefill && patch::on(patch::q_fuse) && a.gqb.split == 1 && a.gqb.n == 32 * kQkDim &&
           !(!taps_.empty() && c.layer == dbg_layer);
  };
  // P4784 gate_q8: a prompt chunk's lanes, SWA (FP8) layer — attn.g8 quantizes the layer input (this rank's SP part,
  // then gathered: half the bytes of the bf16 rows) and the gate runs the format GEMM on it (aproj_q); elsewhere (decode,
  // verify, eager) the gate reads the bf16 input as before and attn.g8 launches nothing
  auto gq8 = [this](const PCtx& c) {
    return c.lane >= 0 && !is_dsa(c.layer) && L_[c.layer]->a.fp8 && gkind_ == kGemmPrefill && patch::on(patch::gate_q8);
  };
  // P2039 attn_prep_ring (SWA, a call of ≤ ring − 512 rows): the prep stores the ring rows, the swa.ring op launches
  // nothing; P2041 attn_out_mg (DSA, ≤ 16 rows — above, 4 redundant partial reads a head cost more than the merge's
  // launch —, not P4780's path, not the debug layer of a tapped step: its o dump):
  // attn.out folds the partials itself, the dsa.merge op launches nothing
  auto pring = [this](const PCtx& c) { return !is_dsa(c.layer) && patch::on(patch::attn_prep_ring) && c.n <= ring_ - kWindow; };
  // P4803 for this call: the step's (hs_on_), or its lane's in ckpt_inside's one step over two pieces (lane_hs_)
  auto hsc = [this](const PCtx& c) {
    return c.lane >= 0 && size_t(c.lane) < lane_hs_.size() ? lane_hs_[size_t(c.lane)] != 0 : hs_on_;
  };
  // (not a head-split call: its core writes o itself and leaves no partials — a prompt chunk's last lane of ≤ 16 rows,
  // e.g. 1,025 rows = 512 + 512 + 1, at layer 0, the BF16 DSA layer outside P4780's path)
  auto outmg = [this, oq8, hsc](const PCtx& c) {
    return is_dsa(c.layer) && patch::on(patch::attn_out_mg) && c.n <= 16 && !oq8(c) && !hsc(c) &&
           !(!taps_.empty() && c.layer == dbg_layer);
  };
  // P4803: the peer's cache rows of the positions before the chunk (its local rows 0 … hs_G_ − 1 of the slot: every
  // rank-0 position below p0, a whole rank-1 page past the last — rows that exist, never read) → recv_ [rank][G][576];
  // P4968, several sequences (hs_pc_): one such block a slot at its offset (synchronous, small: prompts of ≤ 64 rows)
  auto hs_peer = [this](const PCtx& c, bool async) -> int {
    const bf16* dk = dkv_[dsa_of_[c.layer]];
    if (!hs_pc_.empty()) {
      for (const auto& [sl, G, off] : hs_pc_)
        comm_->all_gather_f32(reinterpret_cast<const float*>(dk + size_t(sl) * drows_ * kKvRow),
                              reinterpret_cast<float*>(reinterpret_cast<bf16*>(recv_) + size_t(off) * kKvRow),
                              size_t(G) * kKvRow / 2, c.s);
      return -1;
    }
    const size_t bytes = size_t(hs_G_) * kKvRow * 2;
    const bf16* send = dk + size_t(hs_slot_) * drows_ * kKvRow;
    if (async) return flat_gather_async(*comm_, send, recv_, bytes, c.s);
    comm_->all_gather_f32(reinterpret_cast<const float*>(send), recv_, bytes / 4, c.s);
    return -1;
  };
  // P4803: a lane's union records (attn_core_hs's workspace) after the earlier lanes' (r0 / 3 + lane: no overlap)
  // (P4898: by item — a lane's first item + the lane)
  auto hs_lane_off = [this](const PCtx& c) {
    const int k = std::max(c.lane, 0);
    if (!hs_items_.empty()) return size_t(hs_ioff_[size_t(k)] + k) * (attn_core_hs_ws(3) / 4);
    return size_t(c.r0 / 3 + k) * (attn_core_hs_ws(3) / 4);
  };
  // P4898: a call's items (device, call-relative rows) and count; none: the patches' other forms
  auto hs_it = [this](const PCtx& c) -> std::pair<const int*, int> {
    if (hs_items_.empty()) return {nullptr, 0};
    const size_t k = size_t(std::max(c.lane, 0));
    return {d_items_ + size_t(2) * hs_ioff_[k], hs_ioff_[k + 1] - hs_ioff_[k]};
  };
  auto yq = [this](const PCtx& c, int h) { return reinterpret_cast<uint8_t*>(y_) + size_t(c.r0) * h * kVDim; };
  auto yqs = [this](const PCtx& c, int h) {
    return reinterpret_cast<uint8_t*>(y_) + size_t(c_.max_rows) * 32 * kVDim + size_t(c.r0) * (h * kVDim / 128);
  };

  // ---- the attention side's iHC pre (the previous FFN's post; P2412: its output norm folded in)
  auto ihc_attn = [&] {
    // (GQ: P4784 — the SWA gate names GQ for the layer input it reads, the bf16 rows where it has no e8b copy: the
    // input's writers name GQ too, so the decode plans' side gate keeps its place after them / before the next)
    POp o = op("ihc.attn", {b.R, b.FOUT, b.PF, b.ZB}, {b.R, b.PA, b.INP, b.FOUT, b.GQ}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      Layer& l = W(c);
      const int L = c.layer;
      bf16* R = R_ + size_t(c.r0) * kHcDim;
      float *pf = post_f_ + size_t(c.r0) * 4, *pa = post_a_ + size_t(c.r0) * 4;
      bf16* inp = inp_ + size_t(c.r0) * kHidden;
      if (l.engram >= 0) {
        ihc_pre(l.ha, R, nullptr, nullptr, c.n, ihc_ws_, pa, inp, c.s);
      } else if (L > 0 && dn_) {
        ihc_pre_norm(l.ha, R, zb_ + size_t(c.r0) * kHidden, L_[L - 1]->f.norm, fout_ + size_t(c.r0) * kHidden, pf, c.n,
                     ihc_ws_, pa, inp, c.s);
      } else {
        ihc_pre(l.ha, R, L ? fout_ + size_t(c.r0) * kHidden : nullptr, pf, c.n, ihc_ws_, pa, inp, c.s);
        if (taps(c) && L > 0) tap(tap_r_ + size_t(L - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      }
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { fn(L_[L]->ha, v); };
    o.pdl = pdl();
    return sp_ihc(o);
  };
  // ---- Engram (layers 1, 11, 21, 31): the previous FFN's post, the lookups + projection (the hashes only: P756 early
  // on side stream 4 from the step start) and their all-reduce (prefill lanes: hoisted under the previous FFN front),
  // the update
  auto engram_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("ihc.post", {b.R, b.FOUT, b.PF}, {b.R}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (epost_) return;  // P2802: in engram.update's loads
        ihc_post(R_ + size_t(c.r0) * kHcDim, fout_ + size_t(c.r0) * kHidden, post_f_ + size_t(c.r0) * 4, c.n, c.s);
        if (taps(c)) tap(tap_r_ + size_t(c.layer - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      };
      o.pdl = pdl();
      v.push_back(sp_ihc(o));
    }
    {
      POp o = op("engram.lookup", {b.HASH}, {b.EP}, Rows::kCols);
      o.run = [=](const PCtx& c) {  // rows → X [n, 768] → P = bf16(X · Wᵀ (+ bias on rank 0)) [n, 15360]
        const int e = W(c).engram;
        EngramL& E = *eng_[e];
        bf16* x = ex_ + size_t(c.r0) * kEngramRankK;
        if (eng_mmap_) {  // form bf16: the step's gathered rows of this rank's heads (model.cc engram_rows)
          EngramTable v;
          v.form = kEngramBf16;
          v.rows = (c_.rank ? erow_r_ : erow_d_) + size_t(e) * M_ * kEngramRankK;
          v.row0 = 0, v.row1 = int64_t(M_) * 8;
          engram_lookup(v, E.head_norm, esyn_d_ + (size_t(e) * M_ + c.r0) * 16, c_.rank, c.n, x, c.s);
        } else {
          engram_lookup(E.tab, E.head_norm, d_hash_ + (size_t(e) * M_ + c.r0) * 16, c_.rank, c.n, x, c.s);
        }
        bf16* ep = ep_of(e) + size_t(c.r0) * kEngramProjN;
        if (M_ <= c_.logit_rows) {  // a decode-path step (ep_of: each layer its own rows, fp32 rows beside them)
          float* y = ep4f_ + (size_t(e) * M_ + c.r0) * kEngramProjN;
          lin_forward_f32(E.proj, x, y, c.n, c.s);
          bias_round(y, E.bias, c.n, kEngramProjN, ep, c.s);
        } else if (patch::on(patch::engram_bias) && lin_add_takes(E.proj, c.n)) {  // P2803: the bias in the store
          lin_forward_bias(E.proj, x, E.bias, ep, c.n, c.s);
        } else {
          for (int r = 0; r < c.n; r += kEngRows) {
            const int n = std::min(kEngRows, c.n - r);
            lin_forward_f32(E.proj, x + size_t(r) * kEngramRankK, ep32_, n, c.s);
            bias_round(ep32_, E.bias, n, kEngramProjN, ep + size_t(r) * kEngramProjN, c.s);
          }
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(eng_[L_[L]->engram]->proj, v); };
      o.early = true, o.hoist = true;
      v.push_back(side(o, 4, patch::engram_early));
    }
    {
      POp o = op("engram.ar", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.EP}, o.coll.writes = {b.EP}, o.coll.window = 0;
      o.coll.custom = [=](const PCtx& c, PComm&, bool async) {
        bf16* ep = ep_of(W(c).engram) + size_t(c.r0) * kEngramProjN;
        if (async) return comm_->all_reduce_bf16_async(ep, size_t(c.n) * kEngramProjN, c.s);
        comm_->all_reduce_bf16(ep, size_t(c.n) * kEngramProjN, c.s);
        return -1;
      };
      o.pdl = pdl();
      o.hoist = true;
      v.push_back(o);
    }
    {
      POp o = op("engram.update", {b.R, b.EP, b.HASH, b.FOUT, b.PF}, {b.R}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        const int e = W(c).engram;
        if (epost_)  // P2802: the previous FFN's iHC post step folded in (ihc.post skipped)
          engram_update_post(eng_[e]->gate, R_ + size_t(c.r0) * kHcDim, ep_of(e) + size_t(c.r0) * kEngramProjN,
                             d_hash_ + (size_t(e) * M_ + c.r0) * 16, fout_ + size_t(c.r0) * kHidden,
                             post_f_ + size_t(c.r0) * 4, c.n, c.s);
        else
          engram_update(eng_[e]->gate, R_ + size_t(c.r0) * kHcDim, ep_of(e) + size_t(c.r0) * kEngramProjN,
                        d_hash_ + (size_t(e) * M_ + c.r0) * 16, c.n, c.s);
        if (taps(c)) tap(tap_e_ + size_t(e) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
      };
      v.push_back(sp_ihc(o));
    }
  };

  // ---- attention, both kinds: q_a ‖ kv_a (one fused BF16 linear), the prep (norms, rope, DSA: this rank's keys stored)
  auto front_ops = [&](std::vector<POp>& v, bool dsa) {
    {
      POp o = op("attn.qkva", {b.INP}, {b.QKV}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        lin_forward(W(c).a.qkva, inp_ + size_t(c.r0) * kHidden, qkv_ + size_t(c.r0) * kQkvN, c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.qkva, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    if (!dsa) {  // P4784 gate_q8: the gate's e8b activation of the layer input — in q_a ‖ kv_a's SP run (a prompt chunk's
                 // lanes: this rank's part, gathered with its rows; patch off: a plain op that runs nothing, the bf16
                 // input gathered with q_a ‖ kv_a's rows as before). Decode: on the gate's side stream (P754), forked
                 // after the iHC pre with the gate chained behind it (P672) — where the gate was
      POp o = op("attn.g8", {b.INP}, {b.GQ, b.GQS}, Rows::kRep);
      o.sp = true, o.sp_gate = patch::gate_q8;
      o.run = [=](const PCtx& c) {
        if (!gq8(c)) return;
        gemm_act_quant(kGemmFp8e8, inp_ + size_t(c.r0) * kHidden, kHidden, c.n, kHidden, gq8_ + size_t(c.r0) * kGqLd,
                       kGqLd, gqs8_ + size_t(c.r0) * (kGqLd / 128), c.s);
      };
      v.push_back(side(o, 1, patch::attn_side));
    }
    {
      std::vector<int> wr{b.CQ, b.KROW};
      if (dsa) wr.push_back(b.MLA);
      POp o = op("attn.prep", {b.QKV}, wr, Rows::kRep);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const bf16* qkv = qkv_ + size_t(c.r0) * kQkvN;
        AttnCache cc = cache(c);
        cc.prep_ring = pring(c) ? 1 : 0;  // P2039
        if (qf8(c))  // P4781
          attn_prep_e8(qkv, kQkvN, a.qan, cq_ + size_t(c.r0) * kQLora, kQLora, qkv + kQLora, kQkvN, a.kvan,
                       d_arow_ + c.r0, c.n, a.dsa ? kDsaTheta : kSwaTheta, cc, krow_ + size_t(c.r0) * kKvRow,
                       cq8_ + size_t(c.r0) * kQLora, kQLora, cqs_ + size_t(c.r0) * (kQLora / 128), c.s);
        else
          attn_prep(qkv, kQkvN, a.qan, cq_ + size_t(c.r0) * kQLora, kQLora, qkv + kQLora, kQkvN, a.kvan,
                    d_arow_ + c.r0, c.n, a.dsa ? kDsaTheta : kSwaTheta, cc, krow_ + size_t(c.r0) * kKvRow, c.s);
        if (a.dsa) {
          dbg(c, "inp", inp_, kHidden * 2), dbg(c, "qkv", qkv_, kQkvN * 2), dbg(c, "cq", cq_, kQLora * 2);
          dbg(c, "krow", krow_, kKvRow * 2);
        }
      };
      o.pdl = pdl();
      v.push_back(o);
    }
  };
  // P4871 dsa_qsplit: a decode-path step's DSA FP8 layer computes q_b + absorb for this rank's 16 heads only (views:
  // q_b's 4096 rows, W_UK of those heads) into q576h_, all-gathered into q576_ with the candidates (idx.select's call,
  // a second piece) — the core reads every head's query, the same values
  qs_built_ = patch::on(patch::dsa_qsplit) && q576h_;
  auto qsplit = [this, qf8](const PCtx& c) {
    return qs_built_ && patch::on(patch::dsa_qsplit) && is_dsa(c.layer) && c.lane < 0 && c.n <= c_.logit_rows &&
           L_[c.layer]->a.gqb_h.n > 0 && taps_.empty() && !hs_on_ && !qf8(c);
  };
  // q_b + the absorption of W_UK: the query in the latent space
  auto q_op = [&](const char* n) {
    POp o = op(n, {b.CQ}, {b.Q, b.Q576}, Rows::kHeads);
    o.run = [=](const PCtx& c) {
      AttnW& a = W(c).a;
      if (qsplit(c)) {  // P4871: this rank's 16 heads (q_ holds their q_b rows)
        bf16* q = q_ + size_t(c.r0) * 16 * kQkDim;
        aproj(a.lqb, a.gqb_h, cq_ + size_t(c.r0) * kQLora, kQLora, c.n, q, c.sid, c.s);
        attn_q_absorb(q, a.uk_h, d_arow_ + c.r0, c.n, kDsaTheta, q576h_ + size_t(c.r0) * 16 * kKvRow, c.s);
        return;
      }
      if (qf8(c)) {  // P4781: c_q's e8b bytes from attn.prep; q_b + absorb + RoPE in one kernel (q not stored)
        // P4891 q_hs: a head-split prompt chunk's DSA core reads this rank's 16 heads only — the q op makes just those
        const bool hq = a.dsa && hsc(c) && patch::on(patch::q_hs);
        attn_q_fused(a.gqb.w, a.gqb.s, cq8_ + size_t(c.r0) * kQLora, cqs_ + size_t(c.r0) * (kQLora / 128), kQLora, c.n,
                     a.uk, d_arow_ + c.r0, a.dsa ? kDsaTheta : kSwaTheta, q576_ + size_t(c.r0) * 32 * kKvRow, c.s,
                     hq ? 16 * c_.rank : 0, hq ? 16 : 0);
        return;
      }
      bf16* q = q_ + size_t(c.r0) * a.qb_n;
      aproj(a.lqb, a.gqb, cq_ + size_t(c.r0) * kQLora, kQLora, c.n, q, c.sid, c.s);
      attn_q_absorb(q, a.uk, d_arow_ + c.r0, c.n, a.dsa ? kDsaTheta : kSwaTheta, q576_ + size_t(c.r0) * 32 * kKvRow, c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) {
      if (qs_built_ && L_[L]->a.gqb_h.n) mat(L_[L]->a.gqb_h, v);  // (P4871: the half read)
      else mat(L_[L]->a.lqb, v), mat(L_[L]->a.gqb, v);
    };
    o.pdl = pdl();
    return o;
  };
  // the gate projection (the layer input only)
  auto gate_op = [&](std::vector<int> rd) {
    POp o = op("attn.gate", rd, {b.G}, Rows::kHeads);
    o.run = [=](const PCtx& c) {
      AttnW& a = W(c).a;
      if (gq8(c)) {  // P4784: attn.g8's e8b rows (SWA: rd = GQ, GQS)
        aproj_q(a.ggate, gq8_ + size_t(c.r0) * kGqLd, gqs8_ + size_t(c.r0) * (kGqLd / 128), kGqLd, c.n,
                g_ + size_t(c.r0) * a.gate_n, c.sid, c.s);
        return;
      }
      aproj(a.lgate, a.ggate, inp_ + size_t(c.r0) * kHidden, kHidden, c.n, g_ + size_t(c.r0) * a.gate_n, c.sid, c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.lgate, v), mat(L_[L]->a.ggate, v); };
    o.pdl = pdl();
    return side(o, 1, patch::attn_side);
  };
  // W_UV · gate, o_proj (this rank's heads: a partial) → all-reduce, post_proj_norm (P2412: left to the iHC pre)
  auto back_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("attn.out", {b.O, b.G}, {b.Y}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int h = ho(c);
        if (outmg(c)) {  // P2041: the merge of the two ranks' partials folded into the W_UV tile loads
          const int r = c.rank;
          attn_out_merge(part_ + size_t(2) * c.r0 * kAttnSlab + size_t(r) * c.n * kAttnSlab,
                         recv_ + size_t(2) * c.r0 * kAttnSlab + size_t(1 - r) * c.n * kAttnSlab, a.sink + 16 * r, a.uv,
                         g_ + size_t(c.r0) * a.gate_n, h * kVDim, c.n, y_ + size_t(c.r0) * h * kVDim, h * kVDim, c.s);
        } else if (oq8(c))
          attn_out_q(o_ + size_t(c.r0) * h * kKvLora, a.uv, g_ + size_t(c.r0) * a.gate_n, h * kVDim, c.n, yq(c, h),
                     h * kVDim, yqs(c, h), c.s);
        else
          attn_out(o_ + size_t(c.r0) * h * kKvLora, a.uv, g_ + size_t(c.r0) * a.gate_n, h * kVDim, c.n,
                   y_ + size_t(c.r0) * h * kVDim, h * kVDim, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        const AttnWkvb& u = L_[L]->a.uv;
        if (u.uv12.lo && patch::on(patch::attn_uv12)) {  // P2060: the 12-bit copy the decode kernel reads
          v.push_back(L2Range{u.uv12.lo, size_t(u.heads) * (kVDim / 64) * (kKvLora / 64) * 6144});
          return;
        }
        const size_t n = size_t(u.heads) * kVDim * kKvLora * 2;
        v.push_back(L2Range{u.uv_hi, n});
        if (u.uv_lo) v.push_back(L2Range{u.uv_lo, n});
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("attn.o", {b.Y}, {b.ZB}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int h = ho(c);
        if (oq8(c)) aproj_q(a.go, yq(c, h), yqs(c, h), h * kVDim, c.n, zb_ + size_t(c.r0) * kHidden, c.sid, c.s);
        else aproj(a.lo, a.go, y_ + size_t(c.r0) * h * kVDim, h * kVDim, c.n, zb_ + size_t(c.r0) * kHidden, c.sid, c.s);
        if (a.dsa) {
          dbg(c, "o", o_, 16 * kKvLora * 2), dbg(c, "g", g_, 16 * kVDim * 2), dbg(c, "y", y_, 16 * kVDim * 2);
          dbg(c, "zpart", zb_, kHidden * 2);
        }
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.lo, v), mat(L_[L]->a.go, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 1;
      v.push_back(o);
    }
    {
      POp o = op("attn.norm", {b.ZB}, {b.AOUT}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (W(c).a.dsa) dbg(c, "z", zb_, kHidden * 2);
        if (!dn_)
          rmsnorm(zb_ + size_t(c.r0) * kHidden, nullptr, W(c).a.ppn, c.n, kHidden, kEps, aout_ + size_t(c.r0) * kHidden,
                  nullptr, c.s);
        if (taps(c)) tap(tap_a_ + size_t(c.layer) * taps_.size() * kHidden, aout_, kHidden * 2, kHidden * 2, c.s);
        dbg(c, "aout", aout_, kHidden * 2);
      };
      v.push_back(sp_ihc(o));
    }
  };
  auto swa_ops = [&](std::vector<POp>& v) {
    front_ops(v, false);
    v.push_back(q_op("swa.q"));
    {
      POp o = op("swa.core", {b.Q576, b.KROW, b.SWAO}, {b.O}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        attn_core(q576_ + size_t(c.r0) * 32 * kKvRow, 32, 0, 32, a.sink, nullptr, 0, krow_ + size_t(c.r0) * kKvRow,
                  d_arow_ + c.r0, c.n, cache(c), o_ + size_t(c.r0) * 32 * kKvLora, nullptr, nullptr, aws_, c.s,
                  exact_p());
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // P759: the step rows into the ring beside q_b … the core (they read the step rows from krow_)
      POp o = op("swa.ring", {b.KROW}, {b.SWAN}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        if (ci_id_ >= 0)  // server.checkpoint_inside: the ring rows a fill ending at d keeps → the buffer's ring
          ci_copy(krow_, c.r0, c.n, ring_, size_t(kKvRow) * 2,
                  ck_[ci_id_].buf + size_t(swa_of_[c.layer]) * ring_ * kKvRow * 2, c.s);
        if (pring(c)) return;  // P2039: stored by the prep
        attn_ring_store(krow_ + size_t(c.r0) * kKvRow, d_arow_ + c.r0, c.n, cache(c), c.s);
      };
      o.pdl = pdl();
      v.push_back(side(o, 3, patch::dec_side));
    }
    v.push_back(gate_op({b.GQ, b.GQS}));  // (P4784: GQ stands for the input — see ihc.attn)
    back_ops(v);
  };
  auto dsa_ops = [&](std::vector<POp>& v) {
    {  // P4803 dsa_hsplit: the peer's cache rows of the positions before this chunk (its local rows 0 … p0 / 2 − 1, one
       // contiguous run of the slot's rows) → recv_ [rank][p0 / 2][576], once a chunk (the first lane), hoisted under
       // the previous FFN front; nothing in decode plans or a step without the split
      POp o = op("dsa.ctx", {}, {}, Rows::kCols);
      o.coll.kind = PColl::kCustom, o.coll.reads = {}, o.coll.writes = {b.HSP}, o.coll.window = 0;
      o.coll.on = [] { return false; };
      o.coll.custom = [this, hs_peer](const PCtx& c, PComm&, bool async) -> int {
        if (!hs_on_ || hs_G_ == 0 || !hs_pc_.empty() || c.r0 != 0) return -1;
        return hs_peer(c, async);
      };
      o.hoist = true;
      v.push_back(o);
    }
    front_ops(v, true);
    // P4871: dsa.q before the selection in program order, so idx.select's call (which carries its queries) follows it
    if (qs_built_) v.push_back(side(q_op("dsa.q"), 1, patch::attn_side));
    {  // P759: the IndexPool token keys + head weights (the layer input only) and the pool, beside q_a … the prep
      POp o = op("idx.proj", {b.INP, b.IDXC}, {b.KT, b.HW, b.IDXC}, Rows::kRep);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        const int d = dsa_of_[c.layer];
        bf16* kt = kt_ + size_t(c.r0) * kIdxDim;
        float* y = idx_y_ + size_t(c.r0) * kIdxProjN;
        lin_forward_f32(a.iproj, inp_ + size_t(c.r0) * kHidden, y, c.n, c.s);
        idx_proj_epi(y, c.n, a.idx, kt, hw_ + size_t(c.r0) * kIdxHeads, c.s);
        idx_pool(kt, iseq(c), nseq(c), c.n, a.idx, ic_[d], c.s);
        if (ci_id_ >= 0)  // server.checkpoint_inside: the raw keys a fill ending at d keeps → the buffer's tail (k_tail)
          ci_copy(kt_, c.r0, c.n, kIdxRing, size_t(kIdxDim) * 2,
                  ck_[ci_id_].buf + skv_.size() * size_t(ring_) * kKvRow * 2 + size_t(d) * kIdxRing * kIdxDim * 2, c.s);
        if (kt_keep_)  // P168 long copy rounds: the step's raw keys kept (spec_commit)
          CUDA_CHECK(cudaMemcpyAsync(kt_st_ + (size_t(d) * c_.logit_rows + c.r0) * kIdxDim, kt, size_t(c.n) * kIdxDim * 2,
                                     cudaMemcpyDeviceToDevice, c.s));
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.iproj, v); };
      o.pdl = pdl();
      v.push_back(side(o, 3, patch::dec_side));
    }
    {
      POp o = op("idx.iq", {b.CQ}, {b.QI}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        lin_forward(W(c).a.iq, cq_ + size_t(c.r0) * kQLora, qi_ + size_t(c.r0) * kIdxHeads * kIdxDim, c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->a.iq, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("idx.query", {b.QI, b.HW}, {b.Q8, b.WQ}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        idx_query(qi_ + size_t(c.r0) * kIdxHeads * kIdxDim, hw_ + size_t(c.r0) * kIdxHeads, iseq(c), nseq(c), c.n,
                  W(c).a.idx, q8_ + size_t(c.r0) * kIdxHeads * kIdxDim, wq_ + size_t(c.r0) * kIdxHeads, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // this rank's groups' best 511 → both ranks' candidates
      POp o = op("idx.select", {b.Q8, b.WQ, b.IDXC}, {b.CAND}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        idx_select(q8_ + size_t(c.r0) * kIdxHeads * kIdxDim, wq_ + size_t(c.r0) * kIdxHeads, iseq(c), nseq(c), c.n,
                   maxpos_, ic_[dsa_of_[c.layer]], cand_ + size_t(c.r0) * kIdxList, iws_, iws_bytes_, c.s);
      };
      o.pdl = pdl();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.CAND}, o.coll.writes = {b.CAND2}, o.coll.window = 2;
      if (qs_built_) o.coll.reads.push_back(b.Q576), o.coll.writes.push_back(b.Q576);  // P4871: dsa.q joined first
      o.coll.custom = [this, qsplit](const PCtx& c, PComm&, bool async) {
        IdxCand *s = cand_ + size_t(c.r0) * kIdxList, *r = cand2_ + size_t(2) * c.r0 * kIdxList;
        if (qsplit(c)) {  // P4871: the candidates (flat layout: rank r's rows at r · n rows) + the 16 heads' queries
          const long long cb = kIdxList * (long long)sizeof(IdxCand), qb = 16LL * kKvRow * 2;
          const AgPiece pc[2] = {{s, r, cb, cb, 0, cb * c.n, int(cb)},
                                 {q576h_ + size_t(c.r0) * 16 * kKvRow, q576_ + size_t(c.r0) * 32 * kKvRow, qb, 2 * qb, 0,
                                  qb, int(qb)}};
          if (async) return comm_->all_gather_rows_async(pc, 2, c.n, c.s);
          comm_->all_gather_rows(pc, 2, c.n, c.s);
          return -1;
        }
        if (async) return flat_gather_async(*comm_, s, r, size_t(c.n) * kIdxList * sizeof(IdxCand), c.s);
        comm_->all_gather_f32(reinterpret_cast<float*>(s), reinterpret_cast<float*>(r), size_t(c.n) * kIdxList * 2, c.s);
        return -1;
      };
      v.push_back(o);
    }
    {  // the same global list on both ranks; DFly target layers keep the stashed rows' lists (keep_source)
      POp o = op("idx.merge", {b.CAND2}, {b.IDX}, Rows::kRep);
      o.run = [=](const PCtx& c) {
        const int d = dsa_of_[c.layer], k = dfly_k(c.layer);
        idx_merge(cand2_ + size_t(2) * c.r0 * kIdxList, 2, iseq(c), nseq(c), c.n, d_idx_ + size_t(c.r0) * kIdxTop, c.s);
        if (taps(c)) tap(tap_sel_ + size_t(d) * taps_.size() * kIdxTop, d_idx_, kIdxTop * 4, kIdxTop * 4, c.s);
        if (k >= 0 && n_st_ && c.r0 + c.n == M_)  // (lanes: the stashed row is the chunk's last, in the last lane)
          gather_rows(d_idx_, kIdxTop * 4, d_st_, n_st_, sel_st_ + size_t(k) * c_.logit_rows * kIdxTop, kIdxTop * 4,
                      kIdxTop * 4, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    if (!qs_built_) v.push_back(side(q_op("dsa.q"), 1, patch::attn_side));
    {  // all 32 heads over this rank's positions → fp32 partials; the peer's 16 heads' half goes to it
      POp o = op("dsa.core", {b.Q576, b.IDX, b.MLA, b.KROW, b.HSP}, {b.PART, b.O}, Rows::kHeads);
      o.causal = true;
      o.run = [=](const PCtx& c) {
        AttnW& a = W(c).a;
        dbg(c, "q", q_, 32 * kQkDim * 2), dbg(c, "q576", q576_, 32 * kKvRow * 2);
        if (hsc(c)) {  // P4803: this rank's 16 heads over every listed key → o directly (no partials, no merge)
          // a head-split step outside lanes (eager: 65 … 1,023 rows) runs core/program build_dec's plan, which never
          // issues dsa.ctx (its PColl::on is false: it stays out of decode plans) — the peer's rows fetched here, the
          // same gather on the step's stream right before the core (recv_ holds one layer's rows: no earlier batch)
          if (lanes_.empty() && (hs_G_ > 0 || !hs_pc_.empty()) && c.r0 == 0) hs_peer(c, false);
          const int r = c_.rank;
          const bool many = B_ > 1;  // (P4968: each row's keys from its sequence's start, each slot's peer block)
          attn_core_hs(q576_ + size_t(c.r0) * 32 * kKvRow, 32, 16 * r, a.sink + 16 * r, d_idx_ + size_t(c.r0) * kIdxTop,
                       kIdxTop, krow_ + size_t(c.r0) * kKvRow, many ? -1 : hs_p0_,
                       reinterpret_cast<const bf16*>(recv_) + (many ? 0 : size_t(1 - r) * hs_G_ * kKvRow),
                       d_arow_ + c.r0, c.n, cache(c), o_ + size_t(c.r0) * 16 * kKvLora, hs_ws_ + hs_lane_off(c), c.s,
                       exact_p(), many ? d_poff_ : nullptr, hs_it(c).first, hs_it(c).second);
          return;
        }
        attn_core(q576_ + size_t(c.r0) * 32 * kKvRow, 32, 0, 32, a.sink, d_idx_ + size_t(c.r0) * kIdxTop, kIdxTop,
                  nullptr, d_arow_ + c.r0, c.n, cache(c), nullptr, nullptr, part_ + size_t(2) * c.r0 * kAttnSlab, aws_,
                  c.s, exact_p());
      };
      o.pdl = pdl();
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.PART}, o.coll.writes = {b.RECV}, o.coll.window = 3;
      o.coll.custom = [this, hsc](const PCtx& c, PComm&, bool async) {
        if (hsc(c)) return -1;  // P4803: no partials to exchange
        const float* s = part_ + size_t(2) * c.r0 * kAttnSlab + size_t(1 - c.rank) * c.n * kAttnSlab;
        float* r = recv_ + size_t(2) * c.r0 * kAttnSlab;
        if (async) return flat_gather_async(*comm_, s, r, size_t(c.n) * kAttnSlab * 4, c.s);
        comm_->all_gather_f32(s, r, size_t(c.n) * kAttnSlab, c.s);
        return -1;
      };
      v.push_back(o);
    }
    {
      POp o = op("dsa.merge", {b.PART, b.RECV}, {b.O}, Rows::kHeads);
      o.run = [=](const PCtx& c) {
        if (outmg(c) || hsc(c)) return;  // P2041: folded by attn.out; P4803: o written by the core
        const int r = c.rank;
        const float* pb = part_ + size_t(2) * c.r0 * kAttnSlab;
        const float* rb = recv_ + size_t(2) * c.r0 * kAttnSlab;
        attn_merge2(pb + size_t(r) * c.n * kAttnSlab, rb + size_t(1 - r) * c.n * kAttnSlab, W(c).a.sink + 16 * r, c.n,
                    o_ + size_t(c.r0) * 16 * kKvLora, nullptr, c.s);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    // (CQ: forked after the prep like q_b, behind it on stream 1 — under the selection, the core and the exchange)
    v.push_back(gate_op({b.INP, b.CQ}));
    back_ops(v);
  };

  // ---- FFN: the iHC pre (P2412: the attention's output norm folded in), dense (layer 0) or MoE, the output norm
  auto ihc_ffn = [&] {
    POp o = op("ihc.ffn", {b.R, b.AOUT, b.PA, b.ZB}, {b.R, b.PF, b.INP, b.AOUT, b.GQ}, Rows::kRep);  // (GQ: above)
    o.run = [=](const PCtx& c) {
      Layer& l = W(c);
      bf16* R = R_ + size_t(c.r0) * kHcDim;
      bf16 *aout = aout_ + size_t(c.r0) * kHidden, *inp = inp_ + size_t(c.r0) * kHidden;
      float *pa = post_a_ + size_t(c.r0) * 4, *pf = post_f_ + size_t(c.r0) * 4;
      if (dn_) ihc_pre_norm(l.hf, R, zb_ + size_t(c.r0) * kHidden, l.a.ppn, aout, pa, c.n, ihc_ws_, pf, inp, c.s);
      else ihc_pre(l.hf, R, aout, pa, c.n, ihc_ws_, pf, inp, c.s);
    };
    o.weights = [this](int L, std::vector<L2Range>& v) { fn(L_[L]->hf, v); };
    o.pdl = pdl();
    return sp_ihc(o);
  };
  auto dense_ops = [&](std::vector<POp>& v) {
    {  // gate, up, SiLU on all rows (lanes: the weights read once a chunk)
      POp o = op("dense.gu", {b.INP}, {b.A1}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        lin_forward(f.gate, inp_, g1_, c.n, c.s);
        lin_forward(f.up, inp_, u1_, c.n, c.s);
        silu_mul(g1_, u1_, size_t(c.n) * f.gate.n, a1_, c.s);
        dbg(c, "finp", inp_, kHidden * 2), dbg(c, "g1", g1_, f.gate.n * 2), dbg(c, "u1", u1_, f.gate.n * 2);
        dbg(c, "a1", a1_, f.gate.n * 2);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.gate, v), mat(L_[L]->f.up, v); };
      o.pdl = pdl();
      v.push_back(o);
    }
    {
      POp o = op("dense.down", {b.A1}, {b.ZB}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        lin_forward(f.down, a1_ + size_t(c.r0) * f.down.k, zb_ + size_t(c.r0) * kHidden, c.n, c.s);
        dbg(c, "fzpart", zb_, kHidden * 2);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.down, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 0;
      v.push_back(o);
    }
  };
  // P4870 moe_in_split: a decode-path step (≤ logit_rows rows, not a prompt lane) runs the router and the latent down on
  // this rank's rows (views of their 12-bit copies: 256 of the 512 experts' logits, 768 of the 1536 latent columns —
  // each output whole-K, as the replicated Lins compute it), one all-gather of both halves (moe.in_ag), the selection in
  // moe.experts (moe_topk: the same top-k on the same logits) — every value the replicated path's
  auto insplit = [this](const PCtx& c) {
    return patch::on(patch::moe_in_split) && c.lane < 0 && c.n <= c_.logit_rows && xlh_ && L_[c.layer]->f.ldown_h.n > 0;
  };
  auto moe_ops = [&](std::vector<POp>& v) {
    {
      POp o = op("moe.route", {b.INP}, {b.MIDS, b.MW}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        if (insplit(c)) {  // P4870: this rank's 256 experts' logits (the selection after moe.in_ag)
          lin_forward_f32(W(c).f.router_h, inp_ + size_t(c.r0) * kHidden, rlg_ + size_t(c.r0) * (kExperts / 2), c.n, c.s);
          return;
        }
        moe_route(W(c).f.moe, moe_, inp_ + size_t(c.r0) * kHidden, c.n, d_mids_ + size_t(c.r0) * kTopK,
                  mw_ + size_t(c.r0) * kTopK, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (L_[L]->f.moe.router) v.push_back(L2Range{L_[L]->f.moe.router, size_t(kExperts) * kHidden * 2});
        else if (patch::on(patch::moe_in_split) && L_[L]->f.router_h.n) mat(L_[L]->f.router_h, v);  // (P4870)
        else mat(L_[L]->f.router, v);  // P2616: the router Lin's copy
      };
      v.push_back(side(o, 2, patch::route_side));
    }
    {
      POp o = op("moe.ldown", {b.INP}, {b.XL}, Rows::kRep);
      o.sp = true;
      o.run = [=](const PCtx& c) {
        if (insplit(c)) {  // P4870: this rank's 768 latent columns
          lin_forward(W(c).f.ldown_h, inp_ + size_t(c.r0) * kHidden, xlh_ + size_t(c.r0) * (kLatent / 2), c.n, c.s);
          return;
        }
        lin_forward(W(c).f.ldown, inp_ + size_t(c.r0) * kHidden, xl_ + size_t(c.r0) * kLatent, c.n, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) {
        if (patch::on(patch::moe_in_split) && L_[L]->f.ldown_h.n) mat(L_[L]->f.ldown_h, v);  // (P4870: the half read)
        else mat(L_[L]->f.ldown, v);
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // P4870: both halves (latent rows, router logits) all-gathered in one call; nothing elsewhere (the collective only
       // with the patch on; its run lambda returns −1 outside decode-path steps)
      POp o = op("moe.in_ag", {b.XL, b.MIDS, b.MW}, {b.XL, b.MIDS, b.MW}, Rows::kRep);
      o.coll.kind = PColl::kCustom, o.coll.reads = {b.XL, b.MIDS, b.MW}, o.coll.writes = {b.XL, b.MIDS, b.MW};
      o.coll.window = 0, o.coll.need = patch::moe_in_split;
      o.coll.custom = [this, insplit](const PCtx& c, PComm&, bool async) -> int {
        if (!insplit(c)) return -1;
        const AgPiece pc[2] = {
            {xlh_ + size_t(c.r0) * (kLatent / 2), xl_ + size_t(c.r0) * kLatent, kLatent, kLatent * 2, 0, kLatent, kLatent},
            {rlg_ + size_t(c.r0) * (kExperts / 2), moe_logits_rw(moe_) + size_t(c.r0) * kExperts, kExperts * 2,
             kExperts * 4, 0, kExperts * 2, kExperts * 2}};
        if (async) return comm_->all_gather_rows_async(pc, 2, c.n, c.s);
        comm_->all_gather_rows(pc, 2, c.n, c.s);
        return -1;
      };
      o.pdl = pdl();
      v.push_back(o);
    }
    {  // the shared expert (this rank's 768): its bf16 partial for the latent up's addmm (P4783 shared_lanes: lane by
       // lane in a prompt chunk's lanes — rows r0 …; one call over the step elsewhere, r0 0)
      POp o = op("moe.shared", {b.INP}, {b.ZS, b.A1}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        const size_t ri = size_t(c.r0) * f.gate.n;  // (g1_ / u1_ / a1_: [max_rows][6912], rows of 768 here)
        const bf16* x = inp_ + size_t(c.r0) * kHidden;
        bf16 *g1 = g1_ + ri, *u1 = u1_ + ri, *a1 = a1_ + ri;
        // gate and up on the same x as one call: P671 lin_parts one launch at ≤ 32 rows (768 × 3072 split 2 each: two
        // launches of 24 CTAs → one of 48; unit 36.0 → 32.8 µs at 1 row, 42.3 → 34.3 at 32), else one forward each
        if (patch::on(patch::lin12_glu) && lin_glu_takes(f.gate, f.up, c.n)) {  // P778: gate ‖ up ‖ SiLU · up, one launch
          lin_forward_glu(f.gate, f.up, x, a1, c.n, c.s);
        } else if (patch::on(patch::lin12_glu_dec) && lin_glu_dec_takes(f.gate, f.up, c.n)) {  // P790: ≤ 32 rows, one launch
          lin_forward_glu_dec(f.gate, f.up, x, a1, c.n, c.s);
        } else {
          const Lin* gu[2] = {&f.gate, &f.up};
          const bf16* gx[2] = {x, x};
          bf16* gy[2] = {g1, u1};
          lin_forward_parts(gu, gx, gy, 2, c.n, c.s);
          silu_mul(g1, u1, size_t(c.n) * f.gate.n, a1, c.s);
        }
        lin_forward(f.down, a1, zs_ + size_t(c.r0) * kHidden, c.n, c.s);
      };
      o.by_lane = patch::shared_lanes;
      o.weights = [this](int L, std::vector<L2Range>& v) {
        mat(L_[L]->f.gate, v), mat(L_[L]->f.up, v), mat(L_[L]->f.down, v);
      };
      o.pdl = pdl();
      v.push_back(side(o, 1, patch::shared_side));
    }
    {  // every routed expert's rank half on the latent rows (lanes: all rows, the weights read once a chunk)
      POp o = op("moe.experts", {b.XL, b.MIDS, b.MW}, {b.YL}, Rows::kWhole);
      o.run = [=](const PCtx& c) {
        if (insplit(c)) moe_topk(W(c).f.moe, moe_, c.n, d_mids_, mw_, c.s);  // P4870: on the gathered logits
        moe_experts(W(c).f.moe, moe_, xl_, d_mids_, mw_, c.n, yl_, c.s);
      };
      v.push_back(o);
    }
    {  // z = bf16(fp32(bf16 shared) + yl · latent_upᵀ): vLLM's addmm, one rounding
      POp o = op("moe.lup", {b.YL, b.ZS}, {b.ZB, b.Z32}, Rows::kCols);
      o.run = [=](const PCtx& c) {
        FfnW& f = W(c).f;
        const bf16* yl = yl_ + size_t(c.r0) * kLatent;
        bf16 *zs = zs_ + size_t(c.r0) * kHidden, *zb = zb_ + size_t(c.r0) * kHidden;
        if (patch::on(patch::lin12_add) && lin_add_takes(f.lup, c.n)) {  // P776: the add in the GEMM's store (same bits)
          lin_forward_add(f.lup, yl, zs, zb, c.n, c.s);
          return;
        }
        float* z = z32_ + size_t(c.r0) * kHidden;
        lin_forward_f32(f.lup, yl, z, c.n, c.s);
        add_round(zs, z, size_t(c.n) * kHidden, zb, c.s);
      };
      o.weights = [this](int L, std::vector<L2Range>& v) { mat(L_[L]->f.lup, v); };
      o.pdl = pdl();
      o.coll.kind = PColl::kAllReduce, o.coll.buf = b.ZB, o.coll.window = 0;
      v.push_back(o);
    }
  };
  auto ffn_norm = [&] {  // post_fc2 / combine_output_norm (P2412: left to the next iHC pre — not before an Engram layer)
    POp o = op("ffn.norm", {b.ZB}, {b.FOUT}, Rows::kRep);
    o.run = [=](const PCtx& c) {
      const int L = c.layer;
      FfnW& f = W(c).f;
      if (f.dense) dbg(c, "fz", zb_, kHidden * 2);
      if (!(dn_ && L + 1 < kLayers && L_[L + 1]->engram < 0))
        rmsnorm(zb_ + size_t(c.r0) * kHidden, nullptr, f.norm, c.n, kHidden, kEps, fout_ + size_t(c.r0) * kHidden,
                nullptr, c.s);
      if (f.dense) dbg(c, "fout", fout_, kHidden * 2);
      if (taps(c)) {
        tap(tap_f_ + size_t(L) * taps_.size() * kHidden, fout_, kHidden * 2, kHidden * 2, c.s);
        if (!f.dense) tap(tap_route_ + size_t(L) * taps_.size() * kTopK, d_mids_, kTopK * 4, kTopK * 4, c.s);
      }
    };
    return sp_ihc(o);
  };

  auto make = [&](bool dsa, bool dense, bool engram) {
    std::vector<POp> v;
    if (engram) engram_ops(v);
    v.push_back(ihc_attn());
    if (dsa) dsa_ops(v);
    else swa_ops(v);
    v.push_back(ihc_ffn());
    if (dense) dense_ops(v);
    else moe_ops(v);
    v.push_back(ffn_norm());
    return v;
  };
  int kinds[2][2][2] = {};  // [dsa][dense][Engram]
  for (int d = 0; d < 2; d++)
    for (int f = 0; f < 2; f++)
      for (int e = 0; e < 2; e++)
        kinds[d][f][e] = p.kind(std::string(d ? "dsa" : "swa") + (f ? "_dense" : "_moe") + (e ? "_engram" : ""),
                                make(d, f, e));
  std::vector<int> ks(kLayers);
  for (int L = 0; L < kLayers; L++) ks[L] = kinds[is_dsa(L)][L_[L]->f.dense][L_[L]->engram >= 0];
  p.layers(ks);

  // ---- pre: the token embeddings (the 4 streams; a picture's rows: the tower's) and every Engram layer's hashes
  {
    POp o = op("embed", {}, {b.R, b.HASH}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      embed(emb_, d_ids_, c.n, R_, c.s);
      for (const auto& r : vruns_)  // set_input_embeds' rows: the tower's staging rows in all 4 streams (vLLM
        embed(vis_->staging() + size_t(r[1]) * kHidden, d_iota_, r[2], R_ + size_t(r[0]) * kHcDim, c.s);  // merge)
      engram_hash(ehash_, d_ids_, c.n, d_starts_, B_, d_look_, d_hash_, c.s);
    };
    p.pre({o});
  }
  // ---- post: the head over the logit rows (taps: the residual tapped first) → this rank's vocabulary half → gathered
  {
    POp o = op("head", {b.R, b.FOUT, b.PF}, {b.HEAD}, Rows::kWhole);
    o.run = [=](const PCtx& c) {
      const int R = NR_;
      if (taps(c)) {
        ihc_post(R_, fout_, post_f_, c.n, c.s);
        tap(tap_r_ + size_t(kLayers - 1) * taps_.size() * kHcDim, R_, kHcDim * 2, kHcDim * 2, c.s);
        gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, c.s);
        ihc_head(head_, Rg_, nullptr, nullptr, R, ihc_ws_, hbuf_, c.s);
      } else {
        gather_rows(R_, kHcDim * 2, d_lrows_, R, Rg_, kHcDim * 2, kHcDim * 2, c.s);
        gather_rows(fout_, kHidden * 2, d_lrows_, R, fg_, kHidden * 2, kHidden * 2, c.s);
        gather_rows(post_f_, 16, d_lrows_, R, pg_, 16, 16, c.s);
        ihc_head(head_, Rg_, fg_, pg_, R, ihc_ws_, hbuf_, c.s);
      }
      lin_forward_f32(lm_, hbuf_, lgh_, R, c.s);
    };
    o.weights = [this](int, std::vector<L2Range>& v) { fn(head_, v), mat(lm_, v); };
    o.pdl = pdl();
    o.coll.kind = PColl::kCustom, o.coll.reads = {b.HEAD}, o.coll.writes = {b.HEAD}, o.coll.window = 0;
    o.coll.custom = [this](const PCtx& c, PComm&, bool async) {
      if (vpart_) return -1;  // P812: the round's accept reads this rank's half (target() part)
      const AgPiece pc{lgh_, lg_, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                       kVocabHalf * 4};
      if (async) return comm_->all_gather_rows_async(&pc, 1, NR_, c.s);
      comm_->all_gather_rows(&pc, 1, NR_, c.s);
      return -1;
    };
    p.post({o});
  }
}

}  // namespace hy41
