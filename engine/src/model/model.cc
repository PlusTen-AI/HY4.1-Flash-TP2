// model.cc — the Hy4.1 flash step on this rank (contract: model.h), ported from HY4's. TP=2 placement:
// tools/tensor_table.py; math and rounding points: docs/model.md (the reference forward tools/ref/hy41_ref.py).
#include "model/model.h"

#include <fcntl.h>
#include <malloc.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "core/log.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "model/layer.h"
#include "model/patches.h"

namespace hy41 {

namespace {
// zeroed device array. The memset runs on the legacy stream, which does not order with the engine's non-blocking
// streams: wait for it, so work issued later on s_ (mem_free_gib's first copy into mem_d_, …) never races the zeroing.
template <typename T>
T* dmalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
  return p;
}
// managed memory, preferred location + accessed by this GPU (the growing caches, checkpoints)
void* mmalloc(size_t bytes) {
  void* p = nullptr;
  int d = 0;
  CUDA_CHECK(cudaGetDevice(&d));
  CUDA_CHECK(cudaMallocManaged(&p, std::max<size_t>(bytes, 1)));
  cudaMemLocation loc{};
  loc.type = cudaMemLocationTypeDevice, loc.id = d;
  CUDA_CHECK(cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, loc));
  CUDA_CHECK(cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, loc));
  return p;
}
template <typename T>
std::vector<T> host_as(const Weights& W, const std::string& n, size_t expect) {
  std::vector<int64_t> sh;
  auto b = W.slice(n, &sh);
  if (b.size() != expect * sizeof(T)) qlog::fail("load", "%s: %zu B, expected %zu", n.c_str(), b.size(), expect * sizeof(T));
  std::vector<T> v(expect);
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
// P125 kv_pool: positions taken past what a call writes (kKvSlack; also covers a DFly block written at the new anchor
// right after a verify)
constexpr long kKvSlack = 256;
constexpr long kRowsAlign = 16384;  // DSA rows a slot stride rounds to (× 1152 B = 9 × 2 MiB)
constexpr long kPagesAlign = 8192;  // IndexPool pages likewise (× 8448 B = 33 × 2 MiB)
constexpr size_t kRowB = size_t(kKvRow) * 2;
constexpr int kSlab = kAttnSlab;
constexpr int kVh = kVocabHalf;
constexpr int kDecRowsMax = 128;  // P530 conc_rows: decode / verify steps take the decode path up to this many rows
constexpr int kQkvN = kQLora + kKvRow;  // 1600: the fused q_a ‖ kv_a output (c_q 1024 ‖ kv 576)
constexpr int kEngRows = 1024;          // the Engram projection's fp32 scratch rows (prefill: passes of these)
// MemAvailable (GiB): GB10's driver takes page cache back for CUDA memory
double mem_avail_gib() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) qlog::fail("engine", "cannot read /proc/meminfo");
  char k[64], u[16];
  long v = -1, x;
  while (std::fscanf(f, "%63s %ld %15s", k, &x, u) == 3)
    if (!std::strcmp(k, "MemAvailable:")) v = x;
  std::fclose(f);
  if (v < 0) qlog::fail("engine", "no MemAvailable in /proc/meminfo");
  return v / 1048576.0;
}

// HY41_SYNC (debugging, also the binding's sync_mode): core/stage.h's mode from the environment at load — 1 = synchronize
// after every stage of a step and name the first stage whose kernel failed; 2 = that, and add each stage's wall time
// (since the previous stage) to a per-line table (prof_take; model.cc lines, dfly.cc lines + 2048: core/stage.h's
// model region below kStageProg; core/program's ops and collectives above it)
[[maybe_unused]] const bool g_sync_env = [] {
  if (const char* e = std::getenv("HY41_SYNC")) set_sync_mode(std::atoi(e));
  return true;
}();
}  // namespace

// HY41_EXACT_P=1 (gate diagnostics only, not a serving option): attention P as bf16 hi + lo instead of bf16 (attn.h
// exact_p) — separates FlashMLA's P rounding point from everything else when comparing with the fp32 reference
bool exact_p() {
  static const bool on = [] { const char* e = std::getenv("HY41_EXACT_P"); return e && *e == '1'; }();
  return on;
}

#define CHK(what) chk_stage(s_, what, __LINE__)

// ---- loading ---------------------------------------------------------------------------------------------------------
void* Engine::dev_alloc(size_t bytes) {
  bytes = (bytes + 255) & ~size_t(255);
  if (bytes >= (size_t(64) << 20)) {  // big tensors: their own allocation
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    arena_.push_back(p);
    return p;
  }
  if (bytes > ar_left_) {
    constexpr size_t kBlock = size_t(256) << 20;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, kBlock));
    arena_.push_back(p);
    ar_ptr_ = static_cast<uint8_t*>(p), ar_left_ = kBlock;
  }
  void* p = ar_ptr_;
  ar_ptr_ += bytes, ar_left_ -= bytes;
  return p;
}

void Engine::flush() {
  if (lq_.empty()) return;
  std::vector<size_t> off(lq_.size()), n(lq_.size());
  size_t tot = 0;
  for (size_t i = 0; i < lq_.size(); i++) {
    n[i] = w_->local_bytes(lq_[i].first);
    off[i] = tot;
    tot += (n[i] + 255) & ~size_t(255);
  }
  std::vector<uint8_t> host(tot);
  std::vector<Weights::Job> jobs;
  for (size_t i = 0; i < lq_.size(); i++) jobs.push_back({lq_[i].first, host.data() + off[i]});
  w_->read_many(jobs);
  for (size_t i = 0; i < lq_.size(); i++) {
    void* p = dev_alloc(n[i]);
    CUDA_CHECK(cudaMemcpy(p, host.data() + off[i], n[i], cudaMemcpyHostToDevice));
    *lq_[i].second = p;
  }
  lq_.clear();
}

// A BF16 linear (this rank's slices of `names`, fused along n). P013 lin_pack12: also a lossless 12-bit copy for the
// decode kernel; with P098 lin12_prefill on, only that copy (every M reads it, the same bits as the bf16 copy).
Lin Engine::lin(const std::vector<std::string>& names, int pack12) {
  for (auto& n : names)
    if (w_->info(n).dtype != "BF16") qlog::fail("load", "%s: %s, expected BF16", n.c_str(), w_->info(n).dtype.c_str());
  if (pack12 < 0)
    pack12 = !patch::on(patch::lin_pack12) ? kPack12None : patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
  lins_.push_back(lin_upload(*w_, names, pack12));
  return lins_.back();
}

// P4870 moe_in_split: rows r0 … r0 + n − 1 of a 12-bit-only Lin (P098 / P771: no bf16 copy) as a view of its copy —
// the 12-bit layout is tile-major (768 B per 16-row tile and k32 block), the exception offsets absolute: the view's rows
// are the Lin's rows, read by the same kernel with the same K split (each row's chains as in the whole Lin: same bits).
// n 0 when the Lin has a bf16 copy (P774's fallback) or the rows are not whole 64-row CTA tiles.
static Lin lin_rows(const Lin& L, int r0, int n) {
  if (!L.pk || L.w || L.fmt != WMat::BF16 || L.npad != L.n || r0 % 64 || n % 64 || r0 + n > L.n) return Lin{};
  Lin v = L;
  v.n = n, v.npad = n;
  v.pk = L.pk + size_t(r0 / 16) * (L.k / 32) * 768;
  v.pk_base = L.pk_base + r0;
  v.pk_xo = L.pk_xo + r0 / 16;
  return v;
}

// P4871 dsa_qsplit: rows r0 … r0 + n − 1 of an e8b GemmLin as a view (its packed weights are tile-major — 512 B per
// 16-row tile and k32 block —, the UE8M0 block scales [npad/16][k/128]); the K split kept (each row's arithmetic as in
// the whole weight: gemm_e8.cuh, a row's bits never depend on the other rows or the schedule). n 0 when not possible.
static GemmLin gemm_rows(const GemmLin& L, int r0, int n) {
  if (L.fmt != kGemmFp8e8 || L.glu || L.groups != 1 || L.npad != L.n || r0 % 64 || n % 64 || r0 + n > L.n) return GemmLin{};
  GemmLin v = L;
  v.n = n, v.npad = n;
  v.w = L.w + size_t(r0 / 16) * (L.k / 32) * 512;
  v.s = L.s + size_t(r0 / 16) * (L.k / 128);
  return v;
}

// An FP8 block 128 × 128 linear with BF16 block scales → kGemmFp8e8 after vLLM's UE8M0 re-rounding at load (design ③)
GemmLin Engine::glin(const std::string& name) {
  if (w_->info(name).dtype != "F8_E4M3") qlog::fail("load", "%s: %s, expected F8_E4M3", name.c_str(), w_->info(name).dtype.c_str());
  glins_.push_back(gemm_upload(*w_, {name}, 0, kGemmFp8e8Rq));
  return glins_.back();
}

// kv_b_proj (BF16 [H·448, 512], per head [W_UK 192 | W_UV 256] rows) → the absorbed operands of the H heads (attn.h
// AttnWkvb): uk [H][512][192] = W_UK_h transposed, uv [H][256][512] as stored. BF16 values: hi = the value, no lo half.
static void prep_wkvb(Engine* e, const std::vector<uint8_t>& kvb, int H, AttnWkvb& w, void* (*alloc)(Engine*, size_t)) {
  const uint16_t* src = reinterpret_cast<const uint16_t*>(kvb.data());
  const size_t nk = size_t(H) * kKvLora * kNope, nv = size_t(H) * kVDim * kKvLora;
  std::vector<uint16_t> uk(nk), uv(nv);
  for (int h = 0; h < H; h++) {
    for (int k = 0; k < kNope; k++)
      for (int n = 0; n < kKvLora; n++)
        uk[(size_t(h) * kKvLora + n) * kNope + k] = src[(size_t(h) * 448 + k) * kKvLora + n];
    std::memcpy(uv.data() + size_t(h) * kVDim * kKvLora, src + (size_t(h) * 448 + kNope) * kKvLora,
                size_t(kVDim) * kKvLora * 2);
  }
  bf16* ukd = static_cast<bf16*>(alloc(e, nk * 2));
  bf16* uvd = static_cast<bf16*>(alloc(e, nv * 2));
  CUDA_CHECK(cudaMemcpy(ukd, uk.data(), nk * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(uvd, uv.data(), nv * 2, cudaMemcpyHostToDevice));
  w = AttnWkvb{};
  w.uk_hi = ukd, w.uv_hi = uvd, w.heads = H;
}

void Engine::load_attn(AttnW& a, const std::string& p, bool dsa, bool fp8, bool indexer) {
  a.dsa = dsa, a.fp8 = fp8;
  a.hq = 32, a.ho = dsa ? 16 : 32;
  const std::string q = p + "self_attn.";
  a.qkva = lin({q + "q_a_proj.weight", q + "kv_a_proj_with_mqa.weight"});
  if (a.qkva.n != kQLora + kKvRow || a.qkva.k != kHidden) qlog::fail("load", "%sq_a ‖ kv_a: %d × %d", q.c_str(), a.qkva.n, a.qkva.k);
  if (fp8) {
    a.gqb = glin(q + "q_b_proj.weight");
    a.ggate = glin(q + "linear_gate.weight");
    a.go = glin(q + "o_proj.weight");
    a.qb_n = a.gqb.n, a.gate_n = a.ggate.n, a.o_k = a.go.k;
  } else {
    a.lqb = lin({q + "q_b_proj.weight"});
    a.lgate = lin({q + "linear_gate.weight"});
    a.lo = lin({q + "o_proj.weight"});
    a.qb_n = a.lqb.n, a.gate_n = a.lgate.n, a.o_k = a.lo.k;
  }
  if (a.qb_n != a.hq * kQkDim || a.gate_n != a.ho * kVDim || a.o_k != a.ho * kVDim)
    qlog::fail("load", "%s: q_b %d / gate %d / o_proj k %d for %d / %d heads", q.c_str(), a.qb_n, a.gate_n, a.o_k, a.hq, a.ho);
  want(q + "q_a_layernorm.weight", &a.qan);
  want(q + "kv_a_layernorm.weight", &a.kvan);
  want(q + "post_proj_norm.weight", &a.ppn);
  if (w_->info(q + "learnable_sink_param").dtype == "F32") {
    want(q + "learnable_sink_param", &a.sink);
  } else {  // (a BF16 sink — the drafter's: widened to fp32 exactly)
    auto b = w_->slice(q + "learnable_sink_param");
    std::vector<float> f(b.size() / 2);
    for (size_t i = 0; i < f.size(); i++) {
      const uint32_t u = uint32_t(reinterpret_cast<const uint16_t*>(b.data())[i]) << 16;
      std::memcpy(&f[i], &u, 4);
    }
    a.sink = static_cast<float*>(dev_alloc(f.size() * 4));
    CUDA_CHECK(cudaMemcpy(a.sink, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
  }
  // kv_b: DSA all 32 heads (W_UK of every head; W_UV of this rank's 16 used), SWA this rank's 32 (d0 slice)
  auto kvb = dsa ? w_->raw(q + "kv_b_proj.weight") : w_->slice(q + "kv_b_proj.weight");
  if (kvb.size() != size_t(32) * 448 * kKvLora * 2 || w_->info(q + "kv_b_proj.weight").dtype != "BF16")
    qlog::fail("load", "%skv_b_proj: %zu B", q.c_str(), kvb.size());
  AttnWkvb all;
  prep_wkvb(this, kvb, 32, all, [](Engine* e, size_t n) { return e->dev_alloc(n); });
  a.uk = all;
  a.uv = all;
  if (dsa) {
    a.uv.uv_hi = all.uv_hi + size_t(16) * c_.rank * kVDim * kKvLora;
    a.uv.heads = 16;
  }
  // P2023 / P2060: the lossless 12-bit copies of W_UK (all a.uk heads) / W_UV (a.uv's heads) for the decode path
  const bool k12 = patch::on(patch::attn_kvb12), v12 = patch::on(patch::attn_uv12);
  if (k12 || v12) {
    AttnWkvb t;
    const int uv0 = dsa ? 16 * c_.rank : 0;
    if (attn_wkvb_pack12_bf16(reinterpret_cast<const uint16_t*>(kvb.data()), 32, k12, uv0, v12 ? a.uv.heads : 0, t,
                              [](void* e, size_t n) { return static_cast<Engine*>(e)->dev_alloc(n); }, this)) {
      a.uk.uk12 = t.uk12;
      a.uv.uv12 = t.uv12;
    } else {
      qlog::info("attn", "%skv_b: a 64-row tile over the 12-bit exception limit — the bf16 copies", q.c_str());
    }
  }
  if (dsa && fp8 && patch::on(patch::dsa_qsplit)) {  // P4871: views of this rank's 16 heads' q_b rows and W_UK
    a.gqb_h = gemm_rows(a.gqb, 16 * c_.rank * kQkDim, 16 * kQkDim);
    a.uk_h = a.uk;
    a.uk_h.heads = 16;
    a.uk_h.uk_hi = a.uk.uk_hi + size_t(16) * c_.rank * kKvLora * kNope;
    if (a.uk.uk_lo) a.uk_h.uk_lo = a.uk.uk_lo + size_t(16) * c_.rank * kKvLora * kNope;
    if (a.uk.uk12.lo) a.uk_h.uk12 = attn_w12_heads(a.uk.uk12, 16 * c_.rank, kKvLora, kNope);
  }
  if (dsa && indexer) {  // IndexPool (replicated)
    const std::string ip = q + "compressed_indexer.";
    a.iq = lin({ip + "query_projection.weight"});
    a.iproj = lin({ip + "token_key_projection.weight", ip + "head_weight_projection.weight"});
    if (a.iq.n != kIdxHeads * kIdxDim || a.iproj.n != kIdxProjN) qlog::fail("load", "%s: indexer shapes", ip.c_str());
    auto wv = w_->slice(ip + "key_value_projection.weight"), wg = w_->slice(ip + "key_gate_projection.weight");
    if (wv.size() != size_t(128) * 128 * 4 || wg.size() != wv.size()) qlog::fail("load", "%s: pooling shapes", ip.c_str());
    void *dwv, *dwg;
    CUDA_CHECK(cudaMalloc(&dwv, wv.size()));
    CUDA_CHECK(cudaMalloc(&dwg, wg.size()));
    CUDA_CHECK(cudaMemcpy(dwv, wv.data(), wv.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
    float* pool = static_cast<float*>(dev_alloc(size_t(128) * 32 * 8 * 4));
    float* inv = static_cast<float*>(dev_alloc(32 * 4));
    idx_pack_pool(static_cast<float*>(dwv), static_cast<float*>(dwg), pool, s_);
    idx_rope_inv(inv, kDsaTheta, s_);
    CUDA_CHECK(cudaStreamSynchronize(s_));
    cudaFree(dwv), cudaFree(dwg);
    a.idx.pool = pool, a.idx.inv = inv;
    want(ip + "token_key_norm.weight", &a.idx.tk_norm);
    want(ip + "intra_group_ape", &a.idx.ape);
    want(ip + "key_norm.weight", &a.idx.key_norm);
  }
}

// every routed expert's rank-r half (tensor table: gate‖up rows seg1 768 + 768, down K d2) → kernels/moe's packed form
void Engine::load_experts(FfnW& f, const std::string& p) {
  const std::string x = p + "mlp.experts.";
  const char* nm[4] = {"gate_up_proj_packed", "gate_up_proj_scale", "down_proj_packed", "down_proj_scale"};
  const size_t want_b[4] = {size_t(kExperts) * kExpInter * (kLatent / 2), size_t(kExperts) * kExpInter * (kLatent / 128) * 2,
                            size_t(kExperts) * kLatent * (kMoeInterR / 2), size_t(kExperts) * kLatent * (kMoeInterR / 128) * 2};
  size_t off[5] = {0};
  for (int i = 0; i < 4; i++) {
    const size_t b = w_->local_bytes(x + nm[i]);
    if (b != want_b[i]) qlog::fail("load", "%s%s: %zu B on this rank, expected %zu", x.c_str(), nm[i], b, want_b[i]);
    off[i + 1] = off[i] + ((b + 255) & ~size_t(255));
  }
  if (!exp_host_) {  // (one pinned host buffer and one device staging buffer for every layer, freed after the load)
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&exp_host_), off[4]));
    CUDA_CHECK(cudaMalloc(&exp_dev_, off[4]));
  }
  std::vector<Weights::Job> jobs;
  for (int i = 0; i < 4; i++) jobs.push_back({x + nm[i], exp_host_ + off[i]});
  w_->read_many(jobs);
  CUDA_CHECK(cudaMemcpyAsync(exp_dev_, exp_host_, off[4], cudaMemcpyHostToDevice, s_));
  uint8_t* dst = static_cast<uint8_t*>(dev_alloc(moe_layer_bytes()));
  moe_pack_layer(exp_dev_ + off[0], reinterpret_cast<const uint16_t*>(exp_dev_ + off[1]), exp_dev_ + off[2],
                 reinterpret_cast<const uint16_t*>(exp_dev_ + off[3]), dst, s_);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  f.moe.experts = dst;
}

void Engine::load_layer(int i) {
  auto& l = *L_[i];
  const std::string p = "model.layers." + std::to_string(i) + ".";
  for (int k = 0; k < 2; k++) {
    const std::string h = p + (k ? "hc_mlp_layer" : "hc_attn_layer") + ".hc_pre.";
    auto fn = host_as<float>(*w_, h + "hc_fn", size_t(kHcMix) * kHcDim);
    auto base = host_as<float>(*w_, h + "hc_base", kHcMix);
    auto sc = host_as<float>(*w_, h + "hc_scale", 2);
    auto nw = host_as<uint16_t>(*w_, p + (k ? "post_attention_layernorm.weight" : "input_layernorm.weight"), kHidden);
    (k ? l.hf : l.ha) = ihc_make(kHcMix, fn.data(), base.data(), sc.data(), nw.data());
  }
  load_attn(l.a, p, is_dsa(i), i > 0);
  FfnW& f = l.f;
  f.dense = i == 0;
  if (f.dense) {
    f.gate = lin({p + "mlp.gate_proj.weight"});
    f.up = lin({p + "mlp.up_proj.weight"});
    f.down = lin({p + "mlp.down_proj.weight"});
    want(p + "mlp.post_fc2_norm.weight", &f.norm);
  } else {
    f.gate = lin({p + "mlp.shared_experts.gate_proj.weight"});
    f.up = lin({p + "mlp.shared_experts.up_proj.weight"});
    f.down = lin({p + "mlp.shared_experts.down_proj.weight"});
    f.ldown = lin({p + "mlp.routed_expert_down_proj.weight"});
    f.lup = lin({p + "mlp.routed_expert_up_proj.weight"});
    want(p + "mlp.combine_output_norm.weight", &f.norm);
    if (w_->info(p + "mlp.gate.weight").dtype != "BF16") qlog::fail("load", "%smlp.gate.weight: not BF16", p.c_str());
    f.router = lin({p + "mlp.gate.weight"});  // P2616's logits (lin_forward_f32)
    f.moe.rlin = &f.router;
    if (!patch::on(patch::moe_route_seq)) want(p + "mlp.gate.weight", &f.moe.router);  // the old order's row-major copy
    want(p + "mlp.gate.e_score_correction_bias", &f.moe.bias);
    if (patch::on(patch::moe_in_split)) {  // P4870: this rank's rows as views of the 12-bit copies
      f.ldown_h = lin_rows(f.ldown, c_.rank * kLatent / 2, kLatent / 2);
      f.router_h = lin_rows(f.router, c_.rank * kExperts / 2, kExperts / 2);
      if (!f.ldown_h.n || !f.router_h.n) f.ldown_h = Lin{}, f.router_h = Lin{};
    }
  }
  flush();
  if (!f.dense) load_experts(f, p);
}

Engine::Engine(const EngineCfg& c) : c_(c) {
  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  if (c_.slots < 1 || c_.ctx < 64 || c_.max_rows < 1 || c_.logit_rows < c_.slots || c_.max_rows > kMaxRows)
    qlog::fail("engine", "config: slots %d ctx %d max_rows %d (≤ %d) logit_rows %d", c_.slots, c_.ctx, c_.max_rows,
               kMaxRows, c_.logit_rows);
  qlog::info("engine", "rank%d · patches: %s", c_.rank, patch::active().c_str());
  w_ = std::make_unique<Weights>(c_.model_dir, c_.table, c_.rank);
  comm_ = std::make_unique<Comm>(c_.rank, c_.head_ip, c_.port);
  pc_ = std::make_unique<CommP>(*comm_);
  const int MR = c_.max_rows, LR = c_.logit_rows, S = c_.slots;

  // ---- weights ----
  for (int i = 0; i < kLayers; i++) L_.push_back(std::make_unique<Layer>());
  for (int i = 0; i < kLayers; i++) {
    load_layer(i);
    w_->drop_cache();
    if (i % 7 == 6) qlog::info("load", "rank%d · layers 0–%d · %.0f s", c_.rank, i,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  if (exp_host_) cudaFreeHost(exp_host_), cudaFree(exp_dev_), exp_host_ = exp_dev_ = nullptr;
  for (int e = 0, i = 0; i < kLayers; i++)
    if (is_engram(i)) L_[i]->engram = e++;
  {
    auto fn = host_as<float>(*w_, "model.hc_head.hc_head_fn", size_t(4) * kHcDim);
    auto base = host_as<float>(*w_, "model.hc_head.hc_head_base", 4);
    auto sc = host_as<float>(*w_, "model.hc_head.hc_head_scale", 1);
    auto nw = host_as<uint16_t>(*w_, "model.norm.weight", kHidden);
    head_ = ihc_make(4, fn.data(), base.data(), sc.data(), nw.data());
  }
  lm_ = lin({"lm_head.weight"});
  if (lm_.n != kVh || lm_.k != kHidden) qlog::fail("load", "lm_head: %d × %d a rank, expected %d × %d", lm_.n, lm_.k, kVh, kHidden);
  if (w_->info("model.embed_tokens.weight").dtype != "BF16") qlog::fail("load", "embed_tokens: not BF16");
  want("model.embed_tokens.weight", &emb_);
  flush();
  w_->drop_cache();
  // the format GEMM's scratch: main stream (any step) and each side stream (decode-path rows, P530 ≤ 128)
  {
    const int SR = std::min(LR, kDecRowsMax);
    size_t pm = 0, ps = 0;
    int kmax = 0;
    for (const GemmLin& g : glins_) {
      pm = std::max(pm, gemm_ws_part(g, MR)), ps = std::max(ps, gemm_ws_part(g, SR));
      kmax = std::max(kmax, g.k);
    }
    for (int k = 0; k <= kSides; k++) gws_[k] = gemm_ws_alloc(k ? SR : MR, std::max(kmax, 128), 0, k ? ps : pm);
  }

  // ---- caches ----
  cap_pos_ = long(c_.ctx) + kKvSlack;
  drows_ = (rows_for(cap_pos_) + kRowsAlign - 1) / kRowsAlign * kRowsAlign;
  dpages_ = (pages_for(cap_pos_) + kPagesAlign - 1) / kPagesAlign * kPagesAlign;
  ring_ = kWindow + std::max(LR, kDflyBlock + 2);
  for (int i = 0, d = 0, w = 0; i < kLayers; i++) {
    dsa_of_[i] = is_dsa(i) ? d++ : -1;
    swa_of_[i] = is_dsa(i) ? -1 : w++;
  }
  for (int i = 0; i < kLayers; i++) {
    if (is_dsa(i)) {
      dkv_.push_back(static_cast<bf16*>(mmalloc(size_t(S) * drows_ * kRowB)));
      IdxCache ic;
      ic.pool = static_cast<uint8_t*>(mmalloc(size_t(S) * dpages_ * kIdxPage));
      ic.tail = dmalloc<bf16>(size_t(S) * kIdxRing * kIdxDim);
      ic.slot_pages = dpages_, ic.rank = c_.rank, ic.nrank = 2;
      ic_.push_back(ic);
    } else {
      skv_.push_back(dmalloc<bf16>(size_t(S) * ring_ * kKvRow));
    }
  }
  hist_.assign(S, 0);
  toks_.assign(S, {});
  kv_cover_.assign(S, 0);
  src_pos_.assign(S, -1);
  pool_on_ = patch::on(patch::kv_pool);
  kv_total_ = size_t(S) * kv_need(c_.ctx);  // until kv_pool_init: every slot's whole context

  // ---- activations ----
  moe_ = moe_scratch(MR);
  R_ = dmalloc<bf16>(size_t(MR) * kHcDim);
  inp_ = dmalloc<bf16>(size_t(MR) * kHidden), aout_ = dmalloc<bf16>(size_t(MR) * kHidden);
  fout_ = dmalloc<bf16>(size_t(MR) * kHidden), zb_ = dmalloc<bf16>(size_t(MR) * kHidden);
  zs_ = dmalloc<bf16>(size_t(MR) * kHidden);
  qkv_ = dmalloc<bf16>(size_t(MR) * kQkvN), cq_ = dmalloc<bf16>(size_t(MR) * kQLora);
  cq8_ = dmalloc<uint8_t>(size_t(MR) * kQLora), cqs_ = dmalloc<uint8_t>(size_t(MR) * (kQLora / 128));  // P4781
  gq8_ = dmalloc<uint8_t>(size_t(MR) * kGqLd), gqs8_ = dmalloc<uint8_t>(size_t(MR) * (kGqLd / 128));  // P4784
  krow_ = dmalloc<bf16>(size_t(MR) * kKvRow);
  q_ = dmalloc<bf16>(size_t(MR) * 32 * kQkDim), q576_ = dmalloc<bf16>(size_t(MR) * 32 * kKvRow);
  o_ = dmalloc<bf16>(size_t(MR) * 32 * kKvLora), g_ = dmalloc<bf16>(size_t(MR) * 32 * kVDim);
  y_ = dmalloc<bf16>(size_t(MR) * 32 * kVDim);
  kt_ = dmalloc<bf16>(size_t(MR) * kIdxDim), hw_ = dmalloc<bf16>(size_t(MR) * kIdxHeads);
  qi_ = dmalloc<bf16>(size_t(MR) * kIdxHeads * kIdxDim), q8_ = dmalloc<uint8_t>(size_t(MR) * kIdxHeads * kIdxDim);
  ex_ = dmalloc<bf16>(size_t(MR) * kEngramRankK), ep_ = dmalloc<bf16>(size_t(MR) * kEngramProjN);
  ep32_ = dmalloc<float>(size_t(std::min(MR, kEngRows)) * kEngramProjN);
  g1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2), u1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2);
  a1_ = dmalloc<bf16>(size_t(MR) * kDenseInter / 2);
  xl_ = dmalloc<bf16>(size_t(MR) * kLatent), yl_ = dmalloc<bf16>(size_t(MR) * kLatent);
  if (patch::on(patch::dsa_qsplit)) q576h_ = dmalloc<bf16>(size_t(MR) * 16 * kKvRow);  // P4871
  if (patch::on(patch::moe_in_split))  // P4870 (decode-path steps only: ≤ logit_rows rows)
    xlh_ = dmalloc<bf16>(size_t(MR) * kLatent / 2), rlg_ = dmalloc<float>(size_t(MR) * kExperts / 2);
  post_a_ = dmalloc<float>(size_t(MR) * 4), post_f_ = dmalloc<float>(size_t(MR) * 4);
  ihc_ws_ = dmalloc<float>(ihc_ws_floats(MR));
  part_ = dmalloc<float>(size_t(2) * MR * kSlab), recv_ = dmalloc<float>(size_t(2) * MR * kSlab);
  // P4803's union records (P4898: an item a pair or a lone row — at most M / 2 + one a sequence and a lane, + 1)
  hs_imax_ = MR / 2 + S + kPfMaxLanes + 2;
  hs_ws_ = dmalloc<int>(std::max(attn_core_hs_ws(MR + 3 * (kPfMaxLanes + 1)), attn_core_hs_ws(3 * hs_imax_)) / 4);
  d_poff_ = dmalloc<long>(size_t(S));  // P4968 (several sequences)
  d_items_ = dmalloc<int>(size_t(2) * hs_imax_);  // P4898
  // (P4968: a start p0 below it gathers 2 · hs_rows0(p0) ≤ p0 + 512 rows into recv_)
  hs_max_p0_ = int(std::min<size_t>(kHsMaxP0, size_t(2) * MR * kSlab * 4 / (kKvRow * 2) - 512) / 512 * 512);
  idx_y_ = dmalloc<float>(size_t(MR) * kIdxProjN), wq_ = dmalloc<float>(size_t(MR) * kIdxHeads);
  z32_ = dmalloc<float>(size_t(MR) * kHidden), mw_ = dmalloc<float>(size_t(MR) * kTopK);
  cand_ = dmalloc<IdxCand>(size_t(MR) * kIdxList), cand2_ = dmalloc<IdxCand>(size_t(2) * MR * kIdxList);
  d_idx_ = dmalloc<int>(size_t(MR) * kIdxTop), d_hash_ = dmalloc<int>(size_t(4) * MR * 16);
  d_mids_ = dmalloc<int>(size_t(MR) * kTopK);
  // the step's host inputs in one block (core/step.h StepInputs; P201: one copy up to the end of the rows used)
  si_.init({size_t(S) * sizeof(IdxSeq), size_t(S + 1) * 4, size_t(S) * 8, size_t(LR) * 4, size_t(LR) * 4,
            size_t(kPfMaxLanes) * sizeof(IdxSeq), size_t(MR) * 4, size_t(MR) * sizeof(AttnRow)});
  d_iseq_ = reinterpret_cast<IdxSeq*>(si_.at(0)), d_starts_ = reinterpret_cast<int*>(si_.at(1));
  d_look_ = reinterpret_cast<int*>(si_.at(2)), d_lrows_ = reinterpret_cast<int*>(si_.at(3));
  d_st_ = reinterpret_cast<int*>(si_.at(4)), d_lseq_ = reinterpret_cast<IdxSeq*>(si_.at(5));
  d_ids_ = reinterpret_cast<int*>(si_.at(6));
  d_arow_ = reinterpret_cast<AttnRow*>(si_.at(7));  // (last: a copy ends at its row M)
  ep4_ = dmalloc<bf16>(size_t(4) * LR * kEngramProjN);
  ep4f_ = dmalloc<float>(size_t(4) * LR * kEngramProjN);
  {
    const size_t aw = attn_core_ws_bytes(MR, 32, kAttnMaxList);
    aws_ = dmalloc<uint8_t>(aw);  // zeroed once (its counters return to zero after every call)
    iws_bytes_ = std::max(idx_ws_bytes(1, int(std::min<long>(cap_pos_, INT32_MAX)), 2),
                          std::min(idx_ws_bytes(std::min(MR, 256), int(std::min<long>(cap_pos_, INT32_MAX)), 2),
                                   size_t(512) << 20));
    iws_ = dmalloc<uint8_t>(iws_bytes_);
  }
  Rg_ = dmalloc<bf16>(size_t(LR) * kHcDim), fg_ = dmalloc<bf16>(size_t(LR) * kHidden);
  hbuf_ = dmalloc<bf16>(size_t(LR) * kHidden), pg_ = dmalloc<float>(size_t(LR) * 4);
  lgh_ = dmalloc<float>(size_t(LR) * kVh), lg_ = dmalloc<float>(size_t(LR) * kVocab);
  src_h_ = dmalloc<bf16>(size_t(S) * kHidden), src_sel_ = dmalloc<int>(size_t(S) * kDflyLayers * kIdxTop);
  sel_st_ = dmalloc<int>(size_t(kDflyLayers) * LR * kIdxTop);
  kt_st_ = dmalloc<bf16>(size_t(12) * LR * kIdxDim);
  // M-RoPE: every slot's table (plain positions until set_mrope), read by the rotary kernels
  rtab_h_.assign(S, RopeTab{});
  rtab_d_ = dmalloc<RopeTab>(S);  // (zeroed: e 0, delta 0)
  attn_rope_tab(rtab_d_);
  idx_rope_tab(rtab_d_);
  d_iota_ = dmalloc<int>(MR);
  {
    std::vector<int> io(MR);
    for (int i = 0; i < MR; i++) io[i] = i;
    CUDA_CHECK(cudaMemcpy(d_iota_, io.data(), size_t(MR) * 4, cudaMemcpyHostToDevice));
  }
  if (Vision::present(*w_)) {  // the tower (vit.* rep: every rank), its call buffers in prefill activations
    Vision::Init vi;
    vi.w = w_.get(), vi.s = s_, vi.stage_rows = MR;
    vi.donors = {{q576_, size_t(MR) * 32 * kKvRow * 2}, {o_, size_t(MR) * 32 * kKvLora * 2},
                 {part_, size_t(2) * MR * kSlab * 4}, {recv_, size_t(2) * MR * kSlab * 4}};
    vis_ = std::make_unique<Vision>(vi);
  }
  build_program();
  prog_.init(pc_.get(), s_, {16, 16, 8, 12, 3, 230});  // P350 windows (MiB): FFN, attention o, DSA candidates, DSA
  CUDA_CHECK(cudaDeviceSynchronize());                // partials; delay µs; GB/s (HY41_L2PF)
  malloc_trim(0);
  size_t fr = 0, tot = 0;
  CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
  qlog::ok("engine", "rank%d · loaded in %.0f s · %d slots × %d positions (DSA %ld rows / %ld IndexPool pages a slot, "
           "SWA ring %d) · max_rows %d · logit_rows %d · GPU free %.1f GiB · MemAvailable %.1f GiB", c_.rank,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), S, c_.ctx, drows_, dpages_,
           ring_, MR, LR, fr / 1073741824.0, mem_avail_gib());
}

Engine::~Engine() {
  cudaDeviceSynchronize();
  for (cudaEvent_t e : gev_)
    if (e) cudaEventDestroy(e);
  for (auto& l : L_) ihc_free(l->ha), ihc_free(l->hf);
  ihc_free(head_);
  for (auto& e : eng_) {
    engram_table_free(e->tab);
    engram_gate_free(e->gate);
  }
  if (eng_ready_) engram_hash_free(ehash_);
  for (auto& m : emap_)
    if (m.map) munmap(m.map, m.len);
  if (erow_h_) cudaFreeHost(erow_h_);
  if (esyn_h_) cudaFreeHost(esyn_h_);
  for (void* p : std::initializer_list<void*>{erow_d_, erow_r_, esyn_d_})
    if (p) cudaFree(p);
  dfl_.reset();
  spec_.reset();
  vis_.reset();
  for (auto& t : rtab_h_)
    if (t.p3) cudaFree(const_cast<int*>(t.p3));
  if (rtab_d_) cudaFree(rtab_d_);
  if (d_iota_) cudaFree(d_iota_);
  prog_.destroy();
  graphs_.clear();
  si_.destroy();
  if (moe_) moe_scratch_free(moe_);
  for (Lin& l : lins_) lin_free(l);
  for (GemmLin& g : glins_) gemm_free(g);
  for (GemmWs& g : gws_) gemm_ws_free(g);
  for (void* p : arena_) cudaFree(p);
  for (auto* p : dkv_) cudaFree(p);
  for (auto& ic : ic_) cudaFree(ic.pool), cudaFree(ic.tail);
  for (auto* p : skv_) cudaFree(p);
  for (auto& e : ck_) cudaFree(e.buf);
  for (void* p : std::initializer_list<void*>{cq8_, cqs_, gq8_, gqs8_, R_, inp_, aout_, fout_, zb_, zs_, qkv_, cq_, krow_, q_, q576_, o_, g_,
                                              y_, kt_, hw_, qi_, q8_, ex_, ep_, ep32_, g1_, u1_, a1_, xl_, yl_, post_a_,
                                              post_f_, ihc_ws_, part_, recv_, idx_y_, wq_, z32_, mw_, cand_, cand2_,
                                              ep4_, ep4f_, d_idx_, d_hash_, d_mids_, aws_, iws_, Rg_, fg_,
                                              hbuf_, pg_, lgh_, lg_, src_h_, src_sel_, sel_st_, kt_st_, mem_d_,
                                              d_taps_, tap_r_, tap_a_, tap_f_, tap_e_, tap_h_, tap_route_, tap_sel_,
                                              xlh_, rlg_, q576h_})
    if (p) cudaFree(p);
  pc_.reset();
  comm_.reset();
  if (s_) cudaStreamDestroy(s_);
}

// ---- Engram ---------------------------------------------------------------------------------------------------------
namespace {
// The hash parameters vLLM builds (common/engram.py FlashEngramLayout; hy41_ref.py EngramTables): per layer id the 16
// head primes (config engram_layer_head_vocab_sizes: 8 bigram, 8 trigram) and offsets (their running sum), and the
// multipliers m = default_rng(engram_seed + 10007·id).integers(0, (INT64_MAX // (max(lookup) + 1)) // 2, 3) · 2 + 1.
// numpy's PCG64 stream is not reimplemented here: the multipliers of this checkpoint's settings (engram_seed 0, the
// lookup table's max 92619 — both checked at load) as numpy gives them (stage 1's reference run printed them).
struct EngramIdMult {
  int id;
  int64_t m[3];
};
constexpr int kEngramSeed = 0, kEngramLookupMax = 92619;
constexpr EngramIdMult kEngramMult[4] = {{2, {81853575799317LL, 39690085502883LL, 24229915018165LL}},
                                         {12, {19457948045719LL, 44729556510419LL, 84779352922315LL}},
                                         {22, {72974230057307LL, 21530602121221LL, 55998057243097LL}},
                                         {32, {29128509562787LL, 16745155128523LL, 22474588302733LL}}};

// config.json (the checkpoint's): the text of one key's value (an object / list / number), by bracket matching
std::string cfg_value(const std::string& js, const std::string& key) {
  const size_t k = js.find("\"" + key + "\"");
  if (k == std::string::npos) return "";
  size_t i = js.find(':', k) + 1;
  while (i < js.size() && std::isspace(static_cast<unsigned char>(js[i]))) i++;
  size_t j = i;
  int depth = 0;
  for (; j < js.size(); j++) {
    const char ch = js[j];
    if (ch == '[' || ch == '{') depth++;
    else if (ch == ']' || ch == '}') {
      if (depth == 0) break;
      if (--depth == 0) { j++; break; }
    } else if (ch == ',' && depth == 0) break;
  }
  return js.substr(i, j - i);
}
std::vector<int64_t> ints_of(const std::string& s) {
  std::vector<int64_t> v;
  for (size_t i = 0; i < s.size();) {
    if (std::isdigit(static_cast<unsigned char>(s[i])) || (s[i] == '-' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1])))) {
      size_t e = 0;
      v.push_back(std::stoll(s.substr(i), &e));
      i += e;
    } else {
      i++;
    }
  }
  return v;
}
}  // namespace

void Engine::engram_init() {
  if (eng_ready_) return;
  const auto t0 = std::chrono::steady_clock::now();
  // the config's Engram keys, read on rank 0 (rank 1 may have no checkpoint folder: cluster.weights_on "head") and
  // sent to every rank: [0..3] layer ids, [4] engram_seed, [5] engram_fp8_embedding, [6..69] the 4 × 16 head sizes
  constexpr int kCfgN = 70;
  int32_t cv[kCfgN] = {};
  if (c_.rank == 0) {
    std::string js;
    FILE* f = std::fopen((c_.model_dir + "/config.json").c_str(), "rb");
    if (!f) qlog::fail("engram", "cannot read %s/config.json", c_.model_dir.c_str());
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) js.append(buf, n);
    std::fclose(f);
    const auto ids = ints_of(cfg_value(js, "engram_layer_ids"));
    const auto seed = ints_of(cfg_value(js, "engram_seed"));
    const std::string vs = cfg_value(js, "engram_layer_head_vocab_sizes");
    if (ids.size() != 4 || seed.size() != 1) qlog::fail("engram", "config: engram_layer_ids / engram_seed");
    for (int k = 0; k < 4; k++) {
      cv[k] = int32_t(ids[k]);
      const auto pr = ints_of(cfg_value(vs, std::to_string(ids[k])));
      if (pr.size() != 16) qlog::fail("engram", "config: %zu head sizes for layer id %lld", pr.size(), (long long)ids[k]);
      for (int j = 0; j < 16; j++) cv[6 + 16 * k + j] = int32_t(pr[j]);
    }
    cv[4] = int32_t(seed[0]);
    cv[5] = cfg_value(js, "engram_fp8_embedding").find("true") == 0;
  }
  {
    float* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, size_t(3) * kCfgN * 4));
    CUDA_CHECK(cudaMemcpy(d, cv, kCfgN * 4, cudaMemcpyHostToDevice));
    comm_->all_gather_f32(d, d + kCfgN, kCfgN, s_);  // (bytes only: int32 bits in fp32 slots) [rank0 ‖ rank1]
    CUDA_CHECK(cudaMemcpyAsync(cv, d + kCfgN, kCfgN * 4, cudaMemcpyDeviceToHost, s_));
    CUDA_CHECK(cudaStreamSynchronize(s_));
    cudaFree(d);
  }
  if (cv[0] != 2 || cv[1] != 12 || cv[2] != 22 || cv[3] != 32 || cv[4] != kEngramSeed || cv[5] != 0)
    qlog::fail("engram", "config: engram_layer_ids / engram_seed / engram_fp8_embedding are not this checkpoint's "
               "(2, 12, 22, 32 / %d / false): the built-in hash multipliers do not apply", kEngramSeed);
  const int form = c_.engram_form;
  if (form != kEngramFp8 && form != kEngramBf16) qlog::fail("engram", "form %d", form);
  std::vector<int32_t> lookup;
  int64_t mult[4][3], prime[4][16], off[4][16];
  double load_s = 0;
  bool direct = true;
  for (int i = 0, e = 0; i < kLayers; i++) {
    if (!is_engram(i)) continue;
    const int id = i + 1;
    const std::string p = "model.layers." + std::to_string(i) + ".engram_layer.";
    // primes (config, this id), offsets
    if (cv[e] != id) qlog::fail("engram", "layer %d: config id %d", i, cv[e]);
    int64_t acc = 0;
    for (int k = 0; k < 16; k++) prime[e][k] = cv[6 + 16 * e + k], off[e][k] = acc, acc += prime[e][k];
    std::memcpy(mult[e], kEngramMult[e].m, sizeof mult[e]);
    if (kEngramMult[e].id != id) qlog::fail("engram", "layer %d: id %d", i, id);
    // the table: this rank's heads 8r … 8r + 7 = rows [off[8r], off[8r + 8]) (tensor table rng, checked here)
    const std::string tn = p + "multi_head_embedding.embedding.weight";
    const TensorInfo& ti = w_->info(tn);
    if (ti.dtype != "BF16" || ti.shape.size() != 2 || ti.shape[0] != acc || ti.shape[1] != kEngramDim)
      qlog::fail("engram", "%s: %s %lld × %lld, expected BF16 %lld × 96", tn.c_str(), ti.dtype.c_str(),
                 (long long)ti.shape[0], (long long)(ti.shape.size() > 1 ? ti.shape[1] : 0), (long long)acc);
    const int64_t r0 = off[e][8 * c_.rank], r1 = c_.rank ? acc : off[e][8];
    if (w_->row_base(tn) != r0 || w_->local_shape(tn).at(0) != r1 - r0)
      qlog::fail("engram", "%s: the table's rows on this rank [%lld, +%lld) are not heads %d–%d [%lld, %lld)", tn.c_str(),
                 (long long)w_->row_base(tn), (long long)w_->local_shape(tn).at(0), 8 * c_.rank, 8 * c_.rank + 7,
                 (long long)r0, (long long)r1);
    auto E = std::make_unique<EngramL>();
    if (form == kEngramFp8) {
      E->tab = engram_table_load(c_.model_dir + "/" + ti.file, ti.offset, r0, r1, form);
      load_s += E->tab.load_s, direct = direct && E->tab.direct;
    } else if (c_.rank == 0) {  // bf16: the whole table (all 16 heads) mapped, read through the page cache
      const std::string path = c_.model_dir + "/" + ti.file;
      const int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) qlog::fail("engram", "%s: cannot open (form bf16 maps the tables on rank 0, which needs the files: "
                             "cluster.weights_on head / both)", path.c_str());
      const size_t pg = size_t(sysconf(_SC_PAGESIZE)), a0 = ti.offset / pg * pg;
      const size_t len = ti.offset - a0 + size_t(acc) * kEngramDim * 2;
      void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, off_t(a0));
      ::close(fd);
      if (m == MAP_FAILED) qlog::fail("engram", "%s: mmap of %zu B failed", path.c_str(), len);
      madvise(m, len, MADV_RANDOM);  // (rows are scattered: no readahead)
      emap_[e] = EngMap{static_cast<const uint8_t*>(m) + (ti.offset - a0), m, len};
    }
    auto lk = host_as<int32_t>(*w_, p + "lookup_table", size_t(w_->info(p + "lookup_table").shape.at(0)));
    if (lookup.empty()) lookup = lk;
    else if (lk != lookup) qlog::fail("engram", "layer %d: lookup_table differs from layer 1's", i);
    // this rank's 8 heads' norms
    std::vector<uint16_t> hn(size_t(8) * kEngramDim);
    for (int k = 0; k < 8; k++) {
      auto v = host_as<uint16_t>(*w_, p + "lookup_per_head_norms." + std::to_string(8 * c_.rank + k) + ".weight", kEngramDim);
      std::memcpy(hn.data() + size_t(k) * kEngramDim, v.data(), kEngramDim * 2);
    }
    E->head_norm = static_cast<bf16*>(dev_alloc(hn.size() * 2));
    CUDA_CHECK(cudaMemcpy(E->head_norm, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));
    // projections: this rank's 768 input columns of key_projs.0..3 ‖ value_proj (tensor table d1), biases on rank 0
    std::vector<std::string> pw, pb;
    for (int c = 0; c < 4; c++) pw.push_back(p + "key_projs." + std::to_string(c) + ".weight"), pb.push_back(p + "key_projs." + std::to_string(c) + ".bias");
    pw.push_back(p + "value_proj.weight"), pb.push_back(p + "value_proj.bias");
    E->proj = lin(pw);
    if (E->proj.n != kEngramProjN || E->proj.k != kEngramRankK)
      qlog::fail("engram", "layer %d: projection %d × %d a rank", i, E->proj.n, E->proj.k);
    if (c_.rank == 0) {
      std::vector<uint16_t> b(kEngramProjN);
      for (int c = 0; c < 5; c++) {
        auto v = host_as<uint16_t>(*w_, pb[c], kHidden);
        std::memcpy(b.data() + size_t(c) * kHidden, v.data(), kHidden * 2);
      }
      E->bias = static_cast<bf16*>(dev_alloc(b.size() * 2));
      CUDA_CHECK(cudaMemcpy(E->bias, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    }
    std::vector<uint16_t> nk(size_t(4) * kHidden), nq(size_t(4) * kHidden), bs(size_t(4) * kHidden);
    for (int c = 0; c < 4; c++) {
      const std::string cs = std::to_string(c);
      auto a = host_as<uint16_t>(*w_, p + "norm_key." + cs + ".weight", kHidden);
      auto b = host_as<uint16_t>(*w_, p + "norm_query." + cs + ".weight", kHidden);
      auto d = host_as<uint16_t>(*w_, p + "unified_per_hc_scales." + cs, kHidden);
      std::memcpy(nk.data() + size_t(c) * kHidden, a.data(), kHidden * 2);
      std::memcpy(nq.data() + size_t(c) * kHidden, b.data(), kHidden * 2);
      std::memcpy(bs.data() + size_t(c) * kHidden, d.data(), kHidden * 2);
    }
    auto gm = host_as<uint16_t>(*w_, p + "unified_pre_gamma", kHidden);
    E->gate = engram_gate_make(nk.data(), nq.data(), bs.data(), gm.data());
    eng_.push_back(std::move(E));
    e++;
  }
  // the token map padded to the vocabulary with map[pad] (vLLM: padded-vocab ids hash as pad)
  if (int(lookup.size()) > kVocab || int(lookup.size()) <= kPad) qlog::fail("engram", "lookup_table of %zu", lookup.size());
  const int32_t lmax = *std::max_element(lookup.begin(), lookup.end());
  if (lmax != kEngramLookupMax)
    qlog::fail("engram", "lookup_table max %d, expected %d: the built-in hash multipliers do not apply", lmax, kEngramLookupMax);
  lookup.resize(kVocab, lookup[kPad]);
  ehash_ = engram_hash_make(lookup.data(), mult, prime, off);
  if (form == kEngramBf16) {  // the host side of the mmap path: the hash's tables, the step's row buffers
    eng_mmap_ = true;
    etm_ = lookup, epad_ = lookup[kPad];
    std::memcpy(emul_, mult, sizeof emul_), std::memcpy(epr_, prime, sizeof epr_), std::memcpy(eoff_, off, sizeof eoff_);
    const size_t nr = size_t(2) * 4 * c_.max_rows * kEngramRankK;
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&erow_h_), nr * 2));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&esyn_h_), size_t(4) * c_.max_rows * 16 * 4));
    erow_d_ = dmalloc<bf16>(nr), erow_r_ = dmalloc<bf16>(nr);
    esyn_d_ = dmalloc<int>(size_t(4) * c_.max_rows * 16);
  }
  w_->drop_cache();
  CUDA_CHECK(cudaDeviceSynchronize());
  malloc_trim(0);
  eng_ready_ = true;
  int64_t rows = 0;
  for (auto& e : eng_) rows += e->tab.row1 - e->tab.row0;
  const double rb = kEngramDim + 2;
  if (eng_mmap_)
    qlog::ok("engram", "rank%d · heads %d–%d of 4 layers · bf16 rows %s · %.0f s · MemAvailable %.1f GiB", c_.rank,
             8 * c_.rank, 8 * c_.rank + 7, c_.rank ? "from rank 0 each step" : "mapped (all 16 heads, page cache)",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), mem_avail_gib());
  else
  qlog::ok("engram", "rank%d · heads %d–%d of 4 layers · %s rows · %.1f GiB managed · read %.0f s%s · %.0f s · "
           "MemAvailable %.1f GiB", c_.rank, 8 * c_.rank, 8 * c_.rank + 7, "fp8",
           rows * rb / 1073741824.0, load_s, direct ? " (O_DIRECT)" : "",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), mem_avail_gib());
}

// ---- P125 kv_pool (accounting) -------------------------------------------------------------------------------------
namespace {
size_t chunks(size_t b) { return (b + Engine::kChunk - 1) / Engine::kChunk; }
bool g_discard = true;  // cudaMemDiscardBatchAsync works here (off after its first failure)
}  // namespace

long Engine::rows_for(long tokens) const {
  const long pages = (tokens + 255) / 256;
  return (pages + 1) / 2 * 256;  // rank 0's count (rank 1 holds the same or 256 fewer): both ranks count alike
}
long Engine::pages_for(long tokens) const { return ((tokens + 255) / 256 + 1) / 2; }

size_t Engine::kv_need(long tokens) const {
  const long t = std::min(cap_pos_, tokens + kKvSlack);
  return size_t(12) * (chunks(size_t(rows_for(t)) * kRowB) + chunks(size_t(pages_for(t)) * kIdxPage));
}
size_t Engine::kv_held(int slot) const {
  const long c = kv_cover_.at(slot);
  return c ? size_t(12) * (chunks(size_t(rows_for(c)) * kRowB) + chunks(size_t(pages_for(c)) * kIdxPage)) : 0;
}
size_t Engine::kv_free() const {
  if (!pool_on_) return 0;
  size_t used = 0;
  for (int s = 0; s < c_.slots; s++) used += kv_held(s) + ckpt_held(s);
  return used >= kv_total_ ? 0 : kv_total_ - used;
}

void Engine::kv_ensure(const std::vector<int>& slot, const std::vector<long>& end) {
  for (size_t b = 0; b < slot.size(); b++)
    if (end[b] > c_.ctx) qlog::fail("engine", "slot %d: positions up to %ld past the context %d", slot[b], end[b] - 1,
                                    c_.ctx);
  if (!pool_on_) return;
  size_t need = 0;
  const size_t fr = kv_free();
  for (size_t b = 0; b < slot.size(); b++) {
    const int s = slot[b];
    const long cov = std::min(cap_pos_, end[b] + kKvSlack);
    if (cov <= kv_cover_[s]) continue;
    const size_t want = kv_need(end[b]), have = kv_held(s);
    const size_t n = want > have ? want - have : 0;
    if (need + n > fr) {
      char m[240];
      std::snprintf(m, sizeof m, "KV pool full: slot %d needs %zu more chunks for %ld tokens, %zu of %zu free%s", s, n,
                    end[b], fr - need, kv_total_, need ? " after the step's other sequences" : "");
      qlog::warn("kv pool", "%s", m);
      throw KvFull(s, m);
    }
    need += n;
  }
  for (size_t b = 0; b < slot.size(); b++)
    kv_cover_[slot[b]] = std::max(kv_cover_[slot[b]], std::min(cap_pos_, end[b] + kKvSlack));
}

void Engine::kv_discard(int slot, long from_tokens) {
  if (!g_discard) return;
  std::vector<void*> p;
  std::vector<size_t> n;
  auto add = [&](uint8_t* base, size_t keep, size_t total) {
    keep = (keep + kChunk - 1) / kChunk * kChunk;
    if (keep < total) p.push_back(base + keep), n.push_back(total - keep);
  };
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  for (size_t d = 0; d < dkv_.size(); d++) {
    add(reinterpret_cast<uint8_t*>(dkv_[d]) + size_t(slot) * rb, size_t(rows_for(from_tokens)) * kRowB, rb);
    add(ic_[d].pool + size_t(slot) * pb, size_t(pages_for(from_tokens)) * kIdxPage, pb);
  }
  if (p.empty()) return;
  const cudaError_t e = cudaMemDiscardBatchAsync(p.data(), n.data(), p.size(), 0, s_);
  if (e != cudaSuccess) {
    cudaGetLastError();
    g_discard = false;
    qlog::warn("kv pool", "cudaMemDiscardBatchAsync: %s — pages of reset slots stay taken", cudaGetErrorString(e));
  }
}

void Engine::reset(int slot) {
  if (disk_guard) disk_guard(slot, -1, 0);
  if (rtab_h_.at(slot).e || rtab_h_[slot].delta) set_mrope(slot, {}, 0);
  hist_.at(slot) = 0;
  toks_.at(slot).clear();
  src_pos_.at(slot) = -1;
  if (kv_cover_[slot]) kv_discard(slot, 0);
  kv_cover_[slot] = 0;
  for (int k = 0; k < ckpt_cap(); k++)  // P146: the slot's checkpoints go with its caches
    if (ck_[k].slot == slot) ckpt_drop(k);
  if (tl_) tl_->clear(slot);  // (logit_bias / tok_lp: reset clears them)
}

void Engine::set_history(int slot, int n) {
  hist_.at(slot) = n;
  toks_.at(slot).resize(n, kPad);
  kv_cover_.at(slot) = std::max(kv_cover_[slot], std::min(cap_pos_, long(n) + kKvSlack));
}

std::string Engine::hidden_hash(int rows) {
  if (rows < 0 || rows > M_) qlog::fail("hidden_hash", "%d rows of %d", rows, M_);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint64_t f = 1469598103934665603ull;
  auto add = [&](const void* d, size_t row) {
    std::vector<uint8_t> h(size_t(rows) * row);
    CUDA_CHECK(cudaMemcpy(h.data(), d, h.size(), cudaMemcpyDeviceToHost));
    for (uint8_t b : h) f = (f ^ b) * 1099511628211ull;
  };
  add(R_, size_t(kHcDim) * 2), add(fout_, size_t(kHidden) * 2), add(post_f_, 16);
  char s[17];
  std::snprintf(s, sizeof s, "%016llx", (unsigned long long)f);
  return s;
}

std::vector<double> Engine::mem_free_gib() {
  if (!mem_d_) mem_d_ = dmalloc<float>(8);
  const float v[2] = {float(mem_avail_gib()), 0.f};
  CUDA_CHECK(cudaMemcpyAsync(mem_d_, v, 8, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(mem_d_, mem_d_ + 4, 2, s_);  // [rank0 ‖ rank1], 2 floats each
  float h[4];
  CUDA_CHECK(cudaMemcpyAsync(h, mem_d_ + 4, 16, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return {double(h[0]), double(h[2])};
}

size_t Engine::kv_pool_init(double reserve_gib, double max_gib) {
  if (!pool_on_) return 0;
  // prompt_lp's tile (kernels/lp: [128][this rank's vocabulary half] fp32) now, before the pool takes the room left
  if (!lp_) lp_ = std::make_unique<Lp>(*comm_, kVocab, kVocabHalf, c_.rank * kVocabHalf);
  for (int s = 0; s < c_.slots; s++) reset(s);
  CUDA_CHECK(cudaDeviceSynchronize());
  malloc_trim(0);
  const auto f = mem_free_gib();  // both ranks: the same numbers, so the same chunk count
  const double room = std::min(f[0], f[1]) - reserve_gib;
  long want = long(std::floor(std::max(0.0, room) * 1073741824.0 / kChunk));
  if (max_gib > 0) want = std::min(want, long(max_gib * 1073741824.0 / kChunk));
  const size_t least = kv_need(std::min<long>(c_.ctx, c_.max_rows + c_.logit_rows));
  if (want < long(least))
    qlog::fail("kv pool", "room for %.2f GiB of caches (MemAvailable rank0 %.1f, rank1 %.1f GiB, %.1f GiB kept free%s) — not "
               "even one %d-token sequence", want * double(kChunk) / 1073741824.0, f[0], f[1], reserve_gib,
               max_gib > 0 ? ", capped" : "", c_.max_rows + c_.logit_rows);
  kv_total_ = size_t(want);
  long lo = 0, hi = c_.ctx;  // the longest sequence the whole pool holds (≤ ctx)
  while (lo < hi) {
    const long m = (lo + hi + 1) / 2;
    if (kv_need(m) <= size_t(want)) lo = m;
    else hi = m - 1;
  }
  const double per_tok = 12.0 * (double(kRowB) / 2 + double(kIdxPage) / 512);
  qlog::ok("kv pool", "rank%d · %ld chunks · %.2f GiB · ≈ %.2fM tokens (%.0f B a token a rank; one request ≤ %ld) · "
           "MemAvailable rank0 %.2f, rank1 %.2f GiB (%.1f kept free%s)", c_.rank, want, want * double(kChunk) / 1073741824.0,
           want * double(kChunk) / per_tok / 1e6, per_tok, lo, f[0], f[1], reserve_gib, max_gib > 0 ? ", capped" : "");
  return size_t(want);
}

// ---- P146 prefix_ckpt -------------------------------------------------------------------------------------------------
bool Engine::ckpt_on() const { return pool_on_ && patch::on(patch::prefix_ckpt); }
size_t Engine::ckpt_bytes(long) const {
  return skv_.size() * size_t(ring_) * kRowB + ic_.size() * size_t(kIdxRing) * kIdxDim * 2;
}
size_t Engine::ckpt_held(int slot) const {
  size_t n = 0;
  for (auto& e : ck_)
    if (e.pos >= 0 && e.slot == slot) n += ckpt_need(e.pos);
  return n;
}
void Engine::ckpt_init(int n) {
  if (!ckpt_on() || n < 1) return;
  if (ck_.empty()) {
    ck_.assign(n, Ckpt{});
    last_.assign(n, LastHeld{});
    for (auto& e : ck_) e.buf = static_cast<uint8_t*>(mmalloc(ckpt_bytes(0)));
  } else if (ckpt_cap() != n) {
    qlog::fail("ckpt", "%d buffers asked, %d made", n, ckpt_cap());
  }
  for (int k = 0; k < n; k++) ckpt_drop(k);
}
void Engine::ckpt_move(int slot, uint8_t* p, bool save) {
  auto cp = [&](void* ck, const void* live, size_t n) {
    CUDA_CHECK(cudaMemcpyAsync(save ? ck : const_cast<void*>(live), save ? live : ck, n, cudaMemcpyDeviceToDevice, s_));
  };
  const size_t rb = size_t(ring_) * kRowB, tb = size_t(kIdxRing) * kIdxDim * 2;
  for (size_t i = 0; i < skv_.size(); i++) cp(p + i * rb, reinterpret_cast<uint8_t*>(skv_[i]) + size_t(slot) * rb, rb);
  p += skv_.size() * rb;
  for (size_t d = 0; d < ic_.size(); d++) cp(p + d * tb, reinterpret_cast<uint8_t*>(ic_[d].tail) + size_t(slot) * tb, tb);
}
// server.checkpoint_inside: rows [r0, r0 + n) of the step (B 1, positions p0 + row) that a fill ending at d leaves in
// a ring of `keep` rows — positions [max(p0, d − keep), d) — copied to dst's rows at position % keep (≤ 2 runs a call)
void Engine::ci_copy(const void* src, int r0, int n, long keep, size_t w, uint8_t* dst, cudaStream_t s) const {
  long a = std::max<long>(r0, std::max<long>(0, ci_d_ - keep - ci_p0_));
  const long b = std::min<long>(long(r0) + n, ci_d_ - ci_p0_);
  while (a < b) {
    const long sl = (ci_p0_ + a) % keep, k = std::min(b - a, keep - sl);
    CUDA_CHECK(cudaMemcpyAsync(dst + size_t(sl) * w, static_cast<const uint8_t*>(src) + size_t(a) * w, size_t(k) * w,
                               cudaMemcpyDeviceToDevice, s));
    a += k;
  }
}
bool Engine::ckpt_save(int slot, int id) { return ckpt_save_at(slot, id, hist_.at(slot)); }
bool Engine::ckpt_save_at(int slot, int id, long q) {
  if (disk_guard) disk_guard(-1, id, 0);
  auto& e = ck_.at(id);
  const long h = hist_.at(slot);
  if (e.pos >= 0) ckpt_drop(id);  // (another slot's too: its pages discarded, the count taken again below)
  if (size_t(id) < last_.size()) last_[id].L = -1;
  if (q < 0 || q > h || h - q > std::min<long>(kSaveAtMax, ring_ - kWindow)) return false;  // (rows the rings do not keep)
  if (ckpt_need(q) > kv_free()) return false;
  ckpt_move(slot, e.buf, true);
  e.pos = q, e.slot = slot;
  return true;
}
bool Engine::last_save(int slot, int id) {
  if (slot < 0 || slot >= c_.slots) qlog::fail("ckpt", "last_save: slot %d", slot);
  const long L = hist_.at(slot);
  if (!dfl_ || L < 1 || src_pos_.at(slot) != L - 1) {  // (no draft source at the prompt's end: not right after its LAST)
    if (ck_.at(id).pos >= 0) ckpt_drop(id);
    return false;
  }
  if (!ckpt_save_at(slot, id, L)) return false;
  LastHeld& k = last_.at(id);
  k.h.resize(kHidden), k.sel.resize(size_t(kDflyLayers) * kIdxTop);
  CUDA_CHECK(cudaMemcpyAsync(k.h.data(), src_h_ + size_t(slot) * kHidden, kHidden * 2, cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaMemcpyAsync(k.sel.data(), src_sel_ + size_t(slot) * kDflyLayers * kIdxTop, k.sel.size() * 4,
                             cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  k.L = L;
  return true;
}
long Engine::last_load(int slot, int id) {
  if (slot < 0 || slot >= c_.slots || id < 0 || size_t(id) >= last_.size()) return -1;
  LastHeld& k = last_[id];
  if (k.L < 1 || ck_[id].pos != k.L || ck_[id].slot != slot || hist_.at(slot) < k.L) return -1;
  const long L = k.L;
  const long q = ckpt_restore(slot, id);
  if (q != L) qlog::fail("ckpt", "last_load: buffer %d restored at %ld, saved at %ld", id, q, L);
  // the draft source as the LAST step's keep_source left it
  CUDA_CHECK(cudaMemcpyAsync(src_h_ + size_t(slot) * kHidden, k.h.data(), kHidden * 2, cudaMemcpyHostToDevice, s_));
  CUDA_CHECK(cudaMemcpyAsync(src_sel_ + size_t(slot) * kDflyLayers * kIdxTop, k.sel.data(), k.sel.size() * 4,
                             cudaMemcpyHostToDevice, s_));
  src_pos_[slot] = L - 1;
  // logit row 0: the head op's lm_head call on that row (layer.cc head: hbuf_ → lgh_ at R rows; R 1 here as in a LAST
  // step of one sequence), the vocabulary halves gathered (as the head op's collective), then the step's tail
  CUDA_CHECK(cudaMemcpyAsync(hbuf_, src_h_ + size_t(slot) * kHidden, kHidden * 2, cudaMemcpyDeviceToDevice, s_));
  lin_forward_f32(lm_, hbuf_, lgh_, 1, s_);
  vpart_ = false;
  const AgPiece pc{lgh_, lg_, (long long)kVocabHalf * 4, (long long)kVocab * 4, 0, (long long)kVocabHalf * 4,
                   kVocabHalf * 4};
  comm_->all_gather_rows(&pc, 1, 1, s_);
  if (tl_ && !tl_->idle()) tl_->tail(lg_, kVocab, 1, &slot, false, s_);
  last_rows_ = 1, last_M_ = 1;
  last_lrows_.assign(1, 0);
  CUDA_CHECK(cudaStreamSynchronize(s_));
  return L;
}
long Engine::ckpt_restore(int slot, int id) {
  auto& e = ck_.at(id);
  const long q = e.pos;
  if (e.slot != slot || q < 0 || q > hist_.at(slot))
    qlog::fail("ckpt", "slot %d buffer %d (slot %d) at %ld: history %d", slot, id, e.slot, q, hist_.at(slot));
  if (disk_guard) disk_guard(slot, -1, q);
  ckpt_move(slot, e.buf, false);
  hist_[slot] = int(q);
  toks_[slot].resize(q);
  src_pos_[slot] = -1;
  for (int j = 0; j < ckpt_cap(); j++)  // the slot rewrites its rows from q on
    if (ck_[j].slot == slot && ck_[j].pos > q) ckpt_drop(j);
  kv_cover_[slot] = std::min(cap_pos_, q + kKvSlack);
  kv_discard(slot, kv_cover_[slot]);
  return q;
}
// ---- [prefix] disk prefixes (tests/bind/disk_bind.h) ----------------------------------------------------------------
std::string Engine::disk_layout() const {
  char b[320];
  std::snprintf(b, sizeof b, "hy41 caches 1 · rank %d · world %d · dsa %zu × rows %ld of %d B (pages of 256 by rank) · "
                "indexpool %zu × pages %ld of %d B · swa %zu × ring %d of %d B · tails %d × %d × 2 B · slack %ld",
                c_.rank, comm_->world(), dkv_.size(), drows_, int(kRowB), ic_.size(), dpages_, int(kIdxPage), skv_.size(),
                ring_, int(kRowB), int(kIdxRing), int(kIdxDim), long(kKvSlack));
  return b;
}
std::vector<Engine::DiskRange> Engine::disk_rows(int slot, long a, long b) const {
  if (slot < 0 || slot >= c_.slots || a < 0 || b < a || a % 512) qlog::fail("prefix", "rows of slot %d [%ld, %ld)", slot, a, b);
  std::vector<DiskRange> out;
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  const long r0 = rows_for(a), r1 = rows_for(b), g0 = pages_for(a), g1 = pages_for(b);  // (a: 512-aligned, exact)
  for (size_t d = 0; d < dkv_.size(); d++) {
    if (r1 > r0)
      out.push_back(DiskRange{uint32_t(d) << 8, reinterpret_cast<uint8_t*>(dkv_[d]) + slot * rb + size_t(r0) * kRowB,
                              size_t(r1 - r0) * kRowB, 0});
    if (g1 > g0)
      out.push_back(DiskRange{uint32_t(1) << 24 | uint32_t(d) << 8, ic_[d].pool + slot * pb + size_t(g0) * kIdxPage,
                              size_t(g1 - g0) * kIdxPage, 0});
  }
  return out;
}
std::vector<Engine::DiskRange> Engine::disk_rows_below(int slot, long q) const {
  std::vector<DiskRange> out;
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  const long g0 = q / 256, full = std::max(0L, (g0 + 1 - c_.rank) / 2);  // this rank's pages wholly below q's page
  const bool mine = g0 % 2 == c_.rank;                                       // (pages of 256 positions by rank)
  const long rows = full * 256 + (mine ? q % 256 : 0), groups = mine ? (q % 256) / 4 : 0;
  for (size_t d = 0; d < dkv_.size(); d++) {
    if (rows) out.push_back(DiskRange{uint32_t(d) << 8, reinterpret_cast<uint8_t*>(dkv_[d]) + slot * rb, size_t(rows) * kRowB, 0});
    uint8_t* pg = ic_[d].pool + slot * pb;
    if (full) out.push_back(DiskRange{uint32_t(1) << 24 | uint32_t(d) << 8, pg, size_t(full) * kIdxPage, 0});
    if (groups) {  // (q's page: its keys, then its scales — kernels/indexpool's page layout)
      uint8_t* p = pg + size_t(full) * kIdxPage;
      out.push_back(DiskRange{uint32_t(1) << 24 | uint32_t(d) << 8 | 4, p, size_t(groups) * 128, 0});
      out.push_back(DiskRange{uint32_t(1) << 24 | uint32_t(d) << 8 | 5, p + 64 * 128, size_t(groups) * 4, 0});
    }
  }
  return out;
}

std::vector<Engine::DiskRange> Engine::disk_ck(int slot) const {  // (ckpt_move's layout)
  std::vector<DiskRange> out;
  const size_t rb = size_t(ring_) * kRowB, tb = size_t(kIdxRing) * kIdxDim * 2;
  for (size_t i = 0; i < skv_.size(); i++)
    out.push_back(DiskRange{uint32_t(2) << 24 | uint32_t(i) << 8 | 2, reinterpret_cast<uint8_t*>(skv_[i]) + size_t(slot) * rb,
                            rb, i * rb});
  for (size_t d = 0; d < ic_.size(); d++)
    out.push_back(DiskRange{uint32_t(3) << 24 | uint32_t(d) << 8 | 1, reinterpret_cast<uint8_t*>(ic_[d].tail) + size_t(slot) * tb,
                            tb, skv_.size() * rb + d * tb});
  return out;
}
void Engine::disk_reserve(int dst, long q) {
  if (dst < 0 || dst >= c_.slots || hist_.at(dst) || kv_cover_.at(dst) || ckpt_held(dst))
    qlog::fail("prefix", "reserve: slot %d is not empty (reset it first)", dst);
  kv_ensure({dst}, {q});  // (KvFull: nothing changed)
}
void Engine::disk_placed(int dst, long q, const std::vector<int>& ids) {
  if (dst < 0 || dst >= c_.slots || hist_.at(dst) || long(ids.size()) < q)
    qlog::fail("prefix", "placed: slot %d holds %d positions, %zu ids for %ld", dst, hist_.at(dst), ids.size(), q);
  hist_[dst] = int(q);
  toks_[dst].assign(ids.begin(), ids.begin() + q);
  src_pos_[dst] = -1;
}

long Engine::ckpt_share(int dst, int id) {
  const auto& e = ck_.at(id);
  const int src = e.slot;
  const long q = e.pos;
  if (src < 0 || dst == src || q < 0 || q > hist_.at(src))
    qlog::fail("ckpt", "share to slot %d of buffer %d (slot %d) at %ld", dst, id, src, q);
  if (kv_need(q) > kv_free() + kv_held(dst) + ckpt_held(dst)) return -1;
  reset(dst);
  kv_ensure({dst}, {q});
  const size_t rb = size_t(drows_) * kRowB, pb = size_t(dpages_) * kIdxPage;
  for (size_t d = 0; d < dkv_.size(); d++) {  // the positional rows below q copied (nothing is mapped twice here)
    uint8_t* kv = reinterpret_cast<uint8_t*>(dkv_[d]);
    CUDA_CHECK(cudaMemcpyAsync(kv + dst * rb, kv + src * rb, size_t(rows_for(q)) * kRowB, cudaMemcpyDeviceToDevice, s_));
    CUDA_CHECK(cudaMemcpyAsync(ic_[d].pool + dst * pb, ic_[d].pool + src * pb, size_t(pages_for(q)) * kIdxPage,
                               cudaMemcpyDeviceToDevice, s_));
  }
  ckpt_move(dst, e.buf, false);
  hist_[dst] = int(q);
  toks_[dst].assign(toks_[src].begin(), toks_[src].begin() + q);
  return q;
}
void Engine::ckpt_drop(int id) {
  if (disk_guard) disk_guard(-1, id, 0);
  auto& e = ck_.at(id);
  if (e.pos >= 0 && g_discard) {
    void* p = e.buf;
    size_t n = ckpt_bytes(0) / kChunk * kChunk;
    if (n && cudaMemDiscardBatchAsync(&p, &n, 1, 0, s_) != cudaSuccess) cudaGetLastError(), g_discard = false;
  }
  e.pos = -1, e.slot = -1;
  if (size_t(id) < last_.size()) last_[id].L = -1;
}

// ---- taps -----------------------------------------------------------------------------------------------------------
void Engine::set_taps(const std::vector<int>& rows) {
  for (void* p : std::initializer_list<void*>{d_taps_, tap_r_, tap_a_, tap_f_, tap_e_, tap_h_, tap_route_, tap_sel_})
    if (p) cudaFree(p);
  d_taps_ = nullptr, tap_r_ = tap_a_ = tap_f_ = tap_e_ = tap_h_ = nullptr, tap_route_ = tap_sel_ = nullptr;
  taps_ = rows;
  for (auto& x : dbg_) cudaFree(x.p);
  dbg_.clear();
  const size_t n = rows.size();
  if (!n) return;
  d_taps_ = dmalloc<int>(n);
  CUDA_CHECK(cudaMemcpy(d_taps_, rows.data(), n * 4, cudaMemcpyHostToDevice));
  tap_r_ = dmalloc<bf16>(size_t(kLayers) * n * kHcDim);
  tap_a_ = dmalloc<bf16>(size_t(kLayers) * n * kHidden), tap_f_ = dmalloc<bf16>(size_t(kLayers) * n * kHidden);
  tap_e_ = dmalloc<bf16>(size_t(4) * n * kHcDim), tap_h_ = dmalloc<bf16>(n * kHidden);
  tap_route_ = dmalloc<int>(size_t(kLayers) * n * kTopK), tap_sel_ = dmalloc<int>(size_t(12) * n * kIdxTop);
  CUDA_CHECK(cudaMemset(tap_route_, 0xff, size_t(kLayers) * n * kTopK * 4));
}
void Engine::dbg_keep(int layer, const char* name, const void* src, int width, cudaStream_t s) {
  if (taps_.empty() || layer != dbg_layer) return;
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, taps_.size() * size_t(width)));
  gather_rows(src, width, d_taps_, int(taps_.size()), p, width, width, s);
  dbg_.push_back(Dbg{name, p, width});
}
void Engine::tap(void* dst, const void* src, long ld, int width, cudaStream_t s) {
  gather_rows(src, ld, d_taps_, int(taps_.size()), dst, width, width, s);
}

// ---- the step ---------------------------------------------------------------------------------------------------------
namespace {
constexpr int kGraphs = 32, kGraphsBig = 256;  // P201 step graphs kept (P531 graph_cache: kGraphsBig)
constexpr int kGraphBucket = 2048;
constexpr int kPfLaneMin = 1024, kPfLaneRows = 1024;
int pf_lanes_want(int n, int most) {  // P260: the lanes a prefill step of n rows plans (HY41_PF_LANES, else n / 1024 in 2 … 4)
  const char* e = std::getenv("HY41_PF_LANES");
  return std::clamp(e && *e ? std::atoi(e) : std::clamp(n / kPfLaneRows, 2, 4), 1, most);
}
}  // namespace

bool Engine::hs_pos() const {  // P4803 by position (P4898 hs_pairs or P4968 hs_rows, P4979 prompt_pf): a prompt row
  return patch::on(patch::dsa_hsplit) && patch::on(patch::attn_pf3) && patch::on(patch::prompt_pf) &&  // below hs_max_p0_
         (patch::on(patch::hs_pairs) || patch::on(patch::hs_rows));
}
long Engine::hs_rows0(long p0) {  // rank 0's positions below p0 (≥ rank 1's): the peer rows a step from p0 gathers
  return (p0 >> 9) * 256 + std::min<long>(p0 & 511, 256);
}
bool Engine::hs_at(long ps, long n) const {  // P4803's rule for a prompt step of one sequence from ps (n ≥ 65 rows)
  if (hs_pos()) return ps + n <= hs_max_p0_;  // (by position: every row below the bound)
  return patch::on(patch::dsa_hsplit) && patch::on(patch::attn_pf3) && ps % 512 == 0 && ps <= hs_max_p0_ &&
         ps + n <= c_.ctx;
}
bool Engine::ci_merge(long p0, long d, long end) const {
  const long nA = d - p0, nB = end - d;
  if (nA < 65 || nB < 65 || end - p0 > c_.max_rows || sync_mode() || !taps_.empty() || kt_keep_ || verify_) return false;
  // P4803 the same in both, or on in the first only — its lanes then head split, the second's as a later chunk's
  // (lane_hs_) — when the first needs no peer rows below p0 in recv_ where the second's partials land (p0 0, or room)
  if (hs_pos() && p0 < hs_max_p0_ && end > hs_max_p0_ && d != hs_max_p0_) return false;  // (a piece across the bound)
  const bool a = hs_at(p0, nA), b = hs_at(d, nB);
  if (a != b && !(a && size_t(2) * hs_rows0(p0) * kKvRow * 2 <= size_t(2) * nA * kSlab * 4)) return false;
  if (pf_lanes_want(int(nA), kPfMaxLanes) + pf_lanes_want(int(nB), kPfMaxLanes) > kPfMaxLanes) return false;
  return !(nA % 2 && patch::on(patch::pf_sp));
}

bf16* Engine::ep_of(int e) const {  // (decode-path steps: each layer its own rows, so the lookups may run early)
  return M_ <= c_.logit_rows ? ep4_ + size_t(e) * M_ * kEngramProjN : ep_;
}

// q_b / linear_gate / o_proj: the format GEMM (layers 1–41: FP8 block, UE8M0 re-rounded, W8A8 with the UE8M0 activation
// groups quantized by the call into the stream's GemmWs) or the BF16 linear (layer 0)
void Engine::aproj(const Lin& l, const GemmLin& g, const bf16* x, int ldx, int M, bf16* y, int sid, cudaStream_t s) {
  if (g.w) {
    GemmOut o;
    o.L = &g, o.y = y, o.ldy = g.n, o.epi = kEpiBf16;
    GemmAct a;
    a.x = x, a.ldx = ldx;
    gemm(gkind_, o, a, M, gws_[sid], s);
  } else {
    if (ldx != l.k) qlog::fail("engine", "aproj: BF16 input stride %d ≠ k %d", ldx, l.k);
    lin_forward(l, x, y, M, s);
  }
}

void Engine::aproj_q(const GemmLin& g, const uint8_t* q, const uint8_t* qs, int ldq, int M, bf16* y, int sid,
                     cudaStream_t s) {
  if (!g.w || ldq < g.k || ldq % 128) qlog::fail("engine", "aproj_q: an FP8 weight of k %d (ldq %d)", g.k, ldq);
  GemmOut o;
  o.L = &g, o.y = y, o.ldy = g.n, o.epi = kEpiBf16;
  gemm(gkind_, o, gemm_aq(q, qs, ldq), M, gws_[sid], s);
}

// ---- images ---------------------------------------------------------------------------------------------------------
void Engine::set_input_embeds(const std::vector<int>& rows) {
  if (!rows.empty() && !vis_) qlog::fail("vision", "given embedding rows without a vision tower (tensor table vit.*)");
  if (vis_ && int(rows.size()) > vis_->stage_rows())
    qlog::fail("vision", "%zu given embedding rows > %d staging rows", rows.size(), vis_->stage_rows());
  vgiven_ = rows;
}

void Engine::set_mrope(int slot, const std::vector<int>& pos3, int delta) {
  if (slot < 0 || slot >= c_.slots || pos3.size() % 3 || pos3.size() / 3 > size_t(c_.ctx))
    qlog::fail("mrope", "slot %d · %zu values (3 a row, ≤ ctx rows)", slot, pos3.size());
  for (int v : pos3)
    if (v < 0 || v >= c_.ctx) qlog::fail("mrope", "slot %d: rotary position %d outside 0 … %d", slot, v, c_.ctx - 1);
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (no step of the slot in flight reads the table)
  RopeTab& t = rtab_h_.at(slot);
  if (t.p3) cudaFree(const_cast<int*>(t.p3));
  t = RopeTab{};
  if (!pos3.empty()) {
    int* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, pos3.size() * 4));
    CUDA_CHECK(cudaMemcpy(d, pos3.data(), pos3.size() * 4, cudaMemcpyHostToDevice));
    t.p3 = d, t.e = int(pos3.size() / 3);
  }
  t.delta = pos3.empty() ? 0 : delta;
  CUDA_CHECK(cudaMemcpy(rtab_d_ + slot, &t, sizeof t, cudaMemcpyHostToDevice));
}

// [engram] form bf16: this step's rows of every Engram layer, read on rank 0 through its mapping of the checkpoint's
// tables (the page cache), for this rank's heads into the kernels' row buffer and for rank 1's into the gather's half;
// rank 1 receives them (a gather of [4][M][8][96] bf16 a rank — rank 1's half carries nothing). The hashes on the
// host are engram_hash's (kernels/engram k_hash: int64 products wrapping, the remainder made non-negative), and the
// lookup then reads row t·8 + j of the step's buffer for (token t, head 8·rank + j) — the stored row's values, so X is
// the managed bf16 form's bit for bit. Issued on the main stream before the step (outside its graph: the graph reads
// the buffers at fixed places); the host waits for the previous step first (the pinned buffers are reused).
void Engine::engram_rows(const std::vector<int>& ids, const std::vector<int>& ss, const std::vector<int>& look) {
  const int M = int(ids.size()), B = int(ss.size()) - 1;
  const size_t ne = size_t(4) * M * kEngramRankK;  // a half: [4][M][8][96]
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (ehash_m_ > 0) {  // the previous step's host hashes against its device hashes (k_hash): the port, bit for bit
    std::vector<int> g(size_t(4) * ehash_m_ * 16);
    CUDA_CHECK(cudaMemcpy(g.data(), d_hash_, g.size() * 4, cudaMemcpyDeviceToHost));
    for (size_t x = 0; x < g.size(); x++)
      if (g[x] != ehash_h_[x])
        qlog::fail("engram", "host hash %d ≠ device hash %d (layer %zu, row %zu, head %zu of a %d-row step)", ehash_h_[x],
                   g[x], x / (size_t(ehash_m_) * 16), x / 16 % ehash_m_, x % 16, ehash_m_);
    if (ehash_ok_++ == 0) qlog::info("engram", "rank%d · host hashes == device hashes (checked every step)", c_.rank);
  }
  ehash_h_.assign(size_t(4) * M * 16, -1);
  for (int b = 0; b < B; b++)
    for (int t = ss[b]; t < ss[b + 1]; t++) {
      const int i = t - ss[b], own = ids[t];
      if (own < 0 || own >= kVocab || own == kPad || own == kImagePad) continue;  // (k_hash's skip ids)
      for (int l = 0; l < 4; l++)
        for (int k = 0; k < 16; k++) {
          const int ns = k < 8 ? 2 : 3;
          uint64_t h = 0;
          bool blocked = false;
          for (int q = 0; q < ns; q++) {
            const int id = i - q >= 0 ? ids[t - q] : look[b * 2 + (q - i - 1)];
            blocked |= id < 0 || id >= kVocab;
            h ^= uint64_t(int64_t(blocked ? epad_ : etm_[id])) * uint64_t(emul_[l][q]);
          }
          const int64_t p = epr_[l][k];
          int64_t bk = int64_t(h) % p;
          if (bk < 0) bk += p;
          ehash_h_[(size_t(l) * M + t) * 16 + k] = int(bk + eoff_[l][k]);
        }
    }
  for (int l = 0; l < 4; l++)  // the lookup's indices: this rank's heads
    for (int t = 0; t < M; t++)
      for (int k = 0; k < 16; k++) {
        const int j = k - 8 * c_.rank;
        const bool mine = j >= 0 && j < 8, live = ehash_h_[(size_t(l) * M + t) * 16 + k] >= 0;
        esyn_h_[(size_t(l) * M + t) * 16 + k] = mine && live ? t * 8 + j : -1;
      }
  if (c_.rank == 0) {  // the rows of all 16 heads (rows of tokens without an update: zeros, never read)
    const int nth = std::min(load_threads(), std::max(1, M / 8));
    std::vector<std::thread> th;
    for (int w = 0; w < nth; w++)
      th.emplace_back([&, w] {
        for (int t = w; t < M; t += nth)
          for (int l = 0; l < 4; l++)
            for (int k = 0; k < 16; k++) {
              const int bk = ehash_h_[(size_t(l) * M + t) * 16 + k];
              bf16* d = erow_h_ + (k < 8 ? 0 : ne) + ((size_t(l) * M + t) * 8 + (k & 7)) * kEngramDim;
              if (bk >= 0) std::memcpy(d, emap_[l].rows + size_t(bk) * kEngramDim * 2, kEngramDim * 2);
              else std::memset(d, 0, kEngramDim * 2);
            }
      });
    for (auto& x : th) x.join();
    CUDA_CHECK(cudaMemcpyAsync(erow_d_, erow_h_, 2 * ne * 2, cudaMemcpyHostToDevice, s_));
  }
  CUDA_CHECK(cudaMemcpyAsync(esyn_d_, esyn_h_, size_t(4) * M * 16 * 4, cudaMemcpyHostToDevice, s_));
  comm_->all_gather_f32(reinterpret_cast<const float*>(erow_d_ + ne), reinterpret_cast<float*>(erow_r_), ne / 2, s_);
  ehash_m_ = M;
}

namespace {
bool gctr_on() {  // HY41_GRAPH_CTR (model.h Engine::GraphCtr)
  static const bool on = [] { const char* e = std::getenv("HY41_GRAPH_CTR"); return e && *e == '1'; }();
  return on;
}
// HY41_GRAPH_BUCKET=<power of two> (measurement, dev; read at load): the graphs' position bucket instead of kGraphBucket
// — a test that wants the bucket changes a long serve sees in a short run (the lists are the same at any bucket)
int graph_bucket() {
  static const int b = [] {
    const char* e = std::getenv("HY41_GRAPH_BUCKET");
    const int v = e && *e ? std::atoi(e) : kGraphBucket;
    return v >= 64 && (v & (v - 1)) == 0 ? v : kGraphBucket;
  }();
  return b;
}
}  // namespace
void Engine::gctr_read() {
  if (!gev_pend_) return;
  CUDA_CHECK(cudaEventSynchronize(gev_[1]));
  float ms = 0;
  CUDA_CHECK(cudaEventElapsedTime(&ms, gev_[0], gev_[1]));
  gctr_.gpu_ms += ms, gctr_.gpu_n++, gctr_.gpu_k[gev_kind_] += ms;
  gev_pend_ = false;
}
Engine::GraphCtr Engine::graph_ctr(bool reset) {
  gctr_read();
  const GraphCtr g = gctr_;
  if (reset) gctr_ = GraphCtr{};
  return g;
}

const float* Engine::step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                          const std::vector<int>& ss, bool all_logits, const std::vector<int>& rows) {
  const auto tq0 = std::chrono::steady_clock::now();  // (HY41_GRAPH_CTR)
  const int M = int(ids.size()), B = int(slot.size());
  const CiReq ciq = ci_req_;  // (server.checkpoint_inside: this step's only — a throw below leaves none pending)
  ci_req_ = CiReq{}, ci_done_ = -1, ci_id_ = -1;
  if (!eng_ready_) qlog::fail("engine", "step before engram_init");
  if (B < 1 || int(ss.size()) != B + 1 || ss[0] != 0 || ss[B] != M || int(pos.size()) != M || M > c_.max_rows)
    qlog::fail("engine", "step: %d rows, %d sequences (max_rows %d)", M, B, c_.max_rows);
  // P4968: a prompt step of one sequence across P4803's bound — as two steps, each row its position's form
  if (B == 1 && ciq.id < 0 && hs_pos() && !verify_ && !(rk_ < 0 ? M == B : rk_ == 0) && pos[0] < hs_max_p0_ &&
      pos[M - 1] >= hs_max_p0_)
    return step_cut(int(hs_max_p0_ - pos[0]), ids, pos, slot, all_logits, rows);
  std::vector<AttnRow> ar(M);
  std::vector<IdxSeq> is(B);
  std::vector<int> look(size_t(B) * 2);
  std::vector<long> end(B);
  int max_pos = 0;
  for (int b = 0; b < B; b++) {
    const int s = slot[b], r0 = ss[b], r1 = ss[b + 1];
    if (r1 <= r0 || s < 0 || s >= c_.slots) qlog::fail("engine", "step: sequence %d (slot %d) has no rows", b, s);
    for (int j = 0; j < b; j++)
      if (slot[j] == s) qlog::fail("engine", "step: slot %d twice", s);
    if (pos[r0] != hist_[s]) qlog::fail("engine", "slot %d: rows from %d, history %d", s, pos[r0], hist_[s]);
    for (int i = r0; i < r1; i++) {
      if (pos[i] != pos[r0] + (i - r0)) qlog::fail("engine", "slot %d: positions not consecutive", s);
      ar[i] = AttnRow{pos[i], s, r0, pos[r0], pos[r1 - 1]};
    }
    is[b] = IdxSeq{s, pos[r0], r0, r1 - r0};
    end[b] = pos[r1 - 1] + 1;
    max_pos = std::max(max_pos, pos[r1 - 1]);
    const auto& tk = toks_[s];
    const int p0 = pos[r0];
    look[2 * b] = p0 >= 1 && p0 - 1 < int(tk.size()) ? tk[p0 - 1] : -1;
    look[2 * b + 1] = p0 >= 2 && p0 - 2 < int(tk.size()) ? tk[p0 - 2] : -1;
  }
  kv_ensure(slot, end);  // (KvFull: nothing changed)
  // set_input_embeds' rows (this step's only): runs of consecutive rows ↔ consecutive staging rows
  vruns_.clear();
  {
    std::vector<int> given;
    given.swap(vgiven_);
    for (size_t k = 0; k < given.size(); k++) {
      const int r = given[k];
      if (r < 0 || r >= M || (k && r <= given[k - 1])) qlog::fail("vision", "given row %d of a %d-row step (ascending)", r, M);
      if (!vruns_.empty() && vruns_.back()[0] + vruns_.back()[2] == r) vruns_.back()[2]++;
      else vruns_.push_back({r, int(k) + vbase_, 1});  // (vbase_: step_cut's second step)
    }
  }
  if (eng_mmap_) engram_rows(ids, ss, look);  // (form bf16: this step's Engram rows on both ranks, before the step)
  // logit rows; the stashed rows (DFly sources: verify — every row; else each sequence's last row)
  std::vector<int> lr;
  if (!rows.empty()) lr = rows;
  else if (all_logits) for (int i = 0; i < M; i++) lr.push_back(i);
  else for (int b = 0; b < B; b++) lr.push_back(ss[b + 1] - 1);
  const int R = int(lr.size());
  if (R > c_.logit_rows) qlog::fail("engine", "step: %d logit rows > logit_rows %d", R, c_.logit_rows);
  std::vector<int> st;
  if (verify_) for (int i = 0; i < M; i++) st.push_back(i);
  else for (int b = 0; b < B; b++) st.push_back(ss[b + 1] - 1);
  if (int(st.size()) > c_.logit_rows) st.clear();  // (a verify never has more rows than logit_rows)
  n_st_ = int(st.size());
  const size_t nt = taps_.size();
  // the scheduling (core/step.h decode_path; P530 conc_rows: decode / verify steps — by step kind, never a prefill
  // chunk — up to min(logit_rows, 128) rows, the side streams' workspaces sized for that many; ≤ 64 rows whatever the
  // kind): the decode path's side streams, prefetches and step graph; else one prefill sequence in lanes; else eager
  const bool dec_kind = verify_ || M == B;  // a verify (spec_round / spec_copy) or one row a sequence
  // P4979 prompt_pf: the rows' kind (row_kind(): the binding's iface kind) — generated rows (a verify, DECODE) take the
  // decode-bits attention, prompt rows (PROMPT / LAST / INJECT) the prefill rule, at any M, on any path (eager, the
  // decode path's ≤ 64 rows, lanes, packed). dec_kind above stays the scheduling's (same bits: the kernels are chosen
  // per call by the kind, attn_dec_step)
  const bool gen_rows = verify_ || (rk_ < 0 ? M == B : rk_ == 0);
  // server.checkpoint_inside (ckpt_inside): this step's save at d in the one-step form (ci_merge) — rows of [p0, d)
  const int ci_seg = ciq.id >= 0 && ckpt_on() && B == 1 && slot[0] == ciq.slot && !dec_kind &&
                             ci_merge(pos[0], ciq.at, end[0])
                         ? int(ciq.at - pos[0])
                         : 0;
  // P4803 dsa_hsplit — P4968 on (hs_pos): by POSITION, every prompt row below hs_max_p0_ head split whatever the step
  // (any start, any M, several sequences — each slot's peer block), a step across it split above (step_cut); off: the
  // 12-28 rule, a prompt chunk of one sequence from 65 rows starting at a multiple of 512 ≤ kHsMaxP0. Its DSA cores take
  // this rank's 16 heads over every listed key (layer.cc dsa.ctx / dsa.core); the peer's rows before each sequence's
  // first row in the step (its local rows 0 … hs_rows0(p0) − 1) are gathered into recv_
  hs_pc_.clear(), hs_G_ = 0;
  if (hs_pos()) {
    int below = 0;
    for (int b = 0; b < B; b++) below += pos[ss[b + 1] - 1] < hs_max_p0_;
    if (!gen_rows && below && below < B)
      qlog::fail("engine", "step: %d of %d prompt sequences below P4803's bound %d", below, B, hs_max_p0_);
    hs_on_ = !gen_rows && below == B;
  } else {
    hs_on_ = !dec_kind && B == 1 && M >= 65 && patch::on(patch::dsa_hsplit) && patch::on(patch::attn_pf3) &&
             pos[0] % 512 == 0 && pos[0] <= hs_max_p0_ && pos[M - 1] == pos[0] + M - 1 && pos[0] + M <= c_.ctx;
  }
  hs_p0_ = pos[0], hs_slot_ = slot[0];
  if (B == 1) hs_G_ = int(hs_rows0(pos[0]));  // (also ckpt_inside's head-split lanes: lane_hs_ below)
  if (hs_on_) {
    if (B > 1) {  // several sequences: slot s's peer rows at poff[s] (rows) of recv_, each block [rank][G][576]
      long off = 0;
      hs_poff_.assign(size_t(c_.slots), 0);
      for (int b = 0; b < B; b++) {
        const long G = hs_rows0(pos[ss[b]]);
        if (G) hs_pc_.push_back({long(slot[b]), G, off});
        hs_poff_[size_t(slot[b])] = off + (1 - c_.rank) * G;
        off += 2 * G;
      }
      if (off * kKvRow * 2 > long(2) * c_.max_rows * kSlab * 4)
        qlog::fail("engine", "step: P4803 peer rows of %d sequences (%ld rows) past recv_", B, off);
      CUDA_CHECK(cudaMemcpyAsync(d_poff_, hs_poff_.data(), size_t(c_.slots) * sizeof(long), cudaMemcpyHostToDevice, s_));
    }
  }
  PMode pm;
  bool graph = false;
  lanes_.clear(), lanes_.odd_last = false;
  if (!nt && decode_path(M, dec_kind, std::min(c_.logit_rows, kDecodeRows), patch::on(patch::conc_rows),
                         std::min(c_.logit_rows, kDecRowsMax))) {
    pm.sides = true, pm.nside = kSides;
    pm.l2pf = patch::on(patch::l2pf);
    if (pm.l2pf) prog_.l2().configure(std::getenv("HY41_L2PF"));  // "ffn,attn,cand,part MiB[,delay µs[,GB/s]]"
    if (patch::on(patch::graph_split)) {  // P383: parts cut before these layers (read each step: tests switch it)
      const char* e = std::getenv("HY41_GRAPH_SPLIT");
      pm.cuts = parse_cuts(e && *e ? e : "2,10,24", kLayers);
    }
    // (a step with given rows runs eagerly; a head-split one too: its peer gathers are sized by the step's start)
    graph = patch::on(patch::step_graph) && vruns_.empty() && !hs_on_;
  } else if (B == 1 && !nt && !kt_keep_ && !verify_ && !sync_mode() &&
             ((M >= kPfLaneMin && patch::on(patch::pf_lanes)) || ci_seg > 0)) {
    // P260 pf_lanes: one prefill sequence of ≥ kPfLaneMin rows in lanes (multiples of 256 rows): lane-relative AttnRows
    // (each lane a sub-step: r0 0, p0 / pend its first / last position) and one IdxSeq a lane. ckpt_inside's one-step
    // form (ci_merge): the two segments' own lanes, each planned as its step would plan it (one lane where that step
    // would run without lanes)
    if (ci_seg > 0) {
      lanes_.b.clear();
      for (const auto [a, n] : {std::pair<int, int>{0, ci_seg}, {ci_seg, M - ci_seg}}) {
        Lanes t;
        if (n >= kPfLaneMin && patch::on(patch::pf_lanes)) t.plan(n, pf_lanes_want(n, kPfMaxLanes), 256);
        if (t.empty()) lanes_.b.push_back(a);
        for (int k = 0; k < t.n(); k++) lanes_.b.push_back(a + t.off(k));
      }
      lanes_.b.push_back(M);
    } else {
      lanes_.plan(M, pf_lanes_want(M, kPfMaxLanes), 256);
    }
    if (!lanes_.empty()) {
      pm.lanes = &lanes_, pm.sp = patch::on(patch::pf_sp);
      // P4897 pf_odd_sp: an odd M's last lane is odd — Lanes::odd_last, rank 1's SP part running one scratch row past
      // the step (row M < max_rows of every buffer the SP ops touch: computed from whatever is there, never read) —
      // Flash / Nano / ERNIE's form; without it an odd chunk runs with no SP at all (core/program: Lanes::even)
      lanes_.odd_last = pm.sp && M % 2 && M < c_.max_rows && patch::on(patch::pf_odd_sp);
      for (int k = 0; k < lanes_.n(); k++) {
        const int a0 = lanes_.off(k), a1 = a0 + lanes_.rows(k);
        for (int i = a0; i < a1; i++) ar[i] = AttnRow{pos[i], slot[0], 0, pos[a0], pos[a1 - 1]};
      }
    }
  }
  std::vector<IdxSeq> lsq;
  for (int k = 0; k < lanes_.n(); k++)
    lsq.push_back(IdxSeq{slot[0], pos[lanes_.off(k)], 0, lanes_.rows(k)});
  // idx_select's grids are sized by max_pos (any value ≥ every row's position gives the same lists: each row selects
  // among its own groups), so a graph takes max_pos rounded up to a bucket of kGraphBucket positions
  // P762 graph_pos2: the bucket is the next power of two (at least the bucket above) — a shape's graph key changes at
  // 16,384, 32,768, … positions instead of every 2,048 (each change: every verify shape eager once, captured once)
  if (graph) {
    long b = long(max_pos) | (graph_bucket() - 1);
    if (patch::on(patch::graph_pos2))
      while (b & (b + 1)) b |= b >> 1;  // (all ones up to the top bit: the next power of two minus one)
    max_pos = int(std::min<long>(b, cap_pos_ - 1));
  }
  M_ = M, B_ = B, NR_ = R, maxpos_ = max_pos;
  vpart_ = verify_ && spec_ && spec_->part_only;  // P812: the round's accept from the parts (target() part)
  r_post_ = nt != 0;  // (taps: the head op posts R_ in place — prompt_lp then reads it posted)
  // P2412 (decode / verify, no taps): each sublayer's output norm done by the next iHC pre (not before an Engram layer's
  // post or the head)
  dn_ = !nt && M <= 64 && patch::on(patch::ihc_pdl) && patch::on(patch::ihc_norm);
  // P2802 (no taps: they read R between the post and the update): the Engram layers' iHC post step in engram.update
  epost_ = !nt && patch::on(patch::engram_post);
  const StepInputs::Up up[] = {{d_iseq_, is.data(), size_t(B) * sizeof(IdxSeq)},
                               {d_starts_, ss.data(), size_t(B + 1) * 4},
                               {d_look_, look.data(), size_t(B) * 8},
                               {d_lrows_, lr.data(), size_t(R) * 4},
                               {d_st_, st.data(), size_t(n_st_) * 4},
                               {d_lseq_, lsq.data(), lsq.size() * sizeof(IdxSeq)},
                               {d_ids_, ids.data(), size_t(M) * 4},
                               {d_arow_, ar.data(), size_t(M) * sizeof(AttnRow)}};
  if (graph)  // P201: one copy from pinned memory, up to the end of the step's rows
    si_.send_pinned(up, 8, size_t(reinterpret_cast<uint8_t*>(d_arow_) - si_.base()) + size_t(M) * sizeof(AttnRow), s_);
  else
    si_.send(up, 8, s_);
  // Step kind → the kernels' numerics class (11-28 rule: by kind, never by M): a decode / verify step keeps the decode
  // bits at any M (attn_core without P2025); a prefill chunk takes the prefill-rule attention from 65 rows. The linears
  // give the same bits at any M (kernels/linear; the format GEMM's e8b rule ignores the kind — it is passed as gemm.h
  // asks). Host state read at launch (a captured graph keeps it: only decode-kind steps are captured, and their key
  // holds M).
  // P4875 pack_dec: a prompt step of several sequences (server.prefill_pack: server/model.py PACK_MAX_POS) each of ≤ 64
  // rows takes the decode-bits attention as each of them would read alone (M ≤ 64) — not the prefill rule its M
  // would pick: a packed prompt row gets the bits it gets alone (docs/iface.md §1.3; engine/tests/resend_check.py)
  // P4979 prompt_pf on: the attention by row kind (above) — a packed prompt row takes the prefill rule as it does alone,
  // so P4875 has nothing to do; off: the 12-25 shape rule (M ≤ 64 or one row a sequence: decode bits) with P4875
  bool pack_dec = false;
  if (!patch::on(patch::prompt_pf) && !dec_kind && B > 1 && patch::on(patch::pack_dec)) {
    int mx = 0;
    for (int b = 0; b < B; b++) mx = std::max(mx, ss[b + 1] - ss[b]);
    pack_dec = mx <= 64;
  }
  dec_attn_ = patch::on(patch::prompt_pf) ? gen_rows : dec_kind || pack_dec;
  attn_dec_step(dec_attn_);
  gkind_ = dec_kind ? kGemmDec : kGemmPrefill;
  lane_hs_.clear();  // ckpt_inside's one step (ci_merge): each lane P4803's rule of the piece it belongs to
  if (ci_seg > 0) {
    const bool ha = hs_pos() ? hs_at(pos[0], ci_seg) : hs_on_, hb = hs_at(pos[0] + ci_seg, M - ci_seg);
    if (ha != hb)
      for (int k = 0; k < lanes_.n(); k++) lane_hs_.push_back(lanes_.off(k) < ci_seg ? ha : hb);
    if (hs_pos()) hs_on_ = ha || hb;  // (dsa.ctx gathers for the head-split lanes)
  }
  // P4898 hs_pairs: each head-split call's items — rows of one sequence's positions 2j, 2j + 1 both in the call, else a
  // row alone — call-relative, lane by lane (hs_ioff_[k]: lane k's first item; a call without lanes: lane 0)
  hs_items_.clear(), hs_ioff_.assign(1, 0);
  if (hs_on_ && hs_pos() && patch::on(patch::hs_pairs)) {
    std::vector<int> sqb(static_cast<size_t>(M));
    for (int b = 0; b < B; b++)
      for (int i = ss[b]; i < ss[b + 1]; i++) sqb[size_t(i)] = b;
    const int nl = std::max(1, lanes_.n());
    for (int k = 0; k < nl; k++) {
      const int a0 = lanes_.empty() ? 0 : lanes_.off(k), a1 = lanes_.empty() ? M : a0 + lanes_.rows(k);
      for (int i = a0; i < a1;) {
        const bool two = i + 1 < a1 && pos[i] % 2 == 0 && sqb[size_t(i + 1)] == sqb[size_t(i)];
        hs_items_.push_back(i - a0), hs_items_.push_back(two ? i + 1 - a0 : -1);
        i += two ? 2 : 1;
      }
      hs_ioff_.push_back(int(hs_items_.size() / 2));
    }
    if (hs_ioff_.back() > hs_imax_) qlog::fail("engine", "P4898: %d items > %d", hs_ioff_.back(), hs_imax_);
    CUDA_CHECK(cudaMemcpyAsync(d_items_, hs_items_.data(), hs_items_.size() * 4, cudaMemcpyHostToDevice, s_));
  }
  // server.checkpoint_inside (ckpt_inside): the buffer takes the state at p0 before the step's kernels; the swa.ring and
  // idx.proj ops then write the rows of [p0, d) a fill ending at d keeps (ci_copy) — not on a decode-path step
  if (ciq.id >= 0 && ciq.id < ckpt_cap()) {
    const long d = ciq.at;
    const bool ok = ci_seg > 0 && ci_seg == d - pos[0] && !pm.sides && lanes_.n() >= 2;
    if (disk_guard) disk_guard(-1, ciq.id, 0);
    auto& e = ck_[ciq.id];
    if (e.pos >= 0) ckpt_drop(ciq.id);  // (another slot's too, as ckpt_save_at)
    if (size_t(ciq.id) < last_.size()) last_[ciq.id].L = -1;
    if (ok && ckpt_need(d) <= kv_free()) {
      ckpt_move(slot[0], e.buf, true);
      ci_id_ = ciq.id, ci_d_ = d, ci_p0_ = pos[0];
    }
  }
  chk_begin(s_);
  chk_layer(-1);
  const auto& P = prog_.plan(M, pm);
  if (graph) {
    const long pid = long(std::hash<std::string>{}(pm.l2pf ? prog_.l2().env() : std::string()));  // (P350 budgets)
    const bool gc = gctr_on() && verify_;  // (HY41_GRAPH_CTR: verify steps)
    const long k0 = long(graphs_.keys()), m0 = graphs_.made();
    auto tq1 = tq0;
    if (gc) {
      gctr_read();
      if (!gev_[0]) {
        CUDA_CHECK(cudaEventCreate(&gev_[0]));
        CUDA_CHECK(cudaEventCreate(&gev_[1]));
      }
      tq1 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventRecord(gev_[0], s_));
    }
    const size_t nodes =
        graphs_.run({M, B, R, n_st_, long(kt_keep_), max_pos, pid, prog_.key(P), long(vpart_), long(dec_attn_)},
                    prog_.parts(P),
                    patch::on(patch::graph_cache) ? kGraphsBig : kGraphs, s_, [&] { prog_.exec(P); },
                    [&](int q) { prog_.exec(P, q); });
    if (gc) {  // (a first sight adds a key — at the cache's cap it replaces one: counted by made / keys only)
      const auto tq2 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventRecord(gev_[1], s_));
      gev_pend_ = true;
      gctr_.steps++;
      gev_kind_ = graphs_.made() > m0 ? 2 : long(graphs_.keys()) > k0 ? 1 : 0;
      if (gev_kind_ == 2) gctr_.capt++;
      else if (gev_kind_ == 1) gctr_.eager++;
      const double rm = std::chrono::duration<double, std::milli>(tq2 - tq1).count();
      gctr_.pre_ms += std::chrono::duration<double, std::milli>(tq1 - tq0).count();
      gctr_.run_ms += rm, gctr_.run_k[gev_kind_] += rm;
    }
    if (nodes && (graphs_.made() & (graphs_.made() - 1)) == 0)
      qlog::info("graph", "rank%d · step graph %ld (M %d, B %d, R %d, max_pos ≤ %d): %zu nodes, %.1f ms (%.0f ms in all)",
                 c_.rank, graphs_.made(), M, B, R, max_pos, nodes, graphs_.last_ms(), graphs_.all_ms());
  } else {
    prog_.exec(P);
  }
  if (ci_id_ >= 0) {  // server.checkpoint_inside: the buffer holds the state at d (its copies are queued)
    ck_[ci_id_].pos = ci_d_, ck_[ci_id_].slot = slot[0];
    ci_done_ = ci_d_, ci_id_ = -1;
  }
  if (tl_ && !tl_->idle()) {  // *opt* logit_bias / tok_lp (kernels/lp/tok_lp.h): before anything draws from the rows
    std::vector<int> rs(static_cast<size_t>(R));  // (logit row r: step row lr[r], of the sequence whose rows hold it)
    for (int r = 0; r < R; r++)
      rs[size_t(r)] = slot[size_t(std::upper_bound(ss.begin(), ss.end(), lr[size_t(r)]) - ss.begin() - 1)];
    tl_->tail(vpart_ ? lgh_ : lg_, vpart_ ? kVocabHalf : kVocab, R, rs.data(), vpart_, s_);  // (P812: lgh_'s halves)
  }
  if (nt) {  // hidden of the tapped rows that got logits
    std::vector<int> hi;
    for (int t : taps_) {
      int k = int(std::find(lr.begin(), lr.end(), t) - lr.begin());
      hi.push_back(k < R ? k : -1);
    }
    for (size_t j = 0; j < nt; j++)
      if (hi[j] >= 0)
        CUDA_CHECK(cudaMemcpyAsync(tap_h_ + j * kHidden, hbuf_ + size_t(hi[j]) * kHidden, kHidden * 2,
                                   cudaMemcpyDeviceToDevice, s_));
  }
  // histories, token histories, and (plain steps) each sequence's last row as its slot's draft source
  for (int b = 0; b < B; b++) {
    const int s = slot[b], r0 = ss[b], r1 = ss[b + 1];
    hist_[s] = pos[r1 - 1] + 1;
    auto& tk = toks_[s];
    tk.resize(pos[r0], kPad);
    tk.insert(tk.end(), ids.begin() + r0, ids.begin() + r1);
    src_pos_[s] = -1;
    if (!verify_ && n_st_) {
      const int k = int(std::find(lr.begin(), lr.end(), r1 - 1) - lr.begin());
      if (k < R) keep_source(s, k, b, pos[r1 - 1]);
    }
  }
  last_rows_ = R, last_M_ = M;
  last_lrows_ = lr;
  if (sync_mode()) CHK("step end");
  return lg_;
}

const float* Engine::step_cut(int k, const std::vector<int>& ids, const std::vector<int>& pos,
                              const std::vector<int>& slot, bool all_logits, const std::vector<int>& rows) {
  const int M = int(ids.size());
  if (!taps_.empty()) qlog::fail("engine", "step: taps on a prompt step across P4803's bound %d", hs_max_p0_);
  std::vector<int> want;  // the logit rows asked for (step-local, ascending)
  if (!rows.empty()) want = rows;
  else if (all_logits) for (int i = 0; i < M; i++) want.push_back(i);
  else want = {M - 1};
  for (size_t j = 1; j < want.size(); j++)
    if (want[j] <= want[j - 1]) qlog::fail("engine", "step across P4803's bound: logit rows not ascending");
  std::vector<int> ra, rb, ga, gb, given;
  for (int r : want) (r < k ? ra : rb).push_back(r < k ? r : r - k);
  given.swap(vgiven_);
  for (int g : given) (g < k ? ga : gb).push_back(g < k ? g : g - k);
  const auto sub = [](const std::vector<int>& v, int a, int b) { return std::vector<int>(v.begin() + a, v.begin() + b); };
  vgiven_ = ga, vbase_ = 0;
  step(sub(ids, 0, k), sub(pos, 0, k), slot, {0, k}, false, ra);  // (no rows asked there: its last row, unused)
  const int RA = int(ra.size());
  if (RA) {
    if (!lg_cut_) lg_cut_ = dmalloc<float>(size_t(c_.logit_rows) * kVocab);
    CUDA_CHECK(cudaMemcpyAsync(lg_cut_, lg_, size_t(RA) * kVocab * 4, cudaMemcpyDeviceToDevice, s_));
  }
  vgiven_ = gb, vbase_ = int(ga.size());
  const bool b_asked = !rb.empty() || !RA;  // (nothing asked of it: its last row, then the first's rows alone)
  try {
    step(sub(ids, k, M), sub(pos, k, M), slot, {0, M - k}, false, rb);
  } catch (...) {
    vbase_ = 0;
    throw;
  }
  vbase_ = 0;
  if (RA) {
    const int RB = b_asked ? int(rb.size()) : 0;
    if (RB)
      CUDA_CHECK(cudaMemcpyAsync(lg_cut_ + size_t(RA) * kVocab, lg_, size_t(RB) * kVocab * 4, cudaMemcpyDeviceToDevice,
                                 s_));
    CUDA_CHECK(cudaMemcpyAsync(lg_, lg_cut_, size_t(RA + RB) * kVocab * 4, cudaMemcpyDeviceToDevice, s_));
    last_rows_ = RA + RB, NR_ = RA + RB;
  }
  last_lrows_ = want, last_M_ = M;
  return lg_;
}

void Engine::keep_source(int slot, int li, int si, long pos) {
  CUDA_CHECK(cudaMemcpyAsync(src_h_ + size_t(slot) * kHidden, hbuf_ + size_t(li) * kHidden, kHidden * 2,
                             cudaMemcpyDeviceToDevice, s_));
  for (int k = 0; k < kDflyLayers; k++)
    CUDA_CHECK(cudaMemcpyAsync(src_sel_ + (size_t(slot) * kDflyLayers + k) * kIdxTop,
                               sel_st_ + (size_t(k) * c_.logit_rows + si) * kIdxTop, kIdxTop * 4,
                               cudaMemcpyDeviceToDevice, s_));
  src_pos_[slot] = pos;
}

}  // namespace hy41
