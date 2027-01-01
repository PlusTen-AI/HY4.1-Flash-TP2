// model.h — one step of Hy4.1 flash on this rank (TP=2; docs/model.md, docs/design.md), kernels from src/kernels/*.
// Ported from HY4 (this repo's branch HY4, the same target architecture): its step, caches, IndexPool / attention / iHC
// kernels and DFly interface; the linears on the checkpoint's own formats (consts.h).
// A step takes M = Σ_b T_b rows: rows of sequence b are consecutive positions starting at the slot's history length
// (caches are positional; the caller continues a slot's sequence or resets it). Every rank makes the same calls in the
// same order (collectives in every layer). Output: fp32 logits [R, 120832] on both ranks (each rank computes its vocab
// half with lm_head, the halves are all-gathered).
//
// TP = 2 layout (HY4's: tools/tensor_table.py):
//   DSA (12 layers): MLA latent rows and IndexPool keys split by position — token t on rank (t >> 8) & 1. Each rank
//     scores its own groups (local top-511 → all-gather → idx_merge: the same global list on both), attends with all 32
//     heads over its own positions (fp32 partials), the partials are exchanged and merged (attn_merge2), then 16 heads a
//     rank for W_UV · gate · o_proj (partial sums → bf16 all-reduce → post_proj_norm).
//   SWA (30 layers): KV replicated (a ring of kWindow + logit_rows rows a slot), heads 32 + 32.
//   MoE: router, latent projections replicated; every routed expert's and the shared expert's intermediate 768 + 768
//     (the experts' down input quantized per token over the rank's 768 — design decision ②).
//   Engram: hash heads 0–7 on rank 0, 8–15 on rank 1 (each rank's table rows), partial projections all-reduced.
//   Every all-reduce of bf16 partials is bf16(a + b), then the RMSNorm that vLLM fuses with it.
#pragma once
#include <array>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cache.h"  // KvFull
#include "core/comm.h"
#include "core/common.h"
#include "core/lanes.h"
#include "core/program.h"
#include "core/spec.h"   // SpecSeq, SpecStats, Spec, SpecTarget
#include "core/stage.h"  // ProfLine, set_sync_mode, prof_take, chk_*
#include "core/step.h"
#include "core/weights.h"
#include "kernels/attn/attn.h"
#include "kernels/engram/engram.h"
#include "kernels/gemm/gemm.h"
#include "kernels/ihc/ihc.h"
#include "kernels/indexpool/indexpool.h"
#include "kernels/linear/linear.h"
#include "kernels/lp/lp.h"
#include "kernels/lp/tok_lp.h"
#include "kernels/moe/moe.h"
#include "kernels/sample/sample.h"
#include "model/vision.h"

namespace hy41 {

// Debugging (core/stage.h): chk_stage marks, sync mode (HY4_SYNC / sync_mode()), per-stage times (prof_take).

// SpecSeq / SpecStats (core/spec.h): one sequence in speculative generation, the round's phase times. Here (DFly2.1,
// model/dfly.cc — its owner's): drafts = the drafter's proposals (≤ kDflyBlock − 1) for positions pos + 1 … from the
// target row that produced `last` (its final hidden and the IndexPool selections of layers 25 / 29 / 33 / 37 / 41).

// P125 kv_pool: a step (or a spec round) needs pool chunks the pool does not have → KvFull (core/cache.h), thrown
// before anything changed, on both ranks at the same call; the server ends that slot's request and goes on.

struct EngineCfg {
  std::string model_dir, table;
  int rank = 0;
  std::string head_ip;   // the head's CX7 address (NCCL bootstrap)
  int port = 29611;
  int slots = 4;         // sequences with resident caches
  int ctx = 32768;       // tokens per slot (the caches' address ranges; memory as they grow)
  int max_rows = 4096;   // M per step (prefill chunk)
  int logit_rows = 64;   // rows that can get logits in one step (≥ a verify / copy round)
  int pool_tokens = 0;   // (kept for the binding's signature; the managed pool needs no warm-up room)
  int engram_form = 1;   // [engram] form: 1 fp8 (rows converted at load: Hy4's QAT form, the served default), 0 bf16
};

class Engine {
 public:
  explicit Engine(const EngineCfg& c);
  ~Engine();
  // ids / pos [M], slot [B], seq_start [B+1] (host). Returns device fp32 [R, 120832] (valid until the next step):
  // R = M if all_logits (M ≤ logit_rows), else the last row of each sequence (R = B); `rows` (non-empty) names the
  // logit rows instead (the gate). Each sequence's last row (when it gets logits) becomes its slot's draft source.
  const float* step(const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                    const std::vector<int>& seq_start, bool all_logits, const std::vector<int>& rows = {});
  int logit_rows_last() const { return last_rows_; }
  void reset(int slot);  // history 0 (P125: the slot's chunks go back)
  int history(int slot) const { return hist_.at(slot); }
  void set_history(int slot, int n);  // test hook: the caller vouches for the caches (and the token history)
  void test_verify(bool v) { verify_ = v; }  // test hook: the next step()s are verify-kind (decode bits at any M)
  // P4979 prompt_pf: the row kind of the next step()s, set by the binding from the iface kind (1 prompt rows: PROMPT /
  // LAST / INJECT; 0 generated rows: DECODE; −1 not given — the pre-iface test forms: one row a sequence = generated,
  // else prompt). A verify step's rows are generated whatever this says.
  void row_kind(int k) { rk_ = k; }
  // Gate taps: rows (of the next steps, step-local indices) whose states are kept (device): resid [42][n][4][3072]
  // (after each layer), attn / ffn [42][n][3072] (sublayer outputs after their post norm), route [42][n][16] (expert
  // ids, slot order; layer 0 unset), engram [4][n][4][3072] (residual after the Engram update of layers 1, 11, 21,
  // 31), sel [12][n][2048] (IndexPool lists of the DSA layers), hidden [n][3072] (after hc_head + norm; rows that got
  // logits)
  void set_taps(const std::vector<int>& rows);
  int ntaps() const { return int(taps_.size()); }
  const bf16* tap_resid() const { return tap_r_; }
  const bf16* tap_attn() const { return tap_a_; }
  const bf16* tap_ffn() const { return tap_f_; }
  const int* tap_route() const { return tap_route_; }
  const bf16* tap_engram() const { return tap_e_; }
  const int* tap_sel() const { return tap_sel_; }
  const bf16* tap_hidden() const { return tap_h_; }
  // gate diagnostics: with taps on, layer dbg_layer's intermediates (inputs and outputs of each op) for the tapped rows,
  // this rank's view (local heads / columns), as raw rows; cleared by set_taps
  int dbg_layer = -1;
  struct Dbg {
    std::string name;
    void* p;
    int width;  // bytes a row
  };
  const std::vector<Dbg>& dbg() const { return dbg_; }
  cudaStream_t stream() const { return s_; }
  int rank() const { return c_.rank; }
  const EngineCfg& cfg() const { return c_; }

  // ---- Engram (layers 1, 11, 21, 31): EngineCfg::engram_form. fp8: this rank's hash heads' rows converted at load into
  // managed memory (30.1 GiB a rank). bf16 (the lossless base path): no reservation — rank 0 maps the checkpoint's
  // tables (mmap, the page cache) and gathers every step's rows of all 16 heads on the host; rank 1 gets its heads'
  // rows from rank 0 by a gather before the step (cluster.weights_on "head": rank 1 has no file)
  void engram_init();
  bool engram() const { return eng_ready_; }

  // ---- images (model/vision.h; server/media.py) -------------------------------------------------------------------
  // The tower on every rank (tensor table vit.* rep; no collective). set_input_embeds: the next step's rows that take
  // the tower's staging rows (in order) in place of their token embeddings (all 4 residual streams; the step runs
  // eagerly). set_mrope: the slot's M-RoPE positions (consts.h RopeTab: pos3 flat [3 · e] for its rows < e, later rows
  // p + delta; [] and 0: plain positions again — also after reset), read by the rotary kernels (attention prep /
  // absorb, IndexPool keys / queries) and so by every step of the slot, its cached decode and the drafter's rows.
  Vision* vision() const { return vis_.get(); }
  void set_input_embeds(const std::vector<int>& rows);
  void set_mrope(int slot, const std::vector<int>& pos3, int delta);

  // ---- P125 kv_pool: accounting of the growing caches (DSA MLA rows, IndexPool pages) in 2 MiB chunks -----------
  // The growing caches of all slots live in cudaMallocManaged arrays (preferred location + accessed by the GPU) of
  // ctx positions a slot: pages are taken as rows are written; reset / shrink discard a slot's range above its new
  // length (cudaMemDiscardBatchAsync). The pool counts chunks: a step needs every sequence's positions (+ kKvSlack)
  // covered (KvFull before anything changed when the pool has too few). kv_pool_init (both ranks, after engram_init /
  // dfly_init and a warm-up of the serving paths): every slot reset, then the pool holds the room left = min over both
  // nodes of MemAvailable − reserve_gib, at most max_gib (> 0) — the same chunk count on both ranks. Returns it (0: off).
  size_t kv_pool_init(double reserve_gib, double max_gib);
  bool kv_pool() const { return pool_on_; }
  size_t kv_need(long tokens) const;  // chunks one sequence of `tokens` positions takes (slack included)
  size_t kv_held(int slot) const;
  size_t kv_free() const;
  size_t kv_total() const { return pool_on_ ? kv_total_ : 0; }
  // both nodes' MemAvailable in GiB [rank0, rank1] (a collective: every rank calls it in the same order)
  std::vector<double> mem_free_gib();
  // iface test call hidden_hash (pf_timeline's arms): FNV-1a 64 (16 hex digits) of the last step's head inputs for its
  // rows 0 … rows − 1 — the residual R [rows][4][3072] bf16, the last FFN's normed output [rows][3072] bf16 and its post
  // weights [rows][4] fp32 (a prompt chunk: every row; with P261 the head's gather made them whole on each rank)
  std::string hidden_hash(int rows);
  // the optional iface call prompt_lp (docs/iface.md §1.2; model/lp.cc on kernels/lp): the log-probabilities of the
  // last step's rows row0 … under the head, as the step's head op runs it (hc_head + model.norm, lm_head BF16 fp32;
  // every prompt step computes every row's head inputs: no prompt_lp_next)
  LpOut prompt_lp(int row0, const std::vector<int>& targets, int top);
  // *opt* logit_bias / tok_lp / tok_lp_out (docs/iface.md §1.2; kernels/lp/tok_lp.h, model/lp.cc): the slots' bias
  // entries and kept raw rows on every step's logit rows (step(), after the head and its gather — P812's verify halves
  // when it kept them), the drawn tokens' records over the kept rows of the last step (a collective); spec_obj: the
  // rounds' Spec (its emit_rows: each emitted token's verify row — null before dfly_init)
  TokLp& tok_lp();
  LpOut tok_lp_rows(const std::vector<int>& rows, const std::vector<int>& targets, int top);
  const Spec* spec_obj() const { return spec_.get(); }

  // ---- P146 prefix_ckpt (needs P125) ---------------------------------------------------------------------------------
  // What a slot holds beyond its positional rows only moves forward: the 30 SWA rings (positions Q − R … Q − 1 by
  // position % R) and each DSA layer's IndexPool tail ring (raw keys of positions Q − 16 … Q − 1: the open group's
  // members). A checkpoint copies both at the slot's history Q (one buffer: 30 × R × 1152 + 12 × 16 × 256 bytes);
  // restoring it copies them back, sets the history to Q, drops the slot's buffers above Q and gives back the chunks
  // above Q — the slot is then exactly a slot whose first Q positions just ran. n buffers that all slots share (iface 1:
  // ckpt_init(n), buffer ids 0 … n − 1, each held by one slot). ckpt_share: an empty slot takes another slot's buffer
  // (its first Q positions' rows copied, then the buffer restored into it) → Q, or −1 when the pool has no room for the
  // copy (nothing changed). Every call is the same on both ranks.
  bool ckpt_on() const;
  void ckpt_init(int n);
  int ckpt_cap() const { return int(ck_.size()); }
  size_t ckpt_bytes(long pos) const;
  size_t ckpt_need(long pos) const { return (ckpt_bytes(pos) + kChunk - 1) / kChunk; }
  bool ckpt_save(int slot, int id);
  long ckpt_restore(int slot, int id);
  // *opt* server.checkpoint_last (docs/iface.md): right after a prompt's LAST step that read past q (h − q ≤ kSaveAtMax:
  // the SWA rings keep 64 rows beyond their 512 window, the IndexPool tails 16 raw keys for an open group of ≤ 3), the
  // slot's state at q into buffer id as ckpt_save — the ring slots of positions ≥ q hold their newer rows, outside every
  // window a later step from q reads (the SWA core reads positions ≥ q − 511 from the ring, the tails q's open group)
  static constexpr long kSaveAtMax = 12;
  bool ckpt_save_at(int slot, int id, long q);
  // *opt* server.checkpoint_inside (the binding's fill_ckpt / last_ckpt, docs/iface.md): the next step — a prompt piece
  // of slot's sequence alone, not a decode-path step — also saves the slot's state at d = `at` into buffer id when
  // p0 < d < its end; ckpt_inside_done() after it: d, or −1 (buffer id empty). The bytes ckpt_save stores after a fill
  // that ends at d: before the step's kernels the buffer takes the state at p0 (ckpt_move), then each SWA layer's
  // swa.ring op also copies the step's krow_ rows of positions [max(p0, d − ring), d) into the buffer's ring
  // (position % ring — the rows k_ring_store of a fill ending at d keeps) and each DSA layer's idx.proj its raw keys of
  // [max(p0, d − 16), d) into the buffer's tail (k_tail's rows). Every other cache is one row a position written by its
  // own row (the DSA rows, the IndexPool pages: a group open at d is written again by the step that reads on from d,
  // as after ckpt_save_at): the step's own state at d, byte for byte. = the split steps' (a fill ending at d, then
  // from d) where a row's bits do not follow the split — P4803 dsa_hsplit off (engine/tests/ckpt_inside_check.py nohs:
  // bitwise); with it on a DSA row's bits follow the step's split (attn_core_hs: three adjacent rows of the step a
  // key stream), so the one step's last bits differ from the split steps' (as any other split of the prompt)
  void ckpt_inside(int slot, long at, int id) { ci_req_ = CiReq{slot, at, id}, ci_done_ = -1; }
  // ckpt_inside's one-step form for a step of positions [p0, end) saving at d: true when that step gives every row the
  // bits of the split steps it replaces (a fill [p0, d), then [d, end)) — its lanes are the two steps' own (each
  // segment planned as that step would plan it, every lane a sub-step: P260), both segments ≥ 65 rows (the prefill
  // rule), and P4803's head split the same for both (its key streams are a call's rows: attn_core_hs) and the first
  // segment even under P261 (an odd lane before the last would turn SP off for the whole step). false: the binding
  // runs the split steps themselves (fill_ckpt / last_ckpt)
  bool ci_merge(long p0, long d, long end) const;
  long ckpt_inside_done() const { return ci_done_; }
  // *opt* server.checkpoint_resend (docs/iface.md): last_save right after a prompt's LAST step (the slot's sequence
  // ending its prompt at L, its draft source kept from row L − 1): the state at L into buffer id (ckpt_save) with the
  // source (the head input row src_h_, the 5 layers' selections src_sel_) on the host; false: the buffer is empty.
  // last_load: buffer id restored into slot (ckpt_restore at L), the source put back, logit row 0 made as the step's head
  // op makes it (lm_ on that one row at R 1 — what a LAST step of one sequence runs —, the vocabulary halves gathered,
  // logit_bias / tok_lp's tail) — spec_begin(slot, …, lrow 0) next; −1: not that buffer's slot / position (nothing done)
  bool last_save(int slot, int id);
  long last_load(int slot, int id);
  long ckpt_share(int dst, int id);
  void ckpt_drop(int id);
  long ckpt_pos(int id) const { return ck_.at(id).pos; }
  int ckpt_slot(int id) const { return ck_.at(id).slot; }
  size_t ckpt_chunks(int id) const { return ck_.at(id).pos >= 0 ? ckpt_need(ck_[id].pos) : 0; }
  size_t ckpt_held(int slot) const;
  // [prefix] (tests/bind/disk_bind.h; this engine's own caches): this rank's bytes of a slot's positions [a, b) (a a
  // multiple of 512, b one too or a checkpoint's q) — each DSA layer's rows and IndexPool pages; a checkpoint at q in
  // ckpt_move's layout (its offset in the buffer, the slot's range: the SWA rings, the IndexPool tails); a reset slot
  // taking [0, q) (KvFull before anything changed); its host state after a load (as ckpt_share: the history, the token
  // history); the net a disk job installs (called before a reset, a restore, a save over or a drop of a buffer)
  struct DiskRange {
    uint32_t tag;
    uint8_t* p;
    size_t bytes, off;
  };
  std::string disk_layout() const;
  std::vector<DiskRange> disk_rows(int slot, long a, long b) const;
  std::vector<DiskRange> disk_ck(int slot) const;
  // tests (disk_hash): the bytes that hold positions below q only — the DSA rows and the IndexPool groups (keys and
  // scales) below q of this rank's pages (a row or group at q or past it, or q's open group in the tails, left out)
  std::vector<DiskRange> disk_rows_below(int slot, long q) const;
  uint8_t* ckpt_buf(int id) const { return ck_.at(id).pos >= 0 ? ck_[id].buf : nullptr; }
  void disk_reserve(int dst, long q);
  void disk_placed(int dst, long q, const std::vector<int>& ids);
  std::function<void(int slot, int id, long keep)> disk_guard;
  Comm& comm() { return *comm_; }

  // ==== DFly section (public; model/dfly.cc — the drafter's owner may append declarations here) =========================
  void dfly_init();
  bool dfly() const { return dfl_ != nullptr; }
  // the first token of a sequence whose prompt ran in the last step (its logits row lrow), sampled as run() samples
  // (ctr = q.pos = the token's position); sets q.last, q.pos, q.src_ok. No drafts yet (spec_draft).
  int spec_first(SpecSeq& q, int lrow);
  // drafts at the sequences' anchors (q.last at q.pos) from each slot's kept source row (position q.pos − 1)
  void spec_draft(const std::vector<SpecSeq*>& seqs);
  // verify [last, drafts…] of every sequence in one target step, accept (core/spec), keep the accepted rows, the
  // source row, then draft the next round.
  // Returns per sequence the emitted tokens (1 … k + 1, ≤ cap). The caches and the history end as plain decoding of
  // the emitted tokens would have left them.
  std::vector<std::vector<int>> spec_round(const std::vector<SpecSeq*>& seqs, bool draft_next = true);
  // P168 copy_draft: one sequence's round verifying `copy` in place of drafts (each row drawn as plain decoding draws
  // it), then the DFly drafts unless every copied token and then `follow` (≥ 0) came out.
  std::vector<int> spec_copy(SpecSeq& q, const std::vector<int>& copy, int follow, bool draft_next);
  // decode.copy_shared (P168 copies in shared rounds; the binding's spec_round_copy): spec_round with copies[i] (not
  // empty) verified in place of sequence i's drafts — one-hot drafts under the round's accept (greedy: plain decoding's
  // tokens; sampled: its distribution), no confidences (model/dfly_len.h takes a copy whole, ≤ cap − 1), a sequence of
  // more than 13 rows keeping its IndexPool tail rings as a copy round does; every sequence's next drafts as spec_round
  std::vector<std::vector<int>> spec_round_copy(const std::vector<SpecSeq*>& seqs,
                                                const std::vector<std::vector<int>>& copies, bool draft_next);
  const float* spec_logits(int* rows) const;   // the last verify step's logits [rows, V]
  const float* draft_logits(int* rows) const;  // the last drafting's logits [drafts][B][V] (tests)
  SpecStats spec_stats(bool reset);
  // HY41_GRAPH_CTR=1 (measurement, dev; read at load — off: nothing counted, nothing recorded): the verify steps' host
  // and graph counters — steps (decode-path graph verifies), eager (a shape's first sight: run eagerly), capt (its
  // second: captured then launched), host ms from step() entry to the graph call (pre) and of the graph call itself
  // (run: a launch, or the eager run / capture), GPU ms from the graph call's start to the step's end (cudaEvents)
  struct GraphCtr {
    long steps = 0, eager = 0, capt = 0, gpu_n = 0;
    double pre_ms = 0, run_ms = 0, gpu_ms = 0;
    double run_k[3] = {0, 0, 0}, gpu_k[3] = {0, 0, 0};  // by kind: 0 replay, 1 first sight (eager), 2 capture
  };
  GraphCtr graph_ctr(bool reset);
  // per sequence of the last spec_round / spec_copy, the drafts (copied tokens) it verified (iface 1 spec_verified)
  const std::vector<int>& spec_verified() const;
  // the verify lengths' round cost table (rule ③): ms of a round of B = 1 … nb sequences and R = 0 … rmax verify rows,
  // flattened [B][rmax + 1]; empty: none (each sequence by the gate HY41_DFLY_GATE). A collective (rank 0's numbers)
  void spec_round_cost(const std::vector<float>& ms, int rmax);
  void spec_calib(const std::vector<float>& xy);  // the confidence's calibration (dfly.cc; empty: none)
  // ==== end of the DFly section (public) ================================================================================

  struct AttnW;
  struct FfnW;
  struct Layer;
  struct EngramL;
  struct Dfly;
  static constexpr size_t kChunk = size_t(2) << 20;

 private:
  EngineCfg c_;
  std::unique_ptr<Weights> w_;
  int* agree_buf_ = nullptr;  // P816 (target().agree): [world + 1][n] ints — gathered, then this rank's
  size_t agree_cap_ = 0;
  std::unique_ptr<Comm> comm_;
  cudaStream_t s_ = nullptr;
  std::vector<std::unique_ptr<Layer>> L_;
  IhcW head_;
  Lin lm_;                    // lm_head: this rank's vocabulary half [60416, 3072] BF16, fp32 logits
  bf16* emb_ = nullptr;       // embed_tokens.weight [V, 3072] BF16 (replicated)
  std::vector<void*> arena_;  // device weight blocks
  uint8_t* ar_ptr_ = nullptr;
  size_t ar_left_ = 0;
  void* dev_alloc(size_t bytes);
  // batched upload: want() queues this rank's slice of a tensor for a device pointer field, flush() reads every
  // queued slice (Weights::read_many) and uploads it, setting the fields
  std::vector<std::pair<std::string, void**>> lq_;
  template <typename T>
  void want(const std::string& name, T** dst) { lq_.emplace_back(name, (void**)dst); }
  void flush();
  std::vector<Lin> lins_;       // every Lin of the engine (freed at the end)
  std::vector<GemmLin> glins_;  // every format-GEMM weight (freed at the end; their k sizes the GemmWs)
  // lin_upload of this rank's slices (BF16 only), kept for freeing; pack12 −1: by P013 / P098 (lin_pack12, lin12_prefill)
  Lin lin(const std::vector<std::string>& names, int pack12 = -1);
  GemmLin glin(const std::string& name);                                     // FP8 block → kGemmFp8e8Rq
  void load_attn(AttnW& a, const std::string& p, bool dsa, bool fp8, bool indexer = true);  // fp8: q_b / gate / o FP8 block
  void load_experts(FfnW& f, const std::string& p);
  uint8_t *exp_host_ = nullptr, *exp_dev_ = nullptr;  // the experts' staging (pinned host, device) during the load
  void load_layer(int i);

  // caches
  int dsa_of_[kLayers], swa_of_[kLayers];  // layer → DSA / SWA index (−1)
  std::vector<bf16*> dkv_;                 // DSA: managed [slots][drows_][576]
  std::vector<IdxCache> ic_;               // DSA IndexPool: pool managed [slots][dpages_][kIdxPage], tail [slots][16][128]
  std::vector<bf16*> skv_;                 // SWA: [slots][ring_][576]
  long drows_ = 0, dpages_ = 0;            // per slot (stride: whole 2 MiB chunks)
  int ring_ = 0;
  long cap_pos_ = 0;                       // positions a slot's range holds (ctx + kKvSlack)
  std::vector<int> hist_;
  std::vector<std::vector<int>> toks_;     // per slot: the token history (Engram look-back, checkpoints)
  long rows_for(long tokens) const;        // local DSA rows (both ranks: the larger count) for positions < tokens
  long pages_for(long tokens) const;       // local IndexPool pages for positions < tokens
  // P125 accounting
  bool pool_on_ = false;
  size_t kv_total_ = 0;
  std::vector<long> kv_cover_;  // positions each slot covers (+ slack)
  void kv_ensure(const std::vector<int>& slot, const std::vector<long>& end);
  void kv_discard(int slot, long from_tokens);  // give the pages of positions ≥ from_tokens back
  float* mem_d_ = nullptr;
  // P146
  struct Ckpt {
    uint8_t* buf = nullptr;
    long pos = -1;
    int slot = -1;  // the slot whose state it holds (−1: empty)
  };
  std::vector<Ckpt> ck_;
  struct LastHeld {  // server.checkpoint_resend (last_save): buffer id's prompt end L and its draft source, host copies
    long L = -1;
    std::vector<bf16> h;
    std::vector<int> sel;
  };
  std::vector<LastHeld> last_;  // [ckpt_cap()]; L −1: none (dropped with its buffer: ckpt_save / ckpt_drop)
  void ckpt_move(int slot, uint8_t* buf, bool save);
  // server.checkpoint_inside (ckpt_inside): the request for the next step; this step's save (ci_id_ −1: none)
  struct CiReq {
    int slot = -1;
    long at = 0;
    int id = -1;
  };
  CiReq ci_req_;
  long ci_done_ = -1, ci_d_ = 0, ci_p0_ = 0;
  int ci_id_ = -1;
  // the step's rows [r0, r0 + n) of positions [max(p0, d − keep), d) → buffer rows at position % keep (each row w bytes)
  void ci_copy(const void* src, int r0, int n, long keep, size_t w, uint8_t* dst, cudaStream_t s) const;

  // images
  std::unique_ptr<Vision> vis_;
  std::vector<int> vgiven_;                  // set_input_embeds' rows (the next step's)
  std::vector<std::array<int, 3>> vruns_;    // the step's given rows as runs (row, staging row, n)
  int* d_iota_ = nullptr;                    // device 0 … max_rows − 1 (the runs' row maps)
  RopeTab* rtab_d_ = nullptr;                // device [slots] (attn_rope_tab / idx_rope_tab)
  std::vector<RopeTab> rtab_h_;              // host copies; p3 device memory of each slot's table
  // Engram
  std::vector<std::unique_ptr<EngramL>> eng_;
  EngramHash ehash_{};
  bool eng_ready_ = false;
  // form bf16 through mmap (engram_rows: before each step, outside its graph)
  bool eng_mmap_ = false;
  struct EngMap {
    const uint8_t* rows = nullptr;  // the table's row 0 in the mapping (rank 0)
    void* map = nullptr;
    size_t len = 0;
  } emap_[4];
  std::vector<int32_t> etm_;           // host copy of the hash's token map [V]
  int64_t emul_[4][3] = {}, epr_[4][16] = {}, eoff_[4][16] = {};
  int epad_ = 0;                       // token_map[pad]
  bf16* erow_h_ = nullptr;             // pinned [2][4][max_rows][8][96]: this rank's heads' rows | rank 1's (rank 0)
  int* esyn_h_ = nullptr;              // pinned [4][max_rows][16]: each row's index in the step's rows (−1: no update)
  bf16 *erow_d_ = nullptr, *erow_r_ = nullptr;  // device: the same two halves; the gather's [rank 0's | rank 1's] part
  int* esyn_d_ = nullptr;
  std::vector<int> ehash_h_;           // [4][M][16] the step's hashes (host)
  int ehash_m_ = 0;                    // rows of the step ehash_h_ holds (checked against d_hash_ at the next step)
  long ehash_ok_ = 0;
  void engram_rows(const std::vector<int>& ids, const std::vector<int>& ss, const std::vector<int>& look);

  // activations [max_rows, …]
  MoeScratch* moe_ = nullptr;
  bf16 *R_, *inp_, *aout_, *fout_, *zb_, *qkv_, *cq_, *krow_, *q_, *q576_, *o_, *g_, *y_;
  uint8_t *cq8_ = nullptr, *cqs_ = nullptr;  // P4781: q_b's e8b activation [MR][1024] + UE8M0 [MR][8] (attn.prep)
  // P4784 gate_q8: the SWA gate's e8b activation (attn.g8 on this rank's rows, gathered) — q [MR][kGqLd] (3072 used) +
  // UE8M0 [MR][kGqLd / 128] (24 used): rows of 4096 / 32 bytes — core/program's row gathers take 16-byte multiples and
  // e8b scales a row are ldq / 128 bytes
  static constexpr int kGqLd = 4096;
  uint8_t *gq8_ = nullptr, *gqs8_ = nullptr;
  bf16 *kt_, *hw_, *qi_, *ex_, *ep_, *g1_, *u1_, *a1_, *xl_, *yl_, *zs_;
  bf16* xlh_ = nullptr;   // P4870: this rank's latent-down half [max_rows][768]
  float* rlg_ = nullptr;  // P4870: this rank's router logit half [max_rows][256]
  bf16* q576h_ = nullptr; // P4871: this rank's 16 DSA heads' absorbed queries [max_rows][16][576]
  bool qs_built_ = false; // P4871: on when the program was built (the candidates' gather then waits for dsa.q)
  float *post_a_, *post_f_, *ihc_ws_, *part_, *recv_, *idx_y_, *wq_, *z32_, *mw_, *ep32_;
  // P4803 dsa_hsplit (this step: a prompt chunk of one sequence whose DSA cores run head-split): its first position and
  // slot; attn_core_hs's workspace; the peer's rows before the chunk land in recv_ (free in such a step)
  bool hs_on_ = false;
  int hs_p0_ = 0, hs_slot_ = 0, hs_max_p0_ = 0;
  int hs_G_ = 0;  // P4803: the peer rows a step of one sequence gathers (hs_rows0(its start))
  std::vector<std::array<long, 3>> hs_pc_;  // P4968, several sequences: (slot, peer rows G, block offset) each
  std::vector<long> hs_poff_;               //   its host table (slot → its peer rows' first row in recv_) → d_poff_
  long* d_poff_ = nullptr;
  std::vector<int> hs_items_, hs_ioff_;  // P4898: the step's head-split items (pairs by position), each lane's first
  int* d_items_ = nullptr;
  int hs_imax_ = 0;
  float* lg_cut_ = nullptr;  // step_cut: the first step's logit rows (made at the first need)
  int vbase_ = 0;            // step_cut: the second step's first staging row (set_input_embeds)
  bool hs_pos() const;
  static long hs_rows0(long p0);
  // P4968: a prompt step of one sequence with rows below and from hs_max_p0_ as two steps (rows [0, k), [k, M)) —
  // every prompt row's bits its own position's form; the logit rows asked for (ascending) gathered as one step's
  const float* step_cut(int k, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<int>& slot,
                        bool all_logits, const std::vector<int>& rows);
  std::vector<char> lane_hs_;  // (ci_merge) a lane's P4803 when its pieces differ (empty: hs_on_ for every call)
  bool hs_at(long ps, long n) const;
  int* hs_ws_ = nullptr;  // attn_core_hs's union records (lanes side by side)
  static constexpr int kHsMaxP0 = 131072;  // chunks starting later keep the position split
  uint8_t* q8_ = nullptr;
  IdxCand *cand_, *cand2_;
  int *d_ids_, *d_idx_, *d_hash_, *d_mids_, *d_lrows_, *d_starts_, *d_look_;
  AttnRow* d_arow_ = nullptr;
  IdxSeq* d_iseq_ = nullptr;
  void *aws_ = nullptr, *iws_ = nullptr;
  size_t iws_bytes_ = 0;
  // logit rows [logit_rows, …]
  bf16 *Rg_, *fg_, *hbuf_;
  float *pg_, *lgh_, *lg_;
  int last_rows_ = 0, last_M_ = 0;
  bool r_post_ = false;          // the last step was tapped: its head op applied the last FFN's iHC post to R_ in place
  std::unique_ptr<Lp> lp_;       // prompt_lp's pass (made by kv_pool_init before the pool is sized, else at its first call)
  std::unique_ptr<TokLp> tl_;   // logit_bias / tok_lp (made at the first call: nothing on the device until a slot asks)
  std::vector<int> last_lrows_;  // the last step's logit rows (step-local)

  // DFly sources: per slot the final hidden of the row that produced its last token and the 5 layers' selections
  bf16* src_h_ = nullptr;   // [slots][3072]
  int* src_sel_ = nullptr;  // [slots][kDflyLayers][2048]
  std::vector<long> src_pos_;  // −1: none
  int* sel_st_ = nullptr;   // the step's stashed lists [kDflyLayers][logit_rows][2048] of rows d_st_
  int* d_st_ = nullptr;     // rows stashed (step-local) [logit_rows]
  int n_st_ = 0;
  bool verify_ = false;     // the step is a verify: all its rows stashed
  int rk_ = -1;             // P4979: row_kind()
  bool dec_attn_ = false;   // this step's attn_dec_step (the graph key holds it: a captured step keeps that host state)
  bool kt_keep_ = false;    // P168 long copy rounds: the step's raw IndexPool keys kept (kt_st_)
  bool vpart_ = false;      // P812 dist_sample: this verify keeps its head rows' vocabulary half (no gather; graph key)
  bf16* kt_st_ = nullptr;   // [12][logit_rows][128]
  void keep_source(int slot, int lrow_index, int stash_index, long pos);

  // taps
  std::vector<int> taps_;
  int* d_taps_ = nullptr;
  bf16 *tap_r_ = nullptr, *tap_a_ = nullptr, *tap_f_ = nullptr, *tap_e_ = nullptr, *tap_h_ = nullptr;
  int *tap_route_ = nullptr, *tap_sel_ = nullptr;
  void tap(void* dst, const void* src, long ld, int width, cudaStream_t s);
  std::vector<Dbg> dbg_;
  void dbg_keep(int layer, const char* name, const void* src, int width, cudaStream_t s);

  // ---- the step on core's frame (model/layer.cc: the op table; core/program.h) ----------------------------------
  // The layer program: per layer kind the kernel calls in forward order; the frame derives the decode path's side
  // streams (P754–P757, P759 each an op's gate; P756 the Engram lookups `early`), its L2 prefetch windows (P350), the
  // step graph (P201, P531) in parts (P383), and the prefill lanes (P260) with sequence parallel (P261).
  std::unique_ptr<PComm> pc_;
  Program prog_;
  GraphCache graphs_;
  StepInputs si_;
  Lanes lanes_;
  static constexpr int kSides = 4;  // side streams (1 attention pieces / shared expert, 2 router, 3 P759, 4 Engram)
  GemmWs gws_[kSides + 1] = {};     // the format GEMM's scratch per stream (0 main: max_rows; sides: decode-path rows)
  int gkind_ = kGemmDec;            // the step's kind for the format GEMM (decode / verify vs prefill chunk)
  bf16* ep4_ = nullptr;             // [4][logit_rows][kEngramProjN]: the Engram projections of a decode-path step
  float* ep4f_ = nullptr;           // … their fp32 sums before the bias / rounding
  IdxSeq* d_lseq_ = nullptr;        // [kPfMaxLanes] the lanes' sequences (device)
  static constexpr int kPfMaxLanes = 8;
  int M_ = 0, B_ = 0, NR_ = 0, maxpos_ = 0;  // the step: rows, sequences, logit rows, max position (graph: bucketed)
  bool dn_ = false;                 // P2412: the sublayers' output norms folded into the next iHC pre
  GraphCtr gctr_;                      // HY41_GRAPH_CTR (above)
  cudaEvent_t gev_[2] = {nullptr, nullptr};
  bool gev_pend_ = false;
  int gev_kind_ = 0;
  void gctr_read();  // the pending verify's GPU ms (its events complete)
  bool epost_ = false;              // P2802: the Engram layers' iHC post step folded into engram.update
  struct Bufs {
    int R, INP, AOUT, FOUT, ZB, PA, PF, CQ, KROW, Q, Q576, O, G, Y, KT, HW, QI, Q8, WQ, CAND, CAND2, IDX,
        PART, RECV, HASH, EP, MIDS, MW, XL, YL, Z32, A1, HEAD, MLA, IDXC, SWAN, SWAO, QKV, ZS, GQ, GQS, HSP;
  } b_{};
  void build_program();  // layer.cc
  GemmWs& gws(int sid) { return gws_[sid]; }
  // an attention projection of layer L that is FP8 block on layers 1–41 and BF16 on layer 0: y bf16 [M, n]
  void aproj(const Lin& l, const GemmLin& g, const bf16* x, int ldx, int M, bf16* y, int sid, cudaStream_t s);
  // the format GEMM on an e8b activation already quantized (P4780: q e4m3 [M][ldq], qs UE8M0 [M][ldq / 128])
  void aproj_q(const GemmLin& g, const uint8_t* q, const uint8_t* qs, int ldq, int M, bf16* y, int sid, cudaStream_t s);
  bf16* ep_of(int e) const;  // an Engram layer's projection rows of this step

  // ==== DFly section (private; model/dfly.cc — the drafter's owner may append members here) ==========================
  static void dfly_delete(Dfly* d);
  std::unique_ptr<Dfly, void (*)(Dfly*)> dfl_{nullptr, &dfly_delete};
  std::unique_ptr<Spec> spec_;  // the rounds (core/spec.h): verify, accept, commit, draft
  SpecTarget target();
  void dfly_forward(const std::vector<SpecSeq*>& seqs);
  // a draft layer's DSA attention (q_b + absorb done by the caller when side: the gate then comes from side stream 0)
  void dfly_attn(AttnW& a, int d, int M, const bf16* x, const int* list, int ld, const AttnRow* rows, bf16* out,
                 bool side);
  void spec_commit(const std::vector<SpecSeq*>& seqs, const std::vector<int>& p0, const std::vector<int>& n,
                   const std::vector<int>& keep);
  // ==== end of the DFly section (private) ===============================================================================
};

}  // namespace hy41
