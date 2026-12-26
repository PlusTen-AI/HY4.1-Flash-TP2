// vision.cc — Hy4.1-flash's vision tower on this rank (vision.h has the forward and its source; the ops' float
// operations in kernels/vision/tower.h).
#include "model/vision.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/log.h"

namespace PLUS_NS {

namespace {
const std::string V = "vit.";
constexpr size_t kAlign = 256;
size_t up(size_t b) { return (b + kAlign - 1) / kAlign * kAlign; }
constexpr int kTileCap = vis::kMaxPatches / 64 + 1;
}  // namespace

bool Vision::present(const Weights& w) {
  const std::string n = V + "embeddings.patch_embedding.weight";
  return w.has(n) && w.local_bytes(n) > 0;
}

void* Vision::own(size_t bytes) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
  allocs_.push_back(p);
  obytes_ += bytes;
  return p;
}

std::vector<uint16_t> Vision::host(const Weights& W, const std::string& name, const std::vector<int64_t>& shape) {
  if (!W.has(name)) qlog::fail("vision", "%s: not in the tensor table", name.c_str());
  std::vector<int64_t> sh;
  const auto b = W.slice(name, &sh);
  if (W.info(name).dtype != "BF16" || sh != shape) {
    std::string s;
    for (auto d : shape) s += (s.empty() ? "" : "×") + std::to_string(d);
    qlog::fail("vision", "%s: bf16 [%s] expected on this rank (dtype %s)", name.c_str(), s.c_str(),
               W.info(name).dtype.c_str());
  }
  std::vector<uint16_t> h(b.size() / 2);
  std::memcpy(h.data(), b.data(), b.size());
  return h;
}

const bf16* Vision::vec(const Weights& W, const std::string& name, size_t elems) {
  const auto h = host(W, name, W.info(name).shape.size() == 1 ? std::vector<int64_t>{int64_t(elems)}
                                                              : W.info(name).shape);
  if (h.size() != elems) qlog::fail("vision", "%s: %zu values on this rank, expected %zu", name.c_str(), h.size(), elems);
  void* d = nullptr;
  CUDA_CHECK(cudaMalloc(&d, h.size() * 2));
  allocs_.push_back(d);
  wbytes_ += h.size() * 2;
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return static_cast<const bf16*>(d);
}

Lin Vision::lin_host(const std::vector<uint16_t>& w, int n, int k) {
  Lin L = lin_make(WMat::BF16, n, k, reinterpret_cast<const uint8_t*>(w.data()), nullptr);
  lins_.push_back(L);
  wbytes_ += size_t(L.npad) * L.k * 2;
  return L;
}

// <m>.weight [n][k] and <m>.bias [n] for each m (bf16) → a Lin [Σn][kp]: row i = the weight's row, its bias at
// column k, zeros to kp (the input rows carry 1.0 at k: tower.h's bias columns)
Lin Vision::lin_bias(const Weights& W, const std::vector<std::string>& ms, int n, int k, int kp) {
  const int N = n * int(ms.size());
  std::vector<uint16_t> h(size_t(N) * kp, 0);
  for (size_t p = 0; p < ms.size(); p++) {
    const auto w = host(W, ms[p] + ".weight", {n, k});
    const auto b = host(W, ms[p] + ".bias", {n});
    for (int i = 0; i < n; i++) {
      uint16_t* d = h.data() + (size_t(p) * n + i) * kp;
      std::memcpy(d, w.data() + size_t(i) * k, size_t(k) * 2);
      d[k] = b[i];
    }
  }
  return lin_host(h, N, kp);
}

Vision::Vision(const Init& in) : s_(in.s), stage_rows_(in.stage_rows) {
  const Weights& W = *in.w;
  if (!present(W)) qlog::fail("vision", "the tensor table does not place vit.* on this rank");
  if (stage_rows_ <= 0) qlog::fail("vision", "init: stage rows %d", stage_rows_);
  const int D = vis::kDim;
  // the patch Conv2d [1152][3][16][16] = a [1152][768] linear on (c, py, px) rows (conv form: its bias added after)
  patch_ = lin_host(host(W, V + "embeddings.patch_embedding.weight", {D, 3, vis::kPatch, vis::kPatch}), D,
                    vis::kPatchFeat);
  pbias_ = vec(W, V + "embeddings.patch_embedding.bias", D);
  pos_ = vec(W, V + "embeddings.position_embedding.weight", size_t(vis::kPosSide * vis::kPosSide + 1) * D);
  B_.resize(vis::kDepth);
  for (int i = 0; i < vis::kDepth; i++) {
    const std::string p = V + "layers." + std::to_string(i) + ".";
    Block& b = B_[i];
    b.qkv = lin_bias(W, {p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"}, D, D, vis::kNormLd);
    b.o = lin_bias(W, {p + "self_attn.o_proj"}, D, D, vis::kNormLd);
    b.fc1 = lin_bias(W, {p + "mlp.dense_h_to_4h"}, vis::kInter, D, vis::kNormLd);
    b.fc2 = lin_bias(W, {p + "mlp.dense_4h_to_h"}, D, vis::kInter, vis::kInterLd);
    b.ln1w = vec(W, p + "input_layernorm.weight", D);
    b.ln1b = vec(W, p + "input_layernorm.bias", D);
    b.ln2w = vec(W, p + "post_attention_layernorm.weight", D);
    b.ln2b = vec(W, p + "post_attention_layernorm.bias", D);
  }
  if (W.has(V + "layers." + std::to_string(vis::kDepth) + ".input_layernorm.weight"))
    qlog::fail("vision", "more than %d tower blocks in the table", vis::kDepth);
  pnorm_ = vec(W, V + "perceive.norm.weight", D);
  {  // the merger's Conv2d(1152, 4608, 2, stride 2): columns reordered to (ky, kx, c) — unfold's row order
    const auto w = host(W, V + "perceive.proj.0.weight", {vis::kMergeHid, D, 2, 2});
    std::vector<uint16_t> h(size_t(vis::kMergeHid) * vis::kMergeK);
    for (int o = 0; o < vis::kMergeHid; o++)
      for (int c = 0; c < D; c++)
        for (int q = 0; q < 4; q++)  // q = 2ky + kx
          h[size_t(o) * vis::kMergeK + size_t(q) * D + c] = w[(size_t(o) * D + c) * 4 + q];
    m0_ = lin_host(h, vis::kMergeHid, vis::kMergeK);
  }
  m0b_ = vec(W, V + "perceive.proj.0.bias", vis::kMergeHid);
  m2_ = lin_host(host(W, V + "perceive.proj.2.weight", {vis::kOut, vis::kMergeHid, 1, 1}), vis::kOut, vis::kMergeHid);
  m2b_ = vec(W, V + "perceive.proj.2.bias", vis::kOut);
  newline_ = vec(W, V + "perceive.image_newline", vis::kOut);

  // the call's buffers: donors first (largest first, first fit), the rest of its own. Aliases: the pixel rows in Q3
  // (before block 0's qkv), the patch GEMM out in A; the merger's unfold in Q3, its proj.0 out in G, its GELU rows in
  // H, its proj.2 out in A, perceive.norm's rows in N (compact 1152).
  const size_t P = vis::kMaxPatches;
  struct Need {
    void** p;
    size_t bytes;
  };
  std::vector<Need> need = {{reinterpret_cast<void**>(&R_), P * D * 2},
                            {reinterpret_cast<void**>(&A_), P * D * 2},
                            {reinterpret_cast<void**>(&N_), P * vis::kNormLd * 2},
                            {reinterpret_cast<void**>(&Q3_), P * vis::kQkv * 2},
                            {reinterpret_cast<void**>(&O_), P * vis::kNormLd * 2},
                            {reinterpret_cast<void**>(&G_), size_t(kMlpRows) * vis::kMergeHid * 2},
                            {reinterpret_cast<void**>(&H_), size_t(kMlpRows) * vis::kMergeHid * 2}};
  static_assert(vis::kQkv >= vis::kPatchFeat, "pixel rows in Q3");
  static_assert(size_t(vis::kMaxPatches) * vis::kQkv >= size_t(vis::kMaxPatches / 4) * vis::kMergeK, "unfold in Q3");
  static_assert(size_t(kMlpRows) >= size_t(vis::kMaxPatches / 4) && vis::kMergeHid >= vis::kInterLd, "G / H rows");
  static_assert(size_t(vis::kMaxPatches) * vis::kDim >= size_t(vis::kMaxPatches / 4) * vis::kOut, "proj.2 out in A");
  std::sort(need.begin(), need.end(), [](const Need& a, const Need& b) { return a.bytes > b.bytes; });
  std::vector<std::pair<char*, size_t>> dn;
  for (auto& [p, b] : in.donors) {
    char* a = reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + kAlign - 1) / kAlign * kAlign);
    const size_t skip = size_t(a - static_cast<char*>(p));
    if (p && b > skip) dn.push_back({a, b - skip});
  }
  std::sort(dn.begin(), dn.end(), [](auto& a, auto& b) { return a.second > b.second; });
  size_t in_donors = 0, own_calls = 0;
  for (auto& x : need) {
    bool placed = false;
    for (auto& d : dn)
      if (d.second >= x.bytes) {
        *x.p = d.first;
        const size_t u = std::min(d.second, up(x.bytes));
        d.first += u, d.second -= u, in_donors += x.bytes, placed = true;
        break;
      }
    if (!placed) *x.p = own(x.bytes), own_calls += x.bytes;
  }
  // persistent: the pixel bytes, the tiles, the output, the staging rows, the pixel table
  rgb_ = static_cast<uint8_t*>(own(P * vis::kPatchFeat));
  tiles_ = static_cast<int*>(own(size_t(kTileCap) * 16));
  out_ = static_cast<bf16*>(own(size_t(kMaxOut) * vis::kOut * 2));
  stage_ = static_cast<bf16*>(own(size_t(stage_rows_) * vis::kOut * 2));
  table_ = static_cast<bf16*>(own(256 * 2));
  uint16_t t[256];
  vis::pixel_table(t);
  CUDA_CHECK(cudaMemcpy(table_, t, sizeof t, cudaMemcpyHostToDevice));
  const double G = 1073741824.0;
  qlog::ok("vision", "tower %d blocks + merger · weights %.3f GiB · own buffers %.3f GiB (out, staging %d rows, "
           "pixels%s) · %.3f GiB of the call's buffers in donors", vis::kDepth, wbytes_ / G, obytes_ / G, stage_rows_,
           own_calls ? (", " + std::to_string(own_calls >> 20) + " MiB of the call's").c_str() : "", in_donors / G);
}

Vision::~Vision() {
  cudaDeviceSynchronize();
  for (auto& L : lins_) lin_free(L);
  for (void* p : allocs_) cudaFree(p);
  for (auto& [n, t] : taps_v_)
    if (t.d) cudaFree(t.d);
}

void Vision::lin(const Lin& L, const bf16* x, bf16* y, int M) {
  for (int m0 = 0; m0 < M; m0 += kMaxRows)
    lin_forward(L, x + size_t(m0) * L.k, y + size_t(m0) * L.n, std::min(kMaxRows, M - m0), s_, LinCopy::kBf16);
}

void Vision::tap(const std::string& name, const bf16* src, long rows, long cols) {
  if (!taps_on_) return;
  Tap* t = nullptr;
  for (auto& [n, x] : taps_v_)
    if (n == name) t = &x;
  if (!t) taps_v_.push_back({name, Tap{}}), t = &taps_v_.back().second;
  const size_t bytes = size_t(rows) * cols * 2;
  if (t->cap < bytes) {
    if (t->d) CUDA_CHECK(cudaFree(t->d));
    CUDA_CHECK(cudaMalloc(&t->d, bytes));
    t->cap = bytes;
  }
  t->shape = {rows, cols};
  CUDA_CHECK(cudaMemcpyAsync(t->d, src, bytes, cudaMemcpyDeviceToDevice, s_));
}

std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> Vision::taps() const {
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> v;
  for (auto& [n, t] : taps_v_) v.push_back({n, {t.d, t.shape}});
  return v;
}

void Vision::check(int gh, int gw) const {
  const std::string sz = std::to_string(gw * vis::kPatch) + "x" + std::to_string(gh * vis::kPatch) + " px";
  if (gh < 2 || gw < 2 || gh % 2 || gw % 2)
    throw std::invalid_argument("vision: image " + sz + " (a multiple of 32 each way: the processor's resize)");
  if (long(gh) * gw > kMaxPatches || rows_for(gh, gw) > kMaxOut)
    throw std::invalid_argument("vision: image " + sz + " is " + std::to_string(long(gh) * gw) + " patches / " +
                                std::to_string(rows_for(gh, gw)) + " rows (at most " + std::to_string(kMaxPatches) +
                                " / " + std::to_string(kMaxOut) + ")");
}

void Vision::encode(const uint8_t* rgb, int H, int W) {
  out_n_ = 0;
  if (!rgb || H % vis::kPatch || W % vis::kPatch)
    throw std::invalid_argument("vision: image " + std::to_string(W) + "x" + std::to_string(H) +
                                " px (a multiple of 32 each way: the processor's resize)");
  const int gh = H / vis::kPatch, gw = W / vis::kPatch;
  check(gh, gw);
  CUDA_CHECK(cudaMemcpyAsync(rgb_, rgb, size_t(H) * W * 3, cudaMemcpyHostToDevice, s_));
  vis::patchify(rgb_, gh, gw, table_, Q3_, s_);
  tower(gh, gw);
}

void Vision::encode_rows(const uint16_t* pix, int gh, int gw) {
  out_n_ = 0;
  if (!pix) throw std::invalid_argument("vision: no pixel rows");
  check(gh, gw);
  CUDA_CHECK(cudaMemcpyAsync(Q3_, pix, size_t(gh) * gw * vis::kPatchFeat * 2, cudaMemcpyHostToDevice, s_));
  tower(gh, gw);
}

void Vision::tower(int gh, int gw) {
  const int P = gh * gw, D = vis::kDim, rows = gh / 2, cols = gw / 2, L = rows * cols, R = rows * (cols + 1);
  int tiles[4 * kTileCap];
  const int nt = vit::attn_tiles(&P, 1, tiles, kTileCap, q_rows_);
  CUDA_CHECK(cudaMemcpyAsync(tiles_, tiles, size_t(nt) * 16, cudaMemcpyHostToDevice, s_));
  // the patch embedding (pixel rows in Q3 → A), + bias, + the position table → r; block 0's input_layernorm → n
  lin(patch_, Q3_, A_, P);
  vis::embed(A_, pbias_, pos_, gh, gw, B_[0].ln1w, B_[0].ln1b, R_, N_, s_);
  tap("embed", R_, P, D);
  vis::bias_col(O_, P, vis::kNormLd, D, s_);  // o_proj's bias column (vit::attn writes the first 1152)
  vit::AttnShape sh{vis::kHeads, vis::kQkv, D, 2 * D, vis::kNormLd};
  sh.head_dim = vis::kHeadDim;
  sh.q_rows = q_rows_;
  for (int i = 0; i < vis::kDepth; i++) {
    const Block& b = B_[i];
    const bool last = i + 1 == vis::kDepth;
    lin(b.qkv, N_, Q3_, P);
    vit::attn(sh, Q3_, O_, tiles_, nt, s_);
    lin(b.o, O_, A_, P);
    vis::add_ln(R_, A_, b.ln2w, b.ln2b, N_, P, s_);
    for (int r0 = 0; r0 < P; r0 += kMlpRows) {  // the MLP in passes (the fc1 / GELU buffers)
      const int m = std::min(kMlpRows, P - r0);
      lin(b.fc1, N_ + size_t(r0) * vis::kNormLd, G_, m);
      vis::gelu_col(G_, H_, m, s_);
      lin(b.fc2, H_, A_ + size_t(r0) * D, m);
    }
    // r += the MLP, then the next block's input_layernorm (rows with the bias column) or perceive.norm (compact)
    if (last)
      vis::add_rms(R_, A_, pnorm_, N_, P, s_);
    else
      vis::add_ln(R_, A_, B_[i + 1].ln1w, B_[i + 1].ln1b, N_, P, s_);
    if (taps_on_) tap("block" + std::to_string(i), R_, P, D);
  }
  tap("norm", N_, P, D);
  // the merger: 2 × 2 cells → proj.0 (+ bias) → GELU → proj.2 (+ bias) → rows with image_newline
  vis::unfold(N_, gh, gw, Q3_, s_);
  lin(m0_, Q3_, G_, L);
  vis::bias_gelu(G_, m0b_, H_, L, s_);
  lin(m2_, H_, A_, L);
  vis::place(A_, m2b_, newline_, rows, cols, out_, s_);
  tap("out", out_, R, vis::kOut);
  out_n_ = R;
  CUDA_CHECK(cudaStreamSynchronize(s_));  // (the caller's pixels, the host tiles above)
}

void Vision::stage(int r0, int n, int d0) {
  if (r0 < 0 || n < 0 || r0 + n > out_n_ || d0 < 0 || d0 + n > stage_rows_)
    throw std::invalid_argument("vision: stage rows [" + std::to_string(r0) + ", +" + std::to_string(n) + ") → " +
                                std::to_string(d0) + " (out " + std::to_string(out_n_) + " rows, staging " +
                                std::to_string(stage_rows_) + ")");
  if (n)
    CUDA_CHECK(cudaMemcpyAsync(stage_ + size_t(d0) * vis::kOut, out_ + size_t(r0) * vis::kOut,
                               size_t(n) * vis::kOut * 2, cudaMemcpyDeviceToDevice, s_));
}

}  // namespace PLUS_NS
