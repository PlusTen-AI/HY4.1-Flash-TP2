// Test binding for the decode MoE block (test_moe_dec.py): several MoE layers' router, latent down / up and shared
// expert Lins (this rank's checkpoint slices, copies as Engine::lin) and packed experts; one call per op as layer.cc's
// moe ops run them at decode (moe.route on side stream 2 beside moe.ldown, moe.shared on side stream 1 under both and
// the experts, moe.lup after the experts and the shared partial), eager for bits, as a CUDA graph for µs (L2 flushed).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/glue/glue.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace {
using namespace hy41;
constexpr int kMax = 32, kIr = 768;

struct Layer {
  Lin router, ldown, lup, gate, up, down;
  MoeW w;
  torch::Tensor bias, experts, ids0, w0;  // ids0 / w0: a precomputed routing (route knocked out)
};
std::vector<Layer> g_L;
MoeScratch* g_s = nullptr;
torch::Tensor g_x, g_xl, g_ids, g_w, g_g1, g_u1, g_a1, g_zs, g_z32, g_zb, g_yl, g_flush;
cudaStream_t g_st[3] = {nullptr, nullptr, nullptr};
cudaEvent_t g_ev[8];
int g_rw = 0;  // router: P114's kernel with this many warps a CTA (P115 + lin_p114_warps around the router call), 0 base

template <class T>
T* P(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
int pack_mode() {
  return !patch::on(patch::lin_pack12) ? kPack12None : patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
}
Lin mk(const torch::Tensor& w) {  // host bf16 [n, k] → Lin with the engine's copies
  TORCH_CHECK(!w.is_cuda() && w.is_contiguous() && w.scalar_type() == torch::kBFloat16);
  return lin_make(WMat::BF16, int(w.size(0)), int(w.size(1)), reinterpret_cast<const uint8_t*>(w.data_ptr()), nullptr, 0,
                  pack_mode());
}

void init(int nlayers) {
  if (!g_s) g_s = moe_scratch(kMax);
  auto o = torch::TensorOptions().device(torch::kCUDA);
  g_x = torch::zeros({kMax, kHidden}, o.dtype(torch::kBFloat16));
  g_xl = torch::zeros({kMax, kLatent}, o.dtype(torch::kBFloat16));
  g_ids = torch::zeros({kMax, kTopK}, o.dtype(torch::kInt32));
  g_w = torch::zeros({kMax, kTopK}, o.dtype(torch::kFloat32));
  g_g1 = torch::zeros({kMax, kIr}, o.dtype(torch::kBFloat16));
  g_u1 = torch::zeros({kMax, kIr}, o.dtype(torch::kBFloat16));
  g_a1 = torch::zeros({kMax, kIr}, o.dtype(torch::kBFloat16));
  g_zs = torch::zeros({kMax, kHidden}, o.dtype(torch::kBFloat16));
  g_z32 = torch::zeros({kMax, kHidden}, o.dtype(torch::kFloat32));
  g_zb = torch::zeros({kMax, kHidden}, o.dtype(torch::kBFloat16));
  g_yl = torch::zeros({kMax, kLatent}, o.dtype(torch::kBFloat16));
  g_flush = torch::ones({int64_t(96) << 18}, o.dtype(torch::kFloat32));  // 96 MB written before each timed replay
  for (auto& s : g_st)
    if (!s) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (auto& e : g_ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  g_L.reserve(nlayers);
}

// router, ldown, lup, gate, up, down: host bf16 (this rank's slices); bias cuda fp32 [512]; experts cuda uint8 packed
int add_layer(torch::Tensor router, torch::Tensor bias, torch::Tensor experts, torch::Tensor ldown, torch::Tensor lup,
              torch::Tensor gate, torch::Tensor up, torch::Tensor down) {
  Layer L;
  L.router = mk(router), L.ldown = mk(ldown), L.lup = mk(lup), L.gate = mk(gate), L.up = mk(up), L.down = mk(down);
  L.bias = bias, L.experts = experts;
  L.w.rlin = nullptr, L.w.bias = P<float>(bias), L.w.experts = P<uint8_t>(experts);
  g_L.push_back(std::move(L));
  Layer& B = g_L.back();
  B.w.rlin = &B.router;
  return int(g_L.size()) - 1;
}
// which Lins hold the 12-bit copy (1) or the bf16 copy (0): router, ldown, lup, gate, up, down
std::vector<int> copies(int l) {
  const Layer& L = g_L[l];
  std::vector<int> v;
  for (const Lin* p : {&L.router, &L.ldown, &L.lup, &L.gate, &L.up, &L.down}) v.push_back(p->pk ? 1 : 0);
  return v;
}

void set_x(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.size(1) == kHidden && x.size(0) <= kMax);
  g_x.narrow(0, 0, x.size(0)).copy_(x);
}
void set_routing(int l, torch::Tensor ids, torch::Tensor w) { g_L[l].ids0 = ids.contiguous(), g_L[l].w0 = w.contiguous(); }

void route(Layer& L, int T, cudaStream_t s) {
  if (g_rw) {  // tests: the router on P114's kernel with g_rw warps a CTA (P115's switch around this call only)
    const bool was = patch::on(patch::lin_small);
    patch::set("lin_small", true), lin_p114_warps(g_rw);
    moe_route(L.w, g_s, P<bf16>(g_x), T, P<int>(g_ids), P<float>(g_w), s);
    lin_p114_warps(0), patch::set("lin_small", was);
    return;
  }
  moe_route(L.w, g_s, P<bf16>(g_x), T, P<int>(g_ids), P<float>(g_w), s);
}
void shared(Layer& L, int T, cudaStream_t s) {  // layer.cc moe.shared at ≤ 32 rows
  if (patch::on(patch::lin12_glu_dec) && lin_glu_dec_takes(L.gate, L.up, T)) {
    lin_forward_glu_dec(L.gate, L.up, P<bf16>(g_x), P<bf16>(g_a1), T, s);
  } else {
    const Lin* gu[2] = {&L.gate, &L.up};
    const bf16* gx[2] = {P<bf16>(g_x), P<bf16>(g_x)};
    bf16* gy[2] = {P<bf16>(g_g1), P<bf16>(g_u1)};
    lin_forward_parts(gu, gx, gy, 2, T, s);
    silu_mul(P<bf16>(g_g1), P<bf16>(g_u1), size_t(T) * kIr, P<bf16>(g_a1), s);
  }
  lin_forward(L.down, P<bf16>(g_a1), P<bf16>(g_zs), T, s);
}

// flags: 1 route, 2 shared, 4 latent down, 8 experts, 16 latent up (+ the add), 32 side streams (layer.cc's P755 / P757);
// a knocked-out route leaves the experts on the layer's precomputed routing (set_routing)
void enqueue(int T, int flags, cudaStream_t s0) {
  const bool side = flags & 32;
  cudaStream_t s1 = side ? g_st[1] : s0, s2 = side ? g_st[2] : s0;
  for (auto& L : g_L) {
    if (side) {
      CUDA_CHECK(cudaEventRecord(g_ev[0], s0));
      CUDA_CHECK(cudaStreamWaitEvent(s1, g_ev[0], 0));
      CUDA_CHECK(cudaStreamWaitEvent(s2, g_ev[0], 0));
    }
    if (flags & 1) route(L, T, s2);
    if (side) CUDA_CHECK(cudaEventRecord(g_ev[1], s2));
    if (flags & 2) shared(L, T, s1);
    if (side) CUDA_CHECK(cudaEventRecord(g_ev[2], s1));
    if (flags & 4) lin_forward(L.ldown, P<bf16>(g_x), P<bf16>(g_xl), T, s0);
    if (side) CUDA_CHECK(cudaStreamWaitEvent(s0, g_ev[1], 0));
    const bool pre = !(flags & 1) && L.ids0.defined();
    if (flags & 8)
      moe_experts(L.w, g_s, P<bf16>(g_xl), pre ? P<int>(L.ids0) : P<int>(g_ids), pre ? P<float>(L.w0) : P<float>(g_w), T,
                  P<bf16>(g_yl), s0);
    if (flags & 16) lin_forward_f32(L.lup, P<bf16>(g_yl), P<float>(g_z32), T, s0);
    if (side) CUDA_CHECK(cudaStreamWaitEvent(s0, g_ev[2], 0));
    if (flags & 16) add_round(P<bf16>(g_zs), P<float>(g_z32), size_t(T) * kHidden, P<bf16>(g_zb), s0);
  }
}

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }

// one layer eagerly (all ops, serial on the current stream) → {logits, ids, w, a1, zs, xl}
std::vector<torch::Tensor> run_layer(int l, int T) {
  cudaStream_t s = cur();
  Layer& L = g_L[l];
  route(L, T, s);
  shared(L, T, s);
  lin_forward(L.ldown, P<bf16>(g_x), P<bf16>(g_xl), T, s);
  auto lg = torch::empty({T, kExperts}, g_x.options().dtype(torch::kFloat32));
  CUDA_CHECK(cudaMemcpyAsync(lg.data_ptr(), moe_logits(g_s), size_t(T) * kExperts * 4, cudaMemcpyDeviceToDevice, s));
  return {lg, g_ids.narrow(0, 0, T).clone(), g_w.narrow(0, 0, T).clone(), g_a1.narrow(0, 0, T).clone(),
          g_zs.narrow(0, 0, T).clone(), g_xl.narrow(0, 0, T).clone()};
}

// all layers' block as one CUDA graph: median µs of reps replays, each after an L2 flush (a 96 MB memset, outside the timed span)
double region_us(int T, int flags, int reps) {
  cudaStream_t s0 = g_st[0];
  cudaGraph_t gr;
  cudaGraphExec_t ex;
  CUDA_CHECK(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal));
  enqueue(T, flags, s0);
  CUDA_CHECK(cudaStreamEndCapture(s0, &gr));
  CUDA_CHECK(cudaGraphInstantiate(&ex, gr, 0));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::vector<float> v;
  for (int r = 0; r < reps + 2; r++) {
    CUDA_CHECK(cudaMemsetAsync(g_flush.data_ptr(), r & 1, size_t(g_flush.numel()) * 4, s0));  // L2 flush (writes)
    CUDA_CHECK(cudaEventRecord(e0, s0));
    CUDA_CHECK(cudaGraphLaunch(ex, s0));
    CUDA_CHECK(cudaEventRecord(e1, s0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    if (r >= 2) v.push_back(ms);
  }
  CUDA_CHECK(cudaGraphExecDestroy(ex));
  CUDA_CHECK(cudaGraphDestroy(gr));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  std::sort(v.begin(), v.end());
  return double(v[v.size() / 2]) * 1e3;
}

torch::Tensor pack(torch::Tensor guw, torch::Tensor gus, torch::Tensor dnw, torch::Tensor dns) {
  auto out = torch::empty({int64_t(moe_layer_bytes())}, guw.options());
  moe_pack_layer(P<uint8_t>(guw), P<uint16_t>(gus), P<uint8_t>(dnw), P<uint16_t>(dns), P<uint8_t>(out), cur());
  return out;
}

void set_patch(const std::string& name, bool on) { patch::set(name, on); }
bool get_patch(const std::string& name) { return patch::on(name); }
void router_warps(int w) { g_rw = w; }
void glu_warps(int w) { lin_glu_dec_warps(w); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init);
  m.def("add_layer", &add_layer);
  m.def("copies", &copies);
  m.def("set_x", &set_x);
  m.def("set_routing", &set_routing);
  m.def("run_layer", &run_layer);
  m.def("region_us", &region_us);
  m.def("pack", &pack);
  m.def("set_patch", &set_patch);
  m.def("get_patch", &get_patch);
  m.def("router_warps", &router_warps);
  m.def("glu_warps", &glu_warps);
}
