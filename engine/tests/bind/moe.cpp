// Test binding for kernels/moe (moe.h): pack one layer's experts for a rank, route (bf16 and HY4's fp16 instantiation),
// run the routed experts; the reference pieces (the library's quantizer and row-major chain, the SwiGLU's silu).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace {
using namespace hy41;
MoeW g_w;
MoeScratch* g_s = nullptr;
std::vector<torch::Tensor> g_keep;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
void cu(const torch::Tensor& t, torch::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "a contiguous cuda tensor of the right dtype");
}

// rank slices as the loader reads them: gu codes uint8 [512, 1536, 768], gu scales int16 [512, 1536, 12], dn codes
// uint8 [512, 1536, 384], dn scales int16 [512, 1536, 6] → packed uint8 [moe_layer_bytes()]
torch::Tensor pack(torch::Tensor guw, torch::Tensor gus, torch::Tensor dnw, torch::Tensor dns) {
  cu(guw, torch::kUInt8), cu(dnw, torch::kUInt8), cu(gus, torch::kInt16), cu(dns, torch::kInt16);
  TORCH_CHECK(guw.numel() == int64_t(kExperts) * 1536 * 768 && gus.numel() == int64_t(kExperts) * 1536 * 12 &&
              dnw.numel() == int64_t(kExperts) * 1536 * 384 && dns.numel() == int64_t(kExperts) * 1536 * 6);
  auto out = torch::empty({int64_t(moe_layer_bytes())}, guw.options());
  moe_pack_layer(P<uint8_t>(guw), P<uint16_t>(gus), P<uint8_t>(dnw), P<uint16_t>(dns), out.data_ptr<uint8_t>(), cur());
  return out;
}

void set_layer(torch::Tensor router, torch::Tensor bias, torch::Tensor experts) {
  cu(router, torch::kBFloat16), cu(bias, torch::kFloat32), cu(experts, torch::kUInt8);
  g_keep = {router, bias, experts};
  g_w.router = P<bf16>(router);
  g_w.bias = P<float>(bias);
  g_w.experts = P<uint8_t>(experts);
}

void scratch(int max_rows) {
  if (g_s) moe_scratch_free(g_s);
  g_s = moe_scratch(max_rows);
}

std::vector<torch::Tensor> route(torch::Tensor x) {
  cu(x, torch::kBFloat16);
  const int T = int(x.size(0));
  auto ids = torch::empty({T, kTopK}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({T, kTopK}, x.options().dtype(torch::kFloat32));
  moe_route(g_w, g_s, P<bf16>(x), T, ids.data_ptr<int>(), w.data_ptr<float>(), cur());
  return {ids, w};
}
// HY4's code path: fp16 router weights [512, 3072]
std::vector<torch::Tensor> route_f16(torch::Tensor router, torch::Tensor x) {
  cu(router, torch::kFloat16), cu(x, torch::kBFloat16);
  const int T = int(x.size(0));
  auto ids = torch::empty({T, kTopK}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({T, kTopK}, x.options().dtype(torch::kFloat32));
  moe_route_f16(P<half>(router), g_w.bias, g_s, P<bf16>(x), T, ids.data_ptr<int>(), w.data_ptr<float>(), cur());
  return {ids, w};
}

torch::Tensor logits(int T) {
  auto l = torch::empty({T, kExperts}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaMemcpyAsync(l.data_ptr(), moe_logits(g_s), size_t(T) * kExperts * 4, cudaMemcpyDeviceToDevice, cur());
  return l;
}

torch::Tensor experts(torch::Tensor xl, torch::Tensor ids, torch::Tensor w) {
  cu(xl, torch::kBFloat16), cu(ids, torch::kInt32), cu(w, torch::kFloat32);
  const int T = int(xl.size(0));
  auto yl = torch::empty({T, kLatent}, xl.options());
  moe_experts(g_w, g_s, P<bf16>(xl), ids.data_ptr<int>(), w.data_ptr<float>(), T, reinterpret_cast<bf16*>(yl.data_ptr()),
              cur());
  return yl;
}

torch::Tensor silu(torch::Tensor g) {
  cu(g, torch::kBFloat16);
  auto a = torch::empty_like(g);
  moe_test_silu(P<bf16>(g), reinterpret_cast<bf16*>(a.data_ptr()), int(g.numel()), cur());
  return a;
}
// bf16 [M, K] → (q uint8 [M, K], s fp32 [M])
std::vector<torch::Tensor> act(torch::Tensor x) {
  cu(x, torch::kBFloat16);
  const int M = int(x.size(0)), K = int(x.size(1));
  auto q = torch::empty({M, K}, x.options().dtype(torch::kUInt8));
  auto s = torch::empty({M}, x.options().dtype(torch::kFloat32));
  moe_test_act(P<bf16>(x), M, K, q.data_ptr<uint8_t>(), s.data_ptr<float>(), cur());
  return {q, s};
}
// aq uint8 [R, K], as fp32 [R], codes uint8 [N, K/2], scales int16 [N, K/128] → fp32 [R, N]
torch::Tensor ref(torch::Tensor aq, torch::Tensor as, torch::Tensor w, torch::Tensor s) {
  cu(aq, torch::kUInt8), cu(as, torch::kFloat32), cu(w, torch::kUInt8), cu(s, torch::kInt16);
  const int R = int(aq.size(0)), K = int(aq.size(1)), N = int(w.size(0));
  TORCH_CHECK(w.size(1) * 2 == K && s.size(1) * 128 == K && N % 16 == 0);
  auto y = torch::empty({R, N}, aq.options().dtype(torch::kFloat32));
  moe_test_ref(P<uint8_t>(aq), P<float>(as), R, P<uint8_t>(w), P<uint16_t>(s), N, K, y.data_ptr<float>(), cur());
  return y;
}

// moe_experts by stage: [act, plan, gate/up, SwiGLU + quantizer, down, combine] ms (averages of iters calls)
std::vector<double> prof(torch::Tensor xl, torch::Tensor ids, torch::Tensor w, int iters, bool exact) {
  cu(xl, torch::kBFloat16), cu(ids, torch::kInt32), cu(w, torch::kFloat32);
  const int T = int(xl.size(0));
  auto yl = torch::empty({T, kLatent}, xl.options());
  float ms[6];
  moe_test_prof(g_w, g_s, P<bf16>(xl), ids.data_ptr<int>(), w.data_ptr<float>(), T,
                reinterpret_cast<bf16*>(yl.data_ptr()), iters, exact, ms, cur());
  return std::vector<double>(ms, ms + 6);
}
// the last call's (hq uint8 [P, 768], hs fp32 [P], info int32 [4])
std::vector<torch::Tensor> inter(int P) {
  auto o = torch::TensorOptions().device(torch::kCUDA);
  auto hq = torch::empty({P, 768}, o.dtype(torch::kUInt8));
  auto hs = torch::empty({P}, o.dtype(torch::kFloat32));
  auto info = torch::empty({4}, o.dtype(torch::kInt32));
  moe_test_inter(g_s, P, hq.data_ptr<uint8_t>(), hs.data_ptr<float>(), info.data_ptr<int>(), cur());
  return {hq, hs, info};
}


// ids_all int32 [nr, T, 16], w_all fp32 [nr, T, 16] → mean ms of one call (graph, L2 flushed)
double graph_ms(torch::Tensor xl, torch::Tensor ids_all, torch::Tensor w_all, int reps) {
  cu(xl, torch::kBFloat16), cu(ids_all, torch::kInt32), cu(w_all, torch::kFloat32);
  const int T = int(xl.size(0)), nr = int(ids_all.size(0));
  auto yl = torch::empty({T, kLatent}, xl.options());
  return moe_test_graph_ms(g_w, g_s, P<bf16>(xl), ids_all.data_ptr<int>(), w_all.data_ptr<float>(), T, nr, reps,
                           reinterpret_cast<bf16*>(yl.data_ptr()));
}

// P2616: the router as a common BF16 linear (host bf16 [512, 3072]), copies as Engine::lin (P013 / P098)
Lin g_rlin;
bool g_rlin_set = false;
void set_router_lin(torch::Tensor w) {
  TORCH_CHECK(!w.is_cuda() && w.is_contiguous() && w.scalar_type() == torch::kBFloat16 && w.size(0) == kExperts &&
              w.size(1) == kHidden);
  if (g_rlin_set) lin_free(g_rlin);
  const int pack12 = !patch::on(patch::lin_pack12) ? kPack12None : patch::on(patch::lin12_prefill) ? kPack12Only : kPack12Both;
  g_rlin = lin_make(WMat::BF16, kExperts, kHidden, reinterpret_cast<const uint8_t*>(w.data_ptr()), nullptr, 0, pack12);
  g_rlin_set = true;
  g_w.rlin = &g_rlin;
}

void set_patch(const std::string& name, bool on) { patch::set(name, on); }
#ifdef HY41_MOE_KO_BIND
// (moeko.cpp) KO 16's item trace: int64 [2, 64 CTAs, 512, 4] (kind, tile, start, end ns); clear: zeroed after the copy
torch::Tensor trace(bool clear) {
  auto t = torch::empty({2, 64, 512, 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  moe_test_trace(g_s, reinterpret_cast<unsigned long long*>(t.data_ptr()), clear, cur());
  return t;
}
#endif
void poison() { moe_scratch_poison(g_s, cur()); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack", &pack);
  m.def("set_layer", &set_layer);
  m.def("scratch", &scratch);
  m.def("route", &route);
  m.def("route_f16", &route_f16);
  m.def("logits", &logits);
  m.def("experts", &experts);
  m.def("silu", &silu);
  m.def("act", &act);
  m.def("ref", &ref);
  m.def("set_patch", &set_patch);
  m.def("poison", &poison);
  m.def("prof", &prof);
  m.def("inter", &inter);
  m.def("set_router_lin", &set_router_lin);
  m.def("graph_ms", &graph_ms);
#ifdef HY41_MOE_KO_BIND
  m.def("trace", &trace);
#endif
}
