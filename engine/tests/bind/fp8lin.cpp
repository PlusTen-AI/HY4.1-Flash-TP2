// Test binding for the prefill FP8-linear pieces around the format GEMM (tests/test_fp8lin.py): kernels/attn's absorb
// (W_UK, q_b's consumer) and W_UV · gate (o_proj's producer: attn_out, and P4780's attn_out_q with o_proj's e8b
// activation in its store).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <vector>

#include "kernels/attn/attn.h"
#include "kernels/gemm/gemm.h"
#include "kernels/moe/moe.h"
#include "model/patches.h"

namespace {
using namespace hy41;
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
const T* P(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
void cu(const torch::Tensor& t, torch::ScalarType d) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == d, "a contiguous cuda tensor of the right dtype");
}
AttnWkvb wkvb(const bf16* uk, const bf16* uv, int H) {
  AttnWkvb w;
  w.uk_hi = uk, w.uv_hi = uv, w.heads = H;
  return w;
}

// q bf16 [M, H·256], uk bf16 [H, 512, 192], rows int32 [M, 5] (AttnRow) → q576 bf16 [M, H·576]
torch::Tensor absorb(torch::Tensor q, torch::Tensor uk, torch::Tensor rows, double theta) {
  cu(q, torch::kBFloat16), cu(uk, torch::kBFloat16), cu(rows, torch::kInt32);
  const int M = int(q.size(0)), H = int(uk.size(0));
  auto out = torch::empty({M, int64_t(H) * kKvRow}, q.options());
  attn_q_absorb(P<bf16>(q), wkvb(P<bf16>(uk), nullptr, H), reinterpret_cast<const AttnRow*>(rows.data_ptr()), M,
                float(theta), reinterpret_cast<bf16*>(out.data_ptr()), cur());
  return out;
}
// o bf16 [M, H·512], uv bf16 [H, 256, 512], gate bf16 [M, H·256] → y bf16 [M, H·256]
torch::Tensor out(torch::Tensor o, torch::Tensor uv, torch::Tensor gate) {
  cu(o, torch::kBFloat16), cu(uv, torch::kBFloat16), cu(gate, torch::kBFloat16);
  const int M = int(o.size(0)), H = int(uv.size(0));
  auto y = torch::empty({M, int64_t(H) * kVDim}, o.options());
  attn_out(P<bf16>(o), wkvb(nullptr, P<bf16>(uv), H), P<bf16>(gate), H * kVDim, M, reinterpret_cast<bf16*>(y.data_ptr()),
           H * kVDim, cur());
  return y;
}
// the same → (q uint8 [M, H·256], qs uint8 [M, H·2]) (P4780; every byte 0xFF before the call)
std::vector<torch::Tensor> out_q(torch::Tensor o, torch::Tensor uv, torch::Tensor gate) {
  cu(o, torch::kBFloat16), cu(uv, torch::kBFloat16), cu(gate, torch::kBFloat16);
  const int M = int(o.size(0)), H = int(uv.size(0)), ld = H * kVDim;
  auto q = torch::full({M, int64_t(ld)}, 255, o.options().dtype(torch::kUInt8));
  auto qs = torch::full({M, int64_t(ld / 128)}, 255, o.options().dtype(torch::kUInt8));
  attn_out_q(P<bf16>(o), wkvb(nullptr, P<bf16>(uv), H), P<bf16>(gate), ld, M, q.data_ptr<uint8_t>(), ld,
             qs.data_ptr<uint8_t>(), cur());
  return {q, qs};
}
// attn_prep's c_q path (P4781): qkv bf16 [M, 1600], wq bf16 [1024], wkv bf16 [512], rows int32 [M, 5] →
// (cq_out of attn_prep, cq_out of attn_prep_e8, its q uint8 [M, 1024], qs uint8 [M, 8]) — no cache, no krow
std::vector<torch::Tensor> prep_e8(torch::Tensor qkv, torch::Tensor wq, torch::Tensor wkv, torch::Tensor rows) {
  cu(qkv, torch::kBFloat16), cu(wq, torch::kBFloat16), cu(wkv, torch::kBFloat16), cu(rows, torch::kInt32);
  const int M = int(qkv.size(0)), ld = int(qkv.size(1));
  auto c0 = torch::empty({M, int64_t(kQLora)}, qkv.options()), c1 = torch::empty({M, int64_t(kQLora)}, qkv.options());
  auto q = torch::full({M, int64_t(kQLora)}, 255, qkv.options().dtype(torch::kUInt8));
  auto qs = torch::full({M, int64_t(kQLora / 128)}, 255, qkv.options().dtype(torch::kUInt8));
  const AttnRow* rw = reinterpret_cast<const AttnRow*>(rows.data_ptr());
  AttnCache c{};
  attn_prep(P<bf16>(qkv), ld, P<bf16>(wq), reinterpret_cast<bf16*>(c0.data_ptr()), kQLora, P<bf16>(qkv) + kQLora, ld,
            P<bf16>(wkv), rw, M, 1e4f, c, nullptr, cur());
  attn_prep_e8(P<bf16>(qkv), ld, P<bf16>(wq), reinterpret_cast<bf16*>(c1.data_ptr()), kQLora, P<bf16>(qkv) + kQLora, ld,
               P<bf16>(wkv), rw, M, 1e4f, c, nullptr, q.data_ptr<uint8_t>(), kQLora, qs.data_ptr<uint8_t>(), cur());
  return {c0, c1, q, qs};
}
void set_patch(const std::string& name, bool on) { patch::set(name, on); }

// ms a call: `iters` back-to-back calls between two events (outputs allocated once). what: 0 absorb (a = q, b = uk,
// c = rows), 1 attn_out (a = o, b = uv, c = gate), 2 attn_out_q (the same)
double bench(int what, torch::Tensor a, torch::Tensor b, torch::Tensor c, double theta, int iters, bool cold) {
  const int M = int(a.size(0)), H = int(b.size(0));
  auto st = cur();
  // cold: copies of the weight (b) rotated, ≥ 256 MB of them (a decode step reads it from DRAM)
  const int nc = cold ? int(std::max<int64_t>(1, (int64_t(256) << 20) / (b.numel() * 2) + 1)) : 1;
  std::vector<torch::Tensor> bw;
  for (int i = 0; i < nc; i++) bw.push_back(i ? b.clone() : b);
  int it = 0;
  torch::Tensor y, q, qs;
  if (what == 0) y = torch::empty({M, int64_t(H) * kKvRow}, a.options());
  else if (what == 1) y = torch::empty({M, int64_t(H) * kVDim}, a.options());
  else q = torch::empty({M, int64_t(H) * kVDim}, a.options().dtype(torch::kUInt8)),
       qs = torch::empty({M, int64_t(H) * 2}, a.options().dtype(torch::kUInt8));
  auto one = [&]() {
    const torch::Tensor& b = bw[it++ % nc];
    if (what == 0)
      attn_q_absorb(P<bf16>(a), wkvb(P<bf16>(b), nullptr, H), reinterpret_cast<const AttnRow*>(c.data_ptr()), M,
                    float(theta), reinterpret_cast<bf16*>(y.data_ptr()), st);
    else if (what == 1)
      attn_out(P<bf16>(a), wkvb(nullptr, P<bf16>(b), H), P<bf16>(c), H * kVDim, M, reinterpret_cast<bf16*>(y.data_ptr()),
               H * kVDim, st);
    else
      attn_out_q(P<bf16>(a), wkvb(nullptr, P<bf16>(b), H), P<bf16>(c), H * kVDim, M, q.data_ptr<uint8_t>(), H * kVDim,
                 qs.data_ptr<uint8_t>(), st);
  };
  for (int i = 0; i < 3; i++) one();
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one();
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}

// the router (kernels/moe moe_route, the patches as set): wr bf16 [512, 3072] copies rotated (cold: ≥ 256 MB of them),
// bias fp32 [512], x bf16 [T, 3072] → ms a call (route = logits + top-k); also returns nothing else
MoeScratch* g_ms = nullptr;
double bench_route(torch::Tensor wr, torch::Tensor bias, torch::Tensor x, int iters, bool cold) {
  cu(wr, torch::kBFloat16), cu(bias, torch::kFloat32), cu(x, torch::kBFloat16);
  const int T = int(x.size(0));
  if (!g_ms) g_ms = moe_scratch(8192);
  auto st = cur();
  const int nc = cold ? 96 : 1;  // 96 × 3 MiB
  std::vector<torch::Tensor> cp;
  for (int i = 0; i < nc; i++) cp.push_back(i ? wr.clone() : wr);
  auto ids = torch::empty({T, kTopK}, x.options().dtype(torch::kInt32));
  auto w = torch::empty({T, kTopK}, x.options().dtype(torch::kFloat32));
  auto one = [&](int i) {
    MoeW W;
    W.router = P<bf16>(cp[i % nc]), W.bias = P<float>(bias);
    moe_route(W, g_ms, P<bf16>(x), T, ids.data_ptr<int>(), w.data_ptr<float>(), st);
  };
  for (int i = 0; i < 3; i++) one(i);
  cudaEvent_t e0, e1;
  C10_CUDA_CHECK(cudaEventCreate(&e0));
  C10_CUDA_CHECK(cudaEventCreate(&e1));
  C10_CUDA_CHECK(cudaStreamSynchronize(st));
  C10_CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < iters; i++) one(i + 3);
  C10_CUDA_CHECK(cudaEventRecord(e1, st));
  C10_CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0;
  C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0), cudaEventDestroy(e1);
  return ms / iters;
}
// the router's outputs (ids int32 [T, 16], w fp32 [T, 16], logits fp32 [T, 512]) for bit compares
std::vector<torch::Tensor> route(torch::Tensor wr, torch::Tensor bias, torch::Tensor x) {
  cu(wr, torch::kBFloat16), cu(bias, torch::kFloat32), cu(x, torch::kBFloat16);
  const int T = int(x.size(0));
  if (!g_ms) g_ms = moe_scratch(8192);
  auto ids = torch::full({T, kTopK}, -1, x.options().dtype(torch::kInt32));
  auto w = torch::full({T, kTopK}, -1.f, x.options().dtype(torch::kFloat32));
  MoeW W;
  W.router = P<bf16>(wr), W.bias = P<float>(bias);
  moe_route(W, g_ms, P<bf16>(x), T, ids.data_ptr<int>(), w.data_ptr<float>(), cur());
  auto l = torch::empty({T, kExperts}, x.options().dtype(torch::kFloat32));
  C10_CUDA_CHECK(cudaMemcpyAsync(l.data_ptr(), moe_logits(g_ms), size_t(T) * kExperts * 4, cudaMemcpyDeviceToDevice, cur()));
  return {ids, w, l};
}


// P4781 q_fuse: the q op of a prompt chunk — mode 0 today's (q_b through the model's format GEMM build on bf16 cq:
// its act quant + GEMM into q, then attn_q_absorb), 1 the fused form (gemm_act_quant(kGemmFp8e8) + attn_q_fused).
// w uint8 [8192, 1024] (cpu e4m3), s fp32 [64, 8] (cpu powers of two; made once), x bf16 [M, 1024], uk bf16
// [32, 512, 192], rows int32 [M, 5] → (q576 bf16 [M, 32·576] with every byte 0xFF before the call, ms a call over
// `iters` back-to-back calls; 0: not timed). Mode 2: the fused form with the act quant once before the timing (the ms of
// attn_q_fused alone); h0 / nh (P4891 q_hs): the fused forms' head range (nh 0: all)
GemmLin g_qb;
GemmWs g_ws;
std::vector<torch::Tensor> qfuse(torch::Tensor w, torch::Tensor sc, torch::Tensor x, torch::Tensor uk, torch::Tensor rows,
                                 int mode, int iters, int h0, int nh) {
  cu(x, torch::kBFloat16), cu(uk, torch::kBFloat16), cu(rows, torch::kInt32);
  const int M = int(x.size(0)), H = int(uk.size(0)), k = int(x.size(1));
  if (!g_qb.w) {
    w = w.contiguous(), sc = sc.contiguous();
    g_qb = gemm_make(kGemmFp8e8, int(w.size(0)), int(w.size(1)), w.data_ptr<uint8_t>(), {sc.data_ptr()}, {int(w.size(0))},
                     0, 0);
    g_ws = gemm_ws_alloc(8192, 8192, 0, gemm_ws_part(g_qb, 8192));
  }
  TORCH_CHECK(g_qb.n == H * kQkDim && g_qb.k == k && g_qb.split == 1, "q_b shape");
  auto st = cur();
  auto q = torch::empty({M, int64_t(g_qb.n)}, x.options());
  auto q576 = torch::full({M, int64_t(H) * kKvRow}, -1, x.options().dtype(torch::kInt16)).view(torch::kBFloat16);
  const AttnWkvb wk = wkvb(P<bf16>(uk), nullptr, H);
  const AttnRow* rw = reinterpret_cast<const AttnRow*>(rows.data_ptr());
  bf16* y = reinterpret_cast<bf16*>(q576.data_ptr());
  auto one = [&]() {
    if (mode == 0) {
      GemmOut o;
      o.L = &g_qb, o.y = q.data_ptr(), o.ldy = g_qb.n, o.epi = kEpiBf16;
      GemmAct a;
      a.x = P<bf16>(x), a.ldx = k;
      gemm(kGemmPrefill, o, a, M, g_ws, st);
      attn_q_absorb(reinterpret_cast<const bf16*>(q.data_ptr()), wk, rw, M, 1e4f, y, st);
    } else {
      if (mode == 1) gemm_act_quant(kGemmFp8e8, P<bf16>(x), k, M, k, g_ws.q, k, g_ws.qs, st);
      attn_q_fused(g_qb.w, g_qb.s, g_ws.q, static_cast<const uint8_t*>(g_ws.qs), k, M, wk, rw, 1e4f, y, st, h0, nh);
    }
  };
  if (mode == 2) gemm_act_quant(kGemmFp8e8, P<bf16>(x), k, M, k, g_ws.q, k, g_ws.qs, st);
  one();
  double ms = 0;
  if (iters > 0) {
    for (int i = 0; i < 2; i++) one();
    cudaEvent_t e0, e1;
    C10_CUDA_CHECK(cudaEventCreate(&e0));
    C10_CUDA_CHECK(cudaEventCreate(&e1));
    C10_CUDA_CHECK(cudaStreamSynchronize(st));
    C10_CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; i++) one();
    C10_CUDA_CHECK(cudaEventRecord(e1, st));
    C10_CUDA_CHECK(cudaEventSynchronize(e1));
    float f = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&f, e0, e1));
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    ms = f / iters;
  }
  return {q576, torch::tensor({ms})};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("absorb", &absorb);
  m.def("out", &out);
  m.def("out_q", &out_q);
  m.def("set_patch", &set_patch);
  m.def("bench", &bench);
  m.def("bench_route", &bench_route);
  m.def("route", &route);
  m.def("qfuse", &qfuse, py::arg("w"), py::arg("sc"), py::arg("x"), py::arg("uk"), py::arg("rows"), py::arg("mode"),
        py::arg("iters"), py::arg("h0") = 0, py::arg("nh") = 0);
  m.def("prep_e8", &prep_e8);
}
