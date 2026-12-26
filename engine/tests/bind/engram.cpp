// Test binding for kernels/engram (engram.h): embedding, table load (both forms) + its stored rows, lookup, gated
// update (BF16 weights and HY4's fp16 instance) on torch tensors, and a CPU fmaf (tests/test_engram.py).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

#include "kernels/engram/engram.h"

namespace {
using hy41::bf16;
std::vector<hy41::EngramTable> g_tab;
std::vector<hy41::EngramGate> g_gate;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
bf16* B(const torch::Tensor& t) { return reinterpret_cast<bf16*>(t.data_ptr()); }
half* H(const torch::Tensor& t) { return reinterpret_cast<half*>(t.data_ptr()); }
const uint16_t* U(const torch::Tensor& t) { return reinterpret_cast<const uint16_t*>(t.data_ptr()); }
torch::Tensor cpu(torch::Tensor t) { return t.cpu().contiguous(); }

// table bf16 cuda [V, 3072]; ids int32 cuda [T] → R [T, 4, 3072]
torch::Tensor embed(torch::Tensor table, torch::Tensor ids) {
  const int T = int(ids.numel());
  auto R = torch::empty({T, 4, hy41::kHidden}, table.options());
  hy41::embed(B(table), ids.data_ptr<int>(), T, B(R), cur());
  return R;
}

int table_load(const std::string& path, int64_t data_off, int64_t row0, int64_t row1, int form) {
  g_tab.push_back(hy41::engram_table_load(path, uint64_t(data_off), row0, row1, form));
  return int(g_tab.size()) - 1;
}
// row0, row1, load seconds, O_DIRECT used, form
std::vector<double> table_info(int h) {
  const auto& t = g_tab.at(h);
  return {double(t.row0), double(t.row1), t.load_s, t.direct ? 1.0 : 0.0, double(t.form)};
}
// copies of the stored rows: form bf16 → [rows bf16 [n, 96]]; form fp8 → [q uint8 [n, 96], s bf16 [n]]
std::vector<torch::Tensor> table_data(int h) {
  const auto& t = g_tab.at(h);
  const int64_t n = t.row1 - t.row0;
  cudaDeviceSynchronize();
  auto o = torch::TensorOptions().device(torch::kCUDA);
  if (t.form == hy41::kEngramBf16)
    return {torch::from_blob(const_cast<void*>(t.rows), {n, hy41::kEngramDim}, o.dtype(torch::kBFloat16)).clone()};
  return {torch::from_blob(const_cast<void*>(t.rows), {n, hy41::kEngramDim}, o.dtype(torch::kUInt8)).clone(),
          torch::from_blob(const_cast<bf16*>(t.scale), {n}, o.dtype(torch::kBFloat16)).clone()};
}
void table_free(int h) { hy41::engram_table_free(g_tab.at(h)); }
void piece_rows(int64_t rows) { hy41::engram_table_piece_rows(rows); }

// head_norm bf16 cuda [8, 96] (this rank's heads); hashes int32 cuda [T, 16] → X [T, 768]
torch::Tensor lookup(int h, torch::Tensor head_norm, torch::Tensor hashes, int rank) {
  const int T = int(hashes.size(0));
  auto X = torch::empty({T, hy41::kEngramRankK}, hashes.options().dtype(torch::kBFloat16));
  hy41::engram_lookup(g_tab.at(h), B(head_norm), hashes.data_ptr<int>(), rank, T, B(X), cur());
  return X;
}

// nk, nq, bs [4, 3072], gamma [3072]: bf16 bits (any device)
int gate_make(torch::Tensor nk, torch::Tensor nq, torch::Tensor bs, torch::Tensor gamma) {
  nk = cpu(nk), nq = cpu(nq), bs = cpu(bs), gamma = cpu(gamma);
  g_gate.push_back(hy41::engram_gate_make(U(nk), U(nq), U(bs), U(gamma)));
  return int(g_gate.size()) - 1;
}
void update(int h, torch::Tensor R, torch::Tensor P, torch::Tensor hashes) {
  hy41::engram_update(g_gate.at(h), B(R), B(P), hashes.data_ptr<int>(), int(R.size(0)), cur());
}
// P2802: the iHC post step (y bf16 [T, 3072], post fp32 [T, 4]) folded into the update
void update_post(int h, torch::Tensor R, torch::Tensor P, torch::Tensor hashes, torch::Tensor y, torch::Tensor post) {
  hy41::engram_update_post(g_gate.at(h), B(R), B(P), hashes.data_ptr<int>(), B(y), post.data_ptr<float>(),
                           int(R.size(0)), cur());
}
// nk, nq, bs fp16 cuda [4, 3072]; gamma bf16 cuda [3072]
void update_fp16(torch::Tensor nk, torch::Tensor nq, torch::Tensor bs, torch::Tensor gamma, torch::Tensor R,
                 torch::Tensor P, torch::Tensor hashes) {
  hy41::engram_update_fp16(H(nk), H(nq), H(bs), B(gamma), B(R), B(P), hashes.data_ptr<int>(), int(R.size(0)), cur());
}

// fmaf(x, y, z) elementwise on fp32 tensors (CPU, correctly rounded) → same device as x
torch::Tensor engram_test_fma(torch::Tensor x, torch::Tensor y, torch::Tensor z) {
  auto a = cpu(x.to(torch::kFloat32)), b = cpu(y.to(torch::kFloat32)), c = cpu(z.to(torch::kFloat32));
  auto o = torch::empty_like(a);
  const float *pa = a.data_ptr<float>(), *pb = b.data_ptr<float>(), *pc = c.data_ptr<float>();
  float* po = o.data_ptr<float>();
  for (int64_t i = 0, n = a.numel(); i < n; i++) po[i] = std::fmaf(pa[i], pb[i], pc[i]);
  return o.to(x.device());
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("embed", &embed);
  m.def("table_load", &table_load);
  m.def("table_info", &table_info);
  m.def("table_data", &table_data);
  m.def("table_free", &table_free);
  m.def("piece_rows", &piece_rows);
  m.def("lookup", &lookup);
  m.def("gate_make", &gate_make);
  m.def("update", &update);
  m.def("update_fp16", &update_fp16);
  m.def("update_post", &update_post);
  m.def("fma", &engram_test_fma);
}
