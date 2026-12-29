// kvb12.cpp — tests/test_kvb12.py: P2023 (W_UK) / P2060 (W_UV) 12-bit kv_b copies against the bf16 base kernels
// (attn_q_absorb, attn_out, attn_out_merge) on caller-owned tensors, each on the current stream (capturable).
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <string>

#include "kernels/attn/attn.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {
template <typename T>
T* ptr(int64_t p) { return reinterpret_cast<T*>(p); }
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
std::vector<AttnWkvb> W;  // packed layers (index = handle)
void* dalloc(void*, size_t n) {
  void* p = nullptr;
  cudaMalloc(&p, n);
  return p;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  m.def("dec_step", [](bool on) { attn_dec_step(on); });
  // host kv_b (BF16 bits, [32·448, 512] contiguous, CPU tensor) + the device absorbed bf16 arrays (uk [32][512][192],
  // uv [32][256][512]); uv0 / uvn: the W_UV heads a layer keeps → handle, or −1 when the 12-bit copies are not built
  m.def("pack", [](torch::Tensor kvb, int64_t uk, int64_t uv, int uv0, int uvn) {
    AttnWkvb w;
    w.uk_hi = ptr<const bf16>(uk), w.heads = 32;
    w.uv_hi = ptr<const bf16>(uv) + size_t(uv0) * kVDim * kKvLora;
    if (!attn_wkvb_pack12_bf16(reinterpret_cast<const uint16_t*>(kvb.data_ptr()), 32, true, uv0, uvn, w, dalloc, nullptr))
      return -1;
    W.push_back(w);
    return int(W.size()) - 1;
  });
  m.def("absorb", [](int hd, int64_t q, int64_t rows, int M, double theta, int64_t q576) {
    attn_q_absorb(ptr<const bf16>(q), W[hd], ptr<const AttnRow>(rows), M, float(theta), ptr<bf16>(q576), cur());
  });
  m.def("out", [](int hd, int H, int64_t o, int64_t gate, int M, int64_t y) {
    AttnWkvb w = W[hd];
    w.heads = H;
    attn_out(ptr<const bf16>(o), w, ptr<const bf16>(gate), H * kVDim, M, ptr<bf16>(y), H * kVDim, cur());
  });
  m.def("out_merge", [](int hd, int64_t pa, int64_t pb, int64_t sink, int64_t gate, int M, int64_t y) {
    AttnWkvb w = W[hd];
    w.heads = 16;
    attn_out_merge(ptr<const float>(pa), ptr<const float>(pb), ptr<const float>(sink), w, ptr<const bf16>(gate),
                   16 * kVDim, M, ptr<bf16>(y), 16 * kVDim, cur());
  });
}
