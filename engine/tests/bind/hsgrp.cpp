// hsgrp.cpp — tests/test_hs_pairs.py: P4803's head-split core (attn_core_hs) with P4898's item table (pairs of positions
// 2j, 2j + 1), the per-row form (P4968) and the three-row union, on caller-owned tensors (device pointers as ints).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <string>

#include "kernels/attn/attn.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {
template <typename T>
T* ptr(int64_t p) { return reinterpret_cast<T*>(p); }
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  // items 0: no table (P4968 / the three-row union by the patches); else [nitems][2] int32 call-relative rows
  m.def("core_hs", [](int64_t q, int64_t sink, int64_t list, int ld, int64_t krow, int kp0, int64_t peer, int64_t rows,
                      int M, int64_t kv, int64_t crows, int rank, int64_t o, int64_t ws, int64_t items, int nitems) {
    AttnCache c;
    c.kv = ptr<bf16>(kv), c.rows = crows, c.ring = 0, c.split = 2, c.rank = rank;
    attn_core_hs(ptr<const bf16>(q), 32, 16 * rank, ptr<const float>(sink), ptr<const int>(list), ld,
                 ptr<const bf16>(krow), kp0, ptr<const bf16>(peer), ptr<const AttnRow>(rows), M, c, ptr<bf16>(o),
                 ptr<int>(ws), cur(), false, nullptr, ptr<const int>(items), nitems);
  });
  m.def("hs_ws", [](int M) { return (int64_t)attn_core_hs_ws(M); });
}
