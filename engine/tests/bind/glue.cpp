// Binding of kernels/glue's two epilogues (add_round, bias_round) for tests/test_glue.py.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "kernels/glue/glue.h"

namespace {
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
torch::Tensor add_round(torch::Tensor a, torch::Tensor b) {  // a bf16 [n], b fp32 [n] → bf16 [n]
  auto out = torch::empty_like(a);
  hy41::add_round(reinterpret_cast<const hy41::bf16*>(a.data_ptr()), b.data_ptr<float>(), size_t(a.numel()),
                  reinterpret_cast<hy41::bf16*>(out.data_ptr()), cur());
  return out;
}
torch::Tensor bias_round(torch::Tensor y, c10::optional<torch::Tensor> bias) {  // y fp32 [M, n], bias bf16 [n] → bf16
  auto out = torch::empty(y.sizes(), y.options().dtype(torch::kBFloat16));
  hy41::bias_round(y.data_ptr<float>(), bias ? reinterpret_cast<const hy41::bf16*>(bias->data_ptr()) : nullptr,
                   int(y.size(0)), int(y.size(1)), reinterpret_cast<hy41::bf16*>(out.data_ptr()), cur());
  return out;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_round", &add_round);
  m.def("bias_round", &bias_round, py::arg("y"), py::arg("bias") = py::none());
}
