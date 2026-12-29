// mmab.cpp — tests/bench_mma.py: launches of tests/bind/mmab_k.cu's k_bench on the current stream.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace PLUS_NS {
namespace mmab {
void launch(int mode, int c, int ctas, int threads, int iters, float* out, cudaStream_t s);
}
}  // namespace PLUS_NS

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bench", [](int mode, int c, int ctas, int threads, int iters, int64_t out) {
    PLUS_NS::mmab::launch(mode, c, ctas, threads, iters, reinterpret_cast<float*>(out),
                          c10::cuda::getCurrentCUDAStream().stream());
  });
}
