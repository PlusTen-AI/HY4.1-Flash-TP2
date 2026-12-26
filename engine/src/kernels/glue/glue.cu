// glue.cu — Hy4.1's (from HY4) own glue kernels (contract: glue.h).
#include <algorithm>

#include "core/log.h"
#include "kernels/glue/glue.h"

namespace hy41 {
namespace {

__global__ void k_dfly_lists(const int* __restrict__ sel, int nsel, int layer, const int* __restrict__ slot,
                             const int* __restrict__ anchor, int* list, int ld) {
  const int b = blockIdx.x / kDflyBlock, j = blockIdx.x % kDflyBlock;
  const int* s = sel + (size_t(slot[b]) * nsel + layer) * kIdxTop;
  int* d = list + size_t(blockIdx.x) * ld;
  for (int i = threadIdx.x; i < ld; i += blockDim.x) {
    int v = -1;
    if (i < kIdxTop) v = s[i];
    else if (i - kIdxTop <= j) v = anchor[b] + (i - kIdxTop);
    d[i] = v;
  }
}

__global__ void k_add_round(const bf16* __restrict__ a, const float* __restrict__ b, size_t n, bf16* __restrict__ out) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a[i]), b[i]));
}
__global__ void k_bias_round(const float* __restrict__ y, const bf16* __restrict__ bias, size_t total, int n,
                             bf16* __restrict__ out) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn(bias ? __fadd_rn(y[i], __bfloat162float(bias[i % n])) : y[i]);
}
unsigned grid_of(size_t n) { return unsigned(std::min<size_t>((n + 255) / 256, 4096)); }

}  // namespace

void add_round(const bf16* a, const float* b, size_t n, bf16* out, cudaStream_t s) {
  if (!n) return;
  k_add_round<<<grid_of(n), 256, 0, s>>>(a, b, n, out);
}
void bias_round(const float* y, const bf16* bias, int M, int n, bf16* out, cudaStream_t s) {
  const size_t t = size_t(M) * n;
  if (!t) return;
  k_bias_round<<<grid_of(t), 256, 0, s>>>(y, bias, t, n, out);
}

void dfly_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int* list, int ld,
                cudaStream_t s) {
  if (B <= 0) return;
  if (ld < kIdxTop + kDflyBlock) qlog::fail("misc", "dfly_lists: width %d", ld);
  k_dfly_lists<<<B * kDflyBlock, 256, 0, s>>>(sel, nsel, layer, slot, anchor, list, ld);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace hy41
