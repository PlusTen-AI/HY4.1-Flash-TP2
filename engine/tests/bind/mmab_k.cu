// mmab_k.cu — tests/bench_mma.py's kernels: the decode attention core's inner patterns alone on every SM (no global
// memory in the loop), to know what one SM sustains — m16n8k16 bf16 MMAs from registers (C chains a warp), the same fed
// by ldmatrix.x4 from shared memory (the score chain's form), ldmatrix.x4 alone, and ldmatrix.x2.trans + MMA (P·V's).
#include <cuda_bf16.h>
#include <cstdint>

#include "kernels/latent/dev.cuh"

namespace PLUS_NS {
namespace mmab {
using latent::ldsm_x2_t;
using latent::ldsm_x4;
using latent::mma_bf16;

constexpr int kRows = 32, kRS = 584;  // a 32-key smem tile of key rows (bf16, the core's padded stride)

// MODE 0: MMAs from registers; 1: ldmatrix.x4 + MMA (A from smem, B in registers); 2: ldmatrix.x4 only; 3: per MMA an
// ldmatrix.x2.trans B (A in registers, P·V's form). C independent accumulators a warp, iters steps of C MMAs.
template <int MODE, int C>
__global__ void k_bench(int iters, float* out) {
  __shared__ __align__(16) __nv_bfloat16 k[kRows][kRS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < kRows * kRS; i += blockDim.x) (&k[0][0])[i] = __float2bfloat16(float((i * 7) & 15) * 0.0625f);
  __syncthreads();
  float acc[C][4];
#pragma unroll
  for (int c = 0; c < C; c++) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0.f;
  uint32_t a0 = 0x3c003c00u + lane, a1 = a0, a2 = a0, a3 = a0, b0 = 0x3c003c00u, b1 = b0;
  uint32_t x = 0;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int c = 0; c < C; c++) {
      const int row = (16 * ((c + warp) & 3) + (lane & 15)) & (kRows - 1);
      const int col = (16 * ((it + c) % 36) + (lane >> 4) * 8);
      if constexpr (MODE == 0) {
        mma_bf16(acc[c], a0, a1, a2, a3, b0, b1);
      } else if constexpr (MODE == 1) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4(r0, r1, r2, r3, &k[row][col]);
        mma_bf16(acc[c], r0, r1, r2, r3, b0, b1);
      } else if constexpr (MODE == 2) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4(r0, r1, r2, r3, &k[row][col]);
        x ^= r0 ^ r1 ^ r2 ^ r3;
      } else {
        uint32_t q0, q1;
        ldsm_x2_t(q0, q1, &k[(16 * (c & 1) + (lane & 15)) & (kRows - 1)][(64 * (warp & 7) + 8 * ((it + c) & 7))]);
        mma_bf16(acc[c], a0, a1, a2, a3, q0, q1);
      }
    }
  }
  float s = float(x & 1);
#pragma unroll
  for (int c = 0; c < C; c++) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
  if (s == 1234.5f) out[blockIdx.x * blockDim.x + tid] = s;  // keep the work
}

template <int MODE, int C>
void run(int ctas, int threads, int iters, float* out, cudaStream_t s) {
  k_bench<MODE, C><<<ctas, threads, 0, s>>>(iters, out);
}
template <int MODE>
void run_c(int c, int ctas, int threads, int iters, float* out, cudaStream_t s) {
  if (c == 1) run<MODE, 1>(ctas, threads, iters, out, s);
  else if (c == 2) run<MODE, 2>(ctas, threads, iters, out, s);
  else if (c == 4) run<MODE, 4>(ctas, threads, iters, out, s);
  else run<MODE, 8>(ctas, threads, iters, out, s);
}
void launch(int mode, int c, int ctas, int threads, int iters, float* out, cudaStream_t s) {
  if (mode == 0) run_c<0>(c, ctas, threads, iters, out, s);
  else if (mode == 1) run_c<1>(c, ctas, threads, iters, out, s);
  else if (mode == 2) run_c<2>(c, ctas, threads, iters, out, s);
  else run_c<3>(c, ctas, threads, iters, out, s);
}
}  // namespace mmab
}  // namespace PLUS_NS
