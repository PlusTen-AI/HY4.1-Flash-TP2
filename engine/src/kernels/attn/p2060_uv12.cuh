// p2060_uv12.cuh — P2060 attn_uv12: attn_out (base: attn.cu k_bmm<MT, 1>) and attn_out_merge (P2041, base k_out_mg)
// read a lossless 12-bit copy of W_UV (kv_b_proj's value rows, BF16: P013's value code in p291's tile blocks, built by
// attn_wkvb_pack12_bf16) instead of the bf16 copy. Included by attn.cu after p291_kvb12.cuh (its unpack8 / bulk-copy
// helpers) and after k_out_mg (Fold, fold_ml, final_ml, fold_o, final_o).
//
// A CTA = (head h, 32 rows of W_UV's 256 = half a p291 64-row tile, MT token rows): every k64 block of its half-tile
// (the tile block's lo bytes of rows r … r + 31 = 2 KiB, their nibble words = 1 KiB) requested at once by bulk copies
// (8 blocks = 24 KiB in flight, before griddepcontrol.wait: weights are constants), each rebuilt to the exact bf16
// operand (unpack8, then the tile's exceptions of these rows) in shared memory. Warp w computes rows 8w … 8w + 7 of the
// 32 (one n8 MMA tile; the base's warp computes 16 rows as two n8 tiles): every output element's MMA chain is the base's
// — the same A fragments (ldmatrix of the same [token][k] tile), the same B values, the same k16 steps in the same
// order from 0 — and the same epilogue (bf16(bf16(acc) · sigmoid(gate))): every output the base's, bitwise, for every M.
// AL 0: A = the bf16 o rows (k_bmm's loads); AL 1: A = k_merge2's output folded in the loads (k_out_mg's code).
#pragma once

namespace p2060 {

constexpr int kRows = 32;                 // W_UV rows a CTA
constexpr int kKs = kKvLora / 64;         // k64 blocks (8)
constexpr int kLo = kRows * 64;           // lo bytes of a half-tile block
constexpr int kNb = kRows * 8 * 4;        // nibble bytes of a half-tile block
constexpr int kStg = kLo + kNb;           // 3 KiB

template <int MT, int AL, bool PDL>
__global__ void __launch_bounds__(128) k_uv12(const bf16* x, long xm, const float* pa, const float* pb,
                                              const float* sink, AttnW12 w, int M, bf16* y, long ym, const bf16* gate,
                                              long gm) {
  constexpr int N = kVDim, K = kKvLora, NH = 16;
  const int h = blockIdx.x, m0 = blockIdx.z * MT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int half = blockIdx.y & 1, tile = h * (N / 64) + (blockIdx.y >> 1), n0 = blockIdx.y * kRows;
  __shared__ __align__(128) uint8_t stg[kKs][kStg];
  __shared__ __align__(16) bf16 sa[MT][72];
  __shared__ __align__(16) bf16 sb[kRows][72];
  __shared__ uint32_t sx[p291::kMaxExc];
  __shared__ alignas(8) uint64_t bar[kKs];
  __shared__ latent::Fold fd[AL ? 2 : 1][AL ? MT : 1];
  __shared__ float fin[AL ? 2 : 1][AL ? MT : 1];
  if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;\n" :::);
  const uint8_t* src = w.lo + (size_t)tile * kKs * p291::kBlk;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < kKs; i++) p291::bar_init(&bar[i]);
#pragma unroll
    for (int i = 0; i < kKs; i++) {
      p291::bar_expect(&bar[i], kStg);
      p291::bulk_g2s(stg[i], src + (size_t)i * p291::kBlk + half * kLo, kLo, &bar[i]);
      p291::bulk_g2s(stg[i] + kLo, src + (size_t)i * p291::kBlk + 4096 + half * kNb, kNb, &bar[i]);
    }
  }
  const int x0 = int(w.xo[tile]), nx = int(w.xo[tile + 1]) - x0;
  if (tid < nx) sx[tid] = w.xe[x0 + tid];
  uint32_t bb[2];
#pragma unroll
  for (int j = 0; j < 2; j++) bb[j] = uint32_t(__ldg(w.base + (size_t)h * N + n0 + ((tid + 128 * j) >> 3))) * 0x01010101u;
  if constexpr (PDL) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if constexpr (AL == 1) {  // k_out_mg's per-row fold factors
    for (int i = tid; i < MT; i += 128) {
      const int m = m0 + i;
      if (m < M) {
        const float* A = pa + (size_t)m * kAttnSlab;
        const float* B = pb + (size_t)m * kAttnSlab;
        float mm = -INFINITY, ll = 0.f;
        fd[0][i] = fold_ml(mm, ll, A[NH * kKvLora + h], A[NH * kKvLora + NH + h]);
        fd[1][i] = fold_ml(mm, ll, B[NH * kKvLora + h], B[NH * kKvLora + NH + h]);
        final_ml(mm, ll, sink[h], fin[0][i], fin[1][i]);
      }
    }
  }
  __syncthreads();  // (bars initialized, sx, fd / fin)
  constexpr int NA = MT * 8 / 128;
  float acc[MT / 16][4];
#pragma unroll
  for (int a = 0; a < MT / 16; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
  uint4 ra[NA];
  auto xload = [&](int k0) {
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7, m = m0 + rr;
      ra[j] = make_uint4(0, 0, 0, 0);
      if (m >= M) continue;
      if constexpr (AL == 0) {
        ra[j] = *reinterpret_cast<const uint4*>(x + m * xm + (long)h * K + k0 + c8 * 8);
      } else {
        const size_t e = (size_t)m * kAttnSlab + (size_t)h * kKvLora + k0 + c8 * 8;
        const float4 a0 = *reinterpret_cast<const float4*>(pa + e), a1 = *reinterpret_cast<const float4*>(pa + e + 4);
        const float4 b0 = *reinterpret_cast<const float4*>(pb + e), b1 = *reinterpret_cast<const float4*>(pb + e + 4);
        const latent::Fold f0 = fd[0][rr], f1 = fd[1][rr];
        const float al = fin[0][rr], den = fin[1][rr];
        const float xv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float yv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        float v[8];
#pragma unroll
        for (int q = 0; q < 8; q++) v[q] = final_o(fold_o(fold_o(0.f, xv[q], f0), yv[q], f1), al, den);
        ra[j] = make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7]));
      }
    }
  };
  xload(0);
#pragma unroll 1
  for (int ks = 0; ks < kKs; ks++) {
    const int k0 = 64 * ks;
    __syncthreads();  // the previous step's MMAs done
#pragma unroll
    for (int j = 0; j < NA; j++) {
      const int i = tid + 128 * j;
      *reinterpret_cast<uint4*>(&sa[i >> 3][(i & 7) * 8]) = ra[j];
    }
    p291::bar_wait(&bar[ks], 0);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int i = tid + 128 * j, rr = i >> 3, c8 = i & 7;
      const uint2 lo = *reinterpret_cast<const uint2*>(&stg[ks][rr * 64 + c8 * 8]);
      const uint32_t nb = *reinterpret_cast<const uint32_t*>(&stg[ks][kLo + (rr * 8 + c8) * 4]);
      uint32_t v[4];
      p291::unpack8(lo.x, lo.y, nb, bb[j], v);
      const uint32_t key = uint32_t(half * kRows + rr) << 6 | uint32_t((k0 >> 3) + c8);  // tile row · k group
      for (int e = 0; e < nx; e++) {
        const uint32_t xv = sx[e];
        if (((xv >> 24) << 6 | ((xv >> 11) & 0x3F)) == key) {
          const int vs = (xv >> 8) & 7, sh = (vs & 1) ? 24 : 8;
#pragma unroll
          for (int q = 0; q < 4; q++)
            if (q == vs >> 1) v[q] = (v[q] & ~(0xFFu << sh)) | ((xv & 0xFFu) << sh);
        }
      }
      *reinterpret_cast<uint4*>(&sb[rr][c8 * 8]) = make_uint4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (ks + 1 < kKs) xload(k0 + 64);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      uint32_t b0, b1;
      ldsm_x2(b0, b1, &sb[8 * warp + (lane & 7)][16 * kk + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int a = 0; a < MT / 16; a++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(a0, a1, a2, a3, &sa[16 * a + (lane & 15)][16 * kk + (lane >> 4) * 8]);
        mma_bf16(acc[a], a0, a1, a2, a3, b0, b1);
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
  const int n = n0 + 8 * warp + 2 * t;
#pragma unroll
  for (int a = 0; a < MT / 16; a++)
#pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const int m = m0 + 16 * a + g + 8 * hf;
      if (m >= M) continue;
      float v0 = acc[a][2 * hf], v1 = acc[a][2 * hf + 1];
      const uint32_t gu = *reinterpret_cast<const uint32_t*>(gate + m * gm + h * N + n);
      const float s0 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_lo(gu))));
      const float s1 = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-bf_hi(gu))));
      v0 = __fmul_rn(rbf(v0), s0), v1 = __fmul_rn(rbf(v1), s1);
      *reinterpret_cast<uint32_t*>(y + m * ym + h * N + n) = pack2(v0, v1);
    }
}

}  // namespace p2060
