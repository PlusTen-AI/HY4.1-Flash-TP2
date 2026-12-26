// glue.h — Hy4.1's own glue kernels beside the common kernels/misc: two fp32 → bf16 epilogues of the BF16 linears'
// fp32 outputs (vLLM's one rounding after the add) and the DFly drafter's key lists (from HY4).
#pragma once
#include <cuda_runtime.h>

#include "core/common.h"

namespace hy41 {

// out [n] = bf16(fp32(a) + b): the MoE's addmm — bf16(bf16(shared partial) + yl · latent_upᵀ) with b the fp32 product
void add_round(const bf16* a, const float* b, size_t n, bf16* out, cudaStream_t s);
// out [M, n] = bf16(y + fp32(bias[col])) (bias null: bf16(y)): a row-split partial with its bias on one rank (Engram)
void bias_round(const float* y, const bf16* bias, int M, int n, bf16* out, cudaStream_t s);

// DFly key lists of B blocks of kDflyBlock rows: row kDflyBlock·b + j = sel_b (2048 entries, the source row's selection of this draft
// layer: sel + (slot[b]·nsel + layer)·2048) then anchor[b] + k for k ≤ j, −1 up to ld (ld ≥ 2048 + kDflyBlock). slot, anchor: device
void dfly_lists(const int* sel, int nsel, int layer, const int* slot, const int* anchor, int B, int* list, int ld,
                cudaStream_t s);

}  // namespace hy41
