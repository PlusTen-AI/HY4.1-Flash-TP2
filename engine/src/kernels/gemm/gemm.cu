// gemm.cu — Hy4.1-flash's build of the format GEMM library (common kernels/gemm, contract gemm.h): FP8 block W8A8 with
// UE8M0 scales (kGemmFp8e8, its e8b schedules) for attention q_b / linear_gate / o_proj of layers 1–41 — the
// checkpoint's BF16 block scales re-rounded at load as vLLM's DeepGEMM path loads them (gemm_upload kGemmFp8e8Rq,
// design decision ③). fp8b / mxfp8_a8 are not built. The library's schedule switches at their defaults (the forms ERNIE
// measured) but P1022 e8_rast, P1027 e8_mid16 (measured on Hy4.1's shapes: test_fp8lin), P900 tune.
#define PLUS_GEMM_E8 1
#define PLUS_GEMM_FB 0
#include "kernels/gemm/gemm_impl.cuh"
#include "model/patches.h"

namespace PLUS_NS {

GemmModel gemm_model() {
  GemmModel m;
  m.glu_limit = 10.f;               // swiglu_limit (no glu weight runs here; set for completeness)
  m.tune = patch::on(patch::tune);  // P900
  m.e8_rast = patch::on(patch::f8_rast);  // P1022 (q_b: split 1, K 1024)
  m.e8_mid16 = patch::on(patch::f8_mid16);  // P1027 (verify widths 9 … 16: gate / o of the SWA layers)
  m.e8_ws = patch::on(patch::f8_ws);        // P1030 (prompt-size gate / o: warp-specialized 256 × 128 tiles)
  return m;
}

}  // namespace PLUS_NS
