// layer.h — one decoder layer's weights on this rank (model.cc loads the target's, dfly.cc the draft layers').
#pragma once
#include "kernels/moe/moe.h"
#include "model/model.h"

namespace hy41 {

// HY41_EXACT_P=1 (gate diagnostics only): attention P as bf16 hi + lo (model.cc)
bool exact_p();
// the DFly layer that reads target layer L's cache and IndexPool selection (−1: none)
inline int dfly_k(int L) {
  for (int k = 0; k < kDflyLayers; k++)
    if (kDflyTarget[k] == L) return k;
  return -1;
}

// MLA attention, both kinds (and the DFly layers, which are DSA-shaped). hq: heads this rank attends with (DSA 32 over
// its own positions, SWA its 32); ho: heads it keeps for W_UV · gate · o_proj (DSA 16 = heads 16r …, SWA 32).
// q_b / linear_gate / o_proj: BF16 (layer 0: `l*`) or FP8 block on the format GEMM (layers 1–41, the drafter: `g*`,
// fp8 = true); the one in use is the non-empty one (aproj).
struct Engine::AttnW {
  bool dsa = false, fp8 = false;
  int hq = 32, ho = 32;
  Lin qkva;                  // q_a_proj ‖ kv_a_proj_with_mqa [1024 + 576, 3072] BF16 (replicated): c_q ‖ kv rows
  Lin lqb, lgate, lo;        // layer 0
  GemmLin gqb, ggate, go;    // layers 1–41 (kGemmFp8e8, re-rounded at load)
  int qb_n = 0, gate_n = 0, o_k = 0;  // this rank's q_b / gate output width, o_proj input width
  bf16 *qan = nullptr, *kvan = nullptr, *ppn = nullptr;  // q_a_layernorm, kv_a_layernorm, post_proj_norm
  float* sink = nullptr;                                 // [hq] (DSA: all 32; merge2 takes heads 16r …)
  AttnWkvb uk, uv;                                       // uk: hq heads (absorb); uv: ho heads (out)
  // DSA: IndexPool
  IdxW idx;
  Lin iq;     // query_projection [2048, 1024] BF16
  Lin iproj;  // token_key_projection ‖ head_weight_projection [128 + 16, 3072] BF16 → fp32 (idx_proj_epi)
  // P4871 dsa_qsplit (DSA FP8 layers): q_b's rows of this rank's 16 heads (a view of gqb) and W_UK of those heads (a
  // view of uk, its 12-bit copy too); gqb_h.n 0 when not built
  GemmLin gqb_h;
  AttnWkvb uk_h;
};

struct Engine::FfnW {
  bool dense = false;
  Lin gate, up, down;  // dense FFN (layer 0, 6912 a rank) or the shared expert (768 a rank); BF16
  Lin ldown, lup;      // MoE latent routed_expert_down / up (replicated)
  Lin router;          // P2616 moe_route_seq: mlp.gate.weight as a common BF16 linear (fp32 logits; replicated)
  // P4870 moe_in_split: views of this rank's rows of ldown (768 of 1536) and the router (256 of 512) in their 12-bit
  // copies (no memory of their own); n 0 when not built (the replicated path)
  Lin ldown_h, router_h;
  MoeW moe;
  bf16* norm = nullptr;  // post_fc2_norm / combine_output_norm
};

struct Engine::Layer {
  IhcW ha, hf;
  AttnW a;
  FfnW f;
  int engram = -1;  // index 0 … 3 of an Engram layer
};

struct Engine::EngramL {
  EngramTable tab;
  bf16* head_norm = nullptr;  // this rank's 8 heads' lookup_per_head_norms [8][96]
  Lin proj;                   // key_projs.0..3 ‖ value_proj [15360, this rank's 768 input columns] BF16 → fp32
  bf16* bias = nullptr;       // their biases [15360] (rank 0; null on rank 1: the bias is added once)
  EngramGate gate;
};

}  // namespace hy41
