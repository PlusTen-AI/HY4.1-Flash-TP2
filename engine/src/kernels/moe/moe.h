// moe.h — Hy4.1 LatentMoE on this rank: router + routed experts + slot-order combine (docs/model.md "FFN";
// numerics reference tools/ref/hy41_ref.py route / moe, from vLLM c5b74da + Humming 0.1.21.post1).
// The latent projections (routed_expert_down_proj / up_proj) and the shared expert are BF16 linears (kernels/linear).
//
//   router   P2616 moe_route_seq (default, the new base — gate-judged): logits = lin_forward_f32(the router as a common
//            BF16 linear) — tensor-core MMAs of bf16 operands (products exact) into fp32 accumulators, the shape's fixed K
//            split summed in order (kernels/linear: deterministic, a row's bits independent of M and the other rows); then
//            the selection below. Off (the old order, kept for the gate):
//            HY4's kernels and rule with BF16 weights (fp32 chains: every bf16 × bf16 product exact in fp32):
//            logit[t][e] = Σ_k fp32(x[t][k]) · fp32(gate.weight[e][k]), fixed order: lane c of a warp sums
//            k = 256i + 8c + j (i = 0..11, j = 0..7 ascending) by fmaf from 0, then the 32 lane partials by xor-butterfly
//            16, 8, 4, 2, 1 (out = own + other) — same bits for any T
//            s = 0.5·tanhf(0.5·logit) + 0.5; slots = the 16 experts with the largest s + bias (fp32), descending, equal
//            values → lower id first (vLLM's packed (value, 65535 − id) key); non-finite logit → never picked
//            w_k = s_k · (3.998f / (Σ + 1e-20f)), Σ = cg::reduce plus over 32 lanes (slots 0..15, 16 zeros)
//            (vLLM single_group_topk_block_kernel; HY4 moe.h has the source lines)
//   experts  INT4 g128 W4A8 (common kernels/expert/fmt_int4_a8.cuh, P = Pairs<1536, 768>), per (token t, slot k),
//            e = ids[t][k], this rank's half r of the 1536 intermediate (columns [768r, 768r + 768)):
//            xq, sx = act_tok(xl[t])  over the full 1536 latent, once per token (replicated on both ranks)
//            w13 = bf16(W4A8(xq, gate‖up rank rows))                [768 gate ‖ 768 up] (the library's gate/up call)
//            h = bf16(bf16(silu(min(g, 10))) · clamp(u, −10, 10))   silu(x) = x / (1 + expf(−x)), fp32
//            hq, sh = act_tok(h)  over this rank's 768
//            o = bf16(fl(fl(acc · sh) · w_k))                       the down chain, the routing weight before the one
//                                                                   rounding (vLLM fused_moe GEMM2: acc · w, then bf16)
//   combine  yl[t] = bf16(Σ_{k=0..15} fp32(o_k)), from 0, slot order (vLLM moe_sum) — this rank's partial; the caller
//            adds yl @ latent_up into its shared partial and all-reduces.
// Every (token, slot) output is one chain (the library's: dec == prefill bitwise), so a row's bits never depend on T or
// the other rows. Grouping by expert is moe_common's counting sort (integers only: deterministic).
#pragma once
#include <cstddef>
#include <cstdint>

#include "core/common.h"

namespace hy41 {

struct Lin;  // kernels/linear/linear.h
struct MoeW {
  const bf16* router = nullptr;     // mlp.gate.weight BF16 [512, 3072] (replicated; the old order's — loaded when P2616 is
                                    // off at load)
  const Lin* rlin = nullptr;        // P2616: the same matrix as a common BF16 linear
  const float* bias = nullptr;      // mlp.gate.e_score_correction_bias fp32 [512]
  const uint8_t* experts = nullptr; // this rank's 512 experts packed: 512 × expert::int4a8::Pairs<1536, 768>::kExpertBytes
};
constexpr int kMoeInterR = kExpInter / 2;  // 768: each rank holds intermediate [768r, 768r + 768) of every expert
size_t moe_layer_bytes();                  // bytes of MoeW::experts for one layer

// load: this rank's checkpoint slices (DEVICE pointers, as the loader reads them with the tensor table's rules) →
// dst (moe_layer_bytes(), device). gu_codes: experts.gate_up_proj_packed rank slice = bytes [512][1536 rows][768]
// (rows 0..767 = gate rows 768r.., rows 768..1535 = up rows 1536+768r..; int32 words of 8 nibbles, low nibble = lower k,
// offset binary); gu_scale bf16 bits [512][1536][12]; dn_codes = experts.down_proj_packed rank K-slice [512][1536 rows][384 B]
// (k in [768r, 768r+768)); dn_scale bf16 bits [512][1536][6].
void moe_pack_layer(const uint8_t* gu_codes, const uint16_t* gu_scale, const uint8_t* dn_codes, const uint16_t* dn_scale,
                    uint8_t* dst, cudaStream_t s);

// Scratch for T ≤ max_rows tokens a call (stream-ordered, one per engine; max_rows up to 8192): ~65 KB a token
// (16 pairs × gate‖up output, reused for the slot outputs, 3 KB + the down input 0.75 KB), 533 MB at 8192. The router
// writes only its own part (logits, ticket): it may run on a side stream beside moe_experts of another layer's call.
struct MoeScratch;
MoeScratch* moe_scratch(int max_rows);
void moe_scratch_free(MoeScratch* s);

// x bf16 [T, 3072] (the MoE input) → ids int32 [T, 16] (slot order), w fp32 [T, 16]
// (logits fp32 [T, 512] kept in the scratch; moe_logits returns them for tests).
void moe_route(const MoeW& W, MoeScratch* sc, const bf16* x, int T, int* ids, float* w, cudaStream_t s);
const float* moe_logits(const MoeScratch* sc);  // tests
// P4870 moe_in_split: the router logits [T][512] gathered by the caller into moe_logits_rw (the two ranks' expert
// halves) → the selection (moe_route's own top-k on those logits: the same ids / weights)
float* moe_logits_rw(MoeScratch* sc);
void moe_topk(const MoeW& W, MoeScratch* sc, int T, int* ids, float* w, cudaStream_t s);
// xl bf16 [T, 1536] (latent), ids / w from moe_route → yl bf16 [T, 1536] = this rank's partial.
// T ≤ 32: decode kernels (the library's k_dec chains, one warp a pair), else 64-row prefill tiles — same bits.
void moe_experts(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                 cudaStream_t s);

// ---- tests ------------------------------------------------------------------------------------------------------------
// HY4's router code path: the same kernels instantiated on fp16 router weights (the bf16 instantiation is compared
// against it on weights exact in both)
void moe_route_f16(const half* router, const float* bias, MoeScratch* sc, const bf16* x, int T, int* ids, float* w,
                   cudaStream_t s);
// fill the intermediate buffers (quantized rows, scales, gate‖up / slot outputs) with a NaN pattern
void moe_scratch_poison(MoeScratch* sc, cudaStream_t s);
// act = bf16(silu(min(g, 10))) of n bf16 values, the experts' own device code (reference of the elementwise step)
void moe_test_silu(const bf16* g, bf16* act, int n, cudaStream_t s);
// the library's activation quantizer (bf16 rows [M][K] → e4m3 [M][K], fp32 scales [M]) and its row-major reference
// chain (k_ref: aq [R][K] e4m3, as [R], codes [N][K/2], scales bf16 bits [N][K/128] → fp32 [R][N] = fl(acc · s_tok))
void moe_test_act(const bf16* x, int M, int K, uint8_t* q, float* sc, cudaStream_t s);
void moe_test_ref(const uint8_t* aq, const float* as, int R, const uint8_t* w, const uint16_t* sc, int N, int K, float* y,
                  cudaStream_t s);
// moe_experts timed by stage (iters calls after a warm one, stream events): ms[6] = act, plan, gate/up, SwiGLU +
// quantizer, down, combine (averages); exact: the base prefill gate/up on the counted tiles only (host read)
void moe_test_prof(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids, const float* w, int T, bf16* yl,
                   int iters, bool exact, float* ms, cudaStream_t s);
// one call's mean ms as a CUDA graph launch, L2 flushed before each, routings ids_all / w_all [nr][T·16] in turn
float moe_test_graph_ms(const MoeW& W, MoeScratch* sc, const bf16* xl, const int* ids_all, const float* w_all, int T, int nr,
                        int reps, bf16* yl);
// the last call's down input (hq [P][768], hs [P], plan order) and info[4] (tiles, used experts, placed pairs)
void moe_test_inter(const MoeScratch* sc, int P, uint8_t* hq, float* hs, int* info, cudaStream_t s);
// knockout builds only (tests/bind/moe_ko.cu, HY41_MOE_KO): KO 16's item trace [2][64 CTAs][512][4] (kind, tile, start, end ns)
// → dst (device, may be null), then cleared when clear
void moe_test_trace(MoeScratch* sc, unsigned long long* dst, bool clear, cudaStream_t s);

}  // namespace hy41
