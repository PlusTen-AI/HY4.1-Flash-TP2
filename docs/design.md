# Engine design — Hy4.1 flash on two GB10 (TP = 2)

The model's math is [model.md](model.md). This page is how the engine computes it. The target architecture is Hy4
flash's: the step, caches, layer program and the attention / IndexPool / iHC kernels are HY4's (this repo's branch HY4,
the same target), the linears run the checkpoint's own formats.

## Precision: the checkpoint's own, natively

| tensors | stored | how they run |
|---|---|---|
| routed experts (layers 1–41) | INT4 g128 symmetric, bf16 group scales | `kernels/moe` on the common `kernels/expert/fmt_int4_a8.cuh`: W4A8 as Humming (e4m3 operands q · 2^-9, m16n8k32 e4m3 MMA, a 128-k stage then fma with the group scale, the token's FP8 scale in the epilogue); gate‖up input per token over 1536, down input per token over the rank's 768; the routing weight multiplied before the down output's one bf16 rounding; slot-order combine |
| attention q_b / linear_gate / o_proj (layers 1–41) | FP8 e4m3 block 128 × 128, bf16 block scales | re-rounded at load to UE8M0 block scales (vLLM's DeepGEMM load, `gemm_e8rq.h`), W8A8 on `kernels/gemm` kGemmFp8e8 with the activation's UE8M0 groups (design decision ③) |
| every other linear: q_a ‖ kv_a, layer 0's attention and dense FFN, indexer query / token key / head weight, shared expert, latent down / up, Engram projections, lm_head | BF16 | `kernels/linear` (bf16 MMA, fp32 sums; P013 / P098: a lossless 12-bit copy); lm_head, the indexer key / head-weight sums and the Engram projection to fp32, then the official roundings (`kernels/glue` epilogues, `idx_proj_epi`) |
| router | BF16 | the common bf16 linear into fp32 (`lin_forward_f32`: exact products, fp32 accumulators, one fixed K split summed in order — P2616), top-16 with vLLM's tie key (`kernels/moe`) |
| kv_b_proj | BF16 | W_UK / W_UV rearranged at load (no lo half), bf16 MMAs (`kernels/attn`) |
| token embedding | BF16 | rows copied to the 4 streams |
| Engram tables | BF16 | `[engram] form` fp8 (served default: rows converted at load to e4m3 + a bf16 scale — Hy4's QAT form, KL 0.0151 on answer tokens) or bf16 (as stored: lossless, short context) — `kernels/engram` |
| IndexPool keys and queries | e4m3 after RoPE → H128 (vLLM's path) | `kernels/indexpool`: e4m3 × e4m3 MMA scores, exact top-511 (higher score, then lower group) |
| KV caches | bf16 rows [c_kv 512 ‖ k_pe 64] (the official default) | `kernels/attn`: bf16 scores, fp32 softmax with the sink, P bf16 into the P·V MMA (FlashMLA's point) |
| iHC mixers, sinks, pooling weights | fp32 | `kernels/ihc`: one fixed fp32 order for every T, post fused with the next pre |

Every kernel is deterministic and batch-invariant: a row's result is the same chain of operations whatever M is or
whatever else is in the step. Decode, verify rows and cache reuse therefore give the same bits for the same token.
Prefill attention may sum in its own order (P2025: the same rounding points, deterministic, chunk-size-invariant, not
decode's last bits); it is held to the reference gate.

## TP = 2

[tools/tensor_table.py](../tools/tensor_table.py) is the placement; `engine/src/model/layer.cc` the step's op table on the
common frame (core/program: side streams, prefetch windows, step graphs, prefill lanes derived from it). The server
calls the engine through the common layer's fixed interface ([iface.md](iface.md): `init(cfg)` → the engine's facts;
every step names its kind — Hy4.1's binding keeps HY4's rule: the step's shape picks the kernels, one row a sequence
the decode ones, any other the prefill ones, whose steps of ≤ 64 rows are the decode chain; a verify step is a verify
step). The common layer also runs more than two nodes as a ring (`cluster.world` > 2);
this engine is built for two (`server/model.py` WORLDS).

- **DSA** (12 layers: 0, 1, 5, …, 41): the MLA latent rows and the IndexPool group keys are **split by position** —
  token t lives on rank `(t >> 8) & 1` (256-token pages alternate; a group of 4 follows its tokens). q_a / kv_a /
  q_b / the indexer are replicated. Each rank pools and scores only its own groups, keeps its local top-511, the
  candidate lists are all-gathered and merged to the same global list on both ranks (`idx_merge`). Attention: each
  rank attends with all 32 heads over its own positions (fp32 partials m, l, o), sends the peer the partials of the
  peer's 16 heads (one all-gather), merges (`attn_merge2`, commutative bit for bit), then W_UV · gate · o_proj for its
  16 heads → bf16 partial → all-reduce → post_proj_norm.
- **SWA** (30 layers): KV replicated in a ring of 512 + logit_rows rows a slot (rejected verify rows never overwrite a
  row the next window reads); heads 32 + 32, o_proj row-split.
- **MoE** (layers 1–41): router and latent projections replicated; every routed expert's intermediate split 768 + 768
  (each rank reads half of each selected expert: balanced at decode; the down input quantized per token over the
  rank's 768 — design decision ②), shared expert likewise. Per rank `bf16(bf16(shared partial) + yl · latent_up)`
  (vLLM's addmm), one bf16 all-reduce, combine_output_norm.
- **Dense FFN** (layer 0): intermediate 6912 + 6912, down row-split.
- **Engram** (layers 1, 11, 21, 31): the hash heads 0–7 (2-grams) on rank 0, 8–15 (3-grams) on rank 1 — each rank
  holds only its heads' table rows (managed memory; `[engram] form` fp8: 30.1 GiB a rank, bf16: 59.0); partial
  projections (bias on rank 0) all-reduced as [T, 15360] bf16, the gated update replicated.
- **lm_head** split by vocabulary (60,416 a rank), fp32 logits all-gathered. Embedding replicated (no collective).

Every all-reduce of bf16 partials is `bf16(a + b)` followed by the RMSNorm vLLM fuses with it. Collectives a layer:
DSA 3 (candidates, partials, o_proj), SWA 1, FFN 1, Engram +1; over P001's dual-rail RDMA (NCCL with the patch off —
the same sums). `cluster.weights_on = "head"`: the checkpoint on rank 0's node only, rank 1 reads its tensors over
the link at load (core/weights.cc).

Memory per rank (tools/tensor_table.py): experts 35.7 GiB, Engram rows 30.1 (fp8) / 59.0 (bf16), the rest ~5.6. Growing caches per token on one rank: 12 DSA
layers × (1152 + 33) B / 2 ≈ 7.1 KB; fixed per slot: 30 SWA rings × (512 + logit_rows) × 1152 B.

## Caches and the KV pool

- DSA latent rows and IndexPool pages live in `cudaMallocManaged` arrays (preferred location + accessed by the GPU:
  large `cudaMalloc` / VMM buffers hit GB10's address-translation cliff on random gathers), ctx positions a slot,
  pages taken as rows are written. P125 `kv_pool` counts them in 2 MiB chunks (`kv_need` / `kv_held` / `kv_free`, the
  server's admission) and a reset or rollback discards a slot's pages above its new length
  (`cudaMemDiscardBatchAsync`). The Engram tables are managed too (streamed at load in bounded chunks, converted on the GPU in the fp8 form).
- What only moves forward: the SWA rings and each DSA layer's IndexPool tail ring (raw keys of the last 16 positions:
  the open group's members). P146 checkpoints copy exactly those (30 rings + 12 tail rings, one size for any history).
- Rollback after a verify: only the history shrinks — the next step rewrites every rejected position before reading
  it. A P168 copy round of more than 13 rows that rejects some also rewrites the tail-ring entries its rejected rows
  overwrote (from the pre-step ring and the step's kept raw keys).

## DFly2.1 speculative decoding (`engine/src/model/dfly.cc`)

The checkpoint's drafter: a block of 7 rows at the anchor, fused with the target's final hidden of the row that
produced the last token, 5 layers over the target's position-split DSA caches of layers 25 / 29 / 33 / 37 / 41 at
their IndexPool selections, its own head and 7 logit corrections, and a confidence head. Its large linears run at 4
bits (drafts only: the target verifies every token). How many drafts a round verifies comes from the confidences and
the round's measured cost, by one rule at every temperature; the drafting runs as one CUDA graph (P751).

## Kernels (`engine/src/kernels/<family>`)

| family | what |
|---|---|
| `moe` | router selection (top-16 over the fp32 logits), the routing plan (moe_common), the INT4 W4A8 expert calls of `kernels/expert`, the down epilogue with the routing weight, slot-order combine |
| `attn` | MLA (HY4's): absorb (W_UK), DSA / SWA cores with the sink over bf16 rows, the position-split merge, W_UV · gate |
| `indexpool` | group pooling, e4m3 keys / queries, scores, exact top-511, the cross-rank merge (HY4's) |
| `ihc`, `engram` | the iHC boundary (HY4's); Engram hashes, the table load (two forms), row reads, the gated update |
| `gemm` | the model's build of the format GEMM library (kGemmFp8e8) |
| `glue` | the BF16 linears' fp32 epilogues (addmm, bias on one rank), the DFly key lists |
| `linear`, `sample`, `comm`, `misc` | the common layer's |

## Patches (`engine/src/model/patches.def`)

One line per patch: number, name, default, what it changes and what was measured. The base implementation always
stays; a patch adds a variant (`kernels/<family>/pNNN_<name>.cu(h)` or a branch in `model.cc`) and has an off switch:
`[patches] name = false` in `serve.local.toml`, or `HY41_PATCHES="+name,-name"`. A patch that changes arithmetic must
give the base's bits ([engine/tests/patch_check.py](../engine/tests/patch_check.py): a long prefill, prefill chunks,
decode, multi-row and mixed-slot steps, DFly drafts and verify rows, copy rounds, checkpoint restores, all with the
patch off against on). A prefill kernel under the prefill rule (P2025) passes the reference gate instead.

## Numerics against the reference

The reference is vLLM main @ `c5b74da` (Hy4.1 = PR #77374) with Humming's INT4 W4A8 and DeepGEMM's UE8M0 FP8
arithmetic, written out in plain PyTorch ([tools/ref/hy41_ref.py](../tools/ref/hy41_ref.py); vLLM's own kernels need
cc 9 / 10). The rounding points follow it ([model.md](model.md)). Where the engine differs, on purpose:

- the iHC pre sum goes into its norm without a bf16 rounding (vLLM's fused boundary);
- indexer ties are broken by score, then lower group number (vLLM's top-k is not deterministic there);
- sums in fixed orders of our own where vLLM's are not observable (cuBLAS / DeepGEMM / Triton reductions);
- prefill attention under the prefill rule sums in its own order.

The gate ([engine/tests/gate.py](../engine/tests/gate.py)) compares the engine with the reference layer by layer and
by final logits, prefill, the cached decode path and a DFly round.
