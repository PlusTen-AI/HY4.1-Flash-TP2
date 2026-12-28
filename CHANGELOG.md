# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 2.0.9 — 2026-12-28
- prompt chunks: the sparse-attention (DSA) layers' cores split by heads instead of by key positions (P4803 `dsa_hsplit`) — each machine takes its own 16 heads over every listed key in one pass (the official FlashMLA-sparse form), three adjacent rows a block over the union of their key lists, the peer's earlier key rows gathered once a chunk under the previous layer's experts; no fp32 partials exchange (3.2 GB an 8K chunk) and no merge. It changes the prompt chunks' summation order (decode / verify / drafts unchanged): checked against the reference forward (every gate cell passed), golden remade
- prompt speed, each patch bitwise its base: the persistent prompt grids leave one SM to the prefill lanes' collectives (P4800 `pf_res`, Muse Glimmer's / Mistral 5 Flash's form); attn.out loads its gate words before its K loop on the sliding-window layers (P4802 `out_gpre`); the sliding-window prompt core software-pipelined, the next tile's QK inside the softmax (P2049 `attn_pf_rows_sp`); the 12-bit prefill linears' split-2 cluster sum reads the partner's values at once and split-8 runs without a cluster (common P779 `lin12_cl_sum`, P780 `lin12_seq`, on here). An 8,192-row chunk at position 0 on one pair 1,971.8 → 1,781.1 ms
- speed (bench_lite, --std's prefill cells, one pair): prefill 16K 3,732 → 3,973 tok/s (5.6 → 5.2 s), 32K 3,841 → 4,078 (10.9 → 10.3 s), 64K 3,889 → 4,063 (16.8 → 16.1 s), 128K 3,845 → 4,026 (34.0 → 32.5 s) — against 2.0.0's README numbers; decode gives the same tokens (drafting a little faster, rounds within ~1 %), so the README keeps 2.0.0's decode numbers
- drafting, each patch bitwise its base: each correction step's tail runs on the whole vocabulary on each machine — the head's logit halves exchanged a step ahead (bf16, under the previous step), the correction's out_proj whole, one kernel for the slot scale, out_proj, logit add and the drawn rows' q rows, the draw on the local full row (P3217 `dfly_lclocal`; no per-step fp32 row exchange); the head front and the attention merge + W_UV in fewer launches (P3218 `dfly_fuse3`) — the draft phase of a round 3.60 → 3.46 ms (1 stream), 4.64 → 4.36 (4 streams)
- decode: copy drafts in rounds of several requests too (`decode.copy_shared`, on; the engine call `spec_round_copy`): each request whose reply repeats its history verifies its copied tokens in the shared round in place of its DFly2.1 drafts, accepted by the same rule (greedy replies keep plain decoding's tokens, sampled ones its distribution). The verify lengths take a copy whole and count its rows in the round (`model/dfly_len.h`); a sequence of more than 13 rows keeps its IndexPool tail rings as a copy round does, now for any sequence of the step. A verify step keeps the decode bits at any row count, so the other requests' tokens do not move. Before, copies ran only while one request decoded
- drafting, bitwise: the weights each layer and correction step reads next are prefetched into L2 on a side stream while the drafting waits on its attention core and its all-reduces / all-gathers (P3219 `dfly_l2pf`; the attention partials' exchange itself cannot shrink without loss) — the draft phase of a round 3.46 → 3.20 ms (1 stream), 4.36 → 4.18 (4 streams)
- common: a FITQ A8 prompt GEMM with the clamped squared ReLU in its store (`fitq_linear_relu2c`, Mistral 5 Flash only) — off by default, outputs unchanged
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.8 — 2026-12-28
- common: `./start.sh download`: a variant from its own repository into the folder named after the default weights' repository stops; bench_lite's decode items use a fixed prompt a task; FITQ unit tests at Mistral 5 Flash's shapes — outputs unchanged
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.7 — 2026-12-28
- common: common FITQ: fused SwiGLU prompt GEMM (fitq_glu_n) and FitqModel::pf_res — off by default
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.6 — 2026-12-28
- common: FITQ dense library: codes fq2p5 … fq5p5, any input width, A16 decode and A8 prompt-chunk forms, FitqModel::a8_xr — all off by default, outputs unchanged
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.5 — 2026-12-27
- common: server.slots default 4 → 8 (engines that set their own keep it)
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.4 — 2026-12-26
- prompt log-probabilities on `/v1/completions` (vLLM's `echo` + `logprobs` and `prompt_logprobs`, up to 20 a position; was a 400): the engine's hook on the common pass — the model's own head over the prompt rows (`hc_head` + `model.norm`, `lm_head` BF16, fp32 logits; at TP2 each rank its vocabulary half, one gather), the log-softmax in double; a request that does not ask runs as before

## 2.0.3 — 2026-12-26
- common: scheduler: an engine's last_ckpt reads the last prompt piece and its planned checkpoint as one step (DeepSeek-V4.1 only; other engines unchanged)
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.2 — 2026-12-26
- uncensored variant: `./start.sh download --ablit` makes `<paths.weights>-ablit` on every node (the checkpoint's files hard-linked + the sidecar from `Plus-Ten/Hy4.1-flash-INT4-ablit`: Blackfrost's DERISKED edit of layers 25–41 in the INT4 checkpoint's formats, a shard and its index; sha256 checked, the original folder only read); `./start.sh --ablit` serves it, `check --ablit` and every start check it (the `[ablit]` line)
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.1 — 2026-12-26
- common: test_exl3d compares against the EXL3 dense library of the previous common tag (no dependency on a stopped engine); outputs unchanged
- image `hy41-plus:3c31b541` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.0 — 2026-12-26
- engine: Hy4.1 flash (INT4, `tencent/Hy4.1-flash-INT4`) on two GB10, TP2 — 42 layers (12 sparse-attention with the index pool, 30 sliding-window), latent MoE with 512 experts, Engram, iHC, vision tower; DFly2.1 drafts (up to 7 a round), copy drafts
- numerics of Tencent's vLLM serving: experts INT4 × FP8 activations, attention projections FP8 blocks (power-of-two scales re-rounded at load), BF16 KV, BF16 elsewhere
- Engram tables in FP8 by default (KL 0.0151, top-1 96.6 % on 1,280 answer tokens against BF16 rows; 30 GiB a node instead of 59); `engram.form = "bf16"` runs them as stored
- images (official processor, up to 4,194,304 px), thinking `high` / `no_think`, up to 131,072 reply tokens, context 1,048,576, 4 requests from one shared KV pool
- correctness gate: the engine vs the Python reference forward (vLLM @ c5b74da numerics, the checkpoint's weights as used): layer residuals at the noise floor of two implementations, KL and top-1 within the floor arms
- serving (`./start.sh`, two nodes, served defaults): `checks/server_check.py` smoke, API, thinking and images all pass; tools 11 of 12 — the one left is `tool_choice` auto at effort low with 1,500 reply tokens, where the model on some seeds writes its call as plain text after a long thinking (Tencent's parser returns the same: no call); a 998,919-token prompt answered with its three facts found; KV pool ≈ 3.6M tokens, prefix checkpoints, copy drafts
- patch_check: the default patch set bitwise its base at every stage and in the checkpoint restore; speed in the README (`server/bench_lite.py --std`)
- image `hy41-plus:3c31b541`
- versions: the 2.x line is this Hy4.1 engine; the earlier Hy4 flash engine's 1.x versions (v1.0.0–v1.6.2) live on the branch `HY4`
