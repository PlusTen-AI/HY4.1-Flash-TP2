# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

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
