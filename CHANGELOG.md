# Changelog

One line per change. The newest heading is the engine's version (shown on the server's banner and at `/version`).

## 2.0.26 — 2027-01-02
- common: common-1.6.61 (additive prefill kernels, default off here)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.25 — 2027-01-01
- fix: the same request gives the same bits after a cache hit — every prompt row takes the prefill attention whatever piece it is read in (P4979 prompt_pf: a short follow-up, a resent prompt's last row and packed prompts now equal the cold read); the DSA head split runs in a position-fixed form (P4898: key streams of position pairs, CKPT_ALIGN 2) instead of following the step's start
- prefill: about equal to 2.0.24 at the start of a prompt (an 8,192-token chunk +11 ms) and ~2 % slower near 128K; a short prompt step near 128K +~50 ms
- common: server: `CONTINUE_ALIGN` (server/model.py, default 1: no change) — a slot whose history ends at its last prompt's end off a multiple of it is restored from its checkpoint instead of continued in place
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.24 — 2027-01-01
- speed: decode: the CUDA graph's position bucket grows by powers of two (P762 graph_pos2), so a verify shape is captured again only at 16K, 32K, … instead of every 2,048 positions — the same bits
- common: server: `response_format` together with `tools` is no longer refused (400): with `tool_choice` required or a named tool the call is forced and the schema set aside; with `auto` on engines that guide calls the reply is either a call or the schema's JSON
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.23 — 2027-01-01
- common: server: a re-sent request with logprobs or logit_bias reuses the prompt's saved end state, so it gets the same reply as the first send (it recomputed the last prompt token in another step form)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.22 — 2026-12-31
- common: link: the worker's awake child process removed — no second CPU core kept spinning while serving (only engines with server.link_spin_ms on had it)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.21 — 2026-12-31
- common: README: banner at the top, Performance right after the summary
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.20 — 2026-12-31
- fix: a prompt step of 65–1,023 new tokens starting at a multiple of 512 (the last chunk of a long prompt, or a cached prefix plus a short new part) read stale attention rows of the other rank in the sparse-attention (DSA) layers: the rows it needed were fetched only by long (lanes) prompt steps, so its output followed whatever an earlier step left there (a worse continuation, or NaN logits after a decode or a position-split step). Such a step now fetches them first. Also, the 1–16-token last piece of a long prompt step (e.g. 1,025 tokens) took a merge of partials the head-split attention never wrote at layer 0. Other prompt steps and decoding are unchanged (same bits)

## 2.0.19 — 2026-12-31
- common: stall watch: every line of a later stall block printed too
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.18 — 2026-12-31
- common: idle: memory reads every 30 s while nothing runs (a request reads at once), so an idle TP2 server stops waking the transport proxies every 5 s
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.17 — 2026-12-31
- common: an idle server keeps no CPU core spinning: memory and disk checks no longer wake rank 1's link spinner (TP2)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.16 — 2026-12-31
- common: fix: TP1 starts again (a one-rank gather buffer was 2 floats short; TP2 unchanged)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.15 — 2026-12-31
- common: less memory: EXL3 library loaded on first use, NCCL set up lazily (off by default), engine built uncompressed
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.14 — 2026-12-30
- prompts: the planned checkpoint before a prompt's end is saved inside the step that reads past it (`server.checkpoint_inside`, on), and odd-length steps split across both ranks (P4897): a cold 2K prompt 835 → 629 ms, 8K 2,042 → 1,863, 32K 7,634 → 7,421; bitwise.
- common: the server's start objects are frozen out of Python's garbage collector (`gc.freeze`, as vLLM and SGLang do): no ~35 ms collector pauses between prompt chunks or inside a round.
- common: `serve.local.toml` `[patches]` now reach the engine (they were read but not passed on; `XX_PATCHES` was the only way).
- common: `bench_lite` sizes each prompt to the exact token count (an "8K" prompt was about 10.6K before).

## 2.0.13 — 2026-12-30
- prompts: 12-bit and FP8 block prompt GEMMs warp-specialized (P781, P1030), DSA query on this rank's heads and a faster DSA core (P4891, P2080, P2085), prefill experts (P2735, P2736): an 8K chunk 1,782 → 1,744 ms, bitwise.
- decode: kv_b in 12 bits (P2023/P2060), router and shared expert in fewer launches (P4896, P790, P791), DSA tile buffers (P2097, P2098): a 1-stream round −1.4 ms, bitwise.
- first token: bursts read in one step (prefill_gather_idle_ms 3, prefill_gather_ms 30): server first token x2 233 ms, x4 302 ms.
- TP2: the ranks agree on each round's verify rows and drafts (common P816 spec_agree, on): a round where the two ranks' draft lengths differed could stop both ranks; replies unchanged when they agree.
- common: the server clears a request's per-slot settings (logit_bias, log-probs, masks) before the client sees its end.

## 2.0.12 — 2026-12-30
- common: Flash: experts beside the mixer, round-3 decode work, short-prompt first-token fixes, P3241 draft factor fetched from the drafter repo; common: A8 decode family and persistent workers (off by default)
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.11 — 2026-12-29
- common: /v1/messages (Anthropic Messages API); decode/prefill speed patches (all bit-identical); bench_lite --std cap 8192
- image `hy41-plus:5c3daa4b` (the same Dockerfile, so the same tag; the engine is compiled again at the first start)

## 2.0.10 — 2026-12-28
- API: `logit_bias` and the reply's log-probabilities (chat `logprobs` / `top_logprobs`, `/v1/completions` `logprobs`, with `echo` and `max_tokens` > 1 too; `/v1/responses` `include: ["message.output_text.logprobs"]` + `top_logprobs`) are served instead of a 400 — the engine calls `logit_bias` / `tok_lp` / `tok_lp_out` on the common pass (`kernels/lp/tok_lp.h`): each step's logit rows of an asking request get its bias before the penalties (plain draws, the first token, the rounds' verify rows and copy rounds alike; the drafter's rows untouched, so the acceptance keeps the biased distribution) and keep its raw rows, whose log-softmax (the machines' vocabulary halves merged exactly) gives each emitted token's record. A request without these fields runs the same calls and gets the same tokens as before
- API: `/v1/responses` (OpenAI's Responses API on the chat path, `server/responses.py`; idea and test scenarios from oneES1's PR #2) — what Codex CLI and the OpenAI Agents SDK send: `input` items and `instructions`, function / namespace (shown to the model as `<namespace>__<name>`, the calls split back) / custom (freeform) tools and their results, hosted tools (`web_search`, `mcp`, `code_interpreter` …) dropped as vLLM drops them (this server runs no tool), hosted calls in a history kept when they hold their result, `reasoning.effort` (ultra / persistent → max), `text.format` → `response_format`; named SSE events, with `: ping` after 25 s without a line. `store` (default true), `GET /v1/responses/{id}` and `previous_response_id` from a store taken at start before the KV pool (`server.responses_store_mib` 64, `server.responses_store_seconds` 3600), apart for each API key (`server.api_key`: several keys apart by commas); `background: true` (answered at once as `queued`, `GET` polls, `POST /v1/responses/{id}/cancel` stops it; `store` false or `stream` a 400; 64 at once, 16 an API key, 429 beyond); `truncation: "auto"` a 400, as TensorFold. A turn is the chat endpoint's own (the same template, efforts, thinking budget, loop guard, grammar, parser and scheduler): a Responses request and the chat request it converts to make the same engine calls
- tool calls: streamed live as the model writes them (Mia's DeepSeek-V4.1 0048, TensorFold's tool streamer; common `proto/stream.py` LiveCalls): a call's header (index, id, type, name, arguments `""`) once its name is whole, then its arguments in pieces as they decode (a key with its opening, a string value as JSON-escaped pieces, a typed value when it closes; nothing the parse could still change), the rest and the call under the same id at its parse; a call whose parse differs or never comes gets no more pieces and a warning. On for a streamed reply with tools offered when more than one call is allowed (`parallel_tool_calls` false or a named call: whole at its parse, as before). `/v1/responses`: a call's item opens at its header, each piece a `function_call_arguments.delta` (a custom tool's `input` decoded into `custom_tool_call_input.delta`). Hy4.1: the block's first call (`<arg_key>` / `<arg_value>` as TensorFold streams GLM's; string-only schemas in pieces), the rest at the block's end; a key written twice streams twice, as vLLM's `hy_v4` parser does ("Preserve duplicate occurrences"): the pieces join to the stream's own arguments, the parse keeps the later value
- API: `response_format` `json_object` / `json_schema` (and `/v1/responses` `text.format`): the answer under the schema's grammar (xgrammar, vLLM's structured-output backend) — with thinking on, the thinking stays free and the grammar starts after `</think>` (TensorFold's `after`, vLLM's reasoning-end gate), with thinking off from the first token; beside `tools`, `tool_choice` `auto` puts the schema's grammar in the place of the calls (TensorFold's rule), `required` or a named function with it is a 400; the model gets the grammar path (the binding's `spec_mask` → core `Spec` `gm_set`, `grammar_vocab` from the common `proto/tokens.byte_level_vocab`) and xgrammar 0.2.9 in its image
- API: vLLM's `stop_token_ids` (each ends the reply as an end token: not in the text, finish `stop`) and `min_tokens` (the end tokens and `stop_token_ids` masked until the reply has that many tokens)
- `[prefix]` on (common `server/diskcache.py`, `core/disk_io.h`; `serve.toml` default off, on in this engine's `serve.model.toml`): an idle conversation's reusable prefix (its KV and its prompt-end checkpoint, P146) is saved to each node's own disk (folders `0700`, files `0600`; 64 GiB a node at most, least recently used out) after 10 s idle or before its slot's memory goes to another request, and a later request that starts with it restores it instead of prefilling when reading it is faster — kept in the KV pool while there is room (`prefix.resident_gib`), then in the OS page cache, then on disk, and across restarts; a node's missing, damaged or other-version part (weights, engine, patches, KV layout) sends every node to a normal prefill; prompts with images or video are not saved. Fixed cost: 16 MiB of pinned host memory a node, out of the KV pool's budget and counted by the start's memory check. `./start.sh check` has a `prefix` line (free disk against `disk_gib` + 20 GiB; below it the start turns saving off). TP2 check (`engine/tests/disk_check.py`): a 131,071-token point, the bytes below the point = the source's = a cold read's on both ranks, the same greedy tokens after it, a damaged part on one rank → both ranks read from 0, four slots each saved and restored the same; saved in 0.96 s (0.95 GB a rank), restored in 0.25 s against a 31.6 s prefill (measured with the earlier 16 × 8 MiB buffers; the 8 × 2 MiB ones measured within 0.1 s on DSV4.1 / Flash); three decoding beside a restore 74.7 → 76.7 ms a round
- common: P812 `dist_sample` (the verify round's accept from each rank's vocabulary part, tokens bitwise the full-row accept's; off by default, in this engine's list) and P813 `spec_tree` (tree verification: side branches beside each sequence's drafts in one target step, exact at every temperature; in the library, taken by Muse Glimmer only) — outputs unchanged
- image `hy41-plus:5c3daa4b` (xgrammar 0.2.9 + transformers 5.17.0 added for `response_format`; a new tag — the engine is compiled again at the first start)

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
