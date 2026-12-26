# Hy4.1 flash — what one forward pass computes

The math this engine implements, as the official serving stack computes it on NVIDIA Blackwell. Sources (all read
only, `ref/COMMITS.txt`):

- **Numerics: vLLM main @ `c5b74da`** (Apache-2.0) — `vllm/models/hy_v4_flash/*`, `vllm/models/hy_v4/*`; Hy4.1 support
  is PR #77374 (merge `a8a0566`, 2026-12-24). The model card's image `vllm/vllm-openai:hy41-flash` is built from an
  unpublished commit `fb3ddf7` (label `inferactinc/hy4-oss:…-fb3ddf7-hpc96be0af`); the public main after #77374 is its
  readable counterpart. Tencent's HPC-Ops is in that image but off by default (`VLLM_ENABLE_HPC_OPS=0`).
- Kernels whose arithmetic vLLM delegates: `humming-kernels` 0.1.21.post1 (`vllm-project/humming` @ `4d4bbbf`, the
  INT4 W4A8 experts on Blackwell), DeepGEMM (block-FP8 linears, UE8M0 scales — §Linear layers).
- Cross-checks: SGLang main @ `ec48e9e` (its Blackwell INT4 path differs: W4A16, §Linear layers), transformers
  PR #50903 (training-aligned).
- Checkpoint `tencent/Hy4.1-flash-INT4` @ `511b3709` (compressed-tensors, mixed precision). Target architecture = Hy4
  flash (HY4's `docs/model.md` on this repo's branch HY4, vLLM @ `c58be70`): every `text_config` key is the same except
  `engram_fp8_embedding` (true → **false**: BF16 Engram tables). The drafter (DFly2.1) and the formats are new.

The target sections below (iHC, Engram, attention, IndexPool, MoE routing) are Hy4's math, re-read against `c5b74da`
for the points listed in "Re-verify"; the stage-1 reference forward is written from `c5b74da` itself. Names in `code`
are checkpoint tensor names under `model.layers.N.` unless said otherwise.

## Shapes

| | |
|---|---|
| hidden H | 3072, residual carried as 4 streams (iHC, `hc_mult` 4, no stream mixing) |
| layers | 42: layer 0 dense FFN, 1–41 MoE. Attention: 12 DSA (0, 1, 5, 9, …, 41) + 30 SWA (the rest) |
| vocab | 120,832 · bos 120000 `<｜hy_start:opensource｜>` · eos 120025 `<｜hy_end:opensource｜>` · pad 120002 |
| MLA (both kinds) | q_lora 1024, kv_lora 512, qk 192 nope + 64 rope, v 256, elementwise output gate, learnable sink |
| DSA | 32 heads, RoPE θ 1e7, IndexPool selection (≤ 2048 tokens: 511 groups of 4 + own group) |
| SWA | 64 heads, RoPE θ 1e4, window 512 (511 previous + current) |
| IndexPool | 16 heads × 128, groups of 4 tokens, gated pooling, FP8 scoring |
| MoE | 512 routed (top 16, sigmoid + bias, scale 3.998) in a shared 1536 latent, expert inter 1536, SwiGLU clamp 10; 1 shared expert (inter 1536) on H |
| dense FFN | inter 13824 (layer 0) |
| Engram | layers 1, 11, 21, 31: bigram + trigram hash, 8 heads each × 96, ~165.0M rows a layer, **BF16** (126.72 GB) |
| vision | 27-layer ViT (hidden 1152, 16 heads, patch 16, 2D RoPE), 2×2 merge → RMSNorm-MLP adapter → H |
| draft | DFly2.1, 5 layers under `model.dfly_layers.*`, block 8 (anchor + 7), own FP8 lm_head, INT4 logit correction |

Every RMSNorm: `x · rsqrt(mean(x²) + 1e-5) · w` in fp32, one rounding to bf16 (except where noted).

## Linear layers — formats (official Blackwell path)

| tensors | stored | official compute (vLLM `c5b74da`, SM100) |
|---|---|---|
| routed experts, layers 1–41: `mlp.experts.gate_up_proj_packed` I32 [512, 3072, 192] + `_scale` BF16 [512, 3072, 12]; `down_proj_packed` [512, 1536, 192] + scale [512, 1536, 12] | INT4 symmetric, group 128 along K, offset-binary nibbles (8 a word), BF16 group scales | **W4A8** through Humming (`fused_moe/oracle/w4a8.py:59-97`: CUTLASS is SM90 only, Humming `uint4` × `float8e4m3`, `allow_input_schema_fallback=False`) |
| attention `q_b_proj`, `linear_gate`, `o_proj`, layers 1–41 | FP8 e4m3, block 128 × 128, BF16 block scales | **W8A8 via DeepGEMM with UE8M0 scales** (`kernels/linear/__init__.py:424-436` priority; FlashInfer's block kernel is SM90 only, `utils/flashinfer.py:1426-1432`; `VLLM_USE_DEEP_GEMM`=1, `VLLM_USE_DEEP_GEMM_E8M0`=1, `utils/deep_gemm.py:86-107`) |
| layer 0's q_b / gate / o (`ignore`), q_a, kv_a (fused), kv_b, indexer query / token_key / head_weight, router `mlp.gate`, shared expert, latent `routed_expert_down/up_proj`, dense FFN, Engram key / value projections, lm_head, embedding | BF16 | BF16 × BF16, fp32 accumulate (router and lm_head in fp32: `fast_op_fp32_linear_gemm`, `enable_lm_head_fp32`) |
| pooling `key_value/key_gate_projection`, `key_norm`, `intra_group_ape`, iHC mixers, sinks, `e_score_correction_bias` | F32 | fp32 |
| vision tower, adapter | BF16 | BF16 |

**INT4 W4A8 expert GEMM** (Humming `mainloop_arith.cuh:243-450`, `process_input/quantization.cuh:525-575`):

```
activation (per token, the GEMM input row of this rank):  s_a = max(amax(x), 1e-30) / 448   (fp32)
                                                          q   = e4m3_rn_sat(x · (1 / s_a))
weight:   w[n, k] = nibble − 8 ∈ [−8, 7] (exact in e4m3);  s_w[n, g] = fp32(bf16 scale), g = k / 128
GEMM:     for g ascending:  P_g = Σ_{k ∈ g} q[k] · w[n, k]   (e4m3 × e4m3 MMA from 0, fp32)
                            acc = fma(P_g, s_w[n, g], acc)
          y[n] = bf16(acc · s_a)          (token scale in the epilogue — re-verify, epilogue_arith.cuh)
```

The SM90 CUTLASS W4A8 path rounds the group scales to FP8 against a per-channel alpha (`oracle/w4a8.py:180-185`
`cutlass_pack_scale_fp8`) — Hopper only, not the reference. SGLang main runs this checkpoint's experts on Blackwell
as **Triton W4A16** (bf16 activations: cookbook `Hy4.1-flash.mdx:125,229`, "untuned fallback").

**Block-FP8 linear (DeepGEMM UE8M0)** (`quantization/utils/fp8_utils.py:1142-1192, 1235-1254`, `kernels/linear/fp8/deep_gemm.py:35-45`):

```
load:      W = dequant(e4m3 · fp32(bf16 block scale)) in fp32;  per 128 × 128 block:
           sf = 2^ceil(log2(max(amax, 1e-4) / 448));  W' = e4m3(W · (1 / sf))       # re-rounded once at load
activation per token per 128-k group: s = 2^ceil(log2(max(amax, 1e-10) / 448)); q = e4m3(clamp(x / s, ±448))
GEMM:      both UE8M0 scales in the block-scaled MMA, fp32 accumulate, bf16 out
```

The stored BF16 block scales are therefore not what the official Blackwell engine multiplies by: it re-rounds those
FP8 weights to power-of-two block scales once at load. (Without DeepGEMM — SM90's FlashInfer path or CUTLASS — the
stored BF16 scales are kept exactly.)

## iHC (every sublayer: attention and FFN)

Per layer two mixers (`hc_attn_layer.hc_pre`, `hc_mlp_layer.hc_pre`): `hc_fn` [8, 4H] fp32, `hc_base` [8],
`hc_scale` [2]. Residual `R` [T, 4, H] bf16. Layer 0 starts from `R = [e, e, e, e]`.

```
F      = R.flatten (fp32, 12288)
mix    = (F @ hc_fnᵀ) · rsqrt(mean(F²) + 1e-5)
pre_j  = sigmoid(mix_j · scale0 + base_j) + 1e-6                 j = 0..3
post_j = 2 · sigmoid(mix_{4+j} · scale1 + base_{4+j}) + 1e-6
input  = RMSNorm_w(Σ_j pre_j · R_j)     # fp32 sum, not rounded before the norm (vLLM's fused boundary op)
...    y = sublayer(input)              # bf16, ends in its post norm
R'_j   = bf16(fma(post_j, y, R_j))
```

After layer 41: `pre_j = sigmoid((F @ hc_head_fnᵀ)_j · rsqrt(mean(F²)+1e-5) · scale + base_j) + 1e-6`,
`h = bf16(Σ_j pre_j R_j)` → `model.norm` → `lm_head` (BF16 weights, fp32 accumulation and fp32 logits).

## Engram (layers 1, 11, 21, 31)

Added to all four streams right before that layer's attention pre. The config's `engram_layer_ids` [2, 12, 22, 32]
are 1-based; the hash seeds and prime tables are keyed by those ids (`common/engram.py`, `engram_ops.py`).

```
c_s   = token_map[tok_{t−s}], s = 0, 1, 2       # token_map = engram_layer.lookup_table I32 [120818], padded-vocab ids hash as pad
m     = default_rng(10007·id).integers(0, (INT64_MAX // (max(lookup)+1)) // 2, 3) · 2 + 1   (int64)
h2    = c0·m0 ^ c1·m1 ;  h3 = h2 ^ c2·m2
row_k = Table[(k < 8 ? h2 % p2[k] : h3 % p3[k−8]) + offset_k]           k = 0..15 (primes: engram_layer_head_vocab_sizes)
token 120002 (pad): no update
X     = concat_k bf16(RMSNorm_{eps32}(row_k) · lookup_per_head_norms.k)  # rows are BF16 [96] as stored; eps32 = 1.19e-7
P     = X @ [key_projs.0..3 ; value_proj]ᵀ + bias                        # [T, 5H] bf16
for stream c:
  kn  = bf16(RMSNorm_{eps32}(k_c) · norm_key.c);  qn = bf16(RMSNorm_{eps32}(R_c) · norm_query.c)
  d   = bf16(bf16(Σ_fp32 bf16(kn·qn)) / √3072);   g = bf16(sigmoid(sign(d) · bf16(sqrt(max(|d|, 1e-6)))))
  R_c = bf16(R_c + bf16((g + unified_per_hc_scales.c) · unified_pre_gamma · RMSNorm_{eps32}(v)))
```

Official placement: the table in pinned host memory read through UVA (`FlashEmbedding` `cpu_offload`,
`common/engram.py:200-242`), split across TP ranks by hash head (`head_range`), rows gathered on a side stream ahead of
the layer (`prepare_lookup`, PR #70039). Context: the two previous token ids only (nothing to roll back).

## Attention: MLA, the same absorbed form for both kinds

```
[c_q | kv] = x @ [q_a_proj ; kv_a_proj_with_mqa]ᵀ                 # 1024 | 576, BF16 (one fused GEMM)
c_q  = RMSNorm(c_q; q_a_layernorm);  c_kv = RMSNorm(kv[:512]; kv_a_layernorm);  k_pe = RoPE(kv[512:])
q    = c_q @ q_b_projᵀ → per head [q_nope 192 | q_pe 64];  q_pe = RoPE(q_pe)      # FP8 W8A8 (layer 0 BF16)
gate = x @ linear_gateᵀ                                           # [heads·256], FP8 W8A8 (layer 0 BF16)
ql_h = bf16(q_nope_h @ W_UK_h)  [512];   Q_h = [ql_h | q_pe_h]    # W_UK, W_UV from kv_b_proj (BF16)
cache row j = [c_kv_j | k_pe_j]  (576 bf16, kv_cache_dtype "auto")
s_hj = (Q_h · row_j) / 16                                         # scale 256^-½, j ∈ I_t
o_h  = softmax_j(s_h) · c_kv  [512];   o_h *= e^lse / (e^lse + e^sink_h)          # learnable_sink_param, fp32
out  = bf16( bf16(bf16(o_h) @ W_UV_hᵀ) ⊙ sigmoid(gate_h) )        # fused_sigmoid_gate_mul keeps the rounded product
y    = post_proj_norm(out @ o_projᵀ)                              # FP8 W8A8 (layer 0 BF16); all-reduce fused with the norm
```

RoPE: interleaved pairs on the last 64 dims (GPT-J style), `inv_j = θ^(−2j/64)`, bf16 cos/sin table, fp32 math, bf16
out. For text the interleaved M-RoPE (section [12, 10, 10]) is 1-D RoPE with position = token index; image tokens take
the 3-D positions of `common/mrope.py`. Index sets: SWA `I_t = [max(0, p−511) … p]`; DSA from IndexPool. Below 2048
tokens of context DSA selects everything.

## IndexPool (DSA layers)

```
k̃_t  = bf16(RMSNorm(x_t @ token_key_projectionᵀ; token_key_norm))             [128]
group g = tokens 4g..4g+3, written when 4g+3 exists:
  [V | G] = k̃[4g..4g+3] @ [key_value_projection ; key_gate_projection]ᵀ     fp32, [4, 256]
  w_r     = softmax_r(G[r] + intra_group_ape[r]) per channel;  P = Σ_r V[r]·w_r      (r ascending)
  k̄_g     = bf16(RMSNorm_fp32(P; key_norm));  (k8_g, s_g) = RFQ(k̄_g, pos 4g)
query:  qi = bf16(c_q @ query_projectionᵀ) [16, 128];  (q8_h, sq_h) = RFQ(qi_h, p)
        w_h = fp32(bf16(x @ head_weight_projectionᵀ)_h) · 16^-½ · 128^-½ · sq_h
RFQ(v, pos) = RoPE on v[64:128] (fp32, bf16, de-interleaved) → H128 / √128 → s = 2^ceil(log2(max(amax, 1e-4)/448)), e4m3(clamp(y/s))
score   L_g = Σ_h w_h · ReLU(s_g · (q8_h · k8_g)),   g < p // 4
I_t     = expand(sort_ascending(top-min(511, p//4) groups)) ++ [4·(p//4) … p]       ≤ 2048
```

Ties: vLLM's top-k breaks exact ties by atomic order (not deterministic); ours: higher score, then lower group index.

## FFN

Layer 0 dense (BF16): `z = post_fc2_norm(bf16(bf16(silu(g))·u) @ down_projᵀ)`.

MoE (1–41):

```
logit = fp32(x) @ fp32(gate.weight)ᵀ;  s = sigmoid(logit)                   # [512]
sel   = top16(s + e_score_correction_bias);  w_k = s_sel_k · 3.998 / (Σ_k s_sel_k + 1e-20)
xl    = x @ routed_expert_down_projᵀ                                         # [1536] bf16, shared by all experts
per slot k (e = sel_k):                                                      # experts W4A8 (above)
  [g | u] = W4A8(xl, experts.gate_up_proj[e]);  g = min(g, 10);  u = clamp(u, −10, 10)
  h       = bf16(silu(g)·u)            → W4A8 input: per-token FP8 over this rank's K slice of h (re-verify the fused activation)
  o_k     = W4A8(h, experts.down_proj[e]) · w_k
yl    = Σ_k o_k                                                              # TopKWeightAndReduce order (re-verify)
z     = combine_output_norm(bf16(shared(x) + yl @ routed_expert_up_projᵀ))   # shared expert BF16, no clamp
```

The down GEMM's per-token activation scale covers the K this rank holds: the full 1536 under expert parallelism (the
model card's `--enable-expert-parallel`), each rank's slice under plain TP. Both are the official engine's behaviour
for its layout.

## Vision (both ranks, before the prompt rows)

`vit.*` (`hy_v4/common/vision.py`, `mm_preprocess.py`, `vl_model.py`): smart_resize to multiples of 32 within 4,096 –
4,194,304 px (bicubic, antialias) → 16×16 patch Conv2d + bilinear-interpolated 128×128 position table → 27 blocks of
`x + attn(LN(x))`, `x + MLP(LN(x))` (16 heads of 72, GELU MLP 4304, full attention per image, **no RoPE**: `use_2d_rope`
absent → False) → adapter: RMSNorm, 2×2 Conv2d merge, MLP → 3072. The template writes `Picture N:
<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>`; the pad expands to
R = (gh/2)·(gw/2 + 1) rows replaced by the tower's rows, the extra column of each row a learned newline vector (token
120121 itself unused). M-RoPE positions (`vl_model.py:262-352`): image rows t = s, h = s + i, w = s + j; the next text
position s + max(gh/2, gw/2 + 1). Engram skips the image pad id 120120 (`engram.py:195`). All BF16.

## DFly2.1 draft (`model.dfly_layers.*`) — full derivation in `results/runs/2026-12-25-hy41/dfly21.md`

```
inputs from the last accepted row r: bonus token b, anchor = pos(r) + 1, the target's final hidden h_tgt (after
hc_head + model.norm), the IndexPool selections of layers 25, 29, 33, 37, 41 at r
rows j = 0..N−1 (N = 7 in the official recipe; sample_from_anchor): token (j == 0 ? b : 120009), position anchor + j
E   = embed(tokens);  f = eh_proj([RMS_enorm(E_0) ; RMS_hnorm(h_tgt)])      # BF16 6144 → 3072
E_0 += gate⊙f;  E_1 += gate1⊙f;  E_2 += gate2⊙f                              # fuse012
5 layers, plain pre-norm residual (no iHC): MLA as above (own q_a/kv_a/kv_b BF16, q_b/gate/o FP8 block, 32 heads,
   sink, post_proj_norm) over target layer t_l's cache: I = {i ∈ sel_{t_l}(r) : i < anchor} ++ causal block rows; the
   block rows write their (c_kv, k_pe) into t_l's cache at anchor + j;  then dense SwiGLU 9216 (FP8 block)
H   = final_norm(x);  L_s = lm_head_dfly(H_s)                                # own FP8-block head, bf16 logits
s = 0..N−1:  z = [RMS(H_s) ; RMS(embed(prev_s))]  (prev_0 = b, prev_s = d_{s−1})
             low_s = down(silu(gate(z)) ⊙ up(z)) · slot_scale[s]            # INT4 W4A8, rank 128, 7 slots
             d_s = argmax(L_s + bf16(out_proj(low_s)))                       # 128 → 120832 INT4 W4A8
conf_s = sigmoid(conf_proj([H_s ; low_s]))                                   # read only by adaptive verification (off)
```

Verify: the target runs [b, d_0 … d_{N−1}]; standard speculative sampling with greedy (one-hot) drafts — accept d
with p(d), else resample from p without d; all accepted → bonus from the last row. DFly allows only `standard` (and the
lossy, opt-in `synthetic`) rejection; `probabilistic` drafts (q from the request's temperature) are an option, off.

## Caches (per token, bf16 as the official default)

- MLA row `[c_kv 512 | k_pe 64]` = 1152 B a layer. DSA layers keep the full history; SWA layers keep 512.
- IndexPool: per complete group 128 B e4m3 + 4 B scale (33 B a token a DSA layer), plus the open group's raw keys.
- Growing: 12 × (1152 + 33) = 14,220 B a token. Fixed a sequence: SWA 30 × 512 × 1152 B ≈ 16.9 MiB.
- `fp8_ds_mla` (656 B a row) is an official option (`--kv-cache-dtype fp8`, the Ascend recipes and vLLM's SM120
  path), not the default.
- After a rejection: shorten the length; recompute any group whose last member was rejected.

## Sampling and serving defaults (maker)

`generation_config`: temperature 0.9, top_p 1.0, top_k −1; eos 120025. Card: "Recommended sampling parameters:
temperature=0.9, top_p=1.0". Reasoning effort: `high` (default, prompt ends in `<think:opensource>`) or `no_think`
(`<think:opensource></think:opensource>`); the template refuses any other value. Context 1,048,576. No official maximum output length
(card, vLLM recipe, SGLang cookbook). Parsers: vLLM `hy_v4` reasoning + tool parser. The chat template is byte-identical
to Hy4 flash's (`chat_template.jinja`, 17,235 B).

## Re-verify in the stage-1 reference forward (against `c5b74da`, not assumed)

- Humming's epilogue: where the per-token activation scale and the top-k weight enter (`epilogue_arith.cuh`,
  `fused_humming_moe.py` / `TopKWeightAndReduce*`), whether the SwiGLU clamp + quantization of h is fused (a bf16
  rounding of h or not), the slot-sum order.
- Commits since `c58be70` that touch the target path: `23b2463` (fused iHC boundary everywhere, fused q_a/kv_a),
  `6841d5f` (Engram pad hashing), `355bd23` (gate fusion; the rounded product is kept), `a93eab7` (adaptive
  verification, off by default).
