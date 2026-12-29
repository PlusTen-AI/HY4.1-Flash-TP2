# Making P4803 prefill independent of query grouping

**Implemented in two commits.** `bf425cc` gives each query its own 16-key tiles. `31fdbe0` shares loads across queries whose tiles match exactly. Both retain the gather and merge guards. See [kernel measurements](#gb10-kernel-measurements) and [the deployment record](DSA_HSPLIT_DEPLOYMENT.md).

## What to isolate first

The [GB10 run](DSA_HSPLIT_DEPLOYMENT.md#revised-hardware-regression) kept P4803 on. At M=1024, the eager and 512/512 schedules agreed on rows 0 and 64. Maximum absolute logit differences were 1.162668 on row 639 and 0.786069 on row 1022. At M=1536, 768/768 preserved the triples and all sampled rows matched. These are observations on one input. They do not establish the effect on predicted tokens.

In `5edd3d6`, `k_union` sorted a triple's combined keys before the kernel cut them into tiles. A masked key can move another key across a tile boundary. Each tile has its own [softmax reference and BF16 rounding](../engine/src/kernels/attn/p2043_core_pfr.cuh#L339). For example, 16 consecutive selected keys fit in one tile. Four extra keys from a neighbor inserted before them split the same 16 keys into 12 and 4. Masking preserves which keys contribute, but the reduction can change.

[`test_attn_pf.py --hs`](../engine/tests/test_attn_pf.py#L179) compares a query alone with the same query in each slot of a triple and in a pair. It holds Q, list, row metadata, sink, KV, peer data and chunk base fixed. Inserting four masked keys moves a high-scoring key across a tile boundary in the old implementation. This isolates the mechanism from scheduling, model weights and later layers.

## GB10 kernel measurements

[`k_hs_tiles`](../engine/src/kernels/attn/attn.cu#L1488) merges by first position, breaking ties by row. First positions strictly increase within a row. This gives at most one candidate per other row. Checking all remaining entries, including padding, handles identical first positions with different interiors or lengths. Each matching tile's earliest owner emits it once. The [consumer](../engine/src/kernels/attn/p2043_core_pfr.cuh#L215) uses one validity mask for those owners.

On one GB10 the old kernel failed every grouping comparison (both rank views × P2049 on/off × exact P on/off). Both new versions passed all eight with zero difference. The optimized test also checks the number of distinct tiles and reconstructs each query's list, including shifted matches, partial tiles and the 6,144-entry maximum.

| Prefix | Original | Independent | Shared | Shared vs independent | Producer tiles, independent → shared |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.259 ms | 26.922 ms | 19.405 ms | −27.9% | 918,528 → 739,279 |
| 8,192 | 11.165 ms | 31.539 ms | 25.643 ms | −18.7% | 1,048,576 → 935,909 |

[Kernel log](../evidence/hs-tiles-kernel-20261229.log) from `python3 engine/tests/test_attn_pf.py --hs` on 8,192 synthetic queries. Medians cover one rank's head-split core with the packer, using 9 rounds for the original and 15 for each new version. Runs were separate, with an idle server resident. The original was faster but changed results with grouping. The FP32 reference check passed on 96 sampled rows per prefix.

The `ref1` and `shared2` runs also recorded SHA-256 of the contiguous BF16 output bytes per rank view and the sum of padded record lengths before timing. The four pairs of digests matched across all output rows. The synthetic generator advances between prefixes in this test, unlike the separate CPU estimate below. The `final` run used the checked-in test without the extra logging.

## Implementation choices

1. **Independent tiles per query.** Replace the scalar key merge with a tile packer. Slice each valid list into groups of 16 first. Interleave the three streams in tile order. Mark the owning row with the existing mask bits. For partial tiles, use zero membership bits and a safe in-range position for padding because the producer [fetches the key before applying the mask](../engine/src/kernels/attn/p2043_core_pfr.cuh#L212). Never pass a `-1` sentinel to `hs_ptr`. A consumer already [skips tiles with an empty mask](../engine/src/kernels/attn/p2043_core_pfr.cuh#L296). The worst case is 3 × 128 × 16 = 6,144 entries, which fits [the existing record](../engine/src/kernels/attn/attn.cu#L844). Test both P2049 paths. No change to TP2 communication is needed.

2. **Recover sharing without changing the math.** Merge streams of whole tiles in ascending first-key order, breaking ties by the ordered positions and valid length. Combine masks only for identical tiles, even when they occur at different list offsets. Filtering the packed stream by any row's mask must reproduce its independent tiles exactly. If loads still dominate, investigate sharing KV loads through a small buffer while assembling separate per-row tiles. Fall back to an independent load if a key is unavailable.

3. **Lower-cost mitigation for lane scheduling only.** Restart triples at each absolute 256-row boundary. [Lane offsets](../engine/src/model/model.cc#L1272) are multiples of 256 and eligible chunk starts are multiples of 512. Each full block gets 85 triples and one singleton. A host check for M=1024 found 514 rows whose group members changed between eager and 512/512, falling to zero with this rule. These are group counts, not measured logit changes. Update the union builder, producer, consumer, item counts, [workspace sizing](../engine/src/model/model.cc#L416) and [lane offsets](../engine/src/model/layer.cc#L141) together. Truncating M=65 or 640 can still change its final group. This is inadequate for full chunk invariance.

4. **Operational fallback.** Disabling `dsa_hsplit` gave identical eager and lane results in the earlier diagnostic. It brings back position-split partial exchange and merging. Use it if reproducibility is urgent and measure the throughput impact. It changes the arithmetic relative to P4803, so historical P4803 logits can still differ.

## Estimated tradeoff

CPU counts using the repository's [synthetic list generator](../engine/tests/test_attn_pf.py#L65), NumPy 1.26.3, seed 20261226 reset per prefix, 8,192 rows, `keep=0.9`, one uninterrupted sequence of triples. A producer tile is one 16-key buffer fill. A row-tile is one query processing a tile with a nonempty mask. These counts are neither GPU timings nor measurements of device memory traffic.

| Prefix | Current producer tiles | Independent | Identical tiles shared | Row-tiles, current → proposed |
|---:|---:|---:|---:|---:|
| 0 | 350,026 | 918,528 | 739,279 | 1,048,815 → 918,528 |
| 8,192 | 417,010 | 1,048,576 | 936,214 | 1,249,167 → 1,048,576 |
| 131,072 | 420,288 | 1,048,576 | 940,228 | 1,258,755 → 1,048,576 |

For each triple, count the distinct valid positions rounded up to tiles for the current producer. Count the distinct 16-key tuples including valid length for the shared variant. The CPU check reconstructed every input row's ordered tiles exactly from the proposed shared records. At prefix 8,192, this design needs 2.25× as many producer tiles while processing 16% fewer row-tiles. Benchmark both kernel time and end-to-end prefill before selecting a default.

## Acceptance

- Require the single-query and regrouped kernel results to match bit for bit. Retain the FP32 comparison in `test_attn_pf.py --hs`.
- On TP2, make rows 639 and 1022 at M=1024 strict again. Restore the original sparse final-row comparisons for M=65, 640 and 1023 against M=1024, with the same prefix. Preserve the current gather counts, buffer reuse, aligned M=1536 and short-lane M=1025 checks.
- Test identical prefixes with different following tokens. Check exact logits for the shared rows while both schedules use P4803. Verify cold and restored prefixes separately.
- Use [`gate.py --pf both`](../engine/tests/gate.py#L34) with reference dumps for the same weights to judge KL divergence, top-1 agreement and negative log likelihood. Report kernel latency and prefill throughput for short tails and full chunks. The position-split reference has a different reduction order and has its own numerical quality criteria.
