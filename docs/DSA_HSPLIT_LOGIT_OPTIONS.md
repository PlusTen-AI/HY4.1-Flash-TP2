# Making P4803 prefill independent of query grouping

**Recommendation.** Keep the deployed gather and merge guards. Give each query a fixed sequence of 16-key tiles from its own sorted list. Start with a simple implementation as a reference, then recover sharing where it preserves each query's tile boundaries and order.

## What to isolate first

The [GB10 run](DSA_HSPLIT_DEPLOYMENT.md#revised-hardware-regression) kept P4803 on. At M=1024, the eager and 512/512 schedules agreed on rows 0 and 64. Maximum absolute logit differences were 1.162668 on row 639 and 0.786069 on row 1022. At M=1536, 768/768 preserved the triples and all sampled rows matched. These are observations on one input. They do not establish the effect on predicted tokens.

[`k_union`](../engine/src/kernels/attn/attn.cu#L1488) sorts a triple's combined keys before [the kernel](../engine/src/kernels/attn/p2043_core_pfr.cuh#L112) cuts them into tiles. A masked key can move another key across a tile boundary. Each tile has its own [softmax reference and BF16 rounding](../engine/src/kernels/attn/p2043_core_pfr.cuh#L339). For example, 16 consecutive selected keys fit in one tile. Four extra keys from a neighbor inserted before them split the same 16 keys into 12 and 4. Masking preserves which keys contribute, but the reduction can change.

First extend [`test_attn_pf.py --hs`](../engine/tests/test_attn_pf.py#L179) on a development GPU. Use [`m.core_hs`](../engine/tests/bind/latent.cpp#L130) to compare a query alone (M=1 at the kernel entry) with that query in each slot of a triple. Keep its Q, list, row metadata, sink, KV and peer data identical. Keep the original chunk's `krow` base and `kp0`. Change only the neighboring lists, including an insertion that moves a high-scoring key across a tile boundary. Compare the BF16 attention output directly on both rank views. This isolates the mechanism from scheduling, model weights and later layers. If it does not reproduce, check the first differing layer's selected keys and inputs before pursuing a kernel change.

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
