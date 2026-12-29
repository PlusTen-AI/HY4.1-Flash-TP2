# P4803 fix review

This review covers the earlier gather and merge patch. The branch also implements [query-independent tiles](DSA_HSPLIT_LOGIT_OPTIONS.md#gb10-kernel-measurements) and [strict TP2 comparisons](DSA_HSPLIT_DEPLOYMENT.md#independent-tiles-and-identical-tile-sharing). The archived patches predate the tile changes.

The [one-line deletion](../patches/0001-hy41-dsa_hsplit-eager-dsa-ctx-gather.patch) restores the missing eager gather. I recommend the [combined patch](../patches/alternative-hy41-dsa_hsplit-gather-and-merge.patch) for 2.0.10 and 2.0.11. Apply it directly to an unmodified checkout. The two patches overlap.

## What the deletion misses

**A short final lane can consume stale partials.** For a 1,025-row chunk, the default lane calculation gives 512, 512, 1 ([lanes.cc](../engine/src/core/lanes.cc#L6)). P4803 writes the final attention output to `o_` and skips the partial exchange ([layer.cc](../engine/src/model/layer.cc#L512)). But [outmg](../engine/src/model/layer.cc#L136) tests the lane's row count. Layer 0 uses BF16, so its one-row lane qualifies for P2041 and [attn.out](../engine/src/model/layer.cc#L341) reads `part_` and `recv_` instead of `o_`. This happens even at position zero. The fix requires `!hs_on_` for that merge. Coherent text at 9,218 prompt tokens is compatible with a wrong intermediate row.

**A skipped callback still changes decode scheduling.** [build_dec](../engine/src/core/program.cc#L377) schedules weight prefetches before the callback executes. Removing the gate added 12 L2 prefetch points in the tested decode and verify plans and changed the ranges of earlier windows. The latency impact is unmeasured.

The combined patch uses only row count, side-stream mode and patch state for plan eligibility. [Program::plan](../engine/src/core/program.cc#L224) keys all three. At 65 or more rows, only decode and verify can use the side-stream path. Sequence count, alignment, prefix length and slot remain runtime decisions. A plan first used at position 0 or 8,193 can safely serve position 8,192.

## Checks

The [43-case table](../evidence/dsa_hsplit_dispatch.tsv) records host dispatch. Counts agreed across both simulated ranks and both snapshots. A local C++ harness used the engine's step selection, layer table, planner, executor and DSA dispatch with synthetic weights. CUDA kernels, communication, graph replay and unrelated operations were stubbed. Each count is per rank. `missing` counts head-split core calls without a required prior gather. `invalid_merges` counts calls to `attn_out_merge` during head-split. `ctx_prefetches` counts prefetch points attached to `dsa.ctx`.

| Cases with the issue | Stock | Deletion | Combined |
|---|---:|---:|---:|
| Required gather missing | 15 | 0 | 0 |
| Invalid partial merge | 7 | 7 | 0 |
| Extra prefetch points at dsa.ctx | 0 | 6 | 0 |

Both versions passed patch application checks and host C++ syntax checks with stub headers. The 17:08 test (blob `4552760`) detected simulated missing gathers, incorrect merges, sparse logit changes and nonfinite outputs. On two GB10s running 2.0.10, both ranks passed all 13 bitwise checks and observed 12 peer gathers on each of 11 eligible eager calls. Only patch application was rechecked on 2.0.11 in this round.

The first test assumed that enabling P4803 on both paths kept the summation order fixed. Lane boundaries can change the three-query groups used to tile sparse attention. The 17:08 test compared exact results with matching groups and reported the remaining discrepancies separately. See the [hardware results and command](DSA_HSPLIT_DEPLOYMENT.md#revised-hardware-regression).
