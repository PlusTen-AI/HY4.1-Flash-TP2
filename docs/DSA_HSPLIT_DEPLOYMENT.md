# P4803 combined fix — deployment and hardware validation (2026-12-29)

The first deployment fixed the peer gather and short-lane merge. See [the tile implementation](DSA_HSPLIT_LOGIT_OPTIONS.md#gb10-kernel-measurements) and [the latest two-rank test](#independent-tiles-and-identical-tile-sharing) for the subsequent kernel change.

Deployed the improved combined patch from `patches/alternative-hy41-dsa_hsplit-gather-and-merge.patch` (the fix recommended in `docs/DSA_HSPLIT_REVIEW.md`) to the live server checkout at `72df92d` (engine 2.0.10).

## Original gather and merge deployment

- `git apply` applied cleanly on head; `./start.sh restart --ablit` copied the tree to the worker and rebuilt the engine on both nodes (build 15 s).
- Server started with **default patches** (`./start.sh restart --ablit`, no `--set`): startup line includes `P4803 dsa_hsplit`, model `/models/Hy4.1-flash-INT4-ablit`, `/health` 200, 8 slots, context 1,048,576. The runtime workaround `--set patches.dsa_hsplit=false` is no longer needed.
- Server checkout is now dirty by design: modified `engine/src/model/layer.cc`, `engine/src/model/model.cc`, `engine/src/model/model.h`; untracked `engine/tests/check_dsa_hsplit.py` (from the patch). Commit line shows `72df92d +modified`.

## Cold API probes after the patch (P4803 on, ablit, defaults, greedy high, max_tokens 48)

`evidence/patched_probe_20261229.txt` (before the brief stop for the hardware test):

```text
8300 -> 8300 R=108  SANE
8832 -> 8834 R=642  SANE
9216 -> 9215 R=1023 SANE
9217 -> 9216 R=1024 SANE
9218 -> 9218 R=1026 SANE (1,025-row chunk -> lanes 512/512/1)
17009 -> 17012 R=628 SANE
25216 -> 25219 R=643 SANE
```

`evidence/patched_final_probe.txt` (after the first test and restart):

```text
8300 -> 8312 R=120  SANE
9216 -> 9216 R=1024 SANE
9218 -> 9219 R=1027 SANE
25216 -> 25219 R=643 SANE
```

All request lines verified `(reused 0)` in the server logs.

## First hardware regression (test blob `b436978`)

Ran `engine/tests/check_dsa_hsplit.py` on both ranks in fresh containers with the server's exact env, mounts and PYTHONPATH-free `/work/src` layout; both ranks exited 1:

```text
rank0: DSA logits differ in eager M=65, eager M=640, eager M=1023
rank1: DSA logits differ in eager M=65, eager M=640, eager M=1023
```

Logs: `evidence/hs-test-rank0-20261229-165145.log`, `evidence/hs-test-rank1-20261229-165145.log`.

The M=1,025 P2041 on/off checks passed (bitwise equal) at both starts (0 and 8,192).

## Why the first comparison failed

A follow-up diagnostic on the same hardware (`evidence/hs-diag-rank{0,1}-20261229-165320.log` and `hs-diag2-rank{0,1}-20261229-165452.log`) measured logit deltas:

```text
M=1024, start=8192, rows 0/64/639/1022:
  lanes hs-on  vs lanes hs-off : maxdiff 1.27256  meandiff 0.146629
  eager hs-on  vs eager hs-off : maxdiff 1.31854  meandiff 0.127968
  eager hs-on  vs lanes hs-on  : maxdiff 1.43981  meandiff 0.141347
  eager hs-off vs lanes hs-off : equal=True   maxdiff 0
  eager hs-on  vs lanes hs-off : maxdiff 1.31854
  lanes hs-on  vs eager hs-off : maxdiff 1.27256
eager M=65/640/1023, hs-on vs hs-off (same M): maxdiff 1.27-1.33, meandiff 0.15-0.17
```

Turning off P4803 changed the attention implementation. That comparison alone could not explain why two runs with P4803 **on** differed. The first test assumed that matching the causal prefix kept the arithmetic identical.

In the original kernel, `k_union` merged three consecutive queries' sparse key lists inside each lane. The attention kernel took 16 keys at a time from that union. Masked keys could still move the current query's keys across tile boundaries, changing [softmax scaling and BF16 rounding](../engine/src/kernels/attn/p2043_core_pfr.cuh#L339).

At M=65 and 640 the last groups contain two and one queries respectively. Extending the chunk can complete those groups. Also, the old M=1024 reference split at 512, shifting the groups for the second lane, including row 1022. The revised test keeps the prefix computation fixed and varies scheduling only for the final chunk.

## Revised hardware regression

On 2026-12-29 at 17:08 UTC the pair ran the test from the [combined patch](../patches/alternative-hy41-dsa_hsplit-gather-and-merge.patch). Both ranks passed at 17:09:46 UTC. See [rank 0](../evidence/hs-regression-rank0-20261229-170825.log) and [rank 1](../evidence/hs-regression-rank1-20261229-170825.log).

| Check on each rank | Result |
|---|---|
| Trace the final eager step after filling the prefix | All 11 eligible calls issued 12 peer gathers each, including calls after priming with zero and misaligned starts |
| Start 1024, M=65, 640, 1023, all keys selected | First and last rows matched the 1024-row reference bit for bit |
| Start 8192, same three sizes, sparse keys | Row 0 and the last complete group's final row (62, 638, 1022) matched the first lane of M=2048 bit for bit |
| Replay each sparse shape after a position-split step writes unrelated partials to `recv_` | All sampled rows, including the original last rows (64, 639, 1022), matched bit for bit |
| Start 8192, M=1536, eager vs 768/768 lanes | Rows 0, 64, 639, 767, 768, 1022 and 1535 matched bit for bit |
| Start 8192, M=1024, eager vs 512/512 lanes | Rows 0 and 64 matched bit for bit. Regrouped rows 639 and 1022 had maximum absolute logit differences of 1.162668 and 0.786069 |
| M=1025, lanes 512/512/1, P2041 on vs off at starts 0 and 8192 | The last row matched bit for bit at both starts |

The trace counts `X` calls of the peer KV payload size, `(start / 2) × 576 × 2` bytes per rank, only after the prefix. Each checked shape has a distinct peer payload size from its other gathers. All sampled logits must be finite. The test uses exact comparisons with no tolerance and reports the two regrouped rows separately. A same-shape replay checks repeatability after buffer reuse. It cannot establish that regrouping preserves logits.

**Issue observed at 17:08 UTC.** The M=1024 differences with P4803 enabled on both paths conflict with the chunk-invariance expectation in [design.md](../docs/design.md#L22) and [pf_rule.py](../engine/tests/pf_rule.py#L3). This run covers the gather and merge fixes. It does not settle the significance of the remaining differences for model quality or run the full `gate.py --pf` reference comparison.

## Reproduction of the 17:08 run

Commit `5edd3d6` contains the original gather and merge patch with the test blob `4552760`. The pair needs both GPUs free. The head ran

```sh
python3 server/control.py pair hsreg4552760 --ablit --timeout 240 -- \
  python3 -u engine/tests/check_dsa_hsplit.py \
  --model /models/Hy4.1-flash-INT4-ablit \
  --table /work/results/tables/Hy4.1-flash-INT4-ablit.tsv
```

## Service after the 17:08 run

After the test, `./start.sh start --ablit` restored `hy41-tp2-plus` on both nodes. The head started at 17:09:52 UTC. Both containers had zero restarts. Both checkouts matched the patch's three C++ files and test. The head served `home-spark1` with P4803 enabled and returned HTTP 200 on `/health`. For future restarts use `./start.sh restart --ablit`.

[Post-restart probes](../evidence/hs-regression-probes-20261229-171056.txt) used a fresh nonce, `/tokenize` to hit exact lengths, greedy sampling and high reasoning effort. Three responses hit the initial 128-token limit. With a 512-token budget all four fresh requests returned exactly `OK` and stopped normally at prompt lengths 8,258, 8,833, 9,216 and 9,218 (tail M=65, 640, 1023 and 1025). All eight server log entries showed `reused 0`.

## Independent tiles and identical-tile sharing

At 18:22 UTC the two GB10s tested commit `31fdbe0` on top of `bf425cc` and the existing gather and merge fix. The [kernel results](DSA_HSPLIT_LOGIT_OPTIONS.md#gb10-kernel-measurements) compare the three implementations. Use the branch directly. The archived patch in `patches/` stops at the earlier test revision.

With both GPUs free, the head ran

```sh
python3 server/control.py pair tiles31fdbe0 --ablit --timeout 330 -- \
  python3 -u engine/tests/check_dsa_hsplit.py \
  --model /models/Hy4.1-flash-INT4-ablit \
  --table /work/results/tables/Hy4.1-flash-INT4-ablit.tsv
```

[Both ranks passed](../evidence/hs-tiles-tp2-20261229-182258.log) at 18:24:40 UTC. Each rank passed 18 bitwise comparisons and observed all 12 peer gathers on all 11 eligible eager calls. At an 8,192-token prefix the M=1024 eager and two-lane outputs matched exactly at rows 0, 64, 510, 511, 512, 513, 639, 1022 and 1023. The maximum differences on rows 639 and 1022 fell from 1.162668 and 0.786069 to zero.

The original first and last rows of M=65, 640 and 1023 matched M=1024 exactly. Changing all subsequent token IDs left the logit vectors at rows 64 and 639 unchanged. The tests also retained the dense and complete-group controls, the buffer reuse checks, M=1536 and the P2041 one-row lane at both starts.

The ablit reference dumps and noise-floor files were absent from the test environment. The full `gate.py --pf both` reference quality check remains unrun. Exact repeatability within P4803 does not establish model-wide KL divergence, top-1 agreement or negative log likelihood.

## Service on the optimized kernel

The service restarted with `./start.sh start --ablit` and became ready at 18:25:30 UTC. Both nodes ran the same kernel and TP2 test sources from `31fdbe0`. The `home-spark1` endpoint kept the existing model, default patches including P4803, eight slots and 8,192-row chunks. Health returned HTTP 200.

[Request measurements](../evidence/hs-tiles-api-20261229.log) used identical prompt text before and after, distinct cache salts for cold requests, greedy sampling and no thinking. Each build returned exactly `OK` on eight cold requests and three immediate repeats. Repeats at 8,833, 9,216 and 9,218 tokens restored all but one prompt token via checkpoint. Each matched its corresponding cold answer and the returned log probabilities for the generated tokens.

| Prompt tokens | Cold runs per build | Median before | Median after | Change |
|---:|---:|---:|---:|---:|
| 8,258 | 3 | 2.0484 s | 2.2489 s | +9.8% |
| 9,216 | 3 | 2.1355 s | 2.3822 s | +11.6% |

These short probes measure end-to-end loopback request latency, including two output tokens. The optimized kernel restores consistent results in the tested cases and recovers some of the independent version's cost. Cold requests remained slower than with the original grouping. The sample is too small to estimate throughput under load.

Four additional cold prompts with high reasoning effort and a 512-token limit returned exactly `OK` at 8,258, 8,833, 9,216 and 9,218 tokens. All stopped normally with zero cached prompt tokens.
