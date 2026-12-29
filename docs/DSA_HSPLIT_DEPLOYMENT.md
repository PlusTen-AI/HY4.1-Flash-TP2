# P4803 combined fix — deployment and hardware validation (2026-12-29)

**Both GB10 ranks passed the [revised regression](#revised-hardware-regression) on 2.0.10.** The revision changes the test only. The server is back on the same ablit weights and default patches. A separate sensitivity to sparse query grouping remains reproducible.

Deployed the improved combined patch from `patches/alternative-hy41-dsa_hsplit-gather-and-merge.patch` (the fix recommended in `docs/DSA_HSPLIT_REVIEW.md`) to the live server checkout at `72df92d` (engine 2.0.10).

## Deployment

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

Within each lane, [`k_union`](../engine/src/kernels/attn/attn.cu#L1488) merges the sparse key lists of three consecutive queries. [The attention kernel](../engine/src/kernels/attn/p2043_core_pfr.cuh#L112) takes 16 keys at a time from that union. It masks other queries' keys, but those keys can still move the current query's keys across tile boundaries. This can change [the softmax scaling and BF16 rounding](../engine/src/kernels/attn/p2043_core_pfr.cuh#L339).

At M=65 and 640 the last groups contain two and one queries respectively. Extending the chunk can complete those groups. Also, the old M=1024 reference split at 512, shifting the groups for the second lane, including row 1022. The revised test keeps the prefix computation fixed and varies scheduling only for the final chunk.

## Revised hardware regression

On 2026-12-29 at 17:08 UTC the pair ran the [test](../engine/tests/check_dsa_hsplit.py) from the [combined patch](../patches/alternative-hy41-dsa_hsplit-gather-and-merge.patch). Both ranks passed at 17:09:46 UTC. See [rank 0](../evidence/hs-regression-rank0-20261229-170825.log) and [rank 1](../evidence/hs-regression-rank1-20261229-170825.log).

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

**Open issue.** The M=1024 differences with P4803 enabled on both paths conflict with the chunk-invariance expectation in [design.md](../docs/design.md#L22) and [pf_rule.py](../engine/tests/pf_rule.py#L3). This run covers the gather and merge fixes. It does not settle the significance of the remaining differences for model quality or run the full `gate.py --pf` reference comparison.

## Reproduction

On a fresh checkout apply the combined patch once. On a checkout with the earlier combined patch, replace only `engine/tests/check_dsa_hsplit.py` with [this copy](../engine/tests/check_dsa_hsplit.py) (Git blob `455276047cc067b663408328e732fcede886c186`). The pair needs both GPUs free. From the head checkout with this host's ablit model and table, the test command was

```sh
python3 server/control.py pair hsreg4552760 --ablit --timeout 240 -- \
  python3 -u engine/tests/check_dsa_hsplit.py \
  --model /models/Hy4.1-flash-INT4-ablit \
  --table /work/results/tables/Hy4.1-flash-INT4-ablit.tsv
```

## Final server state

After the test, `./start.sh start --ablit` restored `hy41-tp2-plus` on both nodes. The head started at 17:09:52 UTC. Both containers had zero restarts. Both checkouts matched the patch's three C++ files and test. The head served `home-spark1` with P4803 enabled and returned HTTP 200 on `/health`. For future restarts use `./start.sh restart --ablit`.

[Post-restart probes](../evidence/hs-regression-probes-20261229-171056.txt) used a fresh nonce, `/tokenize` to hit exact lengths, greedy sampling and high reasoning effort. Three responses hit the initial 128-token limit. With a 512-token budget all four fresh requests returned exactly `OK` and stopped normally at prompt lengths 8,258, 8,833, 9,216 and 9,218 (tail M=65, 640, 1023 and 1025). All eight server log entries showed `reused 0`.
