#!/usr/bin/env python3
"""TP2 regression for the P4803 peer gather and the P2041 short-lane guard.

Run from engine/tests in a patched checkout. Keep the same prefill path for
the prefix, even when forcing eager execution of the final chunk.
"""
import argparse
import os
import random
import tempfile

import torch

import ext  # also puts server/ on the import path
import iface
import model
import names


def check(engine, trace, rank):
    rng = random.Random(4803)
    ids = [rng.randrange(100, 100000) for _ in range(8192 + 2048)]
    failures = []

    def report(label, msg):
        print(f"[hs] rank {rank} {label} {msg}", flush=True)

    def logits(start, n, rows, *, force_eager=False):
        engine.reset(0)
        if start:
            engine.fill(iface.PROMPT, ids[:start], list(range(start)), [0], [0, start], [ids[start]])
        end = start + n
        trace.seek(0, os.SEEK_END)
        if force_eager:
            engine.patch("pf_lanes", False)
        try:
            result = engine.step(iface.LAST, ids[start:end], list(range(start, end)), [0], [0, n], False, rows).cpu()
        finally:
            if force_eager:
                engine.patch("pf_lanes", True)
        label = f"start={start} M={n}"
        if not torch.isfinite(result).all():
            failures.append(f"{label} nonfinite logits")
        if start and start % 512 == 0 and (n < 1024 or force_eager):
            # Comm::all_gather_f32 reports X and the bytes sent per rank. These shapes
            # have no other flat gather of this size. Exclude the prefix's calls.
            size = str((start // 2) * 576 * 2).encode()
            count = sum(line.split()[1:3] == [b"X", size] for line in trace.read().splitlines())
            report(label, f"eager peer gathers={count}/12")
            if count != 12:
                failures.append(f"{label} expected 12 peer gathers, got {count}")
        return result

    def compare(label, got, ref):
        same = torch.equal(got.view(torch.int32), ref.view(torch.int32))
        report(label, f"bitwise={same} max_abs={(got - ref).abs().max().item():.6g}")
        if not same:
            failures.append(label)

    # A zero or misaligned start must not suppress a later gather in the same cached plan.
    logits(0, 65, [64])
    logits(1, 640, [639])
    sizes = (65, 640, 1023)

    # With at most 2048 positions all keys are selected. Check the original first
    # and last rows here, including the incomplete final groups at 65 and 640.
    dense = logits(1024, 1024, [0] + [n - 1 for n in sizes])
    for i, n in enumerate(sizes, 1):
        compare(f"dense M={n}", logits(1024, n, [0, n - 1]), dense[[0, i]])

    # Sparse attention tiles the union of three lists at a time. Changing a query's
    # neighbors can change BF16 rounding. Compare complete triples in the first
    # 1024-row lane and check each actual last row against a same-shape replay.
    ends = [n - n % 3 - 1 for n in sizes]
    sparse = logits(8192, 2048, [0] + ends)
    for i, (n, last) in enumerate(zip(sizes, ends), 1):
        rows = sorted({0, last, n - 1})
        got = logits(8192, n, rows)
        compare(f"sparse M={n} rows=0,{last}", got[:2], sparse[[0, i]])
        # A position-split step overwrites recv_ with unrelated partials before reuse.
        logits(1, 256, [255])
        compare(f"sparse M={n} replay through row {n - 1}", logits(8192, n, rows), got)

    # An exact cross-lane control including the boundary and last row. Both
    # 768-row lanes end on a triplet boundary. Only the scheduling changes.
    rows = [0, 64, 639, 767, 768, 1022, 1535]
    ref = logits(8192, 1536, rows)
    compare("aligned M=1536", logits(8192, 1536, rows, force_eager=True), ref)

    # Show the original discrepancy per row. The two lanes at M=1024 split
    # a triple at 512. Only the first two sampled rows retain their grouping.
    rows = [0, 64, 639, 1022]
    ref = logits(8192, 1024, rows)
    got = logits(8192, 1024, rows, force_eager=True)
    compare("M=1024 rows=0,64", got[:2], ref[:2])
    report("M=1024 regrouped rows=639,1022", f"diagnostic max_abs={(got[2:] - ref[2:]).abs().amax(1).tolist()}")

    # M=1025 gives lanes of 512, 512, 1. P2041 must never merge partials after attn_core_hs.
    for start in (0, 8192):
        engine.patch("attn_out_mg", True)
        got = logits(start, 1025, [1024])
        engine.patch("attn_out_mg", False)
        compare(f"one-row lane start={start}", got, logits(start, 1025, [1024]))
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
    ap.add_argument("--port", type=int, default=29691)
    ap.add_argument("--model", default=f"/models/{names.CKPT}")
    ap.add_argument("--table", default="/work/cache/table.tsv")
    a = ap.parse_args()
    if not a.head_ip:
        ap.error("TP2 requires --head-ip")
    os.environ[names.env("PF_LANES")] = "2"
    engine = ext.load("engine", ext.engine_sources(), log=f"/tmp/build-hs-{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
    for name in ("dsa_hsplit", "attn_pf3", "pf_lanes", "attn_out_mg"):
        engine.patch(name, True)
    with tempfile.TemporaryDirectory() as tmp:
        calls = os.path.join(tmp, "calls")
        os.environ[names.env("COMM_CALLS")] = calls
        engine.init(ext.init_cfg(model, a.model, a.table, a.rank, a.head_ip, a.port, 1, 16384, 8192, 64, draft=False))
        try:
            ext.after_init(engine, model, draft=False)
            engine.sync_mode(0)
            with open(f"{calls}.rank{a.rank}", "rb") as trace:
                failures = check(engine, trace, a.rank)
        finally:
            engine.close()
    if failures:
        raise SystemExit("DSA regression failed in " + ", ".join(failures))
    print(f"rank {a.rank} passed DSA eager and short-lane checks")


if __name__ == "__main__":
    main()
