#!/usr/bin/env python3
"""test_dfly_graph.py — the DFly2.1 drafting's graph / fusion check (TP2, both ranks): the drafting as a CUDA graph
(P751) and with P3216's fused launches == the 6c defaults' drafting (P3216 off, as a graph), bitwise (the draft
logits, drafts and confidences of every drafted row), and the drafting ms of three arms — 6c (P3216 off, graph),
eager (P751 off), graph (the defaults) — at B 1 and B 4, greedy and drawn rows (temperature 0.9, P3201). Four slots,
each prefilled to --ctx tokens (the --ids prompt repeated, rotated per slot: the draft attention reads full key
lists), then for each case: the 6c arm's drafting (the reference), the eager arm's once, the graph arm's three times
(the key's eager call, the capture + launch, a replay), each compared to the reference; then --reps timed draftings
per arm (host wall of spec_draft, which ends synchronized; median). The drafts are made again from the same state
every time (the same inputs, the same draws). --det N first: B 4 greedy, the defaults' draftings eager and as a graph
(2N each) — distinct results and graph == eager are failures.
  HY41_TREE=<name> tools/tp2.sh dfly-graph python3 engine/tests/test_dfly_graph.py --model /models \\
      --ids /work/cache/smoke_ids.json
"""
import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "server"))
import ext  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--ids", required=True)
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--det", type=int, default=0, help="first: B 4 greedy, 2 × this many draftings of the defaults eager and "
                "graph each, the distinct results counted, graph == eager; then the graph check below")
a = ap.parse_args()
R0 = a.rank == 0
S = 4
base = json.load(open(a.ids))["ids"]
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
os.environ[names.env("ENGRAM_FORM")] = "fp8"
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, a.ctx + 64, 4096, 64, True, False))
E.engram_init()
E.draft_init(M.DRAFTER, M.draft_args(None))
ARMS = {"6c": {"draft_graph": True, "dfly_fuse2": False},  # (the 6c defaults: the reference)
        "eager": {"draft_graph": False, "dfly_fuse2": True},
        "graph": {"draft_graph": True, "dfly_fuse2": True}}
bad = 0


def say(s):
    if R0:
        print(f"[dgraph] {s}", flush=True)


def arm(name):
    for k, v in ARMS[name].items():
        E.patch(k, v)


def setup(temp):  # every slot prefilled to ctx and its first token drawn (no drafting yet)
    for s in range(S):
        rot = base[s * 5:] + base[:s * 5]
        ids = (rot * (a.ctx // len(rot) + 1))[:a.ctx]
        E.reset(s)
        for c0 in range(0, a.ctx - 1, 4096):
            k = min(4096, a.ctx - 1 - c0)
            E.fill(ids[c0:c0 + k], list(range(c0, c0 + k)), [s], [0, k])
        E.step([ids[-1]], [a.ctx - 1], [s], [0, 1], False)
        E.spec_begin(s, temp, 11 + s, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, False)


def snap(sl):
    return (E.draft_logits().clone(), [list(E.spec_drafts(s)) for s in sl], [list(E.spec_conf(s)) for s in sl])


def same(x, y):
    return torch.equal(x[0], y[0]) and x[1] == y[1] and x[2] == y[2]


def timed(sl, n):
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        E.spec_draft(sl)
        t.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(t)


def diff(x, y):  # where two snaps differ: logits rows (step s · B + b), drafts, confidences
    out = []
    if not torch.equal(x[0], y[0]):
        rows = (x[0] != y[0]).any(1).nonzero().flatten().tolist()
        out.append(f"logits rows {rows[:8]}{'…' if len(rows) > 8 else ''} (of {x[0].shape[0]})")
    if x[1] != y[1]:
        out.append("drafts " + ", ".join(f"slot {i}" for i, (u, v) in enumerate(zip(x[1], y[1])) if u != v))
    if x[2] != y[2]:
        out.append("conf " + ", ".join(f"slot {i}" for i, (u, v) in enumerate(zip(x[2], y[2])) if u != v))
    return " · ".join(out)


DEFAULTS = {k: bool(E.patch_on(k)) for k in ("draft_graph", "dfly_qbgate", "rdma_gather", "dec_pdl", "ar_pdl")}
if a.det:  # B 4 greedy: the draftings of each config compared with each other (pattern of distinct results)
    setup(0.0)
    sl = list(range(S))
    CFG = (("defaults eager", {"draft_graph": False}, 2), ("defaults graph", {"draft_graph": True}, 2))
    firsts = {}
    for name, sw, mult in CFG:
        for k, v in DEFAULTS.items():
            E.patch(k, sw.get(k, v))
        seen, pat = [], ""
        for i in range(a.det * mult):
            E.spec_draft(sl)
            x = snap(sl)
            j = next((u for u, y in enumerate(seen) if same(x, y)), None)
            if j is None:
                seen.append(x)
                j = len(seen) - 1
            pat += "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[min(j, 25)]
        firsts[name] = seen[0]
        bad += len(seen) > 1
        say(f"det B {S} greedy · {name}: {len(pat)} calls {pat} ({len(seen)} distinct)" +
            (f" — B vs A: {diff(seen[1], seen[0])}" if len(seen) > 1 else ""))
    ge = same(firsts["defaults graph"], firsts["defaults eager"])
    bad += not ge
    say(f"det B {S} greedy · defaults graph == defaults eager: {ge}")
    for k, v in DEFAULTS.items():
        E.patch(k, v)

for temp in (0.0, 0.9):
    setup(temp)
    kind = "greedy" if temp == 0 else "drawn (T 0.9)"
    for B in (1, 4):
        sl = list(range(B))
        arm("6c")
        E.spec_draft(sl)
        E.spec_draft(sl)  # (the 6c graph: its key captured on the second call)
        ref = snap(sl)
        arm("eager")
        E.spec_draft(sl)
        ok_e = same(snap(sl), ref)
        arm("graph")
        ok_g = []
        for _ in range(3):  # the key's eager call, its capture + launch, a replay
            E.spec_draft(sl)
            ok_g.append(same(snap(sl), ref))
        good = ok_e and all(ok_g)
        bad += not good
        say(f"B {B} {kind}: eager (P3216) == 6c {ok_e} · graph calls 1 / 2 / 3 == 6c "
            f"{' / '.join(str(x) for x in ok_g)} · {'ok' if good else 'FAIL'} · drafts {ref[1][0]}")
        ms = {}
        for nm in ("6c", "eager", "graph"):
            arm(nm)
            timed(sl, 3)  # (warm: the graph key captured)
            ms[nm] = timed(sl, a.reps)
        say(f"B {B} {kind}: drafting ms (median of {a.reps}, host wall of spec_draft) — 6c {ms['6c']:.3f} · eager "
            f"{ms['eager']:.3f} · graph {ms['graph']:.3f}")
E.close()
print(f"[dgraph] rank{a.rank} {'OK' if not bad else 'FAILED'}", flush=True)
sys.exit(1 if bad else 0)
