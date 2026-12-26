#!/usr/bin/env python3
"""test_dfly_smoke.py — DFly2.1's done check of stage 3 (not the gate): TP2 load, Engram, the drafter (draft_init), one
short prompt — plain greedy decoding through step() (n tokens), then the same prompt with speculative rounds, greedy
(spec_begin + spec_round: the tokens must equal plain greedy's) and one sampled request (temperature 0.9: rounds
complete, accepted drafts > 0). Prints the rounds' stats (rows, verified, accepted, emitted) and draft_logits()' shape.
Both ranks run it (tools/tp2.sh appends --rank / --head-ip):
  HY41_TREE=<name> tools/tp2.sh dfly-smoke python3 engine/tests/test_dfly_smoke.py --model /models --ids /work/cache/smoke_ids.json
--ids: a json {"ids": [...]} with the prompt's token ids (the same file on both nodes)."""
import argparse
import json
import os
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
ap.add_argument("--n", type=int, default=64, help="tokens to decode")
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0
EOS = 120025
ids = json.load(open(a.ids))["ids"]
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
os.environ[names.env("ENGRAM_FORM")] = "fp8"
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 4096, 512, 64, True, False))
E.engram_init()
f = E.draft_init(M.DRAFTER, {})
n = len(ids)
bad = 0


def say(s):
    if R0:
        print(f"[dsmoke] {s}", flush=True)


def prompt():  # the prompt through fill + its last token's step; the logits row 0 of that step
    E.reset(0)
    E.fill(ids[:-1], list(range(n - 1)), [0], [0, n - 1])
    return E.step([ids[-1]], [n - 1], [0], [0, 1], False)


# plain greedy
lg = prompt()
plain, pos = [], n
t0 = time.time()
last = int(lg[0].argmax())
plain.append(last)
while len(plain) < a.n and last != EOS:
    lg = E.step([last], [pos], [0], [0, 1], False)
    last = int(lg[0].argmax())
    plain.append(last)
    pos += 1
say(f"plain greedy · {len(plain)} tokens ({time.time() - t0:.1f} s) · drafter {f}")


def spec(temp, seed):
    prompt()
    out = [E.spec_begin(0, temp, seed, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    dl = tuple(E.draft_logits().shape)
    E.spec_stats(True)
    t1 = time.time()
    while len(out) < a.n and EOS not in out:
        out += E.spec_round([0], True, [])[0]
    s = E.spec_stats(True)
    return out[:a.n], s, time.time() - t1, dl


g, sg, tg, dl = spec(0.0, 1)
k = len(plain)
same = g[:k] == plain
bad += not same or sg["rounds"] == 0
say(f"spec greedy · {len(g)} tokens ({tg:.1f} s) · rounds {sg['rounds']:.0f} · rows {sg['rows']:.0f} · verified "
    f"{sg['verified']:.0f} · accepted {sg['accepted']:.0f} · emitted {sg['emitted']:.0f} · draft_logits {dl} · "
    f"{'IDENTICAL to plain greedy' if same else 'DIFFERENT from plain greedy'}")
if not same:
    i = next((j for j, (x, y) in enumerate(zip(g, plain)) if x != y), min(len(g), k))
    say(f"first difference at token {i}: spec {g[i:i + 8]} · plain {plain[i:i + 8]}")
p, sp, tp, _ = spec(0.9, 7)
ok_p = sp["rounds"] > 0 and sp["accepted"] > 0
bad += not ok_p
say(f"spec T 0.9 · {len(p)} tokens ({tp:.1f} s) · rounds {sp['rounds']:.0f} · rows {sp['rows']:.0f} · verified "
    f"{sp['verified']:.0f} · accepted {sp['accepted']:.0f} · emitted {sp['emitted']:.0f} · {'ok' if ok_p else 'FAIL'}")
if R0:
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
        say(f"greedy text: {tok.decode(g, skip_special_tokens=False)!r}")
        say(f"T 0.9 text: {tok.decode(p, skip_special_tokens=False)!r}")
    except Exception as e:  # (the text is a convenience; the ids are the check)
        say(f"no tokenizer: {e}")
E.close()
print(f"[dsmoke] rank{a.rank} {'OK' if not bad else 'FAILED'}", flush=True)
sys.exit(1 if bad else 0)
