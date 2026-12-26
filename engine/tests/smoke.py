#!/usr/bin/env python3
"""smoke.py — the port's done check (not a gate): TP2 load, Engram tables in each form asked, one short prompt's prefill
and greedy decoding through the engine's step(), every logits row finite, the text printed (rank 0) and each node's
MemAvailable after the load and after engram_init. Both ranks run it (tools/tp2.sh appends --rank / --head-ip):
  tools/tp2.sh smoke python3 engine/tests/smoke.py --model /models --ids /work/cache/smoke_ids.json [--forms fp8,bf16]
--ids: a json {"ids": [...]} with the prompt's token ids (the same file on both nodes: rank 1 may have no tokenizer)."""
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
ap.add_argument("--forms", default="fp8", help="Engram forms, one load each, in this order (fp8, bf16)")
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0
ids = json.load(open(a.ids))["ids"]
tok = None
if R0:
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    except Exception as e:  # (the text is a convenience; the ids are the check)
        print(f"[smoke] no tokenizer: {e}", flush=True)
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
bad = 0
for form in [f for f in a.forms.split(",") if f]:
    os.environ[names.env("ENGRAM_FORM")] = form
    t0 = time.time()
    E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 4096, 512, 64, False, False))
    mf = [("load", E.mem_free(), time.time() - t0)]
    E.engram_init()
    mf.append(("engram_init", E.mem_free(), time.time() - t0))
    if R0:
        print(f"[smoke] {form} · " + " · ".join(f"after {k} ({s:.0f} s) MemAvailable rank0 {v[0]:.1f} / rank1 {v[1]:.1f} GiB"
                                                for k, v, s in mf), flush=True)
    n = len(ids)
    E.fill(ids[:-1], list(range(n - 1)), [0], [0, n - 1])
    out, pos, last = [], n - 1, ids[-1]
    t1 = time.time()
    for _ in range(a.n):
        lg = E.step([last], [pos], [0], [0, 1], False)
        if not bool(torch.isfinite(lg).all()):
            bad += 1
            print(f"[smoke] rank{a.rank} {form}: non-finite logits at position {pos}", flush=True)
            break
        last = int(lg[0].argmax())
        out.append(last)
        pos += 1
        if last == 120025:  # <｜hy_end:opensource｜>
            break
    if R0:
        print(f"[smoke] {form} · prompt {n} tokens · {len(out)} greedy tokens ({time.time() - t1:.1f} s) · ids {out}",
              flush=True)
        if tok is not None:
            print(f"[smoke] {form} text: {tok.decode(out, skip_special_tokens=False)!r}", flush=True)
    E.close()
print(f"[smoke] rank{a.rank} {'OK' if not bad else 'FAILED'}", flush=True)
sys.exit(1 if bad else 0)
