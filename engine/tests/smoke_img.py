#!/usr/bin/env python3
"""smoke_img.py — the stage-4 hook's done check (not the gate): TP2 load with the tower and the drafter, then
  1. text: the stage-3 smoke prompt's greedy ids against its recorded ids (the text path unchanged by the hook);
  2. image: one picture prompt fed as the server feeds it (server/media.py: set_mrope, vision_encode once, vision_stage,
     set_input_embeds before the prefill step holding the pad rows), plain greedy decoding after it (every logits row
     finite, the text printed on rank 0), then the same prompt by DFly rounds at temperature 0 — the tokens must equal
     plain greedy's (the drafter's anchor / draft rows at the slot's M-RoPE positions).
Both ranks run it (tools/tp2.sh appends --rank / --head-ip); the inputs are files of the work folder on both nodes (rank 1
has no checkpoint folder):
  tools/tp2.sh smoke python3 engine/tests/smoke_img.py --model /models --img /work/cache/smoke_img.json \
      --text /work/cache/smoke_ids.json [--expect 28506,4860,…]
--img: {"ids", "span": [first pad row, rows], "pos3", "delta"} with the pixels beside it (<name>.rgb.npy, uint8 [H, W, 3])."""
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
import numpy as np  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--img", required=True)
ap.add_argument("--text", default="")
ap.add_argument("--expect", default="", help="the text prompt's recorded greedy ids (comma list)")
ap.add_argument("--table0", default="", help="first a load with this table and no drafter (e.g. without vit.*: no tower) "
                "for the text prompt alone — the text ids with and without the tower and the drafter")
ap.add_argument("--n", type=int, default=96, help="tokens to decode after the picture prompt")
ap.add_argument("--port", type=int, default=29611)
a = ap.parse_args()
R0 = a.rank == 0
EOS = 120025
img = json.load(open(a.img))
rgb = torch.from_numpy(np.load(os.path.splitext(a.img)[0] + ".rgb.npy")).contiguous()
ids, (s0, sn), pos3, delta = img["ids"], img["span"], img["pos3"], img["delta"]
tok = None
if R0:
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    except Exception as e:
        print(f"[ismoke] no tokenizer: {e}", flush=True)


def say(s):
    if R0:
        print(f"[ismoke] {s}", flush=True)


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)


def greedy(lg, pos, n):
    out = [int(lg[0].argmax())]
    while len(out) < n and out[-1] != EOS:
        lg = E.step([out[-1]], [pos], [0], [0, 1], False)
        if not bool(torch.isfinite(lg).all()):
            return out, False
        out.append(int(lg[0].argmax()))
        pos += 1
    return out, True


def text_ids():
    tids = json.load(open(a.text))["ids"]
    E.reset(0)
    E.fill(tids[:-1], list(range(len(tids) - 1)), [0], [0, len(tids) - 1])
    return greedy(E.step([tids[-1]], [len(tids) - 1], [0], [0, 1], False), len(tids), 64)


T0 = None
if a.table0 and a.text:
    E.init(ext.init_cfg(M, a.model, a.table0, a.rank, a.head_ip, a.port, 1, 4096, 1024, 64, False, False))
    ext.after_init(E, M, draft=False)
    T0, _ = text_ids()
    say(f"text (no tower, no drafter) · ids {T0}")
    E.close()
t0 = time.time()
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 1, 4096, 1024, 64, True, False))
ext.after_init(E, M)
say(f"loaded · {time.time() - t0:.0f} s · MemAvailable rank0 / rank1 {'/'.join(f'{x:.1f}' for x in E.mem_free())} GiB")
bad = 0


# 1. text (informational: the stage-3 record, the load without the tower / drafter, a second run in this process)
if a.text:
    out, fin = text_ids()
    again, _ = text_ids()
    exp = [int(x) for x in a.expect.split(",") if x]
    bad += not fin
    say(f"text · {len(out)} greedy tokens · finite {fin} · ids {out}")
    say(f"text · == stage-3 record {out == exp[:len(out)] if exp else '-'} · == the load without tower / drafter "
        f"{out == T0 if T0 is not None else '-'} · == again in this process {out == again}")


# 2. the picture prompt, as server/media.py feeds it (one prefill step holds every pad row here)
def prompt():
    E.reset(0)
    E.set_mrope(0, pos3, delta)
    n = len(ids)
    rows = E.vision_encode(rgb)
    assert rows == sn, (rows, sn)
    E.vision_stage(0, sn, 0)
    E.set_input_embeds(list(range(s0, s0 + sn)))
    E.fill(ids[:-1], list(range(n - 1)), [0], [0, n - 1])
    return E.step([ids[-1]], [n - 1], [0], [0, 1], False)


t1 = time.time()
lg = prompt()
plain, fin = greedy(lg, len(ids), a.n)
bad += not fin
say(f"image · prompt {len(ids)} rows ({sn} picture rows at {s0}, positions to {len(pos3) // 3}, delta {delta}) · "
    f"{len(plain)} greedy tokens ({time.time() - t1:.1f} s) · finite {fin}")
if tok is not None:
    say(f"image text: {tok.decode(plain, skip_special_tokens=False)!r}")
prompt()
g = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
E.spec_stats(True)
while len(g) < len(plain) and EOS not in g:
    g += E.spec_round([0], True, [])[0]
st = E.spec_stats(True)
same = g[:len(plain)] == plain
bad += not same
say(f"image · spec greedy {len(g)} tokens · rounds {st['rounds']:.0f} · accepted {st['accepted']:.0f} of "
    f"{st['verified']:.0f} · {'IDENTICAL to plain greedy' if same else 'DIFFERENT from plain greedy'}")
if not same:
    i = next((j for j, (x, y) in enumerate(zip(g, plain)) if x != y), min(len(g), len(plain)))
    say(f"first difference at token {i}: spec {g[i:i + 8]} · plain {plain[i:i + 8]}")
E.close()
print(f"[ismoke] rank{a.rank} {'OK' if not bad else 'FAILED'}", flush=True)
sys.exit(1 if bad else 0)
