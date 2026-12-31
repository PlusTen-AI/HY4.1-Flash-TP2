#!/usr/bin/env python3
"""ckpt_inside_check.py — server.checkpoint_inside on this engine (the binding's fill_ckpt / last_ckpt, model.h
ckpt_inside), bitwise against the split steps they replace. GPU, one load; world 2 (tools/tp2.sh: both ranks make the
same calls, rank 0 compares and prints). After DeepSeek-V4.1's ckpt_inside_check.

One 8,192-token text T (doc_long's tokens rotated, repeated to the length) and a 1,025-token tail U:
  split     slot 0: fill [0, 7168), ckpt_save (7,168 = P146's len − 1,024), LAST [7168, 8192), ckpt_save_at 8,191 —
            what the server runs today for a cold 8K prompt → the logit row, spec_begin (greedy) → first token + drafts
  last      slot 1: last_ckpt — ONE LAST step [0, 8192) that saves 7,168 inside it, then ckpt_save_at 8,191 (what the
            server runs with checkpoint_inside): the point answered, both checkpoints' bytes (ckpt_hash: every byte
            ckpt_save copies) = split's, the logit row, first token and drafts = split's. A DSA row's bits under P4803
            follow its call's rows (attn_core_hs: three adjacent rows a key stream), so the one step runs the two
            pieces' own lanes, each lane P4803's rule of its piece (Engine::ci_merge, lane_hs_; 12-30 C–D, plain lanes
            over [0, 8192): different, P4803 off: bitwise); points 7,168 / 7,000 from 0 and 7,000 from 4,096
  fill      slots 2 / 3, from one fill [0, 6800) each (the ring then holds rows older than the step: d − p0 < 576):
            split2 fill [6800, 7167) + ckpt_save (7,167: an IndexPool group open at the point) · inside fill_ckpt
            [6800, 7680) at 7,167 → the point answered and the buffer's bytes = split2's
  read on   each 7,167 checkpoint restored into its slot and U's LAST step from there ([7167, 8192), U's rows): the logit
            row, first token and drafts the same in both (the open group's page rewritten by the step that reads on)
Also: last_ckpt with the point outside its rows answers −1 and leaves the buffer empty. Prints each arm's ms
(synchronized). Exit 1 on any difference (rank 0).
  HY41_TREE=<t> tools/tp2.sh ckin python3 engine/tests/ckpt_inside_check.py --model /models --table /work/cache/table.tsv
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "server"), os.path.join(ROOT, "tools")]
import ext  # noqa: E402
import iface  # noqa: E402
import model as M  # noqa: E402
import names  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--prompts", default="engine/tests/x_golden_prompts.json:doc_long", help="doc_long's ids (ext.doc_tokens)")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29614)
ap.add_argument("--last-arms", default="", help="the last arm under patch sets: 'tag=+p,-q;tag2=…'")
ap.add_argument("--last-only", action="store_true", help="the last arm(s) only")
ap.add_argument("--last-d", default="0:7168,0:7000,4096:7000", help="p0:d — the last arm from p0 saving at d (7,168: both pieces head split; 7,000: only the first — per-lane P4803; from 4,096: the peer rows below p0 beside the second piece's partials)")
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
R0 = a.rank == 0
L, D, Q = 8192, 7168, 8191      # the cold 8K prompt: P146's planned point len − 1,024 and the prompt-end point len − 1
F0, D2, F1 = 6800, 7167, 7680   # the fill arm: p0, the point (an open IndexPool group), the fill's end
os.environ[names.env("ENGRAM_FORM")] = "fp8"


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
T = (d * (L // len(d) + 1))[:L]
r = (997 * 3) % len(d)
U = T[:D2] + ((d[r:] + d[:r]) * 2)[:L - D2]  # (the same text to 7,167, then other tokens)
CTX, S, LR = 16384, 4, 64
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, L, LR, pool=True, world=a.world,
                    links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[ckin] world {a.world} · KV pool {POOL_GIB:g} GiB · {S} slots · ctx {CTX}")
ms = {}


def timed(k, f):
    E.sync()
    t = time.time()
    v = f()
    E.sync()
    ms[k] = ms.get(k, 0.0) + (time.time() - t) * 1e3
    return v


def fill(P, sl, s, e):
    E.fill(iface.PROMPT, P[s:e], list(range(s, e)), [sl], [0, e - s], [P[e]])


def last(P, sl, s):
    return E.step(iface.LAST, P[s:L], list(range(s, L)), [sl], [0, L - s], False, []).cpu()[0]


def begin(sl):
    t = E.spec_begin(sl, 0.0, 1 + sl, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    return t, list(E.spec_drafts(sl))


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


bad = []


def check(name, ok, info):
    say(f"[{name}] {'ok' if ok else 'DIFFERENT'} · {info}")
    if not ok and "information" not in name:
        bad.append(name)


def last_arm(tag, sets, P0, D):
    """split (slot 0) vs last_ckpt (slot 1): both read [0, P0) first, then [P0, 8192) saving at D — with these patches
    switched (E.patch, restored after)"""
    was = {n: E.patch_on(n) for n, _ in sets}
    for n, v in sets:
        E.patch(n, v)
    ms.clear()
    for sl in (0, 1):
        E.reset(sl)
        if P0:
            fill(T, sl, 0, P0)
    timed("split", lambda: fill(T, 0, P0, D))
    assert E.ckpt_save(0, 0)
    lgS = timed("split", lambda: last(T, 0, D))
    assert E.ckpt_save_at(0, 1, Q)
    tS, dS = begin(0)
    q = timed("last", lambda: E.last_ckpt(iface.LAST, T[P0:], list(range(P0, L)), [1], [0, L - P0], D, 2))
    lgI = E.spec_logits().cpu()[0]
    ok_at = E.ckpt_save_at(1, 3, Q)
    tI, dI = begin(1)
    h = {k: E.ckpt_hash(k) for k in range(4)}
    for n, v in was.items():
        E.patch(n, v)
    check(f"last {tag}", q == D and ok_at and h[0] == h[2] and h[1] == h[3] and same(lgS, lgI) and tS == tI and dS == dI,
          f"point {q} · ckpt {D} {h[0]} / {h[2]} · ckpt {Q} {h[1]} / {h[3]} · logit row "
          f"{'same' if same(lgS, lgI) else 'DIFFERENT'} · first token {tS} / {tI} · {len(dS)} drafts "
          f"{'same' if dS == dI else 'DIFFERENT'} · split {ms['split']:.0f} ms (2 steps) · last_ckpt {ms['last']:.0f} ms")


# --last-arms 'tag=+p,-q;…' (default: def — information — and nohs, checked)
for arm in (a.last_arms or "def=").split(";"):
    tag, _, ps = arm.partition("=")
    for pd in a.last_d.split(","):
        p0, dd = (int(x) for x in pd.split(":"))
        last_arm(f"{tag} {p0}→{dd}", [(x[1:], x[0] == "+") for x in ps.split(",") if x], p0, dd)
if a.last_only:
    say(f"[ckin] {'ALL IDENTICAL' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
    E.close()
    sys.exit(1 if bad and R0 else 0)
# fill_ckpt (slots 2 / 3) at an open IndexPool group, d − p0 < the ring
for sl in (2, 3):
    E.reset(sl)
    fill(T, sl, 0, F0)
fill(T, 2, F0, D2)
assert E.ckpt_save(2, 4)
q2 = E.fill_ckpt(iface.PROMPT, T[F0:F1], list(range(F0, F1)), [3], [0, F1 - F0], [T[F1]], D2, 5)
h4, h5 = E.ckpt_hash(4), E.ckpt_hash(5)
check("fill", q2 == D2 and h4 == h5, f"point {q2} · ckpt {D2} {h4} / {h5}")
# read on from each 7,167 checkpoint with U's rows
out = []
for sl, k in ((2, 4), (3, 5)):
    qr = E.ckpt_restore(sl, k)
    lg = last(U, sl, D2)
    out.append((qr, lg, begin(sl)))
(qa, la, (ta, da)), (qb, lb, (tb, db)) = out
check("read on", qa == qb == D2 and same(la, lb) and ta == tb and da == db,
      f"restored at {qa} / {qb} · logit row {'same' if same(la, lb) else 'DIFFERENT'} · first token {ta} / {tb} · "
      f"{len(da)} drafts {'same' if da == db else 'DIFFERENT'}")
# a point outside the step's rows: −1, the buffer empty
E.reset(0)
fill(T, 0, 0, 1024)
qo = E.last_ckpt(iface.LAST, T[1024:L], list(range(1024, L)), [0], [0, L - 1024], 512, 6)
check("outside", qo == -1 and E.ckpt_hash(6) == "", f"point {qo} · buffer {'empty' if E.ckpt_hash(6) == '' else 'HELD'}")
say(f"[ckin] {'ALL IDENTICAL (fill_ckpt / last_ckpt = the split steps, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)
