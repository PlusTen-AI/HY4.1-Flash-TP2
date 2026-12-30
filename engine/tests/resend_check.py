#!/usr/bin/env python3
"""resend_check.py — server.checkpoint_last (the binding's ckpt_save_at), server.checkpoint_resend (last_save /
last_load) and server.prefill_pack (docs/iface.md §1.3, P4875 pack_dec) on this engine, bitwise against the calls they
replace. GPU, one load; world 2 (tools/tp2.sh: both ranks make
the same calls, rank 0 compares and prints). After Mistral 5 Flash's pack_check (its resend part) and DeepSeek-V4.1's
ckpt_inside_check (its save_at part).

Two prompts (doc_long's tokens rotated, repeated to the length): a 43 rows (sparkDash's decode prompt: one step), f 4,800
rows (the SWA rings wrapped: 4,800 > 576; fills of [0, 4096) and [4096, 4760) the same in every arm, then a last piece of
40 rows). Each arm in its own slot:
  split    fill to P146's prompt-end point q = len − 1, ckpt_save (q), the LAST step of row q — what the server runs today
           → the logit row, spec_begin (greedy, drafts at once) → first token + drafts, one decode step's logits
  save_at  the last piece as ONE LAST step (to len), ckpt_save_at(q) after it (server.checkpoint_last), spec_begin, 3
           decode steps (the slot moves past), ckpt_restore(q), the LAST step of row q → the same three = split's
           (bitwise); also ckpt_save_at 20 rows back is refused (kSaveAtMax 12)
  resend   the last piece as one LAST step, last_save right after it, spec_begin → first token, drafts, a decode step;
           3 more decode steps, last_load → logit row 0 = the LAST step's row, first token + drafts + the decode step =
           the cold read's (bitwise)
  pack     four prompts of 43 / 50 / 56 / 64 rows (≤ PACK_MAX_POS) read alone (one LAST step each: checkpoint_last's
           form; spec_begin with its drafts) and packed as the server packs them (ONE fill of the four [0, len − 1) —
           P146's prompt-end point —, ONE LAST step of their last rows, spec_begin without drafts, ONE spec_draft), then
           ONE decode step of the four slots: the last-row logits, first tokens, drafts and decode-step logits bitwise
Rows ≤ 64 a step run the decode chain (bind/engine.cpp head): the split's and the one-step reads give the same rows.
Exit 1 on any difference (rank 0).
  HY41_TREE=<t> tools/tp2.sh rs python3 engine/tests/resend_check.py --model /models --table /work/cache/table.tsv
"""
import argparse
import os
import sys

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
ap.add_argument("--port", type=int, default=29613)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
R0 = a.rank == 0
CH = 4096
LENS = {"a": 43, "f": 4800}
PRE = {"a": [], "f": [(0, 4096), (4096, 4760)]}  # fills before the last piece, the same in every arm
LAST0 = {"a": 0, "f": 4760}                         # the last piece's start
PK = {"b": 43, "c": 50, "d": 56, "e": 64}           # the packed prompts (slots 3 … 6)
PSL = {n: 3 + i for i, n in enumerate(PK)}
os.environ[names.env("ENGRAM_FORM")] = "fp8"


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)
P = {}
for i, (n, ln) in enumerate(list(LENS.items()) + list(PK.items())):
    r = (997 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    P[n] = (rot * (ln // len(rot) + 1))[:ln]
LENS.update(PK)
CTX = 8192
S = 7
LR = 64
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH, LR, pool=True, world=a.world,
                    links=a.links))
ext.after_init(E, M)
POOL_GIB = round((S * E.kv_need(CTX) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.25, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[rs] world {a.world} · KV pool {POOL_GIB:g} GiB · {S} slots · ctx {CTX}")


def fill(n, sl, s, e):
    E.fill(iface.PROMPT, P[n][s:e], list(range(s, e)), [sl], [0, e - s], [P[n][e]])


def last(n, sl, s):
    L = LENS[n]
    return E.step(iface.LAST, P[n][s:L], list(range(s, L)), [sl], [0, L - s], False, []).cpu()[0]


def begin(sl):
    t = E.spec_begin(sl, 0.0, 1 + sl, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    return t, list(E.spec_drafts(sl))


def decode(sl, tok):
    return E.step(iface.DECODE, [tok], [E.history(sl)], [sl], [0, 1], True, []).cpu()[0]


def same(x, y):
    return x.shape == y.shape and torch.equal(x.contiguous().view(torch.int32), y.contiguous().view(torch.int32))


def pre(n, sl):
    E.reset(sl)
    for s, e in PRE[n]:
        fill(n, sl, s, e)


def walk(sl, tok, k=3):  # k greedy decode steps (the slot moves past its prompt)
    for _ in range(k):
        tok = int(decode(sl, tok).argmax())


bad = []
for n in ("a", "f"):
    L = LENS[n]
    q = L - 1
    # split (slot 0): what the server runs today
    pre(n, 0)
    if q > LAST0[n]:
        fill(n, 0, LAST0[n], q)
    assert E.ckpt_save(0, 0)
    lgS = last(n, 0, q)
    tS, dS = begin(0)
    decS = decode(0, tS)
    # save_at (slot 1)
    pre(n, 1)
    lg1 = last(n, 1, LAST0[n])
    ok_at = E.ckpt_save_at(1, 1, q)
    ref20 = not E.ckpt_save_at(1, 2, L - 20)
    t1, _ = begin(1)
    walk(1, t1)
    qr = E.ckpt_restore(1, 1)
    lgR = last(n, 1, q)
    tR, dR = begin(1)
    decR = decode(1, tR)
    ok = [ok_at, ref20, qr == q, same(lgR, lgS), tR == tS, dR == dS, same(decR, decS)]
    say(f"[save_at] {n} ({L} rows): one-step logit row {'= split' if same(lg1, lgS) else 'differs from split (info)'} · "
        f"ckpt_save_at {ok_at} · 20 back refused {ref20} · restored at {qr} · logit row {'same' if ok[3] else 'DIFFERENT'}"
        f" · first token {tS}{'' if ok[4] else ' vs ' + str(tR)} · {len(dS)} drafts {'same' if ok[5] else 'DIFFERENT'}"
        f" · decode-step logits {'same' if ok[6] else 'DIFFERENT'}")
    if not all(ok):
        bad.append(f"save_at:{n}")
    # resend (slot 2)
    pre(n, 2)
    lg0 = last(n, 2, LAST0[n])
    saved = E.last_save(2, 3)
    t0, d0 = begin(2)
    dec0 = decode(2, t0)
    walk(2, int(dec0.argmax()))
    ql = E.last_load(2, 3)
    lgl = E.spec_logits().cpu()[0]
    tl, dl = begin(2)
    decl = decode(2, tl)
    ok = [saved, ql == L, same(lgl, lg0), tl == t0, dl == d0, same(decl, dec0)]
    say(f"[resend] {n} ({L} rows): last_save {saved} · last_load {ql} · logit row {'same' if ok[2] else 'DIFFERENT'}"
        f" · first token {t0}{'' if ok[3] else ' vs ' + str(tl)} · {len(d0)} drafts {'same' if ok[4] else 'DIFFERENT'}"
        f" · next decode-step logits {'same' if ok[5] else 'DIFFERENT'}")
    if not all(ok):
        bad.append(f"resend:{n}")
# prefill_pack (P4875 on: it changes nothing in a step of one sequence)
E.patch("pack_dec", True)


def pread(packed):
    for n in PK:
        E.reset(PSL[n])
    lg, fd = {}, {}
    if not packed:
        for n in PK:
            lg[n] = last(n, PSL[n], 0)
            fd[n] = begin(PSL[n])
    else:
        ids, pos, sl, ss, nx = [], [], [], [0], []
        for n in PK:
            ids += P[n][:PK[n] - 1]
            pos += list(range(PK[n] - 1))
            sl.append(PSL[n]), ss.append(len(ids)), nx.append(P[n][PK[n] - 1])
        E.fill(iface.PROMPT, ids, pos, sl, ss, nx)
        rows = E.step(iface.LAST, [P[n][-1] for n in PK], [PK[n] - 1 for n in PK], sl, list(range(len(PK) + 1)),
                      False, []).cpu()
        for j, n in enumerate(PK):
            lg[n] = rows[j]
        t = {n: E.spec_begin(PSL[n], 0.0, 1 + PSL[n], j, 0, 1.0, 0.0, 1.0, 0.0, 0.0, False) for j, n in enumerate(PK)}
        E.spec_draft([PSL[n] for n in PK])
        fd = {n: (t[n], list(E.spec_drafts(PSL[n]))) for n in PK}
    sl = [PSL[n] for n in PK]
    dec = E.step(iface.DECODE, [fd[n][0] for n in PK], [E.history(x) for x in sl], sl, list(range(len(PK) + 1)), True,
                 []).cpu()
    return lg, fd, {n: dec[j] for j, n in enumerate(PK)}


ref, pk = pread(False), pread(True)
pbad = []
for n in PK:
    ok = [same(ref[0][n], pk[0][n]), ref[1][n][0] == pk[1][n][0], ref[1][n][1] == pk[1][n][1], same(ref[2][n], pk[2][n])]
    if not all(ok):
        pbad.append(n)
    say(f"[pack] {n} ({PK[n]} rows): last-row logits {'same' if ok[0] else 'DIFFERENT'} · first token {ref[1][n][0]}"
        f"{'' if ok[1] else ' vs ' + str(pk[1][n][0])} · {len(ref[1][n][1])} drafts {'same' if ok[2] else 'DIFFERENT'}"
        f" · decode-step logits {'same' if ok[3] else 'DIFFERENT'}")
say(f"[pack] {'IDENTICAL (packed prompt rows = alone, bitwise)' if not pbad else 'DIFFERENT: ' + ','.join(pbad)}")
bad += [f"pack:{n}" for n in pbad]
say(f"[rs] {'ALL IDENTICAL (save_at / resend = the calls they replace, bitwise)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)
