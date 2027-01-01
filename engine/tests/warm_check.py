#!/usr/bin/env python3
"""warm_check.py — one prompt read cold (the server's form: PROMPT fills of 8,192-row chunks, the rest as ONE LAST step,
its prompt-end point L − 1 saved after it: checkpoint_last's ckpt_save_at) and read warm (a checkpoint of a prefix
restored, the rows past it as one LAST step) give the same bits: the last row's logits, the first greedy token, its
drafts and the next decode step's logits. GPU, one load; world 2 (tools/tp2.sh: both ranks make the same calls, rank
0 compares and prints). After Mistral 5 Flash's warm_check (session28: the ported minimum) — Hy4.1 P4979 prompt_pf.

Per length L (--lens, default 9,000 and 131,300: a last piece of 808 rows eager / 228 rows above P4803's bound 131,072;
the 131,300 warm 300 piece and the prefix read's [131000, 131235) fill cross the bound: P4968's two-step form):
  cold     slot 0 reset, fills [0, 8192), [8192, 16384), …, LAST of the rest, ckpt_save_at(L − 1) (ms of each fill)
  resend   that L − 1 point restored, the LAST step of row L − 1 alone (a resend whose resend checkpoint is gone, or
           an image prompt's: the same 1-row prompt step)
  warm n   one other read of the prefix: fills to L − 300 (chunks, then the rest), L − 65, L − 64, L − 17, L − 1,
           a checkpoint at each; each restored in turn and the LAST step of its n = 300 / 65 / 64 / 17 / 1 rows (eager,
           eager, the decode path's ≤ 64 rows) — run twice, the second timed (ms)
  old      (--old, the first length only) the same cold / warm reads with main's 5e2bc554 rules at run time — a arm
           -prompt_pf (≤ 64 rows the decode bits), b arm -hs_pairs (P4803's 12-28 form): info lines, expected to differ
           (they name the two causes); c (every length): each warm step again with -prompt_pf on the same restored
           point — the old step's ms, same load
  hs       (--hs-ms) the cold read at the last length again with -dsa_hsplit (the position split): its fills' ms
pack       four prompts of 43 / 50 / 56 / 64 rows read alone (one LAST step each) and packed (one fill of their first
           len − 1 rows, one LAST step of their last rows): logits, first tokens, drafts, a decode step of the four
Exit 1 when a default-rule hash differs (rank 0).
  HY41_TREE=<t> tools/tp2.sh warm python3 engine/tests/warm_check.py --model /models --table /work/cache/table.tsv
"""
import argparse
import hashlib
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
ap.add_argument("--lens", default="9000,131001,131301")
ap.add_argument("--old", action="store_true")
ap.add_argument("--hs-ms", action="store_true")
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--head-ip", default=os.environ.get(names.env("HEAD_IP"), ""))
ap.add_argument("--port", type=int, default=29619)
a = ap.parse_args()
a.world, a.links = ext.run_world()
if a.world > 1 and not a.head_ip:
    raise SystemExit(f"no head address: --head-ip or {names.env('HEAD_IP')} (tools/tp2.sh passes it)")
R0 = a.rank == 0
os.environ[names.env("ENGRAM_FORM")] = "fp8"  # (the serving default)
CH = 8192
LENS = [int(x) for x in a.lens.split(",")]
NS0 = [300, 65, 64, 17, 1]
AL = M.CKPT_ALIGN if hasattr(M, "CKPT_ALIGN") else 1  # (the server's cuts: every piece from a multiple of it)


def ns_of(L):  # the pieces the server reads for "the last n rows": from the aligned point at or below L − n
    return sorted({L - (L - n) // AL * AL for n in NS0}, reverse=True)


NS = NS0
PK = {"b": 43, "c": 50, "d": 56, "e": 64}
PSL = {n: 1 + i for i, n in enumerate(PK)}
CTX = max(LENS) + 512
S = 1 + len(PK)
LR = 64


def say(*x):
    if R0:
        print(*x, flush=True)


d = ext.doc_tokens(a.prompts)


def text(i, n):
    r = (1999 * (i + 1)) % len(d)
    rot = d[r:] + d[:r]
    return (rot * (n // len(rot) + 1))[:n]


E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
E.init(ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, S, CTX, CH, LR, pool=True, world=a.world,
                    links=a.links))
ext.after_init(E, M)
POOL_GIB = round((E.kv_need(CTX) + len(PK) * E.kv_need(256) + 8 * E.ckpt_need(CTX)) * 1.25 * 2 / 1024 + 0.5, 2)
E.kv_pool_init(6.0, POOL_GIB, False)
E.ckpt_init(8)
say(f"[warm] world {a.world} · KV pool {POOL_GIB:g} GiB · {S} slots · ctx {CTX} · patches: prompt_pf "
    f"{E.patch_on('prompt_pf')} · dsa_hsplit {E.patch_on('dsa_hsplit')} · hs_rows {E.patch_on('hs_rows')} · attn_pf3 "
    f"{E.patch_on('attn_pf3')}")


def sha(x):
    return hashlib.sha256(x.contiguous().view(torch.int32).numpy().tobytes()).hexdigest()[:12]


def fill(P, sl, s, e):
    t = time.perf_counter()
    E.fill(iface.PROMPT, P[s:e], list(range(s, e)), [sl], [0, e - s], [P[e]])
    E.sync()
    return (time.perf_counter() - t) * 1e3


def last(P, sl, s):
    L = len(P)
    t = time.perf_counter()
    lg = E.step(iface.LAST, P[s:L], list(range(s, L)), [sl], [0, L - s], False, []).cpu()[0]
    return lg, (time.perf_counter() - t) * 1e3


def after(sl):
    """greedy spec_begin (drafts at once) → first token, drafts; one decode step's logits"""
    t = E.spec_begin(sl, 0.0, 1 + sl, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
    dr = list(E.spec_drafts(sl))
    dec = E.step(iface.DECODE, [t], [E.history(sl)], [sl], [0, 1], True, []).cpu()[0]
    return t, dr, sha(dec)


def chunks(s, e):
    out, c = [], s
    while e - c > CH:
        out.append((c, c + CH))
        c += CH
    return out, c


def cold(P, rid):
    E.reset(0)
    fs, c = chunks(0, len(P))
    ms = [fill(P, 0, x, y) for x, y in fs]
    lg, msl = last(P, 0, c)
    ms.append(msl)
    ok = E.ckpt_save_at(0, rid, (len(P) - 1) // AL * AL)  # (checkpoint_last: the prompt-end point, aligned)
    return (sha(lg), *after(0)), ms, ok


def warm_prefix(P, ids):
    """fills to L − 300 (chunks, then the rest), then to L − 65, L − 64, L − 17, L − 1 (each aligned down): a checkpoint
    at each"""
    L = len(P)
    NS = ns_of(L)
    E.reset(0)
    fs, c = chunks(0, L - NS[0])
    for x, y in fs:
        fill(P, 0, x, y)
    if c < L - NS[0]:
        fill(P, 0, c, L - NS[0])
    pos = L - NS[0]
    got = {}
    for n in NS:
        if L - n > pos:
            fill(P, 0, pos, L - n)
            pos = L - n
        got[n] = E.ckpt_save(0, ids[n])
    return got


def warm(P, n, cid, reps=2):
    ms = 0.0
    for _ in range(reps):
        q = E.ckpt_restore(0, cid)
        assert q == len(P) - n, (q, len(P) - n)
        lg, ms = last(P, 0, len(P) - n)
    return (sha(lg), *after(0)), ms


def show(tag, ref, got):
    same = got == ref
    what = "same" if same else (f"DIFFERENT (logits {got[0]} vs {ref[0]}, token {got[1]} vs {ref[1]}, drafts "
                                f"{'same' if got[2] == ref[2] else 'differ'}, decode {got[3]} vs {ref[3]})")
    say(f"[warm] {tag}: {what}")
    return same


IDS = {}  # checkpoint buffers a piece size (0: the cold read's prompt-end point)
bad = []
# (a first read on slot 0 to load every kernel: the timed steps below are warm)
E.reset(0)
fill(text(9, CH + 1), 0, 0, CH)
E.reset(0)


def arms(L, tag, expect=True, oldc=False):
    P = text(0, L)
    ref, ms, ok = cold(P, 0)
    say(f"[warm] {tag} L {L}: cold logits {ref[0]} · first token {ref[1]} · {len(ref[2])} drafts · decode {ref[3]} · "
        f"save_at {ok} · fills ms {' '.join(f'{x:.0f}' for x in ms[:-1])} · LAST ms {ms[-1]:.0f}")
    res = [ok]
    q = E.ckpt_restore(0, 0)
    lg, msr = last(P, 0, q)
    res.append(show(f"{tag} L {L} resend (restore {q}, {L - q}-row LAST, {msr:.1f} ms)", ref, (sha(lg), *after(0))))
    NS = ns_of(L)
    IDS.clear()
    IDS.update({n: 1 + i for i, n in enumerate(NS)})
    got = warm_prefix(P, IDS)
    res.append(all(got.values()))
    for n in reversed(NS):  # (highest point first: a restore drops the slot's checkpoints above it)
        h, msw = warm(P, n, IDS[n])
        res.append(show(f"{tag} L {L} warm {n:>3} rows ({msw:.1f} ms)", ref, h))
        if oldc:  # the old ≤ 64-row form's ms on the same restored point (same shapes, same load)
            E.patch("prompt_pf", False)
            h2, ms2 = warm(P, n, IDS[n])
            E.patch("prompt_pf", True)
            say(f"[warm] old-c L {L} warm {n:>3} rows with -prompt_pf: {ms2:.1f} ms · logits {h2[0]}")
    if expect and not all(res):
        bad.append(f"{tag}:{L}")


for L in LENS:
    arms(L, "default", oldc=a.old)
    if a.old and L == LENS[0]:
        E.patch("prompt_pf", False)
        arms(L, "old-a -prompt_pf", expect=False)
        E.patch("prompt_pf", True)
        E.patch("hs_pairs", False)
        arms(L, "old-b -hs_pairs", expect=False)  # (the 12-28 three-row union, the 12-28 rule)
        E.patch("hs_pairs", True)
if a.hs_ms:
    L = LENS[-1]
    E.patch("dsa_hsplit", False)
    _, ms, _ = cold(text(0, L), 0)
    E.patch("dsa_hsplit", True)
    say(f"[warm] hs L {L} -dsa_hsplit cold fills ms {' '.join(f'{x:.0f}' for x in ms[:-1])} · LAST ms {ms[-1]:.0f}")


# pack: alone vs packed (the server's prefill_pack form)
def pread(packed):
    Pp = {n: text(20 + i, ln) for i, (n, ln) in enumerate(PK.items())}
    for n in PK:
        E.reset(PSL[n])
    lg, fd = {}, {}
    if not packed:
        for n in PK:
            lg[n] = sha(last(Pp[n], PSL[n], 0)[0])
            t = E.spec_begin(PSL[n], 0.0, 1 + PSL[n], 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)
            fd[n] = (t, list(E.spec_drafts(PSL[n])))
    else:
        Q = {n: (PK[n] - 1) // AL * AL for n in PK}  # (the server's pieces: a fill to the aligned prompt-end point)
        ids, pos, sl, ss, nx = [], [], [], [0], []
        for n in PK:
            ids += Pp[n][:Q[n]]
            pos += list(range(Q[n]))
            sl.append(PSL[n]), ss.append(len(ids)), nx.append(Pp[n][Q[n]])
        E.fill(iface.PROMPT, ids, pos, sl, ss, nx)
        ids, pos, ss = [], [], [0]
        for n in PK:
            ids += Pp[n][Q[n]:]
            pos += list(range(Q[n], PK[n]))
            ss.append(len(ids))
        rows = E.step(iface.LAST, ids, pos, sl, ss, False, []).cpu()
        for j, n in enumerate(PK):
            lg[n] = sha(rows[j])
        t = {n: E.spec_begin(PSL[n], 0.0, 1 + PSL[n], j, 0, 1.0, 0.0, 1.0, 0.0, 0.0, False) for j, n in enumerate(PK)}
        E.spec_draft([PSL[n] for n in PK])
        fd = {n: (t[n], list(E.spec_drafts(PSL[n]))) for n in PK}
    sl = [PSL[n] for n in PK]
    dec = E.step(iface.DECODE, [fd[n][0] for n in PK], [E.history(x) for x in sl], sl, list(range(len(PK) + 1)), True,
                 []).cpu()
    return {n: (lg[n], fd[n][0], fd[n][1], sha(dec[j])) for j, n in enumerate(PK)}


al, pk = pread(False), pread(True)
for n in PK:
    if not show(f"pack {n} ({PK[n]} rows) alone vs packed", al[n], pk[n]):
        bad.append(f"pack:{n}")
say(f"[warm] {'ALL SAME (cold = resend = warm 300 / 65 / 64 / 17 / 1, packed = alone)' if not bad else 'DIFFERENT: ' + ','.join(bad)}")
E.close()
sys.exit(1 if bad and R0 else 0)
