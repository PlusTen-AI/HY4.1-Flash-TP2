#!/usr/bin/env python3
"""lp_ref.py — the engine's prompt log-probabilities (the optional iface call prompt_lp, model/lp.cc on the common
kernels/lp) against the step's own logits and the reference forward's dumps (tools/ref/hy41_ref.py --dump:
<ref>/<name>.safetensors — logits_sel [P, V] fp32 at pos_sel (every 16th position + the last 32), nll_pos [T − 1] the
whole prompt's next-token NLL; <name>.engram-bf16.safetensors with --engram bf16). gate.py's init and step form; run as
gate.py is:
  HY41_TREE=<t> tools/tp2.sh lp python3 engine/tests/lp_ref.py --ref /work/ref --model /models [--names a,b]
Per prompt, its rows as one prefill step (gate.py's A form: at ≥ 2048 rows the lanes plan with P261's gather before
the head; --chunk n: steps of n rows instead), each step's logit rows the dump's pos_sel rows in it, then
prompt_lp(0, the next tokens — the prompt's last row none —, top 20) over every row of the step:
  self  at the logit rows: prompt_lp against torch.log_softmax (double) of the same step's logits (the decode path's
        head: hc_head + model.norm, lm_head BF16 fp32, the vocabulary halves gathered) — the target's and each top
        token's log-probability within 4e-6 (common test_lp.py's bound: fp32 terms summed in double), top ids = the
        stable descending sort, ranks; the first prompt also: the same call again bitwise, top 0 gives the same target
        values, and the step's head inputs (hidden_hash: R, the last FFN output, its post weights of every row) the
        same before and after the calls (prompt_lp changes no state)
  all   every row of the prompt: the next tokens' mean NLL from prompt_lp against the same mean from the engine's own
        logits of every row (steps of ≤ logit_rows rows, each > 64 rows so all take the prefill rule, every row's
        logits) — within 4e-6
  ref   shown, not judged (the engine's own distance from the reference is the correctness gate's — gate/README.md):
        at the logit rows the next tokens' NLL against log_softmax of the reference's logits, |Δ log-prob| (max, mean),
        top-1 where the reference is sure (p ≥ 0.5); the whole prompt's NLL from prompt_lp against the reference's
        nll_pos mean
The rank that finds the dumps compares (the other only makes the same calls; it needs <ref>/prompts.json). Exit 0 =
every judged line passed."""
import argparse
import json
import math
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import ext  # noqa: E402
import iface  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/ref")
ap.add_argument("--names", default="ko_short,en_tools,doc_long")
ap.add_argument("--model", default="/models")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--engram", choices=["fp8", "bf16"], default="fp8")
ap.add_argument("--chunk", type=int, default=0, help="prompt steps of this many rows (0: the prompt as one step)")
a = ap.parse_args()
TOP, TOL = 20, 4e-6
BAD = []
DUMP = "{}.safetensors" if a.engram == "fp8" else "{}.engram-bf16.safetensors"

prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
names = [n for n in a.names.split(",") if n in prompts]
CMP = any(os.path.exists(os.path.join(a.ref, DUMP.format(n))) for n in names)


def say(*x):
    if CMP:
        print(*x, flush=True)


def check(ok, msg):
    say(f"[lp] {'ok  ' if ok else 'FAIL'} · {msg}")
    if not ok:
        BAD.append(msg)


def sel_positions(T):  # (gate.py's / hy41_ref.py's: the dump's rows)
    return sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T)))


def steps_of(T):
    n = a.chunk if a.chunk > 0 else T
    return [(c0, min(T, c0 + n)) for c0 in range(0, T, n)]


Tmax = max(len(prompts[n]) for n in names)
ctx = -(-(Tmax + 128) // 1024) * 1024
max_rows = max(4608, -(-(a.chunk or Tmax) // 512) * 512)
LR = max([512] + [-(-sum(1 for p in sel_positions(len(prompts[n])) if c0 <= p < c1) // 64) * 64 for n in names
                  for c0, c1 in steps_of(len(prompts[n]))])
t0 = time.time()
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
import model as M  # noqa: E402  (server/model.py)
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=False)
cfg["extra"]["engram_form"] = a.engram
E.init(cfg)
ext.after_init(E, M, draft=False)
say(f"[lp] built + loaded {time.time() - t0:.0f} s · Engram {a.engram} · ctx {ctx} · max rows {max_rows} · logit rows "
    f"{LR} · has prompt_lp {hasattr(E, 'prompt_lp')}")


def as_rows(out, n):
    lp, rank, ids, lps = out
    return (torch.tensor(lp, dtype=torch.float64), torch.tensor(rank), torch.tensor(ids).view(n, TOP),
            torch.tensor(lps, dtype=torch.float64).view(n, TOP))


def same(u, v):
    return all((x == y) or (x != x and y != y) for x, y in zip(u, v))


first = True
for name in names:
    ids = prompts[name]
    T = len(ids)
    D = load_file(os.path.join(a.ref, DUMP.format(name)), device="cuda") if CMP else None
    plg = sel_positions(T)
    if D is not None and (D["ids"].tolist() != ids or D["pos_sel"].tolist() != plg):
        check(False, f"{name}: the dump's ids / pos_sel are not the prompt's / gate.py's sel_positions")
        continue
    E.reset(0)
    all_lp, s_lp, eng_lg, e_top = [], [], [], []
    tsec = 0.0
    for c0, c1 in steps_of(T):
        n = c1 - c0
        lrows = [p - c0 for p in plg if c0 <= p < c1]
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, n], False, lrows or [n - 1])
        tg = list(ids[c0 + 1:c1]) + [ids[c1] if c1 < T else -1]
        torch.cuda.synchronize()
        h0 = E.hidden_hash(n) if first else None
        t1 = time.time()
        out = E.prompt_lp(0, tg, TOP)
        tsec += time.time() - t1
        lp, rk, tid, tlp = as_rows(out, n)
        if first:  # the same call again (bitwise), top 0 (the same targets' values, no lists), the head inputs kept
            again = E.prompt_lp(0, tg, TOP)
            z = E.prompt_lp(0, tg, 0)
            h1 = E.hidden_hash(n)
            check(all(same(u, v) for u, v in zip(out, again)), f"{name}: prompt_lp twice on the same step: bitwise the same")
            check(len(z[2]) == 0 and len(z[3]) == 0 and same(z[0], out[0]),
                  f"{name}: top 0: no lists, the targets' values bitwise top 20's")
            check(h0 == h1, f"{name}: the step's head inputs (hidden_hash of its {n} rows) the same after 3 calls: {h0} · {h1}")
            first = False
        all_lp.append(lp)
        if lrows:
            r = torch.tensor(lrows)
            ref = torch.log_softmax(lg[:len(lrows)].double(), -1)
            order = torch.sort(lg[:len(lrows)].float(), dim=-1, descending=True, stable=True).indices[:, :TOP].cpu()
            t = torch.tensor([tg[i] for i in lrows])
            has = t >= 0
            rt = ref.gather(1, t.clamp(min=0)[:, None].to(ref.device))[:, 0].cpu()
            e_t = (lp[r][has] - rt[has]).abs().max().item() if has.any() else 0.0
            e_k = (tlp[r] - ref.gather(1, order.to(ref.device)).cpu()).abs().max().item()
            ids_ok = torch.equal(tid[r], order)
            want_rk = torch.where(has, ((order == t[:, None]).float().argmax(-1) + 1) * (order == t[:, None]).any(-1), 0)
            rk_ok = torch.equal(rk[r], want_rk)
            nan_ok = all(math.isnan(lp[i]) for i, x in enumerate(tg) if x < 0)
            s_lp.append((e_t, e_k, ids_ok, rk_ok, nan_ok, len(lrows)))
            eng_lg.append(lp[r])
            e_top.append(tid[r][:, 0])
        del lg
    # every row's NLL from the engine's own logits: steps of ≤ LR rows, each > 64 (the prefill rule, as the prompt step)
    E.reset(0)
    k_steps = -(-T // LR)
    per = -(-T // k_steps)
    s_all, n_all = 0.0, 0
    for c0 in range(0, T, per):
        c1 = min(T, c0 + per)
        lg = E.step(iface.LAST, ids[c0:c1], list(range(c0, c1)), [0], [0, c1 - c0], False, list(range(c1 - c0)))
        kk = [i for i in range(c1 - c0) if c0 + i + 1 < T]
        if kk:
            tt = torch.tensor([ids[c0 + i + 1] for i in kk], device=lg.device)
            s_all += -torch.log_softmax(lg[kk].double(), -1).gather(1, tt[:, None]).sum().item()
            n_all += len(kk)
        del lg
    nS = s_all / max(1, n_all)
    if D is None:
        continue
    e_t = max(x[0] for x in s_lp)
    e_k = max(x[1] for x in s_lp)
    ok = e_t <= TOL and e_k <= TOL and all(x[2] and x[3] and x[4] for x in s_lp)
    check(ok, f"{name} self: {T} rows · {len(plg)} logit rows · prompt_lp vs log_softmax of the step's logits: target "
          f"|Δ| {e_t:.1e} · top-20 |Δ| {e_k:.1e} (≤ {TOL:.0e}) · ids {'=' if all(x[2] for x in s_lp) else 'DIFFER'} · ranks "
          f"{'=' if all(x[3] for x in s_lp) else 'DIFFER'} · last row NaN {'ok' if all(x[4] for x in s_lp) else 'NO'} · "
          f"prompt_lp {tsec * 1e3:.0f} ms")
    # against the reference at its logit rows
    lpe = torch.cat(eng_lg)
    rl = torch.log_softmax(D["logits_sel"].double(), -1)
    k = [i for i, p in enumerate(plg) if p + 1 < T]
    t = torch.tensor([ids[plg[i] + 1] for i in k], device=rl.device)
    lr_t = rl[k].gather(1, t[:, None])[:, 0].cpu()
    le_t = lpe[k]
    d = (le_t - lr_t).abs()
    ne, nr = -le_t.mean().item(), -lr_t.mean().item()
    conf = (rl[k].max(-1).values.exp() >= 0.5).cpu()
    agree = (torch.cat(e_top)[k] == rl[k].argmax(-1).cpu())[conf].float()
    ca = agree.mean().item() if conf.any() else float("nan")
    say(f"[lp] info · {name} ref: {len(k)} logit rows · next-token NLL engine {ne:.4f} · reference {nr:.4f} · |Δ log-prob| "
        f"max {d.max().item():.3f} mean {d.mean().item():.4f} · top-1 where the reference is sure {ca:.3f} "
        f"({int(conf.sum())} rows)")
    tot = torch.cat(all_lp)[:T - 1]
    nN = -tot.mean().item()
    nR = D["nll_pos"].double().mean().item() if "nll_pos" in D else float("nan")
    check(abs(nN - nS) <= TOL and bool(torch.isfinite(tot).all()),
          f"{name} all: {T - 1} next tokens · NLL from prompt_lp {nN:.6f} · from the step's logits {nS:.6f} · |Δ| "
          f"{abs(nN - nS):.1e} (≤ {TOL:.0e}) · reference (nll_pos) {nR:.4f}")
    E.reset(0)

if CMP:
    print(f"[lp] {'OK' if not BAD else 'FAILED: ' + '; '.join(BAD[:3])}", flush=True)
sys.exit(1 if BAD else 0)
