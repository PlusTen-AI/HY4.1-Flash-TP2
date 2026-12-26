#!/usr/bin/env python3
"""gate.py — the correctness gate of Hy4.1 flash: the engine (TP2, both ranks) against the reference forward
(tools/ref/hy41_ref.py --dump: vLLM main @ c5b74da + humming W4A8 + DeepGEMM UE8M0 in plain PyTorch, TP2 partial
roundings emulated) layer by layer, and its DFly2.1 rounds against tools/ref/dfly21_ref.py. HY4's gate
(models/hy4-flash/engine/tests/gate.py) on the iface-1 calls, with Flash's prefill-rule judgement and a noise-floor bar.
Run through tools/tp2.sh (it appends --rank and --head-ip):
  HY41_TREE=<t> tools/tp2.sh gate python3 engine/tests/gate.py [--ref /work/ref] [--names a,b] [--engram fp8|bf16]
                                                                [--pf both|off|on|as-is]
The rank that finds the dumps compares (they live on A: rank 0) and writes <ref>/gate-<name><tag>.txt and
<ref>/gate<tag>.txt (the verdicts); the other rank needs <ref>/prompts.json only. Exit 0 only when every judged line
passes.

Dumps in --ref (hy41_ref.py --dump, noise_floor.py, dfly21_ref.py): <name>.safetensors (Engram fp8, the served form —
--engram fp8, the default) or <name>.engram-bf16.safetensors (--engram bf16, the lossless base path: same kernels but the
row read), floor.json and floor-tp1.json (the noise floor's two arms), <name>.dfly.safetensors (the reference drafter's rounds). --engram sets the
engine's init cfg.extra["engram_form"] (the [engram] form setting).

The bar = the spread of the official form itself (common/docs/new-engine.md "A gate bar …", since the
first stage-3 gate): the reference against two independent lossless forms of the same official arithmetic, each made by
hy41_ref.py --dump and measured per position by noise_floor.py —
  arm floor     (#1, floor.json)      attention's P rounded to bf16 before P·V (FlashMLA's form): a perturbation inside
                                       attention only;
  arm floor-tp1 (#2, floor-tp1.json)  the official engine at the TP1 / EP layout: no TP2 partial roundings (o_proj,
                                       dense / shared downs, Engram projection: one GEMM, one bf16 rounding), each
                                       routed expert's down token scale over the full 1536 (the card's EP recipe):
                                       a perturbation in the linears' reductions and scale groups only, none in attention.
Per set of positions and per measure the floor is the wider of the arms present: KL_f = max over arms of KL(ref ‖ arm),
top-1_f = min of their agreement with the reference, NLL_f = max of their NLL. The engine passes the set when
  KL(ref ‖ engine) ≤ KL_X · KL_f + KL_ABS · top-1 drop (top-1_f − the engine's agreement) ≤ max(TOP1_DROP, 2 / n)
  · NLL rise = NLL_engine − max(NLL_f, NLL_ref) ≤ max(NLL_UP, NLL_REL · NLL_ref)
(ERNIE's / Flash's thresholds). Every judged line names each arm's values and the floor taken. Per-layer lines (residual, attention / FFN outputs, routed sets,
Engram residuals, IndexPool lists, final hidden) are printed beside the floor's values for diagnosis, not judged.

Per prompt and pass (--pf: the prefill-rule patches, engine/tests/pf_rule.py when the engine has one — none: one as-is
pass):
  A. the prompt as one prefill step (taps at the dump's rows): layer lines; logits at all dump positions judged against
     the floor (pass off / as-is) — the on pass against the off pass (or pf_rule.ref_floor's verified record), Flash's
     judge
  B. the same prompt through the caches: fill chunks of 1000, the rest less 32 as one, the last 32 positions one decode
     step each: logits judged against the floor at those 32 positions; against A: max |Δ|, bitwise (prefill and decode
     kernels may differ in the last bits — then the reference columns decide)
After the passes, with the drafter made at init as the server makes it:
  D. plain greedy decoding (32 tokens) from the prompt's end — against the reference's greedy continuation (first
     difference; the decode steps' logits while the inputs are the same, KL) — then greedy draft rounds from the same
     point: the tokens must be identical to plain greedy decoding (the verify rows and the accepted tokens exact: the
     lossless check, FAIL otherwise). Each round's draft logits (E.draft_logits after spec_begin / spec_round: the
     corrected bf16 logits widened to fp32, [7, V]) against the reference drafter's round at the same target row while
     the engine's tokens equal the reference's greedy ones. The reference drafter the check reads = dfly21_ref.py
     --weights rtn4 (the default): our 4-bit form, the engine's own (RTN INT4 g128 W4A8 of the FP8 / BF16 linears,
     eh_proj and the private head included; q_a ‖ kv_a, kv_b BF16; LC as stored) — so the bar is tight: the drafter's
     noise floor, the same rtn4 drafter on each floor arm's target states (arm floor-tp1: the drafter at TP1 too),
     the wider arm per measure as above (KL_X × KL_f + KL_ABS; top-1 drop ≤ max(TOP1_DROP, 2 / n, 2σ of the floor's
     binomial top-1 over the n matched slots)). The checkpoint's drafter as stored (official) is printed for
     information only (KL of rtn4 against it).
Image prompts (stage 4; --images, default img_short when <ref>/prompts-img.json is there — tools/ref/img_prompt.py: the
server's own render, resize, pad expansion and positions; results/runs/2026-12-25-hy41/stage3-contract.md "Stage 4 image
case"): after the text prompts, fed exactly as the server feeds them — media.Plan from <name>.media.json / .rgb.npy,
media.place (set_mrope) after every reset, media.feed (vision_encode once, vision_stage, set_input_embeds) before every
prefill step / fill chunk holding pad rows (both ranks: B needs the three files too). The same cells: A — the prompt's
logits against the two-arm floor (the reference: hy41_ref.py --dump on the image prompt, the official bf16 tower's rows,
interleaved M-RoPE); B — fill chunks of 256 (the picture across chunk boundaries), then the text rows after the picture
as decode steps: bit-identical to A (judged: FAIL otherwise) and against the floor; D — spec greedy = plain greedy with
the picture in the cache, the draft logits against dfly21_ref.py's rounds (draft rope at row + delta). The binding
needs vision_encode / vision_stage / set_input_embeds / set_mrope (server/media.py's calls); without them the image
prompt is a FAIL (not run).
The engine binding's taps (HY4's): E.set_taps(rows) before a step, E.taps() after it → (resid [42, n, 4, H], attn
[42, n, H], ffn [42, n, H], route [42, n, 16], engram [4, n, 4, H], dsa_sel [12, n, 2048], hidden [n, H]); draft logits
E.draft_logits() → [drafts, V] of the last drafting."""
import argparse
import json
import os
import sys
import time

import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "server")]
import ext  # noqa: E402
import iface  # noqa: E402
import names  # noqa: E402

try:
    import pf_rule  # noqa: E402  (engine/tests/pf_rule.py: the engine's prefill-rule patches, Flash's form)
except ImportError:
    pf_rule = None

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="/work/ref")
ap.add_argument("--names", default="ko_short,en_tools,doc_long")
ap.add_argument("--model", default=f"/models/{names.CKPT}")
ap.add_argument("--table", default="/work/cache/table.tsv")
ap.add_argument("--rank", type=int, required=True)
ap.add_argument("--head-ip", required=True)
ap.add_argument("--port", type=int, default=29611)
ap.add_argument("--engram", choices=["fp8", "bf16"], default="fp8")
ap.add_argument("--pf", choices=["both", "off", "on", "as-is"], default="both")
ap.add_argument("--no-draft", action="store_true", help="no drafter at init: D without draft rounds")
ap.add_argument("--tag", default="", help="suffix of the summary files")
ap.add_argument("--images", default="img_short", help="image prompts of <ref>/prompts-img.json run after --names (stage "
                "4; '' = none): fed as the server feeds them (server/media.py place / feed)")
a = ap.parse_args()
R0 = a.rank == 0
LAYERS, DSA_N, ENGRAM = 42, 12, (1, 11, 21, 31)
DSA = [i for i in range(LAYERS) if i < 2 or i % 4 == 1]
DFLY_LAYERS = (25, 29, 33, 37, 41)
ND = 7
KL_X, KL_PAIR, KL_ABS, KL_RISE, TOP1_DROP, NLL_UP, NLL_REL = 1.5, 2.0, 0.005, 0.02, 0.02, 0.05, 0.01
# Hy4.1 rule (approved by the project owner 12-25, after the stage-3 gate's diagnostics): the NLL-rise item is judged
# only on a set of ≥ NLL_MIN_POS scored positions — on fewer (ko_short: 38) the mean is printed, not judged: lossless
# forms of the same arithmetic spread −0.014 … +0.051 there (gate/README.md); and the on-vs-off cell's top-1 drop is
# measured from the lower of the off pass and the floor arms (the spread of the official form, as the floor-judged cells)
NLL_MIN_POS = 200
DUMP = "{}.safetensors" if a.engram == "fp8" else "{}.engram-bf16.safetensors"
PF = pf_rule.names() if pf_rule is not None else []


def sel_positions(T):
    """the dump's rows (hy41_ref.py sel_positions)"""
    return sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T)))


t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
todo = [n for n in a.names.split(",") if n in prompts]
PI = os.path.join(a.ref, "prompts-img.json")
IMG = {}                                      # image prompt → its media.Plan (the server's object; built below)
if a.images and os.path.exists(PI):
    pimg = json.load(open(PI))
    for n in a.images.split(","):
        if n in pimg:
            prompts[n] = pimg[n]
            todo.append(n)
            IMG[n] = None
have = {n: os.path.exists(os.path.join(a.ref, DUMP.format(n))) for n in todo}
CMP = any(have.values())
FLOOR_FILES = (("floor", "floor.json"), ("floor-tp1", "floor-tp1.json"))   # the noise floor's arms (#1, #2)
FLOORS = {arm: json.load(open(os.path.join(a.ref, f))) for arm, f in FLOOR_FILES if os.path.exists(os.path.join(a.ref, f))}


def say(*x):
    if CMP or R0:
        print(*x, flush=True)


Tmax = max([len(prompts[n]) for n in todo] + [1])
ctx = -(-(Tmax + 128) // 1024) * 1024
max_rows = max(4608, -(-Tmax // 512) * 512)
LR = max([512] + [-(-len(sel_positions(len(prompts[n]))) // 64) * 64 for n in todo])
E = ext.load("engine", ext.engine_sources(), log=f"/tmp/build{a.rank}.log", ldflags=ext.ENGINE_LDFLAGS)
say(f"[gate] rank {a.rank} · engine built · {time.time() - t0:.0f} s · compares: {CMP}")
import model as M  # noqa: E402  (server/model.py)
if IMG:
    import numpy as np  # noqa: E402
    import media as MD  # noqa: E402  (server/media.py: the server's picture path)
    for n in IMG:
        mj = json.load(open(os.path.join(a.ref, f"{n}.media.json")))
        it = MD.Item(np.load(os.path.join(a.ref, f"{n}.rgb.npy")), tuple(mj["grid"]), mj["digest"])
        IMG[n] = MD.Plan([it], [MD.Span(0, 0, mj["span"][0], mj["span"][1])])
        assert IMG[n].pos3 == mj["pos3"] and IMG[n].delta == mj["delta"], f"{n}: media.mrope differs from the file's"
        assert all(prompts[n][r] == MD.Cfg.load(a.model).pad_id for r in range(mj["span"][0], sum(mj["span"]))), n
DRAFT = bool(M.DRAFTS) and not a.no_draft
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=DRAFT)
cfg["extra"]["engram_form"] = a.engram
E.init(cfg)
ext.after_init(E, M, draft=DRAFT)
start = {n: E.patch_on(n) for n in PF}
PASSES = ([("asis", None)] if not PF else
          {"both": [("off", False), ("on", True)], "off": [("off", False)], "on": [("on", True)],
           "as-is": [("asis", None)]}[a.pf])
RFLOOR = pf_rule.ref_floor(2, PF) if PF else None
say(f"[gate] loaded · {time.time() - t0:.0f} s · Engram {a.engram} · ctx {ctx} · max rows {max_rows} · prefill-rule "
    f"patches {start or 'none'} · passes {[p for p, _ in PASSES]} · noise floor "
    f"{'arms ' + ', '.join(f'{k} {sorted(v)}' for k, v in FLOORS.items()) + ' (the wider per measure)' if FLOORS else 'none (no floor json: A / B not judged)'}")


def set_pf(on):
    if on is not None:
        for n in PF:
            E.patch(n, on)


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def kl_rows(lg, ref_lg):
    lp, lq = torch.log_softmax(ref_lg.double(), -1), torch.log_softmax(lg.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).float()


def logit_stats(lg, ref_lg):
    """top-1 agreement, KL(ref ‖ lg) mean / max, max |Δ|"""
    kl = kl_rows(lg, ref_lg)
    top = (lg.argmax(-1) == ref_lg.argmax(-1)).float()
    return top.mean().item(), kl.mean().item(), kl.max().item(), (lg.float() - ref_lg.float()).abs().max().item()


def nll(lg, nxt):
    t = torch.tensor(nxt, device=lg.device)[:, None]
    return -torch.log_softmax(lg.double(), -1).gather(1, t).mean().item()


def sets_equal(x, y):
    return (x.long().sort(-1).values == y.long().sort(-1).values).all(-1).float().mean().item()


def overlap(x, y):
    """mean over rows of |x ∩ y| / |y| (index rows, −1 = none)"""
    out = []
    for xr, yr in zip(x.long().tolist(), y.long().tolist()):
        ys = {v for v in yr if v >= 0}
        out.append(len(ys & {v for v in xr if v >= 0}) / max(1, len(ys)))
    return sum(out) / max(1, len(out))


def judge_floor(what, sub, lg, D, FS, ids, sel):
    """the engine's logits lg [len(sub), V] at dump positions sub (indices into sel) against the noise floor FS
    ([(arm, the arm's floor json entry of the prompt)]: the wider arm per measure) → (ok or None when no floor, line)"""
    T = len(ids)
    ref = D["logits_sel"][sub]
    t_e, kl_e = logit_stats(lg, ref)[:2]
    k = [j for j, i in enumerate(sub) if sel[i] + 1 < T]
    n_e = nll(lg[k], [ids[sel[sub[j]] + 1] for j in k]) if k else None
    if not FS:
        return None, f"{what}: not judged (no floor) · top-1 {t_e:.3f} · KL {kl_e:.3e}" + (
            f" · NLL {n_e:.3f}" if k else "")
    per = []
    for arm, F in FS:
        kl_a = sum(F["kl"][i] for i in sub) / len(sub)
        t_a = sum(F["top1"][i] for i in sub) / len(sub)
        n_a = sum(F["nll_floor"][sub[j]] for j in k) / len(k) if k else None
        per.append((arm, kl_a, t_a, n_a))
    kl_f, t_f = max(x[1] for x in per), min(x[2] for x in per)
    arms = " · ".join(f"{arm} KL {kl_a:.3e} top-1 {t_a:.3f}" + (f" NLL {n_a:.3f}" if n_a is not None else "")
                      for arm, kl_a, t_a, n_a in per)
    chk = [("KL", kl_e, KL_X * kl_f + KL_ABS), ("top-1 drop", t_f - t_e, max(TOP1_DROP, 2 / len(sub)))]
    nl = ""
    if k:
        n_r = sum(FS[0][1]["nll_ref"][sub[j]] for j in k) / len(k)
        n_f = max(x[3] for x in per)
        if len(k) >= NLL_MIN_POS:
            chk.append(("NLL rise", n_e - max(n_f, n_r), max(NLL_UP, NLL_REL * n_r)))
            nl = f" · NLL engine {n_e:.3f} floor {n_f:.3f} ref {n_r:.3f}"
        else:
            nl = (f" · NLL engine {n_e:.3f} floor {n_f:.3f} ref {n_r:.3f} (rise {n_e - max(n_f, n_r):+.3f} reported, not "
                  f"judged: {len(k)} < {NLL_MIN_POS} positions)")
    ok = all(v <= lim for _, v, lim in chk)
    return ok, (f"{what}: {'PASS' if ok else 'FAIL'} at {len(sub)} positions · floor (wider of {len(per)} arm"
                f"{'s' if len(per) > 1 else ''}: {arms}) KL {kl_f:.3e} top-1 {t_f:.3f} · engine top-1 {t_e:.3f}{nl} · " +
                " · ".join(f"{nm} {v:.3e} ≤ {lim:.3e}" + ("" if v <= lim else " ✗") for nm, v, lim in chk))


def judge_pair(what, sub, off, on, ref, ids, sel, rec=None, FS=()):
    """the on pass against the floor: the off pass, or rec = (source, the prompt's verified record) when a switched-on
    patch changes the reference (Flash's judge)"""
    T = len(ids)
    t_off, kl_off = logit_stats(off, ref)[:2]
    t_on, kl_on = logit_stats(on, ref)[:2]
    kl_pair = logit_stats(on, off)[1]
    k = [j for j, i in enumerate(sub) if sel[i] + 1 < T]
    nxt = [ids[sel[sub[j]] + 1] for j in k]
    n_off, n_on = (nll(off[k], nxt), nll(on[k], nxt)) if k else (None, None)
    n_ref = nll(ref[k], nxt) if k else None
    f = rec[1] if rec is not None and rec[1] and rec[1]["positions"] == len(sub) else None
    if f is not None:
        kl_f, t_f, n_f = f["kl"], round(f["top1"] * len(sub)) / len(sub), f["nll_engine"]
        fl = f"floor verified record ({rec[0]}): KL {kl_f:.3e} top-1 {t_f:.3f} NLL engine {n_f:.3f}"
    else:
        kl_f, t_f, n_f = kl_off, t_off, n_off
        fl = f"floor off: KL(ref‖off) {kl_off:.3e} top-1 {t_off:.3f}"
    t_fl = t_f
    if FS:  # the floor arms' top-1 at these positions: the on pass's drop is measured from the lower of off and them
        t_fl = min([t_f] + [sum(F["top1"][i] for i in sub) / len(sub) for _, F in FS])
        fl += f" · top-1 base min(off, floor arms) {t_fl:.3f}"
    chk = [("KL(ref‖on)", kl_on, KL_X * kl_f + KL_ABS), ("KL(off‖on)", kl_pair, KL_PAIR * kl_f + KL_ABS),
           ("KL rise", kl_on - kl_f, max(KL_RISE, (KL_X - 1) * kl_f)),
           ("top-1 drop", t_fl - t_on, max(TOP1_DROP, 2 / len(sub)))]
    if k and len(k) >= NLL_MIN_POS:
        chk.append(("NLL rise", n_on - max(n_f, n_ref), max(NLL_UP, NLL_REL * n_ref)))
    elif k:
        fl += f" · NLL rise {n_on - max(n_f, n_ref):+.3f} reported, not judged ({len(k)} < {NLL_MIN_POS} positions)"
    ok = all(v <= lim for _, v, lim in chk)
    return ok, (f"{what}: {'PASS' if ok else 'FAIL'} at {len(sub)} positions · {fl} · on top-1 {t_on:.3f} · " +
                " · ".join(f"{nm} {v:.3e} ≤ {lim:.3e}" + ("" if v <= lim else " ✗") for nm, v, lim in chk))


def layer_lines(tp, D, FS, sel):
    """per-layer lines; the floor columns are the wider arm (max of the relative errors, min of the agreements)"""
    r, at, ff, rt, eg, sl, hid = tp

    def fl(key, i=None, worst=max):
        v = [(F[key] if i is None else F[key][i]) for _, F in FS]
        return worst(v) if v else float("nan")
    F = bool(FS)
    S = torch.tensor(sel, device=D["route"].device)
    out = ["  layer  resid (floor)        attn      ffn       experts (floor)  extra"]
    for L in range(LAYERS):
        ex = sets_equal(rt[L], D["route"][L][S]) if L > 0 else 1.0
        fr = fl("resid", L)
        fe = fl("experts", L, min)
        extra = ""
        if L in DSA:
            k = DSA.index(L)
            extra += (f" lists same {sets_equal(sl[k], D['dsa_sel'][k]):.3f} overlap {overlap(sl[k], D['dsa_sel'][k]):.4f}"
                      + (f" (floor {fl('dsa_overlap', k, min):.4f})" if F else ""))
        if L in ENGRAM:
            k = ENGRAM.index(L)
            extra += f" engram {rel(eg[k], D['engram'][k]):.2e}" + (f" (floor {fl('engram', k):.2e})" if F else "")
        out.append(f"  {L:5d}  {rel(r[L], D['resid'][L]):.2e} ({fr:.2e})  {rel(at[L], D['attn'][L]):.2e}  "
                   f"{rel(ff[L], D['ffn'][L]):.2e}  {ex:.3f} ({fe:.3f}){extra}")
    out.append(f"  hidden (hc_head + norm): rel {rel(hid, D['hidden']):.2e}" + (f" (floor {fl('hidden'):.2e})" if F else ""))
    return out


CUR = [None]  # the media.Plan of the prompt being run (None: text)


def reset():
    """E.reset(0), then the prompt's positions placed as the server places them (media.place: set_mrope, or plain
    positions again); the engine's held picture forgotten so the next feed encodes it again"""
    E.reset(0)
    if IMG:
        MD._HELD[0] = None
        MD.place(E, 0, CUR[0])


def feed(c0, c1):
    """before a prefill step / fill of rows [c0, c1): the picture's rows staged as the server stages them (media.feed:
    vision_encode once, vision_stage, set_input_embeds)"""
    if CUR[0] is not None:
        MD.feed(E, CUR[0], c0, c1)


def prefill_last(ids):
    reset()
    feed(0, len(ids))
    return E.step(iface.LAST, ids, list(range(len(ids))), [0], [0, len(ids)], False)


def one_pass(name, ids, sel, D, F, lab, on):
    T = len(ids)
    out, L, oks = {}, [], []
    # A: one step
    reset()
    E.set_taps(sel)
    t = time.time()
    feed(0, T)
    lg = E.step(iface.LAST, ids, list(range(T)), [0], [0, T], False, sel)
    torch.cuda.synchronize()
    dt = time.time() - t
    tp = E.taps()
    E.set_taps([])
    out["lg"] = lg
    say(f"[gate] {name} [{lab}] A {T} tokens in one step · {dt:.2f} s")
    L.append(f"[{lab}] A: {T} tokens in one prefill step · {dt:.2f} s")
    if D is not None:
        L += layer_lines(tp, D, F, sel)
        if on is None or not on:
            ok, line = judge_floor(f"[{lab}] A logits", list(range(len(sel))), lg, D, F, ids, sel)
            oks.append(ok)
            L.append(line)
        else:
            top1, kl, klmax, dmax = logit_stats(lg, D["logits_sel"])
            L.append(f"[{lab}] A logits: top-1 {top1:.3f} · KL mean {kl:.3e} max {klmax:.3e} · max |Δ| {dmax:.3f} "
                     "(judged against the off pass below)")
    del tp
    # B: through the caches (an image prompt: chunks of 256, so the picture's rows run across chunk boundaries, and the
    # decode tail only after the picture)
    reset()
    ch = 256 if CUR[0] is not None else 1000
    end = max([sp.row + sp.n for sp in CUR[0].spans]) if CUR[0] is not None else 0
    tail = min(32, T - 1, T - end)
    cut = T - tail
    pos = 0
    t = time.time()
    while pos < cut:
        n = min(ch, cut - pos)
        feed(pos, pos + n)
        E.fill(iface.PROMPT, ids[pos:pos + n], list(range(pos, pos + n)), [0], [0, n], [])
        pos += n
    lgB = torch.stack([E.step(iface.DECODE, [ids[p]], [p], [0], [0, 1], False)[0] for p in range(cut, T)])
    torch.cuda.synchronize()
    dtb = time.time() - t
    sub = [sel.index(p) for p in range(cut, T)]
    dA = (lgB - lg[sub]).abs().max().item()
    bits = torch.equal(lgB.view(torch.int32), lg[sub].view(torch.int32))
    # an image prompt's cached path must be the one-pass bits on the bitwise path (pass off / as-is); with the
    # prefill-rule patches on, decode steps are not the prefill kernels' bits by design (as for text: reported, and the
    # B logits are judged against the floor below)
    must = CUR[0] is not None and lab in ("off", "asis")
    line = (f"[{lab}] B cached path (chunks of {ch}, then {tail} decode steps, {dtb:.1f} s): against A max |Δ| {dA:.3g} "
            f"bitwise {bits}" + ("" if not must or bits else " — FAIL (an image prompt's cached path must be the "
                                                              "one-pass bits on the bitwise path)"))
    if must:
        oks.append(bits)
    say(f"[gate] {name} {line}")
    L.append(line)
    if D is not None:
        ok, line = judge_floor(f"[{lab}] B logits", sub, lgB, D, F, ids, sel)
        oks.append(ok)
        L.append(line)
    out["lines"], out["oks"] = L, oks
    return out


def draft_d(name, ids, D):
    """D → (ok, lines)"""
    T, N, L = len(ids), 32, []
    lg = prefill_last(ids)
    plain, lgs, t = [], [], int(lg[-1].argmax())
    for i in range(N):
        plain.append(t)
        lgi = E.step(iface.DECODE, [t], [T + i], [0], [0, 1], False)[0]
        lgs.append(lgi)
        t = int(lgi.argmax())
    plain.append(t)
    if D is not None and "greedy" in D:
        g = D["greedy"].tolist()
        first = next((i for i, (x, y) in enumerate(zip(plain, g)) if x != y), None)
        same = len(g) if first is None else first          # tokens equal from the start
        line = (f"D plain greedy {len(plain)} tokens vs the reference's {len(g)}: "
                + ("identical" if first is None else f"first difference at {first}") + f" · engine {plain[:10]}…")
        n = min(max(0, same), D["gen_logits"].shape[0])    # decode step i fed plain[i]: same input while i < same
        if n:
            top1, kl, klmax, _ = logit_stats(torch.stack(lgs[:n]), D["gen_logits"][:n].to(lgs[0].device))
            line += f" · logits of the {n} same-input decode steps: top-1 {top1:.3f} · KL mean {kl:.3e} max {klmax:.3e}"
        L.append(line)
    if not DRAFT:
        reset()
        return True, L
    prefill_last(ids)
    E.spec_stats(True)
    got = hasattr(E, "draft_logits")
    spec = [E.spec_begin(0, 0.0, 1, 0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, True)]
    rounds_dl = [(T - 1, spec[-1], E.draft_logits().clone())] if got else []
    rounds = 0
    while len(spec) < N + 1:
        spec += E.spec_round([0], True, [])[0]
        rounds += 1
        if got and len(spec) < N + 1:
            rounds_dl.append((T + len(spec) - 2, spec[-1], E.draft_logits().clone()))
    st = E.spec_stats(True)
    ok = spec[:N + 1] == plain
    L.append(f"D greedy draft rounds: {rounds} rounds, {len(spec)} tokens, identical to plain greedy decoding {ok}"
             f"{'' if ok else ' — FAIL'} · accepted {st['accepted'] / max(1, st['verified']):.3f} of verified drafts · "
             f"{st['emitted'] / max(1, st['rounds']):.2f} tokens a round")
    fd = os.path.join(a.ref, f"{name}.dfly.safetensors")
    if D is not None and got and os.path.exists(fd) and "greedy" in D:
        F = load_file(fd, device="cuda")
        arm = "rtn4" if int(F["weights"][0]) == 0 else "official"
        g = D["greedy"].tolist()
        at = {int(r): j for j, r in enumerate(F["rows"].tolist()) if int(F["kind"][j]) in (0, 1)}
        two = "has_floor2" in F and bool(F["has_floor2"].any())  # floor arm #2 (floor-tp1) in the reference's rounds
        kls, klf, top, topf, klf2, topf2, kla, nm = [], [], [], [], [], [], [], 0
        for row, bonus, dl in rounds_dl:
            i = row + 1 - T                                    # the bonus' index in the continuation
            if row not in at or spec[:i + 1] != g[:i + 1]:     # (the engine's tokens left the reference's)
                continue
            j = at[row]
            assert int(F["bonus"][j]) == bonus, (row, bonus, int(F["bonus"][j]))
            if not int(F["has_floor"][j]) or (two and not int(F["has_floor2"][j])):
                continue
            m = min(dl.shape[0], ND)
            kls.append(kl_rows(dl[:m], F["logits"][j][:m]))
            top.append((dl[:m].argmax(-1) == F["logits"][j][:m].float().argmax(-1)).float())
            klf.append(F["kl_floor"][j][:m])
            topf.append(F["top1_floor"][j][:m].float())
            if two:
                klf2.append(F["kl_floor2"][j][:m])
                topf2.append(F["top1_floor2"][j][:m].float())
            kla.append(F["kl_alt"][j][:m])
            nm += 1
        if nm:
            ke, kf1 = torch.cat(kls).mean().item(), torch.cat(klf).mean().item()
            te, tf1 = torch.cat(top).mean().item(), torch.cat(topf).mean().item()
            kf2, tf2 = (torch.cat(klf2).mean().item(), torch.cat(topf2).mean().item()) if two else (kf1, tf1)
            kf, tf = max(kf1, kf2), min(tf1, tf2)              # the wider arm per measure
            ns = torch.cat(kls).numel()
            # top-1 over ~10² slots: a 2σ binomial margin (the target's 0.02 is for ~300 positions of a smoother head)
            chk = [("KL", ke, KL_X * kf + KL_ABS),
                   ("top-1 drop", tf - te, max(TOP1_DROP, 2 / ns, 2 * (tf * (1 - tf) / ns) ** 0.5))]
            dok = all(v <= lim for _, v, lim in chk)
            ok &= dok
            acc = F["accepted"][F["kind"] <= 1].float().mean().item()
            L.append(f"D draft logits vs the reference drafter ({arm} weights — our 4-bit form, the engine's) at {nm} "
                     f"matched rounds ({ns} slots): {'PASS' if dok else 'FAIL'} · floor (the same drafter on each floor "
                     f"arm's target states, the wider: floor KL {kf1:.3e} top-1 {tf1:.3f}" +
                     (f" · floor-tp1 KL {kf2:.3e} top-1 {tf2:.3f}" if two else "") +
                     f") KL {kf:.3e} top-1 {tf:.3f} · engine top-1 {te:.3f} · " +
                     " · ".join(f"{n_} {v:.3e} ≤ {lim:.3e}" + ("" if v <= lim else " ✗") for n_, v, lim in chk) +
                     f" · reference accepted {acc:.2f} of 7 a round on the continuation rows · (information: "
                     f"KL({arm} ‖ the other weights arm) {torch.cat(kla).mean().item():.3e})")
        else:
            L.append("D draft logits: no round matched the reference's rows (tokens left the reference's at once)")
    E.reset(0)
    return ok, L


verdicts, all_ok = [], True
for name in todo:
    ids = prompts[name]
    T = len(ids)
    sel = sel_positions(T)
    D = load_file(os.path.join(a.ref, DUMP.format(name)), device="cuda") if have[name] else None
    F = [(arm, v[name]) for arm, v in FLOORS.items() if name in v]
    if D is not None:
        assert D["ids"].tolist() == ids and D["pos_sel"].tolist() == sel, f"{name}: dump ids / positions differ"
        for arm, e in F:
            assert e["pos_sel"] == sel, f"{name}: the {arm} floor's positions differ"
    CUR[0] = IMG.get(name)
    if CUR[0] is not None and not hasattr(E, "vision_encode"):
        say(f"[gate] {name}: not run — the engine binding has no vision_encode")
        if D is not None:
            verdicts.append(f"{name}: FAIL (not run: no vision_encode in the binding)")
            all_ok = False
        continue
    say(f"[gate] {name}: {T} tokens, {len(sel)} positions" + (
        f" · picture rows {CUR[0].spans[0].row} … {CUR[0].spans[0].row + CUR[0].spans[0].n - 1}, delta {CUR[0].delta}"
        if CUR[0] is not None else ""))
    got = {}
    for lab, on in PASSES:
        set_pf(on)
        got[lab] = one_pass(name, ids, sel, D, F, lab, on)
    for n in PF:
        E.patch(n, start[n])
    ok_d, dlines = draft_d(name, ids, D)
    for x in dlines:
        say(f"[gate] {name}: {x}")
    if D is None:
        torch.cuda.empty_cache()
        continue
    lines = [f"{name}: {T} tokens · Engram {a.engram} · passes {', '.join(got)}"]
    oks = [ok_d]
    for g in got.values():
        lines += g["lines"]
        oks += [o for o in g["oks"] if o is not None]
    lines += dlines
    if "off" in got and "on" in got:
        sub = list(range(len(sel)))
        ok, line = judge_pair(f"[on] A logits vs the off pass", sub, got["off"]["lg"], got["on"]["lg"],
                              D["logits_sel"], ids, sel, None if RFLOOR is None else (RFLOOR[0], RFLOOR[1].get(name)), FS=F)
        oks.append(ok)
        lines.append(line)
    pok = all(oks)
    all_ok &= pok
    verdicts += [f"{name}: {'PASS' if pok else 'FAIL'}"] + [x for x in lines if "PASS" in x or "FAIL" in x
                                                           or "not judged" in x]
    txt = "\n".join(lines)
    print(txt, flush=True)
    open(os.path.join(a.ref, f"gate-{name}{a.tag}.txt"), "w").write(txt + "\n")
    del D, got
    torch.cuda.empty_cache()
if CMP:
    open(os.path.join(a.ref, f"gate{a.tag}.txt"), "w").write("\n".join(verdicts) + "\n")
    print("\n".join(verdicts), flush=True)
E.close()
say(f"[gate] done · {time.time() - t0:.0f} s · {'PASS' if all_ok else 'FAILED'}")
sys.exit(0 if all_ok or not CMP else 1)
