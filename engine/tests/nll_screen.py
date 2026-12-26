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
a = ap.parse_args()
R0 = a.rank == 0
LAYERS, DSA_N, ENGRAM = 42, 12, (1, 11, 21, 31)
DSA = [i for i in range(LAYERS) if i < 2 or i % 4 == 1]
DFLY_LAYERS = (25, 29, 33, 37, 41)
ND = 7
KL_X, KL_PAIR, KL_ABS, KL_RISE, TOP1_DROP, NLL_UP, NLL_REL = 1.5, 2.0, 0.005, 0.02, 0.02, 0.05, 0.01
DUMP = "{}.safetensors" if a.engram == "fp8" else "{}.engram-bf16.safetensors"
PF = pf_rule.names() if pf_rule is not None else []


def sel_positions(T):
    """the dump's rows (hy41_ref.py sel_positions)"""
    return sorted(set(range(0, T, 16)) | set(range(max(0, T - 32), T)))


t0 = time.time()
prompts = json.load(open(os.path.join(a.ref, "prompts.json")))
todo = [n for n in a.names.split(",") if n in prompts]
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
DRAFT = bool(M.DRAFTS) and not a.no_draft
cfg = ext.init_cfg(M, a.model, a.table, a.rank, a.head_ip, a.port, 2, ctx, max_rows, LR, draft=DRAFT)
cfg["extra"]["engram_form"] = a.engram
E.init(cfg)
ext.after_init(E, M, draft=DRAFT)

# ---- nll_screen: ko_short NLL / KL per patch configuration, one load (stage-3 gate follow-up, 12-25) ----------------
import re  # noqa: E402
rows = re.findall(r'^HY41_PATCH\(\s*(\d+),\s*(\w+),\s*\w+,', open(os.path.join(HERE, "..", "src", "model", "patches.def")).read(), re.M)
pnames = [n for _, n in rows]
state0 = {}
for n in pnames:
    try:
        state0[n] = bool(E.patch_on(n))
    except Exception:
        pass
name = "ko_short"
ids = prompts[name]
T = len(ids)
sel = sel_positions(T)
D = load_file(os.path.join(a.ref, DUMP.format(name))) if CMP else None
keep = [i for i, p in enumerate(sel) if p < T - 1]
nxt = torch.tensor([ids[sel[i] + 1] for i in keep])


def measure(tag):
    E.reset(0)
    lg = E.step(iface.LAST, ids, list(range(T)), [0], [0, T], False, sel)
    if not CMP:
        return
    lg = lg.float().cpu()
    ref = D["logits_sel"].float()
    lp = torch.log_softmax(lg[keep].double(), -1)
    nll = -lp.gather(1, nxt[:, None])[:, 0]
    rp = torch.log_softmax(ref[keep].double(), -1)
    nref = -rp.gather(1, nxt[:, None])[:, 0]
    kl = (rp.exp() * (rp - lp)).sum(-1)
    t1 = (lg[keep].argmax(-1) == ref[keep].argmax(-1)).float().mean()
    print(f"[screen] {tag:34s} NLL {nll.mean():.4f} (ref {nref.mean():.4f}, rise {nll.mean() - nref.mean():+.4f}) · KL "
          f"{kl.mean():.4f} · top-1 {t1:.3f}", flush=True)


# runtime-safe compute patches of a prefill step (no transport, load-time layout, spec / server or decode-only ones)
SCREEN = ("attn_core_pf", "attn_pf2", "attn_mrow", "attn_side", "attn_dec", "idx_pf_sel", "idx_score_pf", "idx_score3",
          "idx_mdec", "ihc_onepass", "ihc_pdl", "ihc_norm", "moe_route_topk", "moe_route_pf", "route_side", "shared_side",
          "engram_early", "lin12_prefill", "lin_split_pf", "lin_parts", "lin_pair", "lin_small", "lin_small2", "lin_pdl",
          "pf_lanes", "pf_sp", "whole_lanes", "side_chain", "gemm_tune", "tune")
on_list = [n for n in SCREEN if state0.get(n)]
say(f"[screen] {len(state0)} switchable of {len(pnames)} patches · on by default {len(on_list)}")
for base in (True, False):
    for n in PF:
        E.patch(n, base)
    btag = "P2025 on" if base else "P2025 off"
    measure(f"{btag} · all defaults")
    for n in on_list:
        if n in PF:
            continue
        try:
            E.patch(n, False)
        except Exception as e:
            say(f"[screen] {btag} · {n}: not switchable ({e})")
            continue
        measure(f"{btag} · -{n}")
        E.patch(n, True)
for n, v in state0.items():
    E.patch(n, v)
say(f"[screen] done · {time.time() - t0:.0f} s")
