#!/usr/bin/env python3
"""pf_rule.py — the prefill-rule patches of Hy4.1 flash: prefill-only kernels with their own accumulation order (the
reference's rounding points kept, deterministic, batch- and chunk-size invariant within prefill), chosen by the step's
kind (model.cc step: dec_kind), never by M. Not bitwise the base, so gate.py --pf runs every prompt with them off (the
noise floor: the engine's bitwise path against tools/ref/hy41_ref.py) and on, and passes on when it stays at that floor.
A new prefill-rule patch: its name goes into PF_RULE and its patches.def line says "prefill rule" (names() checks both
ways). It must be switchable at run time (E.patch), chosen at dispatch, with no load-time layout of its own.
Hy4.1 (from HY4): P2025 attn_pf3, the one-pass prefill attention core (HY4's prefill rule 11-28); P4803 dsa_hsplit (12-28),
the DSA prompt cores head-split (no partials' merge: one pass over every listed key, under P2025). None changes the
reference (REF_CHANGE empty): the off arm is always the floor."""
import os
import re

PF_RULE = (
    "attn_pf3",  # P2025: prefill attn_core, one online softmax over 16-key tiles (kernels/attn p520_core_pf.cuh)
    "dsa_hsplit",  # P4803: DSA prompt cores head-split, each rank's 16 heads over every listed key in one pass
    "prompt_pf",  # P4979: P2025 for every prompt row at any M (by row kind) — off: from 65 rows only
)
REF_CHANGE = ()
HERE = os.path.dirname(os.path.abspath(__file__))
DEFS = os.path.join(HERE, "..", "src", "model", "patches.def")


def names(defs=DEFS):
    """PF_RULE, checked against patches.def: every name listed there, every line saying "prefill rule" listed here"""
    if not os.path.exists(defs):
        return list(PF_RULE)
    rows = re.findall(r'^HY41_PATCH\(\s*(\d+),\s*(\w+),\s*\w+,\s*"(.*)"\)\s*$', open(defs, encoding="utf-8").read(), re.M)
    known = {n for _, n, _ in rows}
    gone = [n for n in PF_RULE if n not in known]
    if gone:
        raise SystemExit(f"[pf_rule] in pf_rule.PF_RULE but not in patches.def: {gone}")
    said = [f"P{k} {n}" for k, n, d in rows if "prefill rule" in d and n not in PF_RULE]
    if said:
        raise SystemExit(f"[pf_rule] patches.def says 'prefill rule' but pf_rule.PF_RULE lacks: {said}")
    return list(PF_RULE)


def ref_floor(world, on, *args, **kw):
    """the floor of an on arm: None — no prefill-rule patch here changes the reference (the off arm is the floor)"""
    assert set(REF_CHANGE) <= set(PF_RULE), "pf_rule.REF_CHANGE: prefill-rule patches only"
    return None
