#!/usr/bin/env python3
"""noise_floor.py — the gate's noise floor: the distance between two lossless forms of the official arithmetic, the
reference (hy41_ref.py --dump arm fp8: attention P·V with the fp32 probabilities) and its floor arm (arm floor: P rounded
to bf16 before P·V, FlashMLA's form — what a GPU attention kernel does), at the dump positions. Everything else in the
two is the same, so this is the smallest difference an engine with its own kernels can be expected to show; gate.py
judges the engine against it (KL_X × floor KL + KL_ABS, top-1 drop, NLL rise — ERNIE's / Flash's thresholds).
  python3 tools/ref/noise_floor.py <dump dir> [names] [arm]
arm: floor (default: #1, attention P in bf16 → <dir>/floor.json) or floor-tp1 (#2, the TP1 / EP layout: no TP2 partial
roundings, the experts' down token scale over the full 1536 → <dir>/floor-tp1.json). gate.py reads every floor file
there and takes, per measure, the wider of the arms (the spread of the official form itself).
Reads <dir>/<name>.safetensors and <name>.<arm>.safetensors; prints a table and writes the arm's json:
  {name: {pos_sel, kl [P] = KL(ref ‖ floor) per position, top1 [P] (argmax equal), nll_ref / nll_floor [P] (next-token
  NLL, null at the last position), resid / attn / ffn [42] relative L2, engram [4], hidden, experts [42] (rows with the
  same routed set), dsa_same / dsa_overlap [12]}}."""
import json
import os
import sys

import torch
from safetensors.torch import load_file


def rel(x, y):
    x, y = x.float(), y.float()
    return ((x - y).norm() / y.norm().clamp_min(1e-30)).item()


def sets_equal(x, y):
    return (x.long().sort(-1).values == y.long().sort(-1).values).all(-1).float().mean().item()


def overlap(x, y):
    out = []
    for xr, yr in zip(x.long().tolist(), y.long().tolist()):
        ys = {v for v in yr if v >= 0}
        out.append(len(ys & {v for v in xr if v >= 0}) / max(1, len(ys)))
    return sum(out) / max(1, len(out))


def main():
    d = sys.argv[1]
    names = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] else ["ko_short", "en_tools", "doc_long"]
    arm = sys.argv[3] if len(sys.argv) > 3 else "floor"
    js = "floor.json" if arm == "floor" else f"{arm}.json"
    jp = os.path.join(d, "floor.json" if (sys.argv[3] if len(sys.argv) > 3 else "floor") == "floor" else
                      f"{sys.argv[3]}.json")
    res = json.load(open(jp)) if os.path.exists(jp) else {}   # (other prompts' entries kept: a run of some prompts)
    print(f"{'prompt':10} {'P':>4} {'top-1':>6} {'KL mean':>9} {'KL max':>8} {'NLL ref':>8} {'NLL fl':>7} "
          f"{'rel L0':>8} {'rel L20':>8} {'rel L41':>8} {'hidden':>8} {'exp min':>7} {'dsa ovl min':>11}")
    for n in names:
        fr, ff = os.path.join(d, f"{n}.safetensors"), os.path.join(d, f"{n}.{arm}.safetensors")
        if not (os.path.exists(fr) and os.path.exists(ff)):
            print(f"{n:10} (no dump pair)")
            continue
        R, F = load_file(fr), load_file(ff)
        assert torch.equal(R["ids"], F["ids"]) and torch.equal(R["pos_sel"], F["pos_sel"])
        ids, sel = R["ids"].tolist(), R["pos_sel"].tolist()
        T = len(ids)
        a, b = R["logits_sel"].double(), F["logits_sel"].double()
        pa, pb = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
        kl = (pa.exp() * (pa - pb)).sum(-1)
        top1 = a.argmax(-1) == b.argmax(-1)
        nr, nf = [], []
        for i, p in enumerate(sel):
            if p + 1 < T:
                nr.append(-pa[i, ids[p + 1]].item())
                nf.append(-pb[i, ids[p + 1]].item())
            else:
                nr.append(None)
                nf.append(None)
        e = dict(pos_sel=sel, kl=kl.float().tolist(), top1=top1.int().tolist(), nll_ref=nr, nll_floor=nf,
                 resid=[rel(F["resid"][L], R["resid"][L]) for L in range(R["resid"].shape[0])],
                 attn=[rel(F["attn"][L], R["attn"][L]) for L in range(R["attn"].shape[0])],
                 ffn=[rel(F["ffn"][L], R["ffn"][L]) for L in range(R["ffn"].shape[0])],
                 engram=[rel(F["engram"][k], R["engram"][k]) for k in range(R["engram"].shape[0])],
                 hidden=rel(F["hidden"], R["hidden"]),
                 experts=[sets_equal(F["route"][L][sel], R["route"][L][sel]) for L in range(R["route"].shape[0])],
                 dsa_same=[sets_equal(F["dsa_sel"][k], R["dsa_sel"][k]) for k in range(R["dsa_sel"].shape[0])],
                 dsa_overlap=[overlap(F["dsa_sel"][k], R["dsa_sel"][k]) for k in range(R["dsa_sel"].shape[0])])
        res[n] = e
        mr = sum(v for v in nr if v is not None) / max(1, sum(v is not None for v in nr))
        mf = sum(v for v in nf if v is not None) / max(1, sum(v is not None for v in nf))
        print(f"{n:10} {len(sel):4d} {top1.double().mean():6.3f} {kl.mean():9.2e} {kl.max():8.2e} {mr:8.3f} {mf:7.3f} "
              f"{e['resid'][0]:8.1e} {e['resid'][20]:8.1e} {e['resid'][-1]:8.1e} {e['hidden']:8.1e} "
              f"{min(e['experts'][1:]):7.3f} {min(e['dsa_overlap']):11.4f}")
    json.dump(res, open(os.path.join(d, js), "w"))
    print(f"[floor] {arm}: wrote {os.path.join(d, js)}")


if __name__ == "__main__":
    main()
