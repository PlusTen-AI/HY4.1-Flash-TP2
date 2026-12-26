#!/usr/bin/env python3
"""dfly21_ref.py — reference DFly2.1 draft rounds of Hy4.1 flash (plain PyTorch) on hy41_ref.py --dump dumps.

Written from vLLM main @ c5b74da (vllm/models/hy_v4/nvidia/dfly.py, common/dfly_speculator.py, common/dfly_inputs.py,
hy_v4_flash/dfly_config.py; results/runs/2026-12-25-hy41/dfly21.md §1) with hy41_ref.py's blocks and numerics: TP2
partial roundings where TP2 has them (o_proj, MLP down, LC down: two bf16 partials, one fp32 sum, one rounding; a W4A8
GEMM's token scale over the rank's slice — o 4096, MLP down 4608, LC down 1536), bf16 draft logits
(dfly_enable_lm_head_fp32 false) and a bf16 LC add, fp32 attention with the learnable sink, RoPE of the DSA layers
(θ 1e7, interleaved). Drafter weights (--weights picks the arm the gate reads, default rtn4):
  rtn4      our 4-bit form = the engine's drafter (hy41-dfly 68f975c2 model/dfly.cc, kernels/dhead dhead_rtn_*): q_b /
            linear_gate / o_proj / MLP gate, up, down, mtp_fusion.eh_proj and the private lm_head as INT4 g128 RTN
            (s = bf16(amax / 7.5) per 128 inputs of a row, q = clamp(rint(w / s), −8, 7), of the FP8-block weights
            dequantized exactly or of the BF16 weights) run W4A8 (humming arithmetic, per-token e4m3 activations);
            q_a ‖ kv_a and kv_b BF16 as stored; the LC INT4 W4A8 as stored; the confidence head BF16
  official  the checkpoint's drafter as stored (FP8 blocks re-rounded to UE8M0 with UE8M0 group-128 activations —
            design decision ③ —, BF16, LC W4A8): for information (how far our 4-bit form is from it)

One round from a target row `row` (the last accepted row): anchor = row + 1, block rows [bonus, mask × 6] at positions
anchor … anchor + 6 (sample_from_anchor: row j predicts draft j + 1, N = 7 = the official num_speculative_tokens = the
slot_scale count); fuse012 (f = eh_proj([enorm(E₀); hnorm(h_tgt)]), E_j += gate_j ⊙ f for j = 0, 1, 2); five layers —
draft layer l reads target layer (25, 29, 33, 37, 41)[l]'s MLA cache at that layer's IndexPool list of `row` (entries
≥ anchor dropped) plus the block's own rows (causal); final_norm; L_s = head(H_s) for all s at once; then 7 sequential
steps: z = [hidden_norm(H_s); embed_norm(E(prev))], low = down(silu(gate(z)) ⊙ up(z)) · slot_scale[s], L'_s = L_s +
out(low), d_s = argmax L'_s (greedy drafts, ties to the lower id), conf_s = σ(proj([H_s; low]) + b) (the confidence
head with its LC input: what our draft-length rule reads).

Rounds a prompt: kind 0 — the last prompt row (bonus = the dump's greedy[0]); kind 1 — every decode row of the dump's
greedy continuation (row T + i, bonus greedy[i + 1], the target's states from gen_hidden / gen_sel / gen_kv): the rows a
greedy draft-round chain can stand on, so the gate matches the engine's rounds row by row; kind 2 — --rows rows inside
the prompt (bonus = the prompt's next token). Each round's drafts are scored against the true continuation (accepted =
the leading drafts equal to it). Per round three computations:
  the gate's arm (--weights) on the reference's target states (<name>.safetensors) — what the engine is compared with;
  the same arm on the floor dump's target states (<name>.floor.safetensors: the target with attention's P in bf16, a
  lossless perturbation; its decode rows were fed the same tokens) — the drafter's noise floor: KL(arm ‖ arm on floor
  states) is the distance the engine's drafter is allowed (gate.py: KL_X × it + KL_ABS, top-1 drop);
  the same arm at the TP1 layout on the floor-tp1 dump's target states (<name>.floor-tp1.safetensors, floor arm #2: no
  TP2 partial roundings, W4A8 token scales over the full K — target and drafter alike) — the second floor (kl_floor2);
  the other arm on the reference's states (information).

  python3 tools/ref/dfly21_ref.py --model <ckpt> --dumps <hy41_ref --dump out dir> [--names a,b] [--rows 8]
                                  [--weights rtn4|official]

Writes <dumps>/<name>.dfly.safetensors: weights (0 rtn4 / 1 official, [1]), rows / bonus / kind [R] int32, drafts [R, 7]
int32, logits [R, 7, V] bf16 (the corrected draft logits), conf [R, 7] fp32, accepted [R] int32, low [R, 7, 128] bf16,
block [R, 5, 7, H] bf16 (block rows after each draft layer), final [R, 7, H] bf16 (after final_norm); the floor:
drafts_floor, kl_floor [R, 7] = KL(arm ‖ arm on floor states), top1_floor [R, 7] uint8, has_floor [R] uint8; floor #2:
kl_floor2, top1_floor2, has_floor2 (TP1 on the floor-tp1 states); the other
arm: drafts_alt, conf_alt, accepted_alt, kl_alt [R, 7] = KL(arm ‖ other), top1_alt. Prints per prompt the mean accepted
drafts per kind and each computation's greedy chain (rounds along the continuation: tokens a round)."""
import argparse
import os
import sys
import time

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_ref as R  # noqa: E402
from hy41_ref import BF, DEV, F32, ar, bf, lin, plin, rms, sigm, silu_bf, unpack_int4  # noqa: E402

P = "model.dfly_layers."
MASK = 120009          # dfly_mask_token_id
ND = 7                 # official num_speculative_tokens (= logit_correction_num_slots)


RTN = ("self_attn.q_b_proj", "self_attn.linear_gate", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
       "mlp.down_proj", "mtp_fusion.eh_proj", "lm_head")      # the engine's 4-bit linears (dfly.cc's load)


def rtn4(w):
    """INT4 g128 RTN as kernels/dhead dhead_rtn_*: s = bf16(amax / 7.5) per 128 inputs (fp32 amax / 7.5, rounded to
    nearest even), q = clamp(rint(w / s), −8, 7) (fp32 division; s = 0 → q = 0). w fp32 [N, K] → (q int32, s bf16)."""
    N, K = w.shape
    g = w.float().view(N, K // 128, 128)
    s = bf(g.abs().amax(-1) / 7.5)
    sf = s.float()[..., None]
    q = torch.where(sf > 0, torch.clamp(torch.round(g / torch.where(sf > 0, sf, 1.0)), -8, 7), 0.0)
    return q.to(torch.int32).view(N, K), s


class DW(R.W):
    """Drafter weights (prefix model.dfly_layers.…). w4 (the rtn4 arm): the RTN linears as INT4 g128 (("w4", q, s):
    hy41_ref.lin runs them W4A8); the others as stored."""

    def __init__(self, ck, prefix, w4=False):
        super().__init__(ck, prefix)
        self.w4 = w4

    def lin(self, name):
        if not self.w4 or name not in RTN:
            return super().lin(name)
        key = (name, "w4")
        if key not in self.c:
            if self.has(name + ".weight_scale"):
                w8, sb = self.ck.get(self.p + name + ".weight"), self.ck.get(self.p + name + ".weight_scale")
                N, K = w8.shape
                wd = (w8.float().view(N // 128, 128, K // 128, 128) * sb.float()[:, None, :, None]).view(N, K)
            else:
                wd = self.ck.get(self.p + name + ".weight").float()
            self.c[key] = ("w4",) + rtn4(wd)
        return self.c[key]


class Drafter:
    def __init__(self, ck, emb, w4=False):
        self.ck, self.emb, self.w4 = ck, emb, w4
        self.layers = [DW(ck, f"{P}{i}.", w4) for i in range(5)]
        self.top = t = DW(ck, P, w4)
        self.theta = ck.cfg.theta["deepseek_sparse_attention"]   # hy_v4_flash/dfly_config.py: the target layers' RoPE
        hd = t.lin("lm_head")
        self.head = ("fp8", hd[1].float()) if hd[0] == "fp8" else hd   # (fp32 once: reused every round)
        lc = "logit_correction."
        self.lc = {k: ("w4", unpack_int4(t(f"{lc}{k}.weight_packed")), t(f"{lc}{k}.weight_scale"))
                   for k in ("gate_proj", "up_proj", "down_proj", "out_proj")}
        for k, (_, wi, ws) in self.lc.items():
            assert wi.shape[1] == ws.shape[1] * 128, (k, tuple(wi.shape), tuple(ws.shape))
        self.slot = t(lc + "slot_scale")                                 # bf16 [7]
        self.conf_w, self.conf_b = t("confidence_head.proj.weight"), t("confidence_head.proj.bias")
        if not w4:
            wi = self.lc["gate_proj"][1]
            print(f"  LC: gate int4 values min {int(wi.min())} max {int(wi.max())} mean {wi.float().mean().item():+.4f}"
                  f" · slot_scale {[round(v, 4) for v in self.slot.float().tolist()]}", flush=True)

    def round(self, kv5, sel5, row, bonus, h_tgt, delta=0):
        """kv5 [5, ≥ anchor, 576] bf16 (the target layers' cache rows), sel5 [5, 2048] (their lists of `row`), h_tgt [H]
        bf16 (the target's final hidden at `row`) → the round's tensors."""
        top, anchor = self.top, row + 1
        pos = torch.arange(anchor, anchor + ND, device=DEV) + delta   # (rope: row + delta after a picture — dfly_inputs)
        E = self.emb[torch.tensor([bonus] + [MASK] * (ND - 1), device=DEV)].clone()
        f = bf(lin(torch.cat([rms(E[:1], top("mtp_fusion.enorm.weight")),
                              rms(h_tgt[None], top("mtp_fusion.hnorm.weight"))], -1), top.lin("mtp_fusion.eh_proj")))[0]
        for j, g in enumerate(("gate", "gate1", "gate2")):                       # fuse012
            E[j] = bf(E[j].float() + bf(top(f"mtp_fusion.{g}").float() * f.float()).float())
        cs = R.rope_cs(self.theta, pos)
        jb = torch.arange(ND, device=DEV)
        x, res, block = E, None, []
        for l, w in enumerate(self.layers):
            if res is not None:
                x = bf(x.float() + res.float())
            res = x
            a = rms(x, w("input_layernorm.weight"))
            Q, rowkv, _, kvb = R.mla_project(a, w, 32, cs)
            hist = sel5[l][(sel5[l] >= 0) & (sel5[l] < anchor)].long()
            K = torch.cat([kv5[l][hist], rowkv], 0)
            mask = torch.cat([torch.ones(ND, hist.numel(), dtype=torch.bool, device=DEV), jb[None, :] <= jb[:, None]], 1)
            o = R.mla_attend(Q, K, mask, w("self_attn.learnable_sink_param", F32))
            x = bf(R.mla_finish(o, a, w, kvb, 32).float() + res.float())
            res = x
            m = rms(x, w("post_attention_layernorm.weight"))
            act = silu_bf(bf(lin(m, w.lin("mlp.gate_proj"))), bf(lin(m, w.lin("mlp.up_proj"))))
            x = R.row_lin(act, w.lin("mlp.down_proj"))
            block.append(bf(x.float() + res.float()))
        Hf = rms(bf(x.float() + res.float()), top("final_norm.weight"))
        L0 = bf(lin(Hf, self.head))                                               # bf16 logits [7, V]
        lc, prev = "logit_correction.", bonus
        drafts, logits, conf, lows = [], [], [], []
        for s in range(ND):
            hs = Hf[s:s + 1]
            z = torch.cat([rms(hs, top(lc + "hidden_norm.weight")),
                           rms(self.emb[[prev]], top(lc + "embed_norm.weight"))], -1)
            act = silu_bf(bf(lin(z, self.lc["gate_proj"])), bf(lin(z, self.lc["up_proj"])))
            low = R.row_lin(act, self.lc["down_proj"])
            low = bf(low.float() * self.slot[s].float())
            lg = bf(L0[s].float() + bf(lin(low, self.lc["out_proj"]))[0].float())
            c = sigm(bf(plin(torch.cat([hs, low], -1), self.conf_w) + self.conf_b.float()).float())
            prev = int(lg.argmax())
            drafts.append(prev)
            logits.append(lg)
            conf.append(c[0, 0])
            lows.append(low[0])
        return dict(drafts=torch.tensor(drafts, dtype=torch.int32), logits=torch.stack(logits),
                    conf=torch.stack(conf).float(), low=torch.stack(lows), block=torch.stack(block), final=Hf)


def accepted(d, truth):
    n = 0
    while n < min(len(d), len(truth)) and d[n] == truth[n]:
        n += 1
    return n


def chain(acc, kinds, rows, T, n_gen):
    """greedy draft rounds along the continuation: from row T − 1, each round emits its accepted drafts + 1 token
    → (rounds, tokens a round)"""
    at = {int(r): int(a) for r, a, k in zip(rows, acc, kinds) if k in (0, 1)}
    r, emitted, rounds = T - 1, 0, 0
    while r in at and r <= T - 1 + n_gen:
        n = at[r]
        emitted += n + 1
        rounds += 1
        r += n + 1
    return rounds, emitted / max(1, rounds)


def states(D, li, T):
    """a dump's target states for rounds: (kv [5, T + n, 576] bf16, n_gen, (hidden, lists) of a row)"""
    sel = D["pos_sel"].tolist()
    n_gen = D["gen_hidden"].shape[0] if "gen_hidden" in D else 0
    kv = D["dfly_kv"] if not n_gen else torch.cat([D["dfly_kv"], D["gen_kv"]], 1)

    def at(row):
        if row < T:
            k = sel.index(row)
            return D["hidden"][k], D["dsa_sel"][li, k]
        return D["gen_hidden"][row - T], D["gen_sel"][:, row - T]
    return kv.to(DEV), n_gen, at


def kl_drafts(r, q):
    lp, lq = torch.log_softmax(r["logits"].double(), -1), torch.log_softmax(q["logits"].double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).float().cpu(), (r["drafts"] == q["drafts"]).to(torch.uint8).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--names", default="ko_short,en_tools,doc_long")
    ap.add_argument("--rows", type=int, default=8, help="kind-2 rounds at rows inside the prompt")
    ap.add_argument("--row-min", type=int, default=64)
    ap.add_argument("--weights", choices=["rtn4", "official"], default="rtn4", help="the arm the gate reads")
    a = ap.parse_args()
    ck = R.Ckpt(a.model, 0.0)
    li = [ck.cfg.dsa.index(L) for L in R.DFLY_LAYERS]
    t0 = time.time()
    other = "official" if a.weights == "rtn4" else "rtn4"
    with torch.no_grad():
        emb = ck.get("model.embed_tokens.weight")
        arms = {"official": Drafter(ck, emb), "rtn4": Drafter(ck, emb, w4=True)}
        main_d, alt_d = arms[a.weights], arms[other]
        print(f"[dfly] drafter loaded · gate arm {a.weights}, information arm {other} · {time.time() - t0:.0f}s",
              flush=True)
        for name in a.names.split(","):
            f = os.path.join(a.dumps, f"{name}.safetensors")
            if not os.path.exists(f):
                print(f"[dfly] {name}: no dump", flush=True)
                continue
            D = load_file(f)
            ids, sel = D["ids"].tolist(), D["pos_sel"].tolist()
            T = len(ids)
            ff = os.path.join(a.dumps, f"{name}.floor.safetensors")
            FD = load_file(ff) if os.path.exists(ff) else None
            ff2 = os.path.join(a.dumps, f"{name}.floor-tp1.safetensors")
            FD2 = load_file(ff2) if os.path.exists(ff2) else None
            g = D["greedy"].tolist() if "greedy" in D else [int(D["top_ids"][T - 1, 0])]
            dl = int(D["delta"][0]) if "delta" in D else 0     # an image prompt: draft rows' rope at row + delta
            kv, n_gen, at = states(D, li, T)
            if FD is not None:
                assert FD["ids"].tolist() == ids
                fkv, fn_gen, fat = states(FD, li, T)
                if fn_gen and FD["greedy"].tolist()[:fn_gen + 1] != g[:fn_gen + 1]:
                    raise SystemExit(f"[dfly] {name}: the floor dump's decode tokens are not the reference's")
            if FD2 is not None:
                assert FD2["ids"].tolist() == ids
                f2kv, f2n_gen, f2at = states(FD2, li, T)
                if f2n_gen and FD2["greedy"].tolist()[:f2n_gen + 1] != g[:f2n_gen + 1]:
                    raise SystemExit(f"[dfly] {name}: the floor-tp1 dump's decode tokens are not the reference's")
            todo = [(T - 1, 0, g[0], g[1:1 + ND])] + [(T + i, 1, g[i + 1], g[i + 2:i + 2 + ND]) for i in range(n_gen)]
            cand = [p for p in sel if a.row_min <= p <= T - 2 - ND]
            n = min(a.rows, len(cand))
            todo += [(p, 2, ids[p + 1], ids[p + 2:p + 2 + ND]) for p in ([cand[i * len(cand) // n] for i in range(n)]
                                                                       if n else [])]
            keys = ("rows", "bonus", "kind", "drafts", "logits", "conf", "accepted", "low", "block", "final",
                    "drafts_floor", "kl_floor", "top1_floor", "has_floor", "kl_floor2", "top1_floor2", "has_floor2",
                    "drafts_alt", "conf_alt", "accepted_alt",
                    "kl_alt", "top1_alt")
            out = {k: [] for k in keys}
            t1 = time.time()
            for row, kind, bonus, truth in todo:
                h, s5 = at(row)
                r = main_d.round(kv, s5.to(DEV), row, bonus, h.to(DEV), dl)
                q = alt_d.round(kv, s5.to(DEV), row, bonus, h.to(DEV), dl)
                hf = FD is not None and (row < T or row - T < fn_gen)
                if hf:
                    fh, fs5 = fat(row)
                    fl = main_d.round(fkv, fs5.to(DEV), row, bonus, fh.to(DEV), dl)
                    klf, t1f = kl_drafts(r, fl)
                else:
                    fl, klf, t1f = dict(drafts=torch.full((ND,), -1, dtype=torch.int32)), torch.full((ND,), float(
                        "nan")), torch.zeros(ND, dtype=torch.uint8)
                hf2 = FD2 is not None and (row < T or row - T < f2n_gen)
                if hf2:                                        # floor #2: the same drafter at TP1 on TP1 states
                    fh, fs5 = f2at(row)
                    R.TP = 1
                    try:
                        klf2, t1f2 = kl_drafts(r, main_d.round(f2kv, fs5.to(DEV), row, bonus, fh.to(DEV), dl))
                    finally:
                        R.TP = 2
                else:
                    klf2, t1f2 = torch.full((ND,), float("nan")), torch.zeros(ND, dtype=torch.uint8)
                kla, t1a = kl_drafts(r, q)
                for k, v in (("rows", row), ("bonus", bonus), ("kind", kind),
                             ("accepted", accepted(r["drafts"].tolist(), truth)),
                             ("accepted_alt", accepted(q["drafts"].tolist(), truth)), ("has_floor", int(hf)),
                             ("has_floor2", int(hf2)), ("kl_floor2", klf2), ("top1_floor2", t1f2),
                             ("kl_floor", klf), ("top1_floor", t1f), ("drafts_floor", fl["drafts"].cpu()),
                             ("kl_alt", kla), ("top1_alt", t1a), ("drafts_alt", q["drafts"].cpu()),
                             ("conf_alt", q["conf"].cpu())):
                    out[k].append(v)
                for k in ("drafts", "logits", "conf", "low", "block", "final"):
                    out[k].append(r[k].cpu())
                if kind != 1 or row in (T, T + n_gen - 1):
                    print(f"  {name} row {row:5d} (kind {kind}) bonus {bonus:6d} · {a.weights} {r['drafts'].tolist()} "
                          f"accepted {out['accepted'][-1]} · on floor states {fl['drafts'].tolist()} · {other} "
                          f"{q['drafts'].tolist()} accepted {out['accepted_alt'][-1]} · truth {truth} · conf "
                          f"{[round(v, 2) for v in r['conf'].tolist()]}", flush=True)
            res = {k: torch.tensor(out[k], dtype=torch.int32) for k in ("rows", "bonus", "kind", "accepted",
                                                                          "accepted_alt")}
            res["has_floor"] = torch.tensor(out["has_floor"], dtype=torch.uint8)
            res["has_floor2"] = torch.tensor(out["has_floor2"], dtype=torch.uint8)
            res["weights"] = torch.tensor([0 if a.weights == "rtn4" else 1], dtype=torch.int32)
            for k in keys:
                if k not in res:
                    res[k] = torch.stack(out[k])
            save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(a.dumps, f"{name}.dfly.safetensors"))
            kinds, line = res["kind"], []
            for kd, nm in ((0, "last row"), (1, "continuation rows"), (2, "prompt rows")):
                m = kinds == kd
                if m.any():
                    line.append(f"{nm} {int(m.sum())}: accepted {res['accepted'][m].float().mean():.2f} / {other} "
                                f"{res['accepted_alt'][m].float().mean():.2f}")
            c1 = chain(res["accepted"].tolist(), kinds.tolist(), res["rows"].tolist(), T, n_gen)
            c2 = chain(res["accepted_alt"].tolist(), kinds.tolist(), res["rows"].tolist(), T, n_gen)
            hfm = res["has_floor"].bool()
            fl_txt = (f"KL({a.weights} ‖ on floor states) {res['kl_floor'][hfm].mean():.4f} top-1 same "
                      f"{res['top1_floor'][hfm].float().mean():.3f} over {int(hfm.sum())} rounds" if hfm.any()
                      else "no floor dump")
            h2 = res["has_floor2"].bool()
            if h2.any():
                fl_txt += (f" · floor-tp1 KL {res['kl_floor2'][h2].mean():.4f} top-1 same "
                           f"{res['top1_floor2'][h2].float().mean():.3f} over {int(h2.sum())} rounds")
            print(f"[dfly] {name}: {len(todo)} rounds · {(time.time() - t1) / len(todo):.2f} s/round · "
                  + " · ".join(line) + f" · floor {fl_txt} · KL({a.weights} ‖ {other}) {res['kl_alt'].mean():.4f} top-1 "
                  f"same {res['top1_alt'].float().mean():.3f} · greedy chain: {a.weights} {c1[0]} rounds {c1[1]:.2f} "
                  f"tokens a round, {other} {c2[0]} rounds {c2[1]:.2f}", flush=True)
            del D, kv, FD, FD2
    print(f"[dfly] done · {time.time() - t0:.0f}s · GPU peak "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30 if DEV == 'cuda' else 0:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
