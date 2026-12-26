#!/usr/bin/env python3
"""tensor_table.py — loader tensor table (TSV) for tencent/Hy4.1-flash-INT4 (compressed-tensors mixed precision). Stdlib only.
  python3 tools/tensor_table.py <checkpoint dir> <out.tsv> [--world W]   (W ranks, default 2: server/model.py WORLDS)

Reads every *.safetensors header the index names and writes one row per tensor, sorted by (file, offset):
  name file offset nbytes dtype shape layer block part tp lin
  offset  absolute byte offset of the data in `file` (8 + header_len + data_offsets[0])
  shape   dims joined by 'x', scalar '-'
  layer   decoder layer, -1 = model-global, dfly = the DFly2.1 draft (model.dfly_layers.*)
  block   embed lm_head head hc dsa dsa_indexer swa dense router latent shared expert engram engram_rows dfly vit
  tp      TP = W placement, read by engine/src/core/weights.cc (rules in weights.h): rep · own:k · d<k> · heads:… ·
          rng:b0,…,bW · seg<k>:… · skip
  lin     '-' (every tensor is plain: a quantized linear's parts — FP8 weight + weight_scale, INT4 packed + scale —
          carry their own rules, the same split on both)

TP = 2 plan (HY4's, models/hy4-flash/docs/design.md; docs/model.md):
- DSA layers (0, 1, 5, …, 41): MLA latent KV and indexer keys split by token position. Each rank computes all 32 heads
  over its own positions, exchanges (o, lse), merges, then keeps 16 heads for W_UV · gate · o_proj. So q_a, kv_a, q_b,
  the W_UK part of kv_b, the sinks and the whole indexer are replicated; the W_UV part of kv_b, linear_gate (out) and
  o_proj (in) are split by heads (16 a rank).
- SWA layers: KV replicated (512 ring), heads 32 + 32: q_b out, linear_gate out, kv_b dim0 by heads, sinks by heads,
  o_proj in; q_a / kv_a replicated.
- FP8 block linears (q_b / linear_gate / o_proj of layers 1–41): weight and weight_scale [n/128, k/128] split alike
  (out: d0 both, in: d1 both); the half must be a multiple of 128 (whole blocks), checked here.
- Dense FFN (layer 0): gate/up out (6912), down in. MoE: router, bias, latent down/up, combine norm replicated; shared
  expert gate/up out (768), down in; routed experts (packed [512, rows, k/8] int32 + scales [512, rows, k/128]):
  gate_up rows [gate 1536 ‖ up 1536] → seg1:1536,1536 (rank r: gate rows 768r… and up rows 1536 + 768r…), down K
  halved (d2 on the packed words and the scales: k 768r…) — every selected expert read half by each rank.
- Engram (layers 1, 11, 21, 31): the BF16 table's rows split by hash heads (rank 0 heads 0–7, rank 1 8–15; head k's rows
  contiguous, sizes = config engram_layer_head_vocab_sizes of the layer id, vLLM head_range at TP2 — a cut other than
  8 | 8 fails); key_projs / value_proj input split (768 = this rank's 8 heads × 96), biases on rank 0 only (added
  once), norms / scales / lookup replicated.
- embed_tokens replicated (every rank embeds every token, no all-reduce); lm_head out (vocab 60416 a rank).
- DFly2.1 (model.dfly_layers.*): every tensor listed, replicated (the drafter reads them raw and slices them itself).
- vit.* replicated: the vision tower runs on every rank (no collective; model/vision.h), its output rows are a prompt
  step's given rows on both.
"""
import glob
import json
import math
import os
import re
import struct
import sys
from collections import defaultdict

WORLD = 2  # ranks (--world)

COLS = "name file offset nbytes dtype shape layer block part tp lin".split()
ISZ = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4, "F64": 8, "I64": 8, "U64": 8, "U8": 1, "I8": 1,
       "F8_E4M3": 1, "F8_E5M2": 1}
FORMAT_PARTS = ()  # (no multi-tensor linear needs a joint rule: each part has its own)
CONFIG = {}        # config.json's text_config (build)


def is_dsa(i):  # docs/model.md: DSA at 0, 1, 5, 9, …, 41 (checked against config.json and the shapes in check)
    return i < 2 or i % 4 == 1


def attn_rule(q, dsa):
    """self_attn.<q> of a target layer → tp"""
    lin = q.rsplit(".", 1)[0]
    if lin in ("q_a_proj", "kv_a_proj_with_mqa"):
        return "rep"                      # feed every head (both kinds)
    if lin == "q_b_proj":
        return "rep" if dsa else "d0"     # DSA: all heads on each rank's positions (weight and its block scales)
    if lin == "linear_gate":
        return "d0"                       # heads split (DSA: after the merge)
    if lin == "o_proj":
        return "d1"
    if q == "kv_b_proj.weight":           # [heads·(192 W_UK + 256 W_UV), 512], head-major
        return "heads:32:192r,256s" if dsa else "d0"
    if q == "learnable_sink_param":
        return "rep" if dsa else "d0"
    return "rep"                          # the indexer (whole on each rank), q_a / kv_a layernorm, post_proj_norm


def classify(name):
    """→ (layer, block, part, rule) with rule 'tp:<rule>' (every tensor is plain here). Unknown names fail."""
    if name.startswith("vit."):
        return "-1", "vit", name[4:], "tp:rep"   # the tower on every rank (no collective; model/vision.h)
    if name == "model.embed_tokens.weight":
        return "-1", "embed", "embed_tokens.weight", "tp:rep"
    if name == "lm_head.weight":
        return "-1", "lm_head", "weight", "tp:d0"
    if name.startswith(("model.norm.", "model.hc_head.")):
        return "-1", "head", name[6:], "tp:rep"
    if name.startswith("model.dfly_layers."):
        return "dfly", "dfly", name[len("model.dfly_layers."):], "tp:rep"
    m = re.match(r"model\.layers\.(\d+)\.(.+)", name)
    if not m:
        raise SystemExit(f"unclassified tensor {name}")
    L, p = int(m.group(1)), m.group(2)
    if p.startswith(("hc_attn_layer.", "hc_mlp_layer.")) or p in ("input_layernorm.weight",
                                                                    "post_attention_layernorm.weight"):
        return str(L), "hc", p, "tp:rep"
    if p.startswith("self_attn."):
        q = p[len("self_attn."):]
        block = "dsa_indexer" if q.startswith("compressed_indexer.") else "dsa" if is_dsa(L) else "swa"
        return str(L), block, q, "tp:" + attn_rule(q, is_dsa(L))
    if p.startswith("engram_layer."):
        q = p[len("engram_layer."):]
        if q == "multi_head_embedding.embedding.weight":
            return str(L), "engram_rows", q, "tp:rng"  # ranges from the config's head sizes (rng_rule)
        if re.fullmatch(r"(key_projs\.\d|value_proj)\.weight", q):
            return str(L), "engram", q, "tp:d1"        # [3072, 1536 = 16 heads × 96]: this rank's 8 heads
        if re.fullmatch(r"(key_projs\.\d|value_proj)\.bias", q):
            return str(L), "engram", q, "tp:own:0"     # added once (rank 0's partial)
        if q in ("lookup_table", "unified_pre_gamma") or re.fullmatch(
                r"(lookup_per_head_norms\.\d+|norm_key\.\d|norm_query\.\d)\.weight|unified_per_hc_scales\.\d", q):
            return str(L), "engram", q, "tp:rep"
        raise SystemExit(f"unclassified tensor {name}")
    if p.startswith("mlp."):
        q = p[4:]
        if q in ("experts.gate_up_proj_packed", "experts.gate_up_proj_scale"):
            return str(L), "expert", q, "tp:seg1:1536,1536"
        if q in ("experts.down_proj_packed", "experts.down_proj_scale"):
            return str(L), "expert", q, "tp:d2"
        if q.startswith("shared_experts."):
            return str(L), "shared", q, "tp:d1" if q.startswith("shared_experts.down_proj.") else "tp:d0"
        if q in ("gate.weight", "gate.e_score_correction_bias"):
            return str(L), "router", q, "tp:rep"
        if q in ("routed_expert_down_proj.weight", "routed_expert_up_proj.weight", "combine_output_norm.weight"):
            return str(L), "latent", q, "tp:rep"
        if q in ("gate_proj.weight", "up_proj.weight"):
            return str(L), "dense", q, "tp:d0"
        if q == "down_proj.weight":
            return str(L), "dense", q, "tp:d1"
        if q == "post_fc2_norm.weight":
            return str(L), "dense", q, "tp:rep"
    raise SystemExit(f"unclassified tensor {name}")


def format_tp(name, lin, shapes):
    raise SystemExit(f"{name}: no multi-tensor format here ({lin})")


def rng_rule(r, by, ckpt):
    """the Engram table of layer L (config id L + 1): head k's rows are the k-th prime of engram_layer_head_vocab_sizes;
    rank r keeps the heads vLLM's head_range gives it (TP2: heads 0–7 | 8–15, required)"""
    L = int(r["layer"])
    sizes = [p for grp in CONFIG["engram_layer_head_vocab_sizes"][str(L + 1)] for p in grp]
    if len(sizes) != 16 or sum(sizes) != r["dims"][0] or r["dims"][1] != 96:
        raise SystemExit(f"{r['name']}: {r['dims']} vs head sizes {sizes}")
    pre = [0]
    for x in sizes:
        pre.append(pre[-1] + x)
    bounds = [0]  # vLLM common/engram.py head_range
    for k in range(1, WORLD):
        target = pre[-1] * k / WORLD
        cands = range(bounds[-1] + 1, len(sizes) - (WORLD - k) + 1)
        bounds.append(min(cands, key=lambda i: abs(pre[i] - target)))
    bounds.append(len(sizes))
    if WORLD == 2 and bounds != [0, 8, 16]:
        raise SystemExit(f"{r['name']}: vLLM's head cut {bounds} is not 8 | 8 (the engine's layout)")
    return "rng:" + ",".join(str(pre[x]) for x in bounds)


def read_tensor(path, off, nbytes, fmt):
    with open(path, "rb") as fh:
        fh.seek(off)
        b = fh.read(nbytes)
    return list(struct.unpack("<" + fmt * (nbytes // struct.calcsize(fmt)), b))


def build(ckpt):
    CONFIG.update(json.load(open(os.path.join(ckpt, "config.json")))["text_config"])
    """The checkpoint's files as HF loaders read them: with model.safetensors.index.json each tensor from the file its
    weight_map names only (a sidecar shard the index re-points some keys to replaces them; their old copies and files
    the index never names stay unread; a header tensor not in the index fails); no index: every *.safetensors of the
    folder, a name in two files fails."""
    rows = []
    idx = os.path.join(ckpt, "model.safetensors.index.json")
    wm = json.load(open(idx))["weight_map"] if os.path.exists(idx) else None
    files = sorted(set(wm.values())) if wm is not None else \
        sorted(os.path.basename(p) for p in glob.glob(os.path.join(ckpt, "*.safetensors")))
    for f in files:
        with open(os.path.join(ckpt, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            if wm is not None:
                if k not in wm:
                    raise SystemExit(f"{f}: {k} is not in model.safetensors.index.json")
                if wm[k] != f:
                    continue  # the index reads it from another file
            a, b = v["data_offsets"]
            rows.append(dict(name=k, file=f, offset=8 + n + a, nbytes=b - a, dtype=v["dtype"], dims=v["shape"],
                             shape="x".join(map(str, v["shape"])) or "-"))
    if wm is not None:
        have = {r["name"] for r in rows}
        miss = [k for k in wm if k not in have]
        if miss:
            raise SystemExit(f"{len(miss)} index entries not found in their shard, e.g. {miss[0]}")
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("a tensor name appears in two files")
    shapes = {r["name"]: r["dims"] for r in rows}
    by = {r["name"]: r for r in rows}
    for r in rows:
        layer, block, part, rule = classify(r["name"])
        r.update(layer=layer, block=block, part=part)
        is_part = bool(FORMAT_PARTS) and r["name"].rsplit(".", 1)[-1] in FORMAT_PARTS
        if rule.startswith("tp:"):
            r["tp"], r["lin"] = rule[3:], "-"
        elif is_part:
            r["tp"], r["lin"] = format_tp(r["name"], rule, shapes), rule
        elif rule == "rep":
            r["tp"], r["lin"] = "rep", "-"  # plain tensors under a replicated block
        else:
            raise SystemExit(f"{r['name']}: linear rule {rule} on a plain tensor")
        if r["tp"] == "rng":
            r["tp"] = rng_rule(r, by, ckpt)
    return rows


def check(rows):
    """gate 1: every tensor has one rule; the splits divide; the parts of a linear agree. → per-rank bytes by block.
    The checkpoint's own checks at the end: FP8 scales split with their weights, layer kinds against config.json."""
    G = defaultdict(lambda: [0] * WORLD)
    lin = defaultdict(set)
    for r in rows:
        tp, d = r["tp"], r["dims"]
        if r["lin"] != "-":
            lin[r["name"].rsplit(".", 1)[0]].add(r["lin"])
        isz = ISZ[r["dtype"]]
        for rk in range(WORLD):
            if tp == "skip":
                b = 0
            elif tp == "rep":
                b = r["nbytes"]
            elif tp.startswith("own:"):
                b = r["nbytes"] if int(tp[4:]) == rk else 0
            elif re.fullmatch(r"d\d", tp):
                k = int(tp[1:])
                if k >= len(d) or d[k] % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            elif tp.startswith("heads:"):
                _, g, fl = tp.split(":")
                g, fl = int(g), [(int(x[:-1]), x[-1]) for x in fl.split(",")]
                if g * sum(n for n, _ in fl) != d[0] or g % WORLD:
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = sum(n * (g if k == "r" else g // WORLD) for n, k in fl) * (r["nbytes"] // d[0])
            elif tp.startswith("rng:"):
                a = [int(x) for x in tp[4:].split(",")]
                if len(a) != WORLD + 1:
                    raise SystemExit(f"{r['name']}: {tp} is not {WORLD + 1} bounds")
                b = (a[rk + 1] - a[rk]) * (r["nbytes"] // d[0])
            elif re.fullmatch(r"seg\d?:[\d,]+", tp):
                k = int(tp[3]) if tp[3] != ":" else 0
                n = [int(x) for x in tp.split(":")[1].split(",")]
                if k >= len(d) or sum(n) != d[k] or any(x % WORLD for x in n):
                    raise SystemExit(f"{r['name']}: {tp} of {d}")
                b = r["nbytes"] // WORLD
            else:
                raise SystemExit(f"{r['name']}: rule {tp}")
            G[r["block"]][rk] += b
        if r["nbytes"] != isz * math.prod(d):
            raise SystemExit(f"{r['name']}: nbytes ≠ shape × dtype")
    for k, s in lin.items():
        if len(s) != 1:
            raise SystemExit(f"{k}: the parts of one linear disagree {s}")
    by = {r["name"]: r for r in rows}
    for r in rows:  # FP8 block weights: the scale beside each, split alike, whole 128-blocks on every rank
        if r["dtype"] == "F8_E4M3" and r["block"] in ("dsa", "swa"):
            sc = by.get(r["name"] + "_scale")
            if not sc or sc["tp"] != r["tp"]:
                raise SystemExit(f"{r['name']}: weight_scale missing or split otherwise")
            if re.fullmatch(r"d\d", r["tp"]) and r["dims"][int(r["tp"][1])] % (128 * WORLD):
                raise SystemExit(f"{r['name']}: {r['tp']} of {r['dims']} cuts a 128-block")
    for i in range(42):  # layer kinds: the indexer exactly on DSA layers; SWA has 64 heads; FP8 from layer 1
        has_idx = any(r["layer"] == str(i) and r["block"] == "dsa_indexer" for r in rows)
        sinks = by[f"model.layers.{i}.self_attn.learnable_sink_param"]["dims"][0]
        qb = by[f"model.layers.{i}.self_attn.q_b_proj.weight"]["dtype"]
        if has_idx != is_dsa(i) or sinks != (32 if is_dsa(i) else 64) or (qb == "F8_E4M3") != (i > 0) or \
                (CONFIG["layer_types"][i] == "deepseek_sparse_attention") != is_dsa(i):
            raise SystemExit(f"layer {i}: DSA / FP8 rule disagrees with the shapes or config.json")
    return G


def main():
    global WORLD
    args = sys.argv[1:]
    if "--world" in args:
        i = args.index("--world")
        WORLD = int(args[i + 1])
        del args[i:i + 2]
    ckpt, out = args[0], args[1]
    rows = build(ckpt)
    G = check(rows)
    rows.sort(key=lambda r: (r["file"], r["offset"]))
    with open(out, "w") as fo:
        fo.write("\t".join(COLS) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]) for c in COLS) + "\n")
    tot = [sum(v[k] for v in G.values()) for k in range(WORLD)]
    n_skip = sum(r["tp"] == "skip" for r in rows)
    print(f"[table] TP{WORLD} · {len(rows)} tensors ({n_skip} skipped) → {out} · per rank "
          f"{' / '.join(f'{t / 2**30:.2f}' for t in tot)} GiB: " +
          " · ".join(f"{k} {v[0] / 2**30:.2f}" + ("" if len(set(v)) == 1 else "/" + "/".join(f"{x / 2**30:.2f}" for x in v[1:]))
                     for k, v in sorted(G.items(), key=lambda x: -x[1][0]) if any(v)))


if __name__ == "__main__":
    main()
