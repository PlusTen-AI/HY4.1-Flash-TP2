"""Hy4.1 flash's part of the server process (server/main.py, server/control.py and engine/tests read it; the rest of
server/ is model-independent). Import has no side effects, stdlib only."""
import os

# the banner's engine name
NAME = "Hy4.1-flash"

# the model's positions (config.json max_position_embeddings); server.context must be within it
MAX_CONTEXT = 1048576

# ranks the engine builds for (engine/src/model: HY4's TP2 layout — DSA rows by position over two ranks, heads 32 + 32)
WORLDS = (2,)

# DFly2.1 (decode.draft): up to 7 drafts a round — the checkpoint's dfly_block_size 8 = the anchor + 7 (its slot_scale
# has 7 entries; vLLM's num_speculative_tokens 7). Every slot verifies up to 8 rows a round, so the engine keeps logits
# for slots × 8 rows.
DRAFTS = 7
DRAFTER = "dfly"  # the binding's draft_init kind (model/dfly.cc: model.dfly_layers.* of the checkpoint)
# server.prefill_pack takes only prompts of at most this many tokens into a shared call; every prompt row takes the
# prefill-rule attention at any M (P4979 prompt_pf: by row kind) — packed = alone, bitwise (engine/tests/warm_check.py)
PACK_MAX_POS = 64
# P4803 dsa_hsplit in P4898's form: a DSA prompt row's key stream is shared with its position pair (2j, 2j + 1) when both
# are in one call — so every prompt cut (chunk ends, decode_chunk pieces, the prompt-end checkpoint, planned points) is at
# an even position (a restore reads on from a pair's start: at most one extra row)
CKPT_ALIGN = 2

# rows of one sequence in one verify step at most: a copy round's (P168) — the penalty kernels count ≤ 64 extra tokens
# a row (kernels/sample kPenMaxX), the SWA rings hold 512 + logit_rows rows
VERIFY_ROWS = 64

# drafts of a sampling sequence drawn from the drafter's q at its temperature — P3201 prob_draft, on (the official
# `probabilistic` option; stage 6a measured it faster in every cell); greedy sequences draw argmax drafts
PROB_DRAFTS = True

# after init, both ranks: each rank's hash heads of the Engram tables (rank 0 heads 0–7, rank 1 8–15) into managed
# memory, in the form [engram] form names (init_extra)
INIT_CALLS = ("engram_init",)

# tests (engine/tests): tools/ref/prompts.py writes prompts.json (no fallback); conc_prof's drafting stages (dfly.cc chk
# points "dfly …") and its request thinks (the template's high)
PROMPTS_FALLBACK = ""
DRAFT_PREFIXES = ("dfly",)
CHAT_THINKING = True

# tests (engine/tests/patch_screen.py): patches it does not flip in-process — name → why (init: read at the
# engine's start; load: the copy chosen at load is the only one; server: the scheduler's; state: a slot's state) — the
# common ones below, then the model's own. Optional SCREEN_DRAFTS = (d1, d4): drafts a sequence in its c 1 / c 4
# verify steps under the engine's rule (default DRAFTS both).
PATCH_FIXED = {
    "rdma_ar": "init (core/comm: the transport chosen at start)",
    "ar_staging": "init (core/comm: the RDMA staging sized at start)",
    "rdma_ce": "init in effect (kernels/comm/rdma_ar ce_ok: off for the process once a stream is captured)",
    "kv_pool": "init (the pool made at start)",
    "lin_pack12": "load (the BF16 linears' 12-bit copies are built at load)",
    "lin12_prefill": "load (the prefill linears' bf16 copy is not uploaded)",
    "copy_draft": "server (scheduler: copy drafts)",
}


# Drafter rule ① (docs/claude/new-engine.md, 12-13: no fixed count — each sequence's verify length from the drafts'
# confidence and the round's real row cost; model/dfly_len.h): ms of a DFly round by sequences B and verify rows R.
# Measured stage 6 final (12-26, A–B TP2, hy41 54179d65, results/runs/2026-12-25-hy41/speed/final/conc.log, step_prof
# --seqs 1,4 --ctx 8192 --distinct, thinking on, the serving sampling): the verify step's wall by rows ([width], prose —
# B 1 × 1 … 8 rows, B 4 × 1 … 8 rows a sequence, each slot its own request) and the rest of a round (draft + accept +
# commit, the mean of prose and code under the defaults: 3.72 + 0.10 · 3.78 + 0.11; 4.74 + 0.24 · 4.75 + 0.28). The
# widths ran with P777 on (off since, by the same run's rounds: ~0.4–0.6 ms less a verify step, not re-measured).
# Refresh both from the next merged step_prof (its [width] and [round] lines) when the drafting or the verify step
# changes. Only how many drafts a round verifies depends on them — the tokens are the target's either way.
ROUND_VERIFY_MS = {1: ((1, 29.85), (2, 33.59), (3, 36.80), (4, 38.82), (5, 41.74), (6, 43.21), (7, 45.36), (8, 46.88)),
                   4: ((4, 43.21), (8, 54.65), (12, 63.47), (16, 70.58), (20, 78.49), (24, 83.10), (28, 87.28),
                       (32, 93.82))}
ROUND_REST_MS = ((1, 3.86), (4, 5.01))


def round_cost(slots, rmax, verify=None, rest=None):
    """ms of a DFly round for B = 1 … slots sequences and R = 0 … rmax verify rows, flattened [B][R] (the engine's
    spec_round_cost; server/dspark_cost.py over this model's tables)"""
    import dspark_cost  # (common server/, stdlib only)
    return dspark_cost.round_cost(slots, rmax, verify or ROUND_VERIFY_MS, rest or ROUND_REST_MS)


# The confidence's calibration (model/dfly_len.h DfCalib): the share of rounds whose drafts 1 … j were all accepted by
# the product Π_{i ≤ j} σ(conf_i) the rule estimates them with — one table for every draft index, B and temperature (the
# rule's estimate, not a per-temperature branch). Measured stage 6 final (12-26, A–B TP2, hy41 54179d65, results/runs/
# 2026-12-25-hy41/speed/final/conc.log: the [calib] lines of all four same-bit variants, c 1 / c 4, prose / code,
# serving sampling; 14,947 drafts reached): bin centres 0.15 … 0.95 → 0.064 0.138 0.195 0.278 0.375 0.445 0.567 0.696
# 0.923, the ends 0 → 0 and 1 → 1 (the 0.0–0.1 bin: 6 drafts, left out). The head ranks drafts right but is over-
# confident in the middle. Only how many drafts a round verifies depends on it — the tokens are the target's.
DRAFT_CALIB = ((0.0, 0.0), (0.15, 0.064), (0.25, 0.138), (0.35, 0.195), (0.45, 0.278), (0.55, 0.375), (0.65, 0.445),
               (0.75, 0.567), (0.85, 0.696), (0.95, 0.923), (1.0, 1.0))
# Off: the A/B (12-26, A–B TP2, step_prof --seqs 1,4 --distinct, prose + code in turns, variants base / dargs with it)
# measured tokens a ms (tokens/round × B / round ms) c 1 prose −13 % (2.62 → 2.16 tokens, 44.95 → 42.88 ms), c 1 code
# −5 %, c 4 prose +6 %, c 4 code −1 %: the rows it cuts still paid for themselves (results/runs/2026-12-25-hy41/speed/
# dfl/6d/tp2d-calib.log).
CALIB_ON = False  # draft_args passes DRAFT_CALIB


def draft_args(S, calib=None):
    """draft_init's args (engine/tests/bind/engine.cpp): round_cost (ms by B = 1 … slots sequences and R = 0 … rmax
    verify rows, flattened — round_cost above), rmax (every slot's DRAFTS + 1) and — calib (default CALIB_ON) —
    DRAFT_CALIB as x, y pairs. S None (tests): the serving defaults' slots (serve.toml < serve.model.toml) — the tests
    run the served rule."""
    import dspark_cost  # (common server/, stdlib only)
    if S is None:
        import settings  # (server/settings.py, stdlib only)
        S = settings.defaults()[0]
    slots = int(S["server"]["slots"])
    dc = S.get("decode", {})  # (decode.copy_shared: a shared round's copies reach the logit rows — max(slots × (drafts
    # + 1), copy_rows); the table's values for R ≤ slots × (drafts + 1) are the same either way)
    rmax = dspark_cost.rmax_of(slots, DRAFTS, dc.get("copy_rows", 0) if dc.get("copy") and dc.get("copy_shared") else 0)
    out = {"round_cost": round_cost(slots, rmax), "rmax": rmax}
    if CALIB_ON if calib is None else calib:
        out["calib"] = [v for xy in DRAFT_CALIB for v in xy]
    return out


def verify_note(S):
    """the start line's words for how a round's drafts are verified"""
    return "verify lengths by the round-cost table and the drafts' confidence (drafter rule 12-13)"


def init_extra(S):
    """init cfg.extra: the Engram tables' form ([engram] form: "fp8" — rows converted at load to e4m3 + one bf16 scale a
    row, Hy4's QAT form, the served default — or "bf16", the stored rows: lossless, short context). S None (tests):
    {} — the engine's default fp8 (HY41_ENGRAM_FORM overrides)."""
    if S is None:
        return {}
    return {"engram_form": str(S["engram"]["form"])}


# memory per rank (the start check in main.py; tests/mem_report.py groups the weights by MEM_GROUPS), estimates from
# tools/tensor_table.py's per-rank bytes, to re-measure with tests/mem_report.py:
#   experts 35.7 + Engram rows 30.1 (fp8; bf16 59.0) + attention / latent / shared / embed / lm_head / the rest 5.6 +
#   the drafter ~0.7 + workspaces ~4 (an 8192-row chunk) ≈ 76 GiB (bf16 Engram: ≈ 105)
ENGINE_GIB = 76.0
CHUNK_GIB = 1.5     # + per 4096 chunk rows above 4096 (activations, FFN scratch; estimated)
# growing caches a token a rank: 12 DSA layers × (MLA row 1152 B + IndexPool 33 B), each rank half the positions
TOKEN_BYTES = 12 * (1152 + 33) / 2
# fixed a slot a rank: 30 SWA layers × 512-row window × 1152 B (replicated)
SLOT_BYTES = 30 * 512 * 1152
MEM_GROUPS = [("experts", ("expert",)), ("Engram table rows", ("engram_rows",)),
              ("attention (DSA, SWA, indexer)", ("dsa", "swa", "dsa_indexer")),
              ("dense / shared / latent / router", ("dense", "shared", "latent", "router")),
              ("embed / lm_head / iHC / norms", ("embed", "lm_head", "head", "hc")), ("Engram projections", ("engram",)),
              ("DFly2.1 draft", ("dfly",))]

# one weight set: tencent/Hy4.1-flash-INT4 @ weights_revision (serve.model.toml)
VARIANTS = {}
SHARED = {}
# MemAvailable (GiB) a node needs before a start (./start.sh check): the rank's weights ~76 + workspaces + a KV pool
NEED_MEM_GIB = 100
WEIGHT_GLOBS = ("*.safetensors",)

# ./start.sh --ablit (server/control.py): the uncensored variant — paths.weights = <checkpoint>-ablit: every file of the
# checkpoint folder as a hard link, with the ablit sidecar of ABLIT_RELEASE (Blackfrost's Hy4.1-flash-DERISKED edit
# carried into the INT4 checkpoint: model-ablit.safetensors = layers 25–41 routed_expert_up_proj and
# shared_experts.down_proj in BF16, self_attn.o_proj in FP8 blocks on the checkpoint's own scales; its
# model.safetensors.index.json points those 66 keys at it — tools/tensor_table.py follows the index; ABLIT.json the
# record) in place of the copy's index; a paths.weights already ending in -ablit stays, a --set paths.weights wins as
# always. ./start.sh download --ablit makes the folder on every node (ablit_make: hard links, the three files from Hugging
# Face, sha256 checked; the original folder only read); check --ablit and every start look at it (ablit_check: the
# [ablit] line). README "Weights".
ABLIT_SUFFIX = "-ablit"
ABLIT_RELEASE = ("Plus-Ten/Hy4.1-flash-INT4-ablit", "0ea0a0354f4857c338c69024c85ad83b9c00b53e",
                 {"model-ablit.safetensors": (1000432856, "8fd8d86b89c6bcf1e906218d17f8f97becbb5bd67d8980264761f1aa6db6fa9d"),
                  "model.safetensors.index.json": (195782, "95b2f3f17dddf2fff0a2f47e6cf4fffa85abba890dadd0ecc7e4299b6689a0c0"),
                  "ABLIT.json": (4450, "6f596e96d44915aa58d66d269453e0f4b3cad6e21ed23df6cbe60f8935e2e182")})
ABLIT_FILES = tuple(ABLIT_RELEASE[2])  # (the sidecar shard, the index, the record)
ABLIT_MARKER = "config.json"           # the checkpoint's marker (server/control.py MARKER)


def ablit_sets(S):
    w = str(S["paths"]["weights"] or "").rstrip("/")
    if not w:
        raise ValueError("--ablit: set paths.weights (the checkpoint's folder) first")
    src = w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else w
    return ([f"paths.weights={src + ABLIT_SUFFIX}"],
            f"make it with `./start.sh download --ablit` (hard links of {src}'s files + the ablit sidecar from "
            f"{ABLIT_RELEASE[0]}, on every node; README \"Weights\")")


def _ablit_where(ctl):
    """(the --ablit folder, its source folder — "" when the folder does not end in ABLIT_SUFFIX: a --set one)"""
    w = ctl.S["paths"]["weights"].rstrip("/")
    return w, (w[:-len(ABLIT_SUFFIX)] if w.endswith(ABLIT_SUFFIX) else "")


def _ablit_list(ctl, r, w, src):
    """rank r's look: (the sidecar files' sha256, "" where missing; {file: (bytes, inode)} of w; the same of src or
    None)"""
    import shlex
    q = shlex.quote
    sums = " ".join(q(os.path.join(w, x)) for x in ABLIT_FILES)
    o = ctl.sh(r, f"for f in {sums}; do echo \"$(sha256sum < \"$f\" 2>/dev/null | cut -c1-64)\"; done; echo --; "
                  f"find {q(w)} -type f -printf '%s %i %P\\n' 2>/dev/null; echo --; " +
                  (f"find {q(src)} -type f -printf '%s %i %P\\n' 2>/dev/null" if src else "true"), timeout=120).stdout
    parts = (o.split("--\n") + ["", ""])[:3]

    def files(t):
        out = {}
        for line in t.splitlines():
            s, i, name = (line.split(" ", 2) + ["", ""])[:3]
            if name:
                out[name] = (int(s), i)
        return out
    return tuple(x.strip() for x in parts[0].splitlines()), files(parts[1]), (files(parts[2]) if src else None)


def ablit_check(ctl):
    """(control.py ablit_state, once the folder's MARKER is on the head) → (what is wrong, "" = good; the [ablit] line's
    words): on every node the three sidecar files = the release's (sha256), every other file of the source folder there
    at its size (hard links counted)."""
    w, src = _ablit_where(ctl)
    how = ablit_sets(ctl.S)[1]
    rel = tuple(v[1] for v in ABLIT_RELEASE[2].values())
    words = f"sidecar {ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]} · sha256 {rel[0][:12]}"
    linked = []
    for r in ctl.ranks:
        got, have, orig = _ablit_list(ctl, r, w, src)
        if not have:
            return f"{w}: not on {ctl.node(r)} — {how}", words
        if got != rel:
            bad = [f for f, g, x in zip(ABLIT_FILES, got + ("",) * 3, rel) if g != x]
            return (f"{w} on {ctl.node(r)}: {', '.join(bad)} not the release's (sha256) — move it away, then {how}"), words
        if orig is not None:
            orig = {f: v for f, v in orig.items() if f not in ABLIT_FILES}
            if not orig:
                return f"{src} on {ctl.node(r)}: no files to compare with", words
            miss = [f for f, (s, _) in orig.items() if have.get(f, (None,))[0] != s]
            if miss:
                return (f"{w} on {ctl.node(r)}: {len(miss)} of {src}'s files missing or of another size "
                        f"({miss[0]}…) — move it away, then {how}"), words
            linked.append(sum(1 for f, (_, i) in orig.items() if have[f][1] == i))
    if src:
        words += (f" · {os.path.basename(src)}'s other {len(orig)} files there on {ctl.nodes_txt} (hard links "
                  f"{'/'.join(map(str, linked))})")
    else:
        words += f" · same on {ctl.nodes_txt}"
    return "", words


def _ablit_fetch(name, dst, size, sha):
    """ABLIT_RELEASE's file `name` into dst (stdlib, streamed; HF_ENDPOINT, HF_TOKEN from the environment — the token
    only as the header), its size and sha256 checked; → "" or what failed"""
    import hashlib
    import time
    import urllib.request
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{ep}/{ABLIT_RELEASE[0]}/resolve/{ABLIT_RELEASE[1]}/{name}"
    hdr = {"User-Agent": "plus-ablit/1.0"}
    if os.environ.get("HF_TOKEN"):
        hdr["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    err = ""
    for t in range(4):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r, \
                    open(dst, "wb") as f:
                for b in iter(lambda: r.read(8 << 20), b""):
                    h.update(b)
                    f.write(b)
                    n += len(b)
            if n == size and h.hexdigest() == sha:
                return ""
            err = f"{name}: {n} B sha256 {h.hexdigest()[:12]}, want {size} B {sha[:12]}"
        except Exception as e:  # noqa: BLE001 (any network failure: tried again, then said)
            err = f"{url}: {e}"
        time.sleep(3 * (t + 1))
    return err


def ablit_make(ctl, args):
    """./start.sh download --ablit [--dry-run] (control.py): the --ablit folder on every node where it is missing —
    <folder>.part: hard links of every file of the source folder (cp -al; the original only read), the copy's own
    links of the three sidecar names removed (unlinked: the original's index keeps its inode and bytes), the three files
    (fetched once on the head, copied to the workers) put in, their sha256 checked on that node, renamed into place; a
    node that has the folder keeps it. Then the [ablit] line (ablit_check). → exit code"""
    import shlex
    import shutil
    import subprocess
    import tempfile
    import qlog
    q = shlex.quote
    other = [a for a in args if a != "--dry-run"]
    if other:
        qlog.fail("download", f"download --ablit takes only --dry-run (not {other[0]!r}) — the checkpoint itself: "
                              "./start.sh download (without --ablit)")
    w, src = _ablit_where(ctl)
    if not src:
        qlog.fail("ablit", f"paths.weights {w} (--set) does not end in {ABLIT_SUFFIX}: download --ablit makes "
                           f"<checkpoint>{ABLIT_SUFFIX} from paths.weights — leave paths.weights at the checkpoint folder")
    part = w + ".part"
    st = {}
    for r in ctl.ranks:
        st[r] = ctl.sh(r, f"if [ -f {q(w)}/{ABLIT_MARKER} ]; then echo have; elif [ -e {q(w)} ]; then echo other; "
                          f"elif [ ! -f {q(src)}/{ABLIT_MARKER} ]; then echo nosrc; "
                          f"elif [ -e {q(src)}/{ABLIT_FILES[0]} ]; then echo ablit; else echo make; fi").stdout.strip()
        n = ctl.node(r)
        if st[r] == "nosrc":
            qlog.fail("ablit", f"{n}: {src} holds no checkpoint (no {ABLIT_MARKER}) — ./start.sh download first "
                               "(without --ablit)")
        if st[r] == "other":
            qlog.fail("ablit", f"{n}: {w} exists without the checkpoint's {ABLIT_MARKER} — move it away, then run again")
        if st[r] == "ablit":
            qlog.fail("ablit", f"{n}: {src} has an {ABLIT_FILES[0]} of its own — paths.weights should be the official "
                               "checkpoint folder")
        if st[r] not in ("have", "make"):
            qlog.fail("ablit", f"{n}: no answer ({st[r] or 'ssh failed'})")
    todo = [r for r in ctl.ranks if st[r] == "make"]
    if "--dry-run" in args:
        for r in ctl.ranks:
            qlog.info("download", f"dry run · {ctl.node(r)}: {w} " + (
                "present (kept)" if st[r] == "have" else
                f"would be made: hard links of {src}'s files + {', '.join(ABLIT_FILES)} from "
                f"{ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]}"))
        return 0
    if todo:
        stage = tempfile.mkdtemp(prefix="plus-ablit-")
        try:
            qlog.info("download", f"{ABLIT_RELEASE[0]} @ {ABLIT_RELEASE[1][:7]}: {', '.join(ABLIT_FILES)}")
            for name, (size, sha) in ABLIT_RELEASE[2].items():
                err = _ablit_fetch(name, os.path.join(stage, name), size, sha)
                if err:
                    qlog.fail("download", err)
            want = " ".join(v[1] for v in ABLIT_RELEASE[2].values())
            drop = " ".join(q(os.path.join(part, x)) for x in ABLIT_FILES)
            for r in todo:
                n = ctl.node(r)
                o = ctl.sh(r, f"rm -rf -- {q(part)} && mkdir -p {q(part)} && cp -al -- {q(src)}/. {q(part)}/ && "
                              f"rm -f -- {drop} && echo ok", timeout=600)
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: hard links of {src} into {part} failed (the same disk?): "
                                       f"{o.stderr.strip()[-200:]}")
                files = [os.path.join(stage, x) for x in ABLIT_FILES]
                if r == 0:
                    for f in files:
                        shutil.copyfile(f, os.path.join(part, os.path.basename(f)))
                else:
                    sa, t = ctl.data_ssh(r, fast=ctl.world > 2)
                    c = subprocess.run(["rsync", "-a", "-e", shlex.join(sa), *files, f"{t}:{part}/"],
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
                    if c.returncode:
                        qlog.fail("ablit", f"copy of the sidecar to {n} failed: {c.stderr.strip()[-200:]}")
                sums = " ".join(q(os.path.join(part, x)) for x in ABLIT_FILES)
                o = ctl.sh(r, f"[ \"$(for f in {sums}; do sha256sum < \"$f\" | cut -c1-64; done | xargs)\" = {q(want)} ] "
                              f"&& mv -T -- {q(part)} {q(w)} && echo ok", timeout=300)
                if o.stdout.strip() != "ok":
                    qlog.fail("ablit", f"{n}: the sidecar's sha256 in {part} is not the release's, or the rename "
                                       f"failed: {o.stderr.strip()[-200:]}")
                qlog.info("download", f"{n}: {w} made")
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    bad, words = ablit_check(ctl)
    if bad:
        qlog.fail("ablit", bad)
    qlog.ok("ablit", f"{w} · " + words + ("" if todo else " · present (nothing made)"))
    return 0


def engine_gib(chunk, rank=0):
    """GiB one rank takes before its caches at a prefill chunk of `chunk` rows."""
    return ENGINE_GIB + max(0, chunk - 4096) * CHUNK_GIB / 4096


# checks/server_check.py: images (server/media.py; videos are not read); the 448×224 test image → 448 × 224 px
# (smart_resize, factor 32) = 7 rows × (14 + 1 newline) columns = 105 pad rows between its start and end tokens; the off
# form (reasoning_effort no_think); a next turn reads the first prompt's last row again (the template drops an earlier
# reply's reasoning unless preserved_thinking)
MEDIA = ("image",)
IMAGE_ROWS = 105
THINK_OFF = (("kwargs reasoning_effort no_think", {"chat_template_kwargs": {"reasoning_effort": "no_think"}}),)
REUSE_SHORT = 1
# the tokens a plain answer generates beside its text and its end token (usage counts them): none — the no_think
# generation prompt opens the answer
ANSWER_FRAME = 0

# [prefix] (server/diskcache.py): the prefill rate a restore from disk is weighed against before the server measured its
# own (a cold prompt's tok/s, 128K, README 2.0.9)
PREFIX_PREFILL_TPS = 4026
