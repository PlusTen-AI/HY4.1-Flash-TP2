"""Hy4.1 flash's part of the server process (server/main.py, server/control.py and engine/tests read it; the rest of
server/ is model-independent). Import has no side effects, stdlib only."""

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
    rmax = dspark_cost.rmax_of(slots, DRAFTS)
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
