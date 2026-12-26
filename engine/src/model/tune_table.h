// tune_table.h — Hy4.1-flash: P900 tune's table (core/tune.h), read by the build. The calls below are this model's BF16
// linear calls a rank makes at prefill (TP2; one P260 lane of a chunk = 2,048 rows — the 6a staged ms of qkva / latent
// down match the unit ms at 2,048 — whole-chunk ops at 8,192); tools/tune.py measures their same-bit candidates on one
// GPU with random weights and rewrites the rows after its mark (edit the calls only). Not listed: the K-split Lins (the
// shared expert's 768 × 3072 gate / up, idx.proj 144 × 3072 split 8: P775's cluster takes its rule's tile — Row at split
// 2), the latent up (P776's lin_forward_add has the one tile), the layer-0 attention, lm_head and the Engram projections
// (one layer, or decode / last rows only); decode linears: P115 is off (no choice).
// PLUS_TUNE_CALL(name, lib, fmt, "parts", k, epi, "kinds", w12, split) — fields: tools/tune.py
PLUS_TUNE_CALL("attn.qkva", lin, bf16, "1600", 3072, bf16, "pf", only, 0)
PLUS_TUNE_CALL("moe.ldown", lin, bf16, "1536", 3072, bf16, "pf", only, 0)
PLUS_TUNE_CALL("idx.iq", lin, bf16, "2048", 1024, bf16, "pf", only, 0)
PLUS_TUNE_CALL("dense.gate / up", lin, bf16, "6912", 3072, bf16, "pf", only, 0)
PLUS_TUNE_CALL("moe.shared down", lin, bf16, "3072", 768, bf16, "pf", only, 0)
PLUS_TUNE_CALL("dense.down (P774: bf16)", lin, bf16, "3072", 6912, bf16, "pf", none, 0)
// rows — tools/tune.py on NVIDIA GB10 (family, fmt, n, k, epi, M lo, M hi, pick)
PLUS_TUNE(1, 3, 1600, 3072, 0, 4097, 8192, 0)
PLUS_TUNE(1, 3, 1536, 3072, 0, 513, 8192, 0)
PLUS_TUNE(1, 3, 6912, 3072, 0, 1025, 8192, 0)
PLUS_TUNE(1, 3, 3072, 768, 0, 257, 512, 0)
