#!/usr/bin/env python3
"""test_vision.py — the vision tower (engine/src/model/vision.{h,cc}, kernels/vision/tower.cu and the common vit.cu at
head_dim 72) on one GPU, against the official tower as vLLM main @ c5b74da runs it (tools/ref/vision_ref.py: the
module code of vllm/models/hy_v4/common/vision.py op by op, in bf16 as served and in fp32 as the truth).

  python3 engine/tests/test_vision.py build                                  compile the binding only
  python3 engine/tests/test_vision.py check [--model <checkpoint folder>]    one run of what decides:
      inputs  a synthetic 896 × 640 picture (56 × 40 patches → 28 × 20 cells, 580 rows), its pixel rows by the
              processor's arithmetic (vision_ref.pixel_values)
      gate    the tower gate, two rules kept apart (DeepSeek-V4.1-Flash's form, margin 1.25):
              kernels  every stage on the engine's own input (its previous tap; Tower.local): the engine's rms error
                       against the official op in fp32 ≤ 1.25 × the official op's in bf16 as served, on that input
              end      the whole forward's output rows: the engine's rms error against the fp32 forward ≤ 1.25 × the
                       official bf16 forward's
              the carried errors at a few stages print as a diagnostic only
      checks  the uint8 path (patchify + pixel table on the GPU) bitwise the processor's bf16 rows path; a second
              encode at 64 query rows a CTA bitwise the first at 128 (vit q_rows: the same bits; determinism); the
              staging copy and the put_rows hook bitwise
      ms      1024 × 1024 (4,096 patches, 1,056 rows) and 2048 × 2048 (16,384 patches, 4,160 rows: the largest) — 5
              back-to-back encodes each (events), against the FLOP floor at 103 TFLOPS bf16
  <checkpoint folder>: the one with vit.* (default /models: tools/agent.sh mounts site.local.sh MODELS there); the
  table: <work>/table.tsv (written here from the shard headers, every vit.* tensor `rep`)."""
import os

os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)  # (NGC sets it; the fp32 truth must not run TF32)
import argparse  # noqa: E402
import json  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "ref"))
WD = os.path.join(os.path.dirname(ROOT), "vision") if os.path.isdir("/work") else "/tmp/vision"  # (beside the sandbox)
SRC = ["src/model/vision.cc", "src/kernels/vision/tower.cu", "src/kernels/vision/vit.cu",
       "src/kernels/linear/linear.cu", "src/core/weights.cc", "src/model/patches.cc"]
BF = torch.bfloat16


def mod():
    os.makedirs(WD, exist_ok=True)
    log = f"{WD}/vision-build.log"
    try:
        return ext.load("vision_test", SRC, log=log, ldflags=["-lcuda"])
    except Exception as x:  # noqa: BLE001
        print(f"[vision] build FAILED: {str(x).splitlines()[-1] if str(x) else x} · log {log}")
        sys.exit(1)


def table(d):
    """a tensor table of the vit.* tensors (every one `rep`) → its path"""
    idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    files = sorted({os.path.join(d, f) for k, f in idx.items() if k.startswith("vit.")})
    os.makedirs(WD, exist_ok=True)
    path = f"{WD}/table.tsv"
    cols = "name file offset nbytes dtype shape layer block part tp lin".split()
    with open(path, "w") as fo:
        fo.write("\t".join(cols) + "\n")
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
                if k == "__metadata__" or not k.startswith("vit."):
                    continue
                a, b = v["data_offsets"]
                row = dict(name=k, file=os.path.relpath(f, d), offset=8 + n + a, nbytes=b - a, dtype=v["dtype"],
                           shape="x".join(map(str, v["shape"])) or "-", layer=-1, block="vision", part="-", tp="rep",
                           lin="-")
                fo.write("\t".join(str(row[c]) for c in cols) + "\n")
    return path


def flop_floor_ms(gh, gw, peak=103e12):
    P, L = gh * gw, (gh // 2) * (gw // 2)
    lin = 2 * P * 768 * 1152 + 27 * 2 * P * (1152 * 3456 + 1152 * 1152 + 1152 * 4304 + 4304 * 1152)
    att = 27 * 16 * 4 * P * P * 72
    mrg = 2 * L * (4608 * 4608 + 4608 * 3072)
    return (lin + att + mrg) / peak * 1e3


def check(a):
    import vision_ref as R
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    m = mod()
    gib = m.init(a.model, table(a.model), 4096)
    print(f"[vision] tower on GPU · {gib:.2f} GiB (weights + buffers of its own) · torch {torch.__version__} · tf32 "
          f"matmul {torch.backends.cuda.matmul.allow_tf32} cudnn {torch.backends.cudnn.allow_tf32} · bf16 reduced "
          f"reduction {torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction} (served default)")
    rgb = R.synthetic(640, 896)
    pix, (gh, gw) = R.pixel_values(rgb)
    img = torch.from_numpy(rgb).contiguous()
    out = m.encode(img, True)
    taps = dict(m.taps())
    print(f"[vision] 896x640 → {gh}x{gw} patches → {gh // 2}x{gw // 2} cells · {out.shape[0]} rows")
    ok = True
    # 1. kernels: every stage on the engine's own input
    sd = R.load_state(a.model)
    t16, t32 = R.Tower(sd, "cuda", BF), R.Tower(sd, "cuda", torch.float32)
    del sd
    names = ["embed"] + [f"block{i}" for i in range(R.DEPTH)] + ["norm", "out"]
    key = ("embed", "block0", "block13", "block26", "norm", "out")
    rows = R.stage_gate(taps, t16.local(pix, taps, gh, gw), t32.local(pix, taps, gh, gw), names)
    worst = (0.0, "")
    for k, er, sr, bit, good in rows:
        ok &= good
        worst = max(worst, (er / max(sr, 1e-30), k))
        if k in key or not good:
            print(f"[vision] kernel {k:7s} on the engine's input, rms rel vs fp32 op: engine {er:.2e} · served {sr:.2e} "
                  f"(× {er / max(sr, 1e-30):.2f}) · bitwise vs served {bit * 100:5.1f} % · {'ok' if good else 'FAIL'}")
    print(f"[vision] kernels: worst engine / served {worst[0]:.2f} ({worst[1]}) · "
          f"{'OK' if all(r[4] for r in rows) else 'FAIL'} (≤ {R.BF16_MARGIN}) · served attention: "
          f"{R.FUSED_USED.get(BF, '?')}")
    # 2. the whole forward
    ref32, ref16 = t32.run(pix, gh, gw), t16.run(pix, gh, gw)
    for k in key[:-1]:  # the carried errors: a diagnostic
        print(f"[vision] carried  {k:7s} rms rel vs fp32: engine {R.rel(taps[k], ref32[k])[1]:.2e} · served "
              f"{R.rel(ref16[k], ref32[k])[1]:.2e} · bitwise vs served {R.bitwise(taps[k], ref16[k]) * 100:5.1f} %")
    er, sr, bar, good = R.end_gate(taps["out"], ref32["out"], ref16["out"])
    ok &= good
    print(f"[vision] end (out rows) rms rel vs fp32: engine {er:.2e} · served {sr:.2e} (× {er / max(sr, 1e-30):.2f}) · "
          f"max rel engine {R.rel(taps['out'], ref32['out'])[0]:.2e} · served {R.rel(ref16['out'], ref32['out'])[0]:.2e}"
          f" · {'OK' if good else 'FAIL'} (≤ {bar:.2e} = {R.BF16_MARGIN} × served)")
    del t16, t32, ref16, ref32
    # 3. the uint8 path == the processor's rows; 64 query rows a CTA == 128; staging; the hook
    rows_out = m.encode_rows(pix.to(BF).contiguous(), gh, gw, False)
    same_px = torch.equal(rows_out.view(torch.int16), out.view(torch.int16))
    m.set_q_rows(64)
    again = m.encode(img, False)
    m.set_q_rows(128)
    det = torch.equal(again.view(torch.int16), out.view(torch.int16))
    sg = m.stage(5, 100, 7, 107)
    stg = torch.equal(sg[7:107].view(torch.int16), out[5:105].view(torch.int16))
    e = torch.randn(300, 3072, device="cuda").to(BF)
    idx = torch.tensor([3, 50, 299], dtype=torch.int32, device="cuda")
    src = out[:3].contiguous()
    e1, e2 = e.clone(), e.clone()
    m.put_rows(e1, idx, src, False)
    m.put_rows(e2, idx, src, True)
    keep = torch.ones(300, dtype=torch.bool, device="cuda")
    keep[idx.long()] = False
    hook = (torch.equal(e1[idx.long()].view(torch.int16), src.view(torch.int16)) and
            bool((e2[idx.long()] == 0).all()) and torch.equal(e1[keep], e[keep]) and torch.equal(e2[keep], e[keep]))
    nl = torch.equal(out[gw // 2::gw // 2 + 1].cpu().view(torch.int16),
                     R.load_state(a.model, layers=0)["vit.perceive.image_newline"][None].expand(gh // 2, -1)
                     .contiguous().view(torch.int16))
    ok &= same_px and det and stg and hook and nl
    print(f"[vision] uint8 path == processor rows bitwise {same_px} · q_rows 64 == 128 (second encode) {det} · "
          f"newline rows bitwise {nl} · staging {stg} · put_rows {hook}")
    # 4. ms
    for H, W in ((1024, 1024), (2048, 2048)):
        im = torch.from_numpy(R.synthetic(H, W, seed=7)).contiguous()
        ms = m.time_encode(im, 5)
        print(f"[vision] ms {W}x{H} ({H // 16}x{W // 16} patches, {(H // 32) * (W // 32 + 1)} rows): {ms:.1f} ms an "
              f"encode (warm, 5) · FLOP floor {flop_floor_ms(H // 16, W // 16):.1f} ms (103 TFLOPS)")
    m.close()
    print(f"[vision] {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check"])
    ap.add_argument("--model", default="/models")
    a = ap.parse_args()
    if a.what == "build":
        mod()
        print("[vision] built")
        sys.exit(0)
    sys.exit(0 if check(a) else 1)
