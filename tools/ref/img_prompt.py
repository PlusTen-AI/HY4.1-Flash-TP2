#!/usr/bin/env python3
"""img_prompt.py — the stage-4 image case's input, made by the engine's own server path so the reference
(hy41_ref.py --dump), the engine and gate.py read the same ids, pixels and positions (results/runs/2026-12-25-hy41/
stage3-contract.md "Stage 4 image case").

The picture: tools/ref/vision_ref.py synthetic(640, 896) (seed 0; the 896 × 640 case of VIS's tower gate, 40 × 56
patches → 20 × 28 cells → 20 × 29 = 580 rows with the newline column), sent as a PNG data: URL in one user message
(image part first, then the question), thinking on (reasoning_effort high). The server's code makes everything else:
server/chat.py normalize_messages → Chat.render (the template) → Chat.encode_chat (server/media.py: decode, smart_resize
— 640 × 896 is kept —, the placeholder expanded into the 580 pad rows, M-RoPE positions). The resized pixels are
checked to be the synthetic picture's bytes.

  python3 tools/ref/img_prompt.py --src <exported engine tree> --model <ckpt> --out <dir> [--name img_short]

Writes <out>/prompts-img.json ({name: the expanded ids}), <out>/<name>.rgb.npy (uint8 [640, 896, 3]: the pixels
vision_encode takes) and <out>/<name>.media.json (grid (H, W, rows, cols), span (first pad row, rows), pos3 (flat
[3 · e]: (t, h, w) of the rows up to the picture's end), delta (later rows: position = row + delta), digest, question,
the rendered text)."""
import argparse
import base64
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTION = ("Describe this picture in detail: the colours, the shapes and the patterns you can see, where they sit in "
            "the frame, and anything that looks like text or a recognisable object. Then say in one sentence what kind "
            "of image it probably is.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="an exported engine tree (tools/export.sh): its server/ is used")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="img_short")
    a = ap.parse_args()
    sys.path[:0] = [HERE, os.path.join(a.src, "server")]
    import numpy as np
    from PIL import Image
    import vision_ref as V
    import chat as C
    rgb = V.synthetic(640, 896)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    png = buf.getvalue()
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    ch = C.Chat(a.model)
    msgs = C.normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                              {"type": "text", "text": QUESTION}]}])
    rd = ch.render(msgs, thinking=True)
    ids = ch.encode_chat(rd)
    plan = ids.media
    assert plan is not None and len(plan.items) == 1 and len(plan.spans) == 1, "one picture expected"
    it, sp = plan.items[0], plan.spans[0]
    assert it.img.shape == rgb.shape and (it.img == rgb).all(), "the server's resized pixels are not the picture"
    os.makedirs(a.out, exist_ok=True)
    json.dump({a.name: list(ids)}, open(os.path.join(a.out, "prompts-img.json"), "w"))
    np.save(os.path.join(a.out, f"{a.name}.rgb.npy"), np.ascontiguousarray(it.img))
    text = "".join(t for _, t in rd.spans)
    json.dump(dict(grid=list(it.grid), span=[sp.row, sp.n], pos3=list(plan.pos3), delta=plan.delta, digest=it.digest,
                   png_sha256=hashlib.sha256(png).hexdigest(), question=QUESTION, rendered=text.replace(
                       "<｜hy_image▁pad:opensource｜>", "<pad>")),
              open(os.path.join(a.out, f"{a.name}.media.json"), "w"), indent=1)
    print(f"[img] {a.name}: {len(ids)} ids · picture {it.grid[1]} × {it.grid[0]} → {it.grid[2]} × {it.grid[3]} = "
          f"{sp.n} rows at {sp.row} … {sp.row + sp.n - 1} · positions to {len(plan.pos3) // 3} rows, delta "
          f"{plan.delta} · text after the picture {len(ids) - sp.row - sp.n} ids", flush=True)
    print(f"[img] rendered: {text[:400]!r}", flush=True)


if __name__ == "__main__":
    main()
