# SPDX-License-Identifier: Apache-2.0
# Portions ported from vLLM @ c5b74da (Copyright contributors to the vLLM project, Apache-2.0; Copyright 2025 The HunYuan
# team): transformers_utils/processors/hy_v4.py smart_resize / get_replacement / vision_token_grid,
# models/hy_v4/common/vl_model.py get_mrope_input_positions (images), multimodal/image.py convert_image_mode.
"""Image input (OpenAI `image_url` / `image` parts) → the picture as the official processor resizes it, its placeholder
expanded into its rows, and the prompt's M-RoPE positions — the official serving's path (vLLM @ c5b74da, the model
card's command; processor_config.json of the checkpoint):

- decode (vLLM MediaConnector, PIL backend): PIL opens the bytes, EXIF orientation applied (ImageOps.exif_transpose),
  then RGB — a picture with transparency composited on white (convert_image_mode), any other mode .convert("RGB").
- size (HYV4VLImageProcessor, smart_resize with factor patch 16 × merge 2 = 32, min_pixels 4,096, max_pixels
  4,194,304 = processor_config's size): each side rounded to a multiple of 32, scaled down (floor) into max_pixels or up
  (ceil) to min_pixels, aspect ratio at most 200.
- pixels: the uint8 [3, H, W] tensor resized by torchvision (tvF.resize, BICUBIC — processor_config's resample 1 =
  LANCZOS is mapped to BICUBIC by the processor — antialias on), held as uint8 [H][W][3]: the engine makes the
  processor's float pixels (x − 127.5) / 127.5 (its fused rescale-normalize: mean 0.5 · 255, std 0.5 · 255, float32) and
  its 16 × 16 patches, row-major, from these bytes.
- rows (get_replacement): rows = H / 32, cols = W / 32 + 1 (use_image_newline_token: a newline column a row), rows ·
  cols image-pad tokens between the template's <｜hy_image▁start｜> and <｜hy_image▁end｜>; every pad row takes the
  tower's row (the adapter's rows with their newline column).
- positions (get_mrope_input_positions, images; cat_extra_token 0): a text row's position is its index on a running
  counter; an image's rows get (t, h, w) = (s, s + r, s + c) for row r, column c, s the counter at its first row, and the
  counter then moves on by max(rows, cols); delta = the last position + 1 − the prompt's length (rows after the last
  image: position = row + delta).

Videos (the template's video parts, vLLM's video path) are not read: refused (HTTP 400). Limits: a picture is resized
into max_pixels (4,194,304 px) by construction; the request's cap is server.max_media_tokens (0 = none, as vLLM),
checked from the pictures' headers before any is decoded. Media: data: URLs and http(s) URLs of public addresses (the
common server/mediaurl.py: server.fetch_urls). The server calls `Media.items` in its media threads (app.py), off the
event loop; `place` and `feed` run on the scheduler thread.

Engine binding (VIS / ENG; the shapes of DeepSeek-V4.1's and Qwen3.8's): vision_encode(uint8 [H, W, 3] cpu tensor) →
the tower's rows · cols output rows [3072] held by the engine; vision_stage(r0, n, d0) — rows r0 … r0 + n of that output
to staging rows d0 …; set_input_embeds(rows) — those step rows take the staging rows in place of the token embeddings;
set_mrope(slot, pos3, delta) — the slot's (t, h, w) positions for its prompt rows up to the last picture's end, flat
[3 · e] ([] and 0: plain positions again), and every later row's offset (position = row + delta, (p, p, p)). Each
through the command link: every rank gets the call."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
from dataclasses import dataclass

import mediaurl  # (the common server's: server.fetch_urls and its guards)

IMAGE_BYTES = 64 << 20      # an encoded picture at most
FETCH_TIMEOUT = 30.0        # seconds, connect to last byte
WORKERS = 4                 # pictures of one request decoded at once
MEDIA_TYPES = ("image_url", "image", "video_url", "video")


class MediaError(ValueError):
    """Media the server refuses: HTTP 400."""


@dataclass(frozen=True)
class Cfg:
    """The checkpoint's vision settings: config.json (token ids, vision_config) and processor_config.json
    (image_processor)."""
    start_id: int = 120118      # <｜hy_image▁start:opensource｜>
    end_id: int = 120119        # <｜hy_image▁end:opensource｜>
    pad_id: int = 120120        # <｜hy_image▁pad:opensource｜>
    patch: int = 16
    merge: int = 2
    min_pixels: int = 4096
    max_pixels: int = 4194304
    newline: bool = True        # vision_config use_image_newline_token (vLLM's HYV4VLVisionConfig default: True)
    extra: int = 0              # vision_config cat_extra_token

    @classmethod
    def load(cls, model_dir):
        def js(name):
            p = os.path.join(model_dir, name) if model_dir else ""
            if not p or not os.path.exists(p):
                return {}
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        c, ip = js("config.json"), js("processor_config.json").get("image_processor", {})
        vc, d = c.get("vision_config") or {}, cls()
        size = ip.get("size") or {}
        return cls(c.get("image_start_token_id", d.start_id), c.get("image_end_token_id", d.end_id),
                   c.get("image_token_id", d.pad_id), vc.get("patch_size", d.patch),
                   vc.get("spatial_merge_size", d.merge),
                   ip.get("min_pixels", size.get("shortest_edge", d.min_pixels)),
                   ip.get("max_pixels", size.get("longest_edge", d.max_pixels)),
                   bool(vc.get("use_image_newline_token", d.newline)), int(vc.get("cat_extra_token", d.extra)))


# ---------------------------------------------------------------------- size (transformers_utils/processors/hy_v4.py)
def smart_resize(height, width, factor=32, min_pixels=4096, max_pixels=4194304):
    if min(height, width, factor, min_pixels) <= 0 or max_pixels < min_pixels:
        raise MediaError("Image dimensions and pixel limits must be positive and ordered")
    if max(height, width) / min(height, width) > 200:
        raise MediaError("Image aspect ratio must not exceed 200")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / scale / factor) * factor)
        w = max(factor, math.floor(width / scale / factor) * factor)
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    h, w = max(h, factor), max(w, factor)
    if h * w > max_pixels:
        raise MediaError("Image aspect ratio and patch rounding exceed max_pixels")
    return h, w


def plan(width, height, cfg):
    """(H, W, rows, cols) of a width × height picture: the resized size and its token grid (vision_token_grid)"""
    f = cfg.patch * cfg.merge
    h, w = smart_resize(height, width, f, cfg.min_pixels, cfg.max_pixels)
    return h, w, h // f, w // f + int(cfg.newline)


# ------------------------------------------------------------------------------------------------------------ pixels
def _open(data):
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(data))
    except Exception as e:  # PIL raises many kinds (UnidentifiedImageError, OSError, DecompressionBombError, ...)
        raise MediaError(f"Failed to load image: {e}") from None
    try:
        im = ImageOps.exif_transpose(im)  # (vLLM normalize_image; errors suppressed there too)
    except Exception:  # noqa: BLE001
        pass
    return im


def header_size(data):
    """(width, height) as displayed (EXIF orientation applied), from the header"""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # (a transposing orientation: sides swap)
                w, h = h, w
            return w, h
    except Exception as e:
        raise MediaError(f"Failed to load image: {e}") from None


def rgb(im):
    """vLLM's convert_image_mode(image, "RGB"): transparency composited on white, else .convert("RGB")"""
    from PIL import Image
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in getattr(im, "info", {}):
        if im.mode != "RGBA":
            im = im.convert("RGBA")
        out = Image.new("RGB", im.size, (255, 255, 255))
        out.paste(im, mask=im.split()[3])
        return out
    return im if im.mode == "RGB" else im.convert("RGB")


def resized(data, cfg):
    """Encoded bytes → (uint8 numpy [H][W][3], (H, W, rows, cols)): the processor's pixels before its float step."""
    import numpy as np
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as tvF
    try:
        im = _open(data)
        im.load()
        im = rgb(im)
    except MediaError:
        raise
    except Exception as e:
        raise MediaError(f"Failed to load image: {e}") from None
    h, w, rows, cols = plan(im.width, im.height, cfg)
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8)).permute(2, 0, 1).contiguous()  # (HF process_image)
    x = tvF.resize(x, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True)
    arr = np.ascontiguousarray(x.permute(1, 2, 0).numpy())
    if arr.shape != (h, w, 3):
        raise MediaError(f"image: resized to {arr.shape}, expected ({h}, {w}, 3)")
    return arr, (h, w, rows, cols)


# --------------------------------------------------------------------------------------------------------- fetch
def fetch(url, cap=IMAGE_BYTES, timeout=FETCH_TIMEOUT):
    return mediaurl.get(url, cap, timeout, "image", "hy41-plus", MediaError)


def _url(part):
    """The URL of an image part: {"image_url": {"url"}} / {"image_url": "…"} / {"image": …} / {"url": …}"""
    t = part.get("type")
    if t in ("video_url", "video"):
        raise MediaError("this server reads images; video parts are not supported")
    src = part.get(t) or part.get("image_url") or part.get("url")
    url = src.get("url") if isinstance(src, dict) else src
    if not isinstance(url, str) or not url:
        raise MediaError(f"a {t} part needs a url")
    return url


# ----------------------------------------------------------------------------------------------------------- API
@dataclass
class Item:
    """One image part, resized."""
    img: object             # uint8 [H][W][3] numpy; None once its rows are fed (the frame's rule)
    grid: tuple             # (H, W, rows, cols)
    digest: str             # sha256 over the resized picture's size and bytes (they fix the tower's rows)

    @property
    def tokens(self):
        return self.grid[2] * self.grid[3]

    def pixels(self):
        import torch
        if self.img is None:
            raise RuntimeError("media: a picture's pixels were let go before all its rows were fed")
        return torch.from_numpy(self.img)


@dataclass
class Span:
    """A picture's pad rows in the expanded prompt."""
    item: int
    group: int              # always 0 (stills)
    row: int                # first prompt position of its pad rows
    n: int                  # rows · cols


class Plan:
    """A request's pictures, their pad rows (spans) and the prompt's M-RoPE positions: pos3, flat [3 · n] for its rows up
    to the last picture's end, and delta (rows past them: position = row + delta)."""

    def __init__(self, items, spans):
        self.items, self.spans = items, spans
        self.pos3, self.delta = mrope(spans, items)


def image(data, cfg):
    arr, grid = resized(data, cfg)
    h = hashlib.sha256(b"hy41-image")
    h.update(struct.pack("<2q", *arr.shape[:2]))
    h.update(memoryview(arr).cast("B"))
    return Item(arr, grid, h.hexdigest())


def expand_prompt(ids, items, cfg):
    """Rendered ids (the template's start, pad, end a picture, in order) → (expanded ids, spans): each pad becomes its
    picture's rows · cols pads (get_replacement)."""
    out, spans, k = [], [], 0
    for i, tok in enumerate(ids):
        if tok != cfg.pad_id:
            out.append(tok)
            continue
        if not (i and ids[i - 1] == cfg.start_id and i + 1 < len(ids) and ids[i + 1] == cfg.end_id):
            raise MediaError("an image placeholder outside its start / end markers")
        if k >= len(items):
            raise MediaError("the prompt has more image placeholders than image parts")
        n = items[k].tokens
        spans.append(Span(k, 0, len(out), n))
        out.extend([cfg.pad_id] * n)
        k += 1
    if k != len(items):
        raise MediaError(f"found {k} image placeholders but got {len(items)} images")
    return out, spans


def mrope(spans, items):
    """(pos3, delta) of an expanded prompt (vl_model.py get_mrope_input_positions, images, cat_extra_token 0): pos3 flat
    [3 · e] for its rows up to e, the last picture's end; a row r ≥ e is at r + delta (its own (p, p, p))."""
    pos, s, st = [], 0, 0
    for sp in spans:
        _, _, rows, cols = items[sp.item].grid
        if sp.row < st:
            raise MediaError("image rows overlap")
        for k in range(sp.row - st):
            pos += (s + k,) * 3
        s += sp.row - st
        for r in range(rows):
            for c in range(cols):
                pos += (s, s + r, s + c)
        s += max(rows, cols)
        st = sp.row + rows * cols
    return pos, s - st


class Media:
    def __init__(self, model_dir, workers=WORKERS):
        self.cfg = Cfg.load(model_dir)
        if (self.cfg.patch, self.cfg.merge, self.cfg.extra) != (16, 2, 0):
            raise MediaError(f"vision_config: patch {self.cfg.patch}, merge {self.cfg.merge}, cat_extra_token "
                             f"{self.cfg.extra} (this engine's tower: 16, 2, 0)")
        self.workers = workers

    def _map(self, fn, xs):
        if len(xs) <= 1:
            return [fn(x) for x in xs]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(self.workers, len(xs))) as ex:
            return list(ex.map(fn, xs))

    def tokens(self, width, height):
        _, _, rows, cols = plan(width, height, self.cfg)
        return rows * cols

    def items(self, parts, max_tokens=0):
        """Image parts in authored order → one Item each: all fetched, their headers read against the request's cap
        (max_tokens: server.max_media_tokens, 0 = none — chat.media_items) before any is decoded."""
        datas = self._map(fetch, [_url(p) for p in parts])
        n = sum(self.tokens(*header_size(d)) for d in datas)
        if max_tokens and n > max_tokens:
            raise MediaError(f"the request's {len(datas)} images are {n} image tokens in all; this server takes at most "
                             f"{max_tokens} a request (server.max_media_tokens)")
        return self._map(lambda d: image(d, self.cfg), datas)

    def expand(self, ids, items, encode=None):
        return expand_prompt(ids, items, self.cfg)


# ---- the engine side: a request's pictures through the prefill chunks ----------------------------------------------
_HELD = [None]   # digest of the picture whose rows the engine holds (its one output buffer, all requests)
_MROPE = set()   # slots whose engine holds a plan's positions


def place(eng, slot, plan):
    """A request took the slot: its prompt's M-RoPE positions — or, without images, plain positions again when the slot
    had some (every rank)."""
    if plan is None:
        if slot in _MROPE:
            eng.set_mrope(slot, [], 0)
            _MROPE.discard(slot)
        return
    eng.set_mrope(slot, plan.pos3, plan.delta)
    _MROPE.add(slot)


def feed(eng, plan, c0, c1, slot=None):
    """Before the prefill step of prompt rows [c0, c1): each picture the chunk needs is encoded once (vision_encode, every
    rank), its rows go to the staging rows in prompt order (vision_stage) and the step takes them in place of the token
    embeddings (set_input_embeds). The scheduler lets go of a picture's pixels after the chunk with its last row."""
    rows = []
    for sp in plan.spans:
        lo, hi = max(c0, sp.row), min(c1, sp.row + sp.n)
        if lo >= hi:
            continue
        it = plan.items[sp.item]
        if _HELD[0] != it.digest:  # a picture running across a chunk boundary (or sent twice) is encoded once
            _HELD[0] = None
            eng.vision_encode(it.pixels())
            _HELD[0] = it.digest
        eng.vision_stage(lo - sp.row, hi - lo, len(rows))
        rows += range(lo - c0, hi - c0)
    if rows:
        eng.set_input_embeds(rows)
