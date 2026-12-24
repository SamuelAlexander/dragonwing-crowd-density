"""The author's brand (v4, petrol and copper) for the media renderers, imported live from the
author's own folder: its tokens (colors, the mark), grounds, layouts (cards, the title
fit) and fine.py (everything drawn on footage). The app itself (crowd_app.py, render.py)
never needs it.

    from brand_mark import T, F, L, ground, mark_ground, bug
    canvas = ground(1920, 1080, "low")        # a brand ground (never over footage), as RGB array
    mark_ground(img)                          # the mark on a brand ground, bottom right
    bug(img)                                  # the corner bug on bare footage

The folder is $STUDIO/brand (STUDIO defaults to ~/Projects/studio; BRAND_DIR names the brand
folder itself). Without it the media renderers stop with a message: they draw the brand.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

SEED = 11       # one per project: slides the grounds' lights along their edges (media/brand.json too)


def _brand_dir() -> str:
    d = os.environ.get("BRAND_DIR") or os.path.join(
        os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")), "brand")
    if not os.path.isfile(os.path.join(d, "tokens.py")):
        raise SystemExit(f"brand_mark: no brand folder at {d} (set STUDIO or BRAND_DIR)")
    return d


sys.path.insert(0, _brand_dir())
import fine as F  # noqa: E402
import layouts as L  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402

BRAND = T
BugShade = T.BugShade
_GROUNDS: dict = {}


def ground(W: int, H: int, name: str = "low") -> np.ndarray:
    """A brand ground (grounds.py) as an RGB array, rendered once per size and name."""
    k = (W, H, name)
    if k not in _GROUNDS:
        _GROUNDS[k] = np.asarray(T.ground((W, H), name, seed=SEED).convert("RGB")).copy()
    return _GROUNDS[k].copy()


def background(W: int, H: int) -> np.ndarray:
    """The ground behind a composed frame (panels of footage, a chart, text): `low`."""
    return ground(W, H, "low")


def mark_ground(img: Image.Image, right: float | None = None, bottom: float | None = None,
                frame: tuple[int, int] | None = None, frac: float = T.MARK) -> Image.Image:
    """The mark on a brand ground (bone at 85 %), its bottom-right corner at (right, bottom);
    by default on a 64 px margin per 1600 of width. frame=(W, H) sizes it for a whole frame
    when img is part of one."""
    W, H = frame or img.size
    m = round(64 * img.width / 1600)
    T.paste_mark(img, img.width - m if right is None else right, img.height - m if bottom is None else bottom,
                 "r", h=frac * min(W, H))
    return img


def bug(img: Image.Image, color="auto", corner: str = "br", lift: float = 0.0) -> Image.Image:
    """The corner bug on bare footage or a still of it (35 %, white or black by the corner)."""
    T.paste_bug(img, colour=color, corner=corner, lift=lift)
    return img


def mark_still(img: Image.Image) -> Image.Image:
    """The corner bug on a footage still (compare images, frame grabs)."""
    return bug(img)


# ---- shared drawing for the media renderers ----
def boxes_on(img: Image.Image, boxes, cap: int = 50, s: float | None = None) -> Image.Image:
    """A detector's boxes (x1, y1, x2, y2, score) on footage: counted, one class, azure
    (fine.Overlay: 5 px per 1600 of width, ink outside, boxes behind closing at half stroke).
    s: the stroke scale, when the frame is shown at another size than its own (the
    published frame's width / 1600, times the frame's own width over the width shown)."""
    o = F.Overlay(img, s)
    for x1, y1, x2, y2, *_ in list(boxes)[:cap]:
        o.box((x1, y1, x2 - x1, y2 - y1), F.AZURE)
    return o.render()


def plate_size(parts, size: int) -> tuple[int, int]:
    """(w, h) of plate(): parts [(text, weight, color[, scale])]."""
    padx, pady, gap = round(size * 0.46), round(size * 0.40), size * 0.42
    big = max(p[3] if len(p) > 3 else 1.0 for p in parts)
    w = 2 * padx + sum(typo.width(p[0], p[1], round(size * (p[3] if len(p) > 3 else 1.0))) for p in parts) \
        + gap * (len(parts) - 1)
    return round(w), round(typo.CAP * size * big) + 2 * pady


def plate(d, x: float, y: float, parts, size: int, fill=None, frame=None) -> tuple[int, int]:
    """A label on footage or a panel: an opaque ink plate (fill) with bone text, its top-left
    at (x, y), capitals centered; parts as in plate_size(), or a plain string (SemiBold bone).
    frame=<color>: a 2 px frame (the alert chip: fill ALERT_FILL, frame ALERT). Returns (w, h)."""
    if isinstance(parts, str):
        parts = [(parts, "SemiBold", T.TEXT)]
    w, h = plate_size(parts, size)
    fw = max(1, round(size / 18)) if frame else 0
    d.rectangle((round(x), round(y), round(x) + w - 1, round(y) + h - 1), fill=fill or T.INK,
                outline=frame, width=fw)
    padx, pady, gap = round(size * 0.46), round(size * 0.40), size * 0.42
    base = y + h - pady
    cx = x + padx
    for p in parts:
        k = p[3] if len(p) > 3 else 1.0
        cx += typo.put(d, (cx, base), p[0], p[1], round(size * k), fill=p[2]) + gap
    return w, h
