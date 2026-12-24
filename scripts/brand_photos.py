"""Photos for the brand's covers (media/brand.json, ~/Projects/studio/brand/tools/render.py):
each function f(w, h) returns a frame cropped to w x h with its overlay drawn.

thumb   MOT20-05 frame 1601, the night square, with the density map over it (the frame the
        README's first comparison shows; the count is in results/media/explain-density.json)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import heat_overlay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
MOT20 = Path("~/Datasets/crowd-density/mot20/MOT20/train").expanduser()     # as in render_visuals.SEQS


def _cover(bgr: np.ndarray, w: int, h: int, fx: float, fy: float) -> Image.Image:
    """Scale to cover w x h, then crop around (fx, fy), shares of the frame."""
    H, W = bgr.shape[:2]
    k = max(w / W, h / H)
    im = cv2.resize(bgr, (max(w, round(W * k)), max(h, round(H * k))), interpolation=cv2.INTER_AREA)
    x = min(max(0, round(fx * im.shape[1] - w / 2)), im.shape[1] - w)
    y = min(max(0, round(fy * im.shape[0] - h / 2)), im.shape[0] - h)
    return Image.fromarray(cv2.cvtColor(im[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))


def thumb(w: int, h: int) -> Image.Image:
    bgr = cv2.imread(str(MOT20 / "MOT20-05" / "img1" / "001601.jpg"))
    dmap = np.load(EVAL / "maps" / "MOT20-05" / "001601.npy").astype(np.float32)
    heat_overlay(bgr, dmap, 0.25)
    return _cover(bgr, w, h, 0.62, 0.5)
