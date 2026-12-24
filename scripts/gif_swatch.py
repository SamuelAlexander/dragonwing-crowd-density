#!/usr/bin/env python3
"""A band of the brand's state, footage and accent colors, for a GIF's palette.

    python scripts/gif_swatch.py /tmp/crowd-swatch.png

scripts/media_render.sh stacks it under every frame the palette is built from, so the
palette keeps these colors exactly. Without it the walkway's amber came out cream and the
copper line salmon in images/hero.gif: the clip has few pixels of either.
"""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_mark import F, T  # noqa: E402

COLS = [T.WARN, T.ALERT, T.ALERT_FILL, T.OK, T.ACCENT, F.AQUA, F.AZURE, T.LAGOON,
        T.TEXT, T.TEXT_2, T.INK, T.PETROL]

img = Image.new("RGB", (len(COLS) * 60, 48))
for i, c in enumerate(COLS):
    img.paste(tuple(c), (i * 60, 0, i * 60 + 60, 48))
img.save(sys.argv[1])
