#!/usr/bin/env python3
"""The pipeline in four numbered panels, for the top of the README and in every post shape.

  1 Frame          the camera frame (MOT20-02, a station concourse filling up)
  2 Density map    what the model outputs: 120x68 cells, each a fraction of a person, on
                   panel 3's color scale and blur (one dot per person), without the photo;
                   the footnote splits the total into the zones and the rest
  3 Per zone       the map summed inside each zone
  4 Rule           the walkway count over time, its limit, and the rule's states as bands
                   behind it (amber "Climbing", red "Crowd alert")

Real time, every frame through the model (PyTorch reference on the Mac; the board runs
the same network on the NPU). The rule is warmed up on the saved 5-per-second maps from
the clip's start, so its state at the first rendered frame is the state the app had.

    python scripts/hero_pipeline.py --scene configs/mot20-02.yaml --start 18 --end 42 \\
        --out results/hero-pipeline.mp4 --shapes 4x3,16x9,4x5,9x16 --diagram-assets images/src/assets

4x3 (1440x1080, the README's) is a 2x2 grid of 4:3 crops; 16x9 a 2x2 grid of whole frames;
4x5 and 9x16 put panels 1 and 2 side by side over panel 3 (the whole frame) and panel 4, inside
the 9x16 safe zone. Shapes other than 4x3 go to media/hero-pipeline-<shape>.mp4.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Step 1 clones DM-Count into the repository folder; CKPT overrides the checkpoint.
CKPT_DEFAULT = os.environ.get("CKPT", str(Path(__file__).resolve().parents[1] / "DM-Count" / "pretrained_models" / "model_qnrf.pth"))
import mot  # noqa: E402
from brand_mark import F, T, plate, plate_size  # noqa: E402
from render import heat_alpha, heat_overlay, heat_rgb  # noqa: E402
from zones import Scene, SurgeRule  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G = 12
ASSET_SHAPE = "16x9"  # its panel 3 is the whole frame


def tiles_for(shape):
    """(W, H, [(x, y, w, h) for panels 1 to 4])."""
    if shape in ("4x3", "16x9"):
        W, H = (1440, 1080) if shape == "4x3" else (1920, 1080)
        pw, ph = (W - 3 * G) // 2, (H - 3 * G) // 2
        return W, H, [(G + (k % 2) * (pw + G), G + (k // 2) * (ph + G), pw, ph) for k in range(4)]
    if shape == "4x5":
        W, H, (x0, y0, x1, y1) = 1080, 1350, (G, G, 1080 - G, 1350 - G)
    else:                                          # 9x16: inside the platforms' safe zone
        W, H, (x0, y0, x1, y1) = 1080, 1920, (60, 220, 1080 - 140, 1920 - 440)
    cw = x1 - x0
    sw = (cw - G) // 2
    sh = round(sw * 3 / 4)
    fh = round(cw * 9 / 16)
    y2 = y0 + sh + G
    y3 = y2 + fh + G
    return W, H, [(x0, y0, sw, sh), (x0 + sw + G, y0, sw, sh), (x0, y2, cw, fh), (x0, y3, cw, y1 - y3)]
SEQ = Path("~/Datasets/crowd-density/mot20/MOT20/train/MOT20-02").expanduser()
CKPT = Path(CKPT_DEFAULT)
# Zones and the rule's state (brand v4): aqua while calm, amber while the rule counts toward an
# alert (climbing at half the surge rate, or over the limit for less than hold_s), red while an
# alert the app raised is on. Amber starts below the limit, so its word is "Climbing".
STATE_RGB = {"ok": F.AQUA, "rising": T.WARN, "high": T.ALERT, "surge": T.ALERT}
ALERTS = ("high", "surge")
STATE_WORD = {"ok": "Calm", "rising": "Climbing", "high": "Over limit", "surge": "Filling fast"}


def f(weight, size):
    return ImageFont.truetype(T.FONT[weight], size)


class Crop:
    """A fixed window of the frame with the panel's aspect (the whole width when the panel is
    as wide as the frame), scaled to the panel."""

    def __init__(self, fw, fh, x0, pw, ph):
        self.cw, self.fh, self.pw, self.ph = min(fw, round(fh * pw / ph)), fh, pw, ph
        self.x0 = min(x0, fw - self.cw)
        self.s = pw / self.cw

    def img(self, frame):
        c = frame[:, self.x0:self.x0 + self.cw]
        return cv2.resize(c, (self.pw, round(self.fh * self.s)), interpolation=cv2.INTER_AREA)[:self.ph]

    def pt(self, x, y, fw, fh):
        return int((x * fw - self.x0) * self.s), int(y * fh * self.s)


TAG = 28            # the panels' name plates and footnotes, px
CHIP = round(26 * F.HEAD / F.LABEL)  # the alert chip: headline size (36 over the 24 label), against the 26 px plates


def number_tag(dr, n, text):
    """The panel's name, top left: an ink plate, its number in secondary text."""
    plate(dr, 0, 0, [(str(n), "ExtraBold", T.TEXT_2), (text, "Bold", T.TEXT)], TAG)


def foot(dr, PW, PH, text, color=T.TEXT, lift=0):
    """A footnote plate at the panel's bottom right; lift: plates stacked above it."""
    w, h = plate_size([(text, "SemiBold", color)], 24)
    plate(dr, PW - w, PH - h * (lift + 1) - 2 * lift, [(text, "SemiBold", color)], 24)


def panel_map(dmap, heat_max):
    """The model's cells on black, colored exactly as panel 3's overlay colors them (same
    1-cell blur, scale and opacity), so a person is one dot in both panels."""
    d = cv2.GaussianBlur(dmap.astype(np.float32), (0, 0), 1.0)
    v = np.clip(d / heat_max, 0, 1)
    a = heat_alpha(v)[..., None]
    return (np.array(T.bgr(T.INK), np.float32) * (1 - a) + heat_rgb(v) * a).astype(np.uint8)


class Ema:
    """The rule's smoothing (zones.SurgeRule), for the whole-frame total. It is linear, so
    the smoothed total minus the smoothed zone counts is the smoothed count outside them."""
    def __init__(self, smooth_s):
        self.s, self.t, self.v = smooth_s, None, None

    def update(self, t, x):
        dt = 0.0 if self.t is None else max(0.0, t - self.t)
        self.t = t
        a = 1.0 if dt == 0 else 1.0 - np.exp(-dt / max(self.s, 1e-6))
        self.v = x if self.v is None else self.v + a * (x - self.v)
        return self.v


# The rule's states on the chart (brand round 5): a band behind the line over the plot's height,
# amber while the rule counts toward an alert, red while the alert is on, each with its word. The
# app's one alert escalates from "filling fast" to "over limit" without ending, so both are one red
# band with one word; the tag above the chart says which reason holds now.
BAND = {"rising": ("warn", "Climbing"), "surge": ("alert", "Crowd alert"), "high": ("alert", "Crowd alert")}
BAND_WORD = 24      # px, Bold, on an ink plate


def band_runs(state_hist):
    """[(t0, t1, kind, word)]: the state history joined into bands; a band runs to the next one's
    start, so two touching bands leave no gap."""
    rs = []
    for k, (t0, t1, st) in enumerate(state_hist):
        nxt = state_hist[k + 1][0] if k + 1 < len(state_hist) else t1
        if st not in BAND:
            continue
        kind, word = BAND[st]
        if rs and rs[-1][2] == kind and rs[-1][3] == word and abs(rs[-1][1] - t0) < 0.5:
            rs[-1][1] = nxt
        else:
            rs.append([t0, nxt, kind, word])
    return rs


def chart(im, PW, PH, hist, limit, t_now, t_end, state_hist):
    """Panel 4: the walkway count so far, drawn with PIL in panel coordinates, the rule's state
    periods as bands behind it."""
    x0, x1, y0, y1 = 70, PW - 24, 80 if PH < 450 else 90, PH - (50 if PH < 450 else 80)
    ymax = 100
    X = lambda t: x0 + (x1 - x0) * t / t_end  # noqa: E731
    Y = lambda c: y1 - (y1 - y0) * min(c, ymax) / ymax  # noqa: E731
    runs = band_runs(state_hist)
    if runs:                                                         # tints first, under the grid and the line
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        for t0, t1, kind, _ in runs:
            ld.rectangle([round(X(t0)), y0, max(round(X(t0)) + 1, round(X(t1))), y1],
                         fill=(*T.STATE[kind], round(255 * T.BAND_ALPHA[kind])))
        base = im.convert("RGBA")
        base.alpha_composite(layer)
        im.paste(base.convert("RGB"))
    dr = ImageDraw.Draw(im)
    fl = f("SemiBold", 20)
    for c in (0, 25, 50, 75, 100):
        dr.line([x0, Y(c), x1, Y(c)], fill=T.LINE, width=1)
        dr.text((x0 - 10, Y(c)), str(c), font=fl, fill=T.TEXT_2, anchor="rm")
    for s in range(0, int(t_end) + 1, 20):
        dr.text((X(s), y1 + 12), f"{s} s", font=fl, fill=T.TEXT_2, anchor="mt")
    for xx in range(round(x0), round(x1), 16):                       # the limit, dashed haze
        dr.line([xx, Y(limit), min(xx + 9, x1), Y(limit)], fill=T.HAZE, width=2)
    dr.text((x0 + 6, Y(limit) - 6), f"limit {limit:.0f}", font=fl, fill=T.TEXT_2, anchor="lb")
    for t0, t1, kind, _ in runs:                                     # each band's solid cap on its top edge
        dr.rectangle([round(X(t0)), y0 - 6, max(round(X(t0)) + 1, round(X(t1))), y0 - 1], fill=T.STATE[kind])
    pts = [(X(t), Y(c)) for t, c in hist]
    if len(pts) > 1:
        dr.line(pts, fill=T.ACCENT, width=4, joint="curve")
    dr.line([X(t_now), y0, X(t_now), y1], fill=T.HAZE, width=1)
    placed = []                                                      # the words, at each band's start, a row lower if they'd touch
    for t0, t1, kind, word in runs:
        parts = [(word, "Bold", T.STATE[kind])]
        w, h = plate_size(parts, BAND_WORD)
        x, y = round(X(t0)) + 4, y0 + 8
        x = min(x, x1 - w)
        while any(x < px + pw + 6 and x + w + 6 > px and y < py + ph + 4 and y + h + 4 > py
                  for px, py, pw, ph in placed):
            y += h + 6
        plate(dr, x, y, parts, BAND_WORD)
        placed.append((x, y, w, h))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", default="configs/mot20-02.yaml")
    ap.add_argument("--clip-start", type=float, default=40,
                    help="seconds into MOT20-02 where the scene clip starts (the camera "
                         "tilts before that); times below count from here")
    ap.add_argument("--start", type=float, default=18, help="clip time, s")
    ap.add_argument("--end", type=float, default=42, help="clip time, s")
    ap.add_argument("--x0", type=int, default=60, help="left edge of the 4:3 crop, px")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hero-pipeline.mp4")
    ap.add_argument("--shapes", default="4x3", help="any of 4x3,16x9,4x5,9x16")
    ap.add_argument("--diagram-assets", type=Path, default=None,
                    help="also save the strip's moment, panels 1 to 3 of the 16x9 layout without their "
                         "number tags, here (images/src/assets: the how-it-works diagram's photos)")
    a = ap.parse_args()
    if a.diagram_assets:
        a.diagram_assets.mkdir(parents=True, exist_ok=True)

    from eval_counts import TorchCounter, frame_rgb01
    scene = Scene.load(a.scene)
    zone = scene.zones[0]
    seq = mot.load(SEQ)
    rule = SurgeRule(scene)
    total = Ema(scene.smooth_s)
    warm = ROOT / "results" / "eval" / "maps" / "MOT20-02-5fps"
    hist, states = [], []

    def track(t):
        st = rule.st[zone.name]
        hist.append((t, st.count))
        if states and states[-1][2] == st.state:
            states[-1][1] = t
        else:
            states.append([t, t, st.state])

    c0 = a.clip_start
    f_clip = int(c0 * seq.fps) + 1
    f_start, f_end = int((c0 + a.start) * seq.fps) + 1, int((c0 + a.end) * seq.fps)
    for fr in range(f_clip, f_start, 5):
        wmap = np.load(warm / f"{fr:06d}.npy").astype(np.float32)
        rule.update((fr - 1) / seq.fps - c0, wmap)
        total.update((fr - 1) / seq.fps - c0, float(wmap.sum()))
        track((fr - 1) / seq.fps - c0)

    cache = ROOT / "results" / "eval" / "maps" / "MOT20-02-hero"
    cache.mkdir(parents=True, exist_ok=True)
    net = None
    from render_media import Shape, Writer, background, end_card, mark
    shapes = a.shapes.split(",")
    layouts = {sh: tiles_for(sh) for sh in shapes}
    crops = {sh: [Crop(seq.width, seq.height, a.x0, w, h) for (_, _, w, h) in layouts[sh][2][:3]]
             for sh in shapes}
    outs = {sh: a.out if sh == "4x3" else ROOT / "media" / f"hero-pipeline-{sh}.mp4" for sh in shapes}
    writers = {sh: Writer(outs[sh], seq.fps, *layouts[sh][:2]) for sh in shapes}
    n_frames = f_end - f_start + 1
    last_alert = (n_frames - 1) * 3 // 4
    still = ROOT / "images" / "pipeline-strip.jpg"
    panels = [["frame_png", "mot20_frame", "clip_t", "total", *[z.name for z in scene.zones],
               "outside", "walkway_state"]]
    for i, fr in enumerate(range(f_start, f_end + 1)):
        t = (fr - 1) / seq.fps - c0
        p = cache / f"{fr:06d}.npy"
        if p.exists():
            dmap = np.load(p).astype(np.float32)
        else:
            net = net or TorchCounter(str(CKPT))
            dmap = net(frame_rgb01(seq.frame_path(fr), 960, 544))
            np.save(p, dmap.astype(np.float16))
        rule.update(t, dmap)
        tot = total.update(t, float(dmap.sum()))
        track(t)
        snap = rule.snapshot()
        bgr = cv2.imread(str(seq.frame_path(fr)))
        shown = [round(snap[z.name]["count"]) for z in scene.zones]
        panels.append([i, fr, f"{t:.2f}", round(tot), *shown, round(tot) - sum(shown),
                       snap[zone.name]["state"]])
        full_map = cv2.resize(panel_map(dmap, scene.heat_max), (seq.width, seq.height),
                              interpolation=cv2.INTER_NEAREST)
        heat = bgr.copy()
        heat_overlay(heat, dmap, scene.heat_max)

        for sh in shapes:
            W, H, tl = layouts[sh]
            c1, c2, c3 = crops[sh]
            p1, p2, p3 = c1.img(bgr), c2.img(full_map), c3.img(heat)
            o = F.Overlay(Image.fromarray(cv2.cvtColor(p3, cv2.COLOR_BGR2RGB)), s=W / 1600)  # zones: band, fading tint
            for z in scene.zones:
                o.zone([c3.pt(x, y, seq.width, seq.height) for x, y in z.polygon], STATE_RGB[snap[z.name]["state"]])
            p3 = cv2.cvtColor(np.asarray(o.render()), cv2.COLOR_RGB2BGR)
            canvas = Image.fromarray(background(W, H))
            for k, tile in enumerate([p1, p2, p3, None]):
                x, y, PW, PH = tl[k]
                im = canvas.crop((x, y, x + PW, y + PH)) if tile is None else \
                    Image.fromarray(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
                dr = ImageDraw.Draw(im)
                keep = sh == ASSET_SHAPE and i == last_alert and a.diagram_assets
                if keep and k < 2:                  # the how-it-works diagram's photos, before any label
                    im.save(a.diagram_assets / ("frame.jpg", "density-map.jpg")[k], quality=90)
                if k == 0:
                    number_tag(dr, 1, "Frame")
                elif k == 1:
                    number_tag(dr, 2, "Density map")
                    foot(dr, PW, PH, f"cells add up to {round(tot)} people", lift=1)
                    foot(dr, PW, PH, f"{' + '.join(map(str, shown))} in the zones, "
                                     f"{round(tot) - sum(shown)} outside", color=T.TEXT_2)
                elif k == 2:
                    by = PH - 16                        # plates stack up from the panel's foot, walkway first
                    for z in scene.zones:
                        zx, zy = c3.pt(min(q[0] for q in z.polygon), max(q[1] for q in z.polygon),
                                       seq.width, seq.height)
                        st_ = snap[z.name]
                        if st_["state"] in ALERTS:      # the frame's one alert: a solid chip at headline size
                            size = CHIP
                            parts, fill, frame = [(z.label, "Bold", T.TEXT), (f"{st_['count']:.0f}", "Bold", T.TEXT, 1.25)], \
                                T.ALERT_FILL, T.ALERT
                        else:                           # an ink plate; the figure amber while the rule counts
                            size = 26
                            parts, fill, frame = [(z.label, "SemiBold", T.TEXT), (
                                f"{st_['count']:.0f}", "Bold", T.WARN if st_["state"] == "rising" else T.TEXT)], None, None
                        tw, th = plate_size(parts, size)
                        bx = min(max(zx + 20, 8), PW - tw - 8)
                        by -= th
                        plate(dr, bx, by, parts, size, fill=fill, frame=frame)
                        by -= 10
                    if keep:
                        im.save(a.diagram_assets / "zones.jpg", quality=90)
                    number_tag(dr, 3, "People per zone")
                else:
                    number_tag(dr, 4, "Rule")
                    chart(im, PW, PH, hist, zone.limit, t, seq.length / seq.fps - c0, states)
                    dr = ImageDraw.Draw(im)
                    st = snap[zone.name]["state"]           # the state in its color as text on ink
                    parts = [(f"{zone.label}:", "SemiBold", T.TEXT),
                             (STATE_WORD[st], "Bold", T.TEXT if st == "ok" else STATE_RGB[st])]
                    plate(dr, PW - plate_size(parts, TAG)[0], 0, parts, TAG)
                canvas.paste(im, (x, y))
            mark(canvas, Shape(sh))
            if sh == "4x3" and i == last_alert:
                canvas.save(still, quality=88)
            writers[sh].add(canvas)
        if i % 100 == 0:
            print(f"frame {fr} t={t:.1f} walkway {snap[zone.name]}", flush=True)
    for sh, w in writers.items():
        card = end_card(Shape(sh), "Count the people a detector can't see",
                        "A density map on the Qualcomm IQ-9075's NPU")
        if card:
            w.add(card, repeat=50)
        w.close()
    # The numbers each frame shows, so the README's figures trace to a file: the strip is
    # frame_png == last_alert, the README GIF is the 4x3 MP4 from 6 s for 10 s.
    import csv
    pdir = ROOT / "results" / "hero"
    pdir.mkdir(parents=True, exist_ok=True)
    with (pdir / "panels.csv").open("w", newline="") as fh:
        csv.writer(fh).writerows(panels)
    if "4x3" in shapes:
        (pdir / "strip.txt").write_text(f"images/pipeline-strip.jpg is frame_png {last_alert}\n")
    print(*(os.path.relpath(p, ROOT) for p in [*outs.values(), still]))


if __name__ == "__main__":
    main()
