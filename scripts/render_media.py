#!/usr/bin/env python3
"""Video clips for the guide's video and README, from the dense runs of scripts/media_runs.sh,
in every shape a post needs.

    python scripts/render_media.py race --name MOT20-03-every4 --seq MOT20-03 \\
        --title "Stadium exit" --speed 4 --out media/race-mot20-03.mp4 --shapes 16x9,4x3,4x5,9x16
    python scripts/render_media.py explain --name MOT20-05-1601 --seq MOT20-05 --frame 1601 \\
        --out media/explain-density.mp4 --shapes 16x9,4x3,4x5,9x16
    python scripts/render_media.py stock --video <stock>/pexels_37439460.mp4 --title "Station plaza" \\
        --out media/scene-plaza.mp4 --shapes 16x9,4x3,4x5

race     the same frames twice, YOLOX boxes and the density map, with both counts and the
         annotated count drawn as lines over time underneath
explain  one frame, step by step: the frame, its density map, one head's cells adding up to
         about one person, then every cell added row by row into the count
stock    a stock clip (no annotations): both counts over time; the models run once and their
         outputs are cached under results/eval/{maps,boxes}/stock-<clip>

Shapes: 16x9 1920x1080 for YouTube, 4x3 1440x1080 for the README, 4x5
1080x1350 for feeds, 9x16 1080x1920 for Reels and Shorts with everything inside the safe
zone (220 px clear at the top, 440 at the bottom, 60 left, 140 right). Each shape is laid out
again (side by side in landscape, stacked in portrait), never letterboxed or center-cropped.
The 16x9 file keeps the --out name; the others get -4x3, -4x5, -9x16 before the suffix.

Every number drawn comes from results/media/<name>_{density,yolox}.csv and the saved maps;
each clip also writes results/media/<clip>.json with the numbers it showed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand_mark import T, background, boxes_on, mark_ground, plate, plate_size  # noqa: E402
from render import heat_overlay, heat_rgb  # noqa: E402
from render_visuals import load_seq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
MEDIA_RES = ROOT / "results" / "media"
FFMPEG = os.environ.get("FFMPEG", "/opt/homebrew/bin/ffmpeg")
THREADS = os.environ.get("THREADS", "4")       # x264 threads: an even, gentle load beside other jobs
# Series colors on the brand surface (T.SERIES order): the density map is what the clips are
# about, so it leads in copper; the annotated count in bone; detection in lagoon.
DENSITY, ANNOTATED, DETECTION = T.ACCENT, T.TEXT, T.LAGOON
SHAPES = {"16x9": (1920, 1080), "4x3": (1440, 1080), "4x5": (1080, 1350), "9x16": (1080, 1920)}
SAFE_9x16 = (60, 220, 1080 - 140, 1920 - 440)   # x0, y0, x1, y1 kept clear of platform UI


class Shape:
    def __init__(self, name: str):
        self.name = name
        self.W, self.H = SHAPES[name]
        self.portrait = self.H > self.W
        m = 32
        self.box = SAFE_9x16 if name == "9x16" else (m, 28, self.W - m, self.H - 28)
        self.u = 1.1 if self.portrait else 1.0

    def px(self, v: float) -> int:
        return int(round(v * self.u))

    def out(self, base: Path) -> Path:
        return base if self.name == "16x9" else base.with_name(f"{base.stem}-{self.name}{base.suffix}")


def mark(img: Image.Image, sh: "Shape") -> Image.Image:
    """The mark on every composed frame, README heroes included: bone at
    85 % on the brand ground, its bottom-right corner on the layout's box (inside the safe
    zone on 9:16), 3.5 % of the frame's short side."""
    x0, y0, x1, y1 = sh.box
    return mark_ground(img, right=x1, bottom=y1, frame=(sh.W, sh.H))


CARDS = ROOT / "media" / "cards"


def end_card(sh: "Shape", title: str = "", line: str = "") -> Image.Image | None:
    """2 s at the end of the 4:5 and 9:16 cuts: the title card rendered by the brand's
    render.py from media/brand.json (media/cards/end-<shape>.png), with its mark."""
    if sh.name not in ("4x5", "9x16"):
        return None
    p = CARDS / f"end-{sh.name}.png"
    if not p.exists():
        raise SystemExit(f"{os.path.relpath(p, ROOT)} missing: run ~/Projects/studio/brand/tools/render.py media/brand.json")
    return Image.open(p).convert("RGB")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(T.FONT[weight], size)


def tag(dr, x, y, parts, size=28):
    """A label on a footage panel: an ink plate with bone text (brand_mark.plate)."""
    return plate(dr, x, y, parts, size)


class Writer:
    """Raw RGB frames into ffmpeg (H.264, yuv420p), at `fps`, written at 25 FPS."""

    def __init__(self, out: Path, fps: float, w: int, h: int):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(
            [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-framerate", str(fps), "-i", "-", "-vf", "fps=25", "-c:v", "libx264", "-crf", "18",
             "-preset", "medium", "-threads", THREADS, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
            stdin=subprocess.PIPE)
        self.out, self.n = out, 0

    def add(self, img: Image.Image, repeat: int = 1) -> None:
        b = img.convert("RGB").tobytes()
        for _ in range(repeat):
            self.p.stdin.write(b)
            self.n += 1

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()
        print(os.path.relpath(self.out, ROOT), f"{self.n} frames in", flush=True)


def read_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def clock(s: float) -> str:
    return f"{int(s // 60)}:{int(s % 60):02d}"


def header(dr, sh: Shape, title: str, sub: str, right: str) -> int:
    """Title, subtitle and a right-hand note; returns the header's height."""
    x0, y0, x1, _ = sh.box
    ft, fs = font("ExtraBold", sh.px(40)), font("SemiBold", sh.px(26))
    dr.text((x0, y0), title, font=ft, fill=T.TEXT)    # bone title, secondary sub line and note
    rw = dr.textlength(right, font=fs)
    if sh.portrait:                      # two lines: title and note, then the subtitle
        dr.text((x1 - rw, y0 + sh.px(10)), right, font=fs, fill=T.TEXT_2)
        dr.text((x0, y0 + sh.px(56)), sub, font=fs, fill=T.TEXT_2)
        return sh.px(108)
    tw = dr.textlength(title, font=ft)
    dr.text((x0 + tw + 24, y0 + 12), sub, font=fs, fill=T.TEXT_2)
    dr.text((x1 - rw, y0 + 10), right, font=fs, fill=T.TEXT_2)
    return sh.px(76)


# ----------------------------------------------------------------------------- race
def nice_max(v: float) -> tuple[float, list[float]]:
    """A y-axis top a little above v, on a half tick, and round ticks under it."""
    import math
    for step in (10, 20, 50, 100, 200, 500):
        if v * 1.1 <= step * 3.5:
            top = math.ceil(v * 1.1 / (step / 2)) * step / 2
            return top, [k * step for k in range(int(top // step) + 1)]
    return v * 1.1, [0]


def panel_layout(sh: Shape, src_wh, top: int, chart_min: int, gap: int):
    """Two panels side by side or stacked, whichever is bigger in the space left above the chart.
    Returns (pw, ph, [(x, y), (x, y)], bottom)."""
    sw, shh = src_wh
    x0, y0, x1, y1 = sh.box
    cw, avail = x1 - x0, y1 - top - chart_min
    best = None
    for stacked in (False, True):
        pw = cw if stacked else (cw - gap) // 2
        ph = round(pw * shh / sw)
        need = 2 * ph + gap if stacked else ph
        if need > avail:
            ph = (avail - gap) // 2 if stacked else avail
            pw = round(ph * sw / shh)
        if best is None or pw * ph > best[0] * best[1]:
            best = (pw, ph, stacked)
    pw, ph, stacked = best
    if stacked:
        x = x0 + (cw - pw) // 2
        pos = [(x, top), (x, top + ph + gap)]
        return pw, ph, pos, top + 2 * ph + gap
    x = x0 + (cw - 2 * pw - gap) // 2
    return pw, ph, [(x, top), (x + pw + gap, top)], top + ph


def two_panel_clip(sh: Shape, out: Path, title: str, subtitle: str, speed: int, fps_in: float,
                   t: np.ndarray, clocks: list[float], get, lines: list, heat_max: float,
                   src_wh: tuple[int, int], cap: bool = True) -> None:
    """get(i) -> (bgr, boxes, dmap). lines: (name, values, color)."""
    sw, shh = src_wh
    W, H = sh.W, sh.H
    bx0, by0, bx1, by1 = sh.box
    gap = sh.px(24)
    hh = sh.px(108) if sh.portrait else sh.px(76)
    split = sh.portrait            # one frame, boxes on its left half and the map on its right
    if split:
        cw = bx1 - bx0
        pw, ph = cw, round(cw * shh / sw)
        if ph > (by1 - by0) // 2:
            ph = (by1 - by0) // 2
            pw = round(ph * sw / shh)
        pos = [(bx0 + (cw - pw) // 2, by0 + hh)]
        stat_y = pos[0][1] + ph + sh.px(22)
        pbottom = stat_y + sh.px(118)
    else:
        chart_min = round((by1 - by0) * 0.30)
        pw, ph, pos, pbottom = panel_layout(sh, src_wh, by0 + hh, chart_min, gap)
    cy0, cy1 = pbottom + sh.px(84), by1 - sh.px(40)
    cx0, cx1 = bx0 + sh.px(88), bx1 - sh.px(230)
    ymax, ticks = nice_max(max(float(np.max(v)) for _, v, _ in lines))
    tmax = max(float(t[-1]), 1e-6)

    def X(tt):
        return cx0 + (cx1 - cx0) * tt / tmax

    def Y(v):
        return cy1 - (cy1 - cy0) * min(v, ymax) / ymax

    wr = Writer(out, fps_in, W, H)
    drawn: dict = {}
    clean = Image.fromarray(background(W, H))
    names = {n: v for n, v, _ in lines}
    f_ax, f_lab, tsz = font("SemiBold", sh.px(20)), font("Bold", sh.px(24)), sh.px(28 if pw > 700 else 24)
    for i in range(len(t)):
        bgr, boxes, dmap = get(i)
        if i not in drawn:              # the frame's overlays once, for every shape
            right = bgr.copy()
            heat_overlay(right, dmap, heat_max)
            left = boxes_on(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), boxes,
                            s=W / 1600 * sw / pw)      # 5 px per 1600 of the published frame
            drawn.clear()
            drawn[i] = (cv2.cvtColor(np.asarray(left), cv2.COLOR_RGB2BGR), right)
        left, right = drawn[i]
        canvas = background(W, H)
        if split:
            x, y = pos[0]
            L = cv2.resize(left, (pw, ph), interpolation=cv2.INTER_AREA)
            R = cv2.resize(right, (pw, ph), interpolation=cv2.INTER_AREA)
            half = pw // 2
            L[:, half:] = R[:, half:]
            canvas[y:y + ph, x:x + pw] = cv2.cvtColor(L, cv2.COLOR_BGR2RGB)
            canvas[y:y + ph, x + half - 1:x + half + 1] = T.TEXT
        else:
            for (x, y), im in zip(pos, (left, right)):
                canvas[y:y + ph, x:x + pw] = cv2.cvtColor(
                    cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        img = Image.fromarray(canvas)
        dr = ImageDraw.Draw(img)
        header(dr, sh, title, subtitle, (f"{speed}x speed   " if speed != 1 else "") + clock(clocks[i]))
        if split:
            x, y = pos[0]
            ts = sh.px(24)
            tag(dr, x + 12, y + 12, "Boxes (YOLOX)", ts)
            tag(dr, x + pw - 12 - plate_size([("Density map", "SemiBold", T.TEXT)], ts)[0], y + 12, "Density map", ts)
            stats = [("Detection", names["Detection"][i], DETECTION), ("Density", names["Density"][i], DENSITY)]
            if "Annotated" in names:
                stats.append(("Annotated", names["Annotated"][i], ANNOTATED))
            colw = (bx1 - bx0) // len(stats)
            for k, (n, v, col) in enumerate(stats):
                sx_ = bx0 + k * colw
                dr.text((sx_, stat_y), n, font=font("SemiBold", sh.px(22)), fill=T.TEXT_2)
                dr.text((sx_, stat_y + sh.px(26)), f"{v:.0f}", font=font("ExtraBold", sh.px(64)), fill=col)
        else:
            for (px_, py_), name, v in ((pos[0], "Detection (YOLOX)", names["Detection"][i]),
                                        (pos[1], "Density map (DM-Count)", names["Density"][i])):
                tag(dr, px_ + 14, py_ + 14, [(name, "SemiBold", T.TEXT), (f"{v:.0f}", "Bold", T.TEXT, 1.25),
                                             ("people", "SemiBold", T.TEXT)], tsz)
        for v in ticks:
            dr.line([(cx0, Y(v)), (cx1, Y(v))], fill=T.LINE, width=1)
            s = f"{v:g}"
            dr.text((cx0 - 14 - dr.textlength(s, font=f_ax), Y(v) - 12), s, font=f_ax, fill=T.TEXT_2)
        step = 20 if tmax > 40 else (5 if tmax > 12 else 2)
        if (cx1 - cx0) / (tmax / step) < sh.px(70):
            step *= 2
        for s in np.arange(0, tmax + 1e-6, step):
            lab = f"{s:.0f} s"
            dr.text((X(s) - dr.textlength(lab, font=f_ax) / 2, cy1 + 10), lab, font=f_ax, fill=T.TEXT_2)
        show_cap = cap and 50 < ymax
        head = "People counted" + (", and annotated" if "Annotated" in names else "")
        note = "dashed: IMSDK's cap of 50 boxes" if show_cap else ""
        if note and dr.textlength(f"{head}   ({note})", font=f_ax) <= bx1 - cx0:
            head, note = f"{head}   ({note})", ""
        dr.text((cx0, cy0 - sh.px(note and 62 or 36)), head, font=f_ax, fill=T.TEXT_2)
        if note:
            dr.text((cx0, cy0 - sh.px(36)), f"({note})", font=f_ax, fill=T.TEXT_2)
        if show_cap:
            for xx in range(cx0, cx1, 18):                   # IMSDK's box cap, dashed
                dr.line([(xx, Y(50)), (min(xx + 9, cx1), Y(50))], fill=T.HAZE, width=2)
            s = "cap 50"                                  # named at the axis, clear of the data
            dr.text((cx0 - 14 - dr.textlength(s, font=f_ax), Y(50) - 12), s, font=f_ax, fill=T.TEXT_2)
        for _, v, col in lines:
            pts = [(X(t[j]), Y(v[j])) for j in range(i + 1)]
            if len(pts) > 1:
                dr.line(pts, fill=col, width=4, joint="curve")
            dr.ellipse([pts[-1][0] - 6, pts[-1][1] - 6, pts[-1][0] + 6, pts[-1][1] + 6], fill=col)
        labs = sorted((Y(v[i]), f"{n} {v[i]:.0f}", col) for n, v, col in lines)
        ys: list[float] = []
        for yy, _, _ in labs:
            ys.append(max(yy, ys[-1] + sh.px(30)) if ys else yy)
        for (_, s, col), yy in zip(labs, ys):          # each line named at its head, in its color, the
            lx = X(t[i]) + 16                          # lines behind it cleared back to the ground
            box = tuple(round(v) for v in (lx - 6, yy - 16, lx + dr.textlength(s, font=f_lab) + 6, yy + 14))
            img.paste(clean.crop(box), box[:2])
            dr.text((lx, yy - 14), s, font=f_lab, fill=col)
        wr.add(mark(img, sh))
    wr.add(img, repeat=round(fps_in * 2))  # hold the last frame 2 s
    card = end_card(sh)
    if card:
        wr.add(card, repeat=round(fps_in * 2))
    wr.close()


def race(a, shapes) -> None:
    seq = load_seq(a.seq)
    den, det = read_rows(MEDIA_RES / f"{a.name}_density.csv"), read_rows(MEDIA_RES / f"{a.name}_yolox.csv")
    frames = [int(r["frame"]) for r in den]
    t = np.array([(f - frames[0]) / seq.fps for f in frames])
    gt = np.array([float(r["gt_all"]) for r in den])
    dc = np.array([float(r["count"]) for r in den])
    yc = np.array([float(r["count"]) for r in det])
    step = frames[1] - frames[0]

    def get(i):
        fr = frames[i]
        return (cv2.imread(str(seq.frame_path(fr))),
                json.loads((EVAL / "boxes" / a.name / f"{fr:06d}.json").read_text()),
                np.load(EVAL / "maps" / a.name / f"{fr:06d}.npy").astype(np.float32))
    lines = [("Annotated", gt, ANNOTATED), ("Density", dc, DENSITY), ("Detection", yc, DETECTION)]
    for sh in shapes:
        sub = f"{a.seq}, people annotated in every frame" if not sh.portrait else f"{a.seq}, every person annotated"
        two_panel_clip(sh, sh.out(Path(a.out)), a.title, sub, a.speed, seq.fps * a.speed / step, t,
                       [(f - 1) / seq.fps for f in frames], get, lines, a.heat_max, (seq.width, seq.height))
    summary = {"seq": a.seq, "frames": [frames[0], frames[-1]], "step": step, "speed": a.speed,
               "annotated": [int(gt.min()), int(gt.max())],
               "density_mae": round(float(np.abs(dc - gt).mean()), 2),
               "detection_mae": round(float(np.abs(yc - gt).mean()), 2),
               "detection_at_cap": int((yc >= 50).sum()), "n": len(frames),
               "command": " ".join(sys.argv[1:])}
    (MEDIA_RES / f"{Path(a.out).stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def stock(a, shapes) -> None:
    """A stock clip (no ground truth): both counts on every `--every`th frame, in real time.
    The models run once; their maps and boxes are cached for the other shapes."""
    stem = Path(a.out).stem
    mdir, bdir = EVAL / "maps" / f"stock-{stem}", EVAL / "boxes" / f"stock-{stem}"
    rows = MEDIA_RES / f"{stem}.csv"
    cap = cv2.VideoCapture(str(Path(a.video).expanduser()))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cached = rows.exists() and mdir.exists()
    model = yolo = None
    if not cached:
        from detect_counts import YoloX
        from eval_counts import TorchCounter
        from render_visuals import CKPT_DEFAULT
        model = TorchCounter(CKPT_DEFAULT)
        yolo = YoloX(str(ROOT / "models" / "yolox_w8a8" / "yolox.tflite"))
        mdir.mkdir(parents=True, exist_ok=True)
        bdir.mkdir(parents=True, exist_ok=True)
    frames, n = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if n % a.every == 0:
            if bgr.shape[0] > 1080:
                bgr = cv2.resize(bgr, (round(bgr.shape[1] * 1080 / bgr.shape[0]), 1080),
                                 interpolation=cv2.INTER_AREA)
            if cached:
                dmap = np.load(mdir / f"{n:06d}.npy").astype(np.float32)
                boxes = json.loads((bdir / f"{n:06d}.json").read_text())
            else:
                x = cv2.cvtColor(cv2.resize(bgr, (960, 544), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                dmap = model(x.astype(np.float32) / 255)
                boxes = [list(map(float, b)) for b in yolo(bgr, 0.30)[:50]]
                np.save(mdir / f"{n:06d}.npy", dmap.astype(np.float32))
                (bdir / f"{n:06d}.json").write_text(json.dumps(boxes))
            frames.append((n, bgr, boxes, dmap))
        n += 1
    t = np.array([f[0] / fps for f in frames])
    dc = np.array([float(f[3].sum()) for f in frames])
    yc = np.array([float(len(f[2])) for f in frames])
    with open(rows, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "density", "yolox"])
        for (fr, *_), tt, d, y in zip(frames, t, dc, yc):
            w.writerow([fr, f"{tt:.3f}", f"{d:.2f}", int(y)])
    h, w_ = frames[0][1].shape[:2]
    lines = [("Density", dc, DENSITY), ("Detection", yc, DETECTION)]
    for sh in shapes:
        two_panel_clip(sh, sh.out(Path(a.out)), a.title, a.subtitle, 1, fps / a.every, t, list(t),
                       lambda i: frames[i][1:], lines, a.heat_max, (w_, h), cap=a.cap)
    summary = {"video": Path(a.video).name, "every": a.every, "frames": len(frames),
               "density": [round(float(dc.min()), 1), round(float(dc.max()), 1), round(float(dc.mean()), 1)],
               "yolox": [int(yc.min()), int(yc.max()), round(float(yc.mean()), 1)],
               "heat_max": a.heat_max, "command": " ".join(sys.argv[1:]).replace(str(Path.home()), "~")}
    (MEDIA_RES / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


# ----------------------------------------------------------------------------- explain
def pick_head(seq, fr: int, dmap: np.ndarray, k: int = 5):
    """The annotated head farthest from any other (in map cells), with its k x k window
    centered on the map's peak within one cell of the head. The sum is whatever it is."""
    heads = seq.heads(fr)
    gh, gw = dmap.shape
    cells = np.c_[heads[:, 0] / seq.width * gw, heads[:, 1] / seq.height * gh]
    r = k // 2
    best = None
    for j, (cx, cy) in enumerate(cells):
        ix, iy = int(cx), int(cy)
        if not (r + 1 <= ix < gw - r - 1 and r + 1 <= iy < gh - r - 1):
            continue
        others = np.delete(cells, j, axis=0)
        near = float(np.min(np.hypot(*(others - cells[j]).T))) if len(others) else 99.0
        if best is None or near > best[3]:
            nb = dmap[iy - 1:iy + 2, ix - 1:ix + 2]
            dy, dx = np.unravel_index(int(np.argmax(nb)), nb.shape)
            px, py = ix + dx - 1, iy + dy - 1
            best = (px, py, float(dmap[py - r:py + r + 1, px - r:px + r + 1].sum()), near)
    return best


def explain_clip(sh: Shape, out: Path, a, seq, bgr, dmap, gt, head) -> None:
    fr = a.frame
    gh, gw = dmap.shape
    k = 5
    ix, iy, _, _ = head
    r = k // 2
    W, H = sh.W, sh.H
    bx0, by0, bx1, by1 = sh.box
    P = sh.px
    hh = P(108) if sh.portrait else P(88)
    if sh.portrait:                       # frame across the top, the steps underneath
        fw = bx1 - bx0
        fh = round(fw * seq.height / seq.width)
        fx, fy = bx0, by0 + hh
        card = (bx0, fy + fh + P(24), bx1, fy + fh + P(24) + P(150))
        below = card[3] + P(28)
        cell = min(P(84), (by1 - below) // k)
        gx, gy = bx0, below
        sum_xy = (gx + k * cell + P(30), gy + k * cell // 2 - P(50))
        cnt_xy, ann_xy = (bx0, below), (bx0 + (bx1 - bx0) // 2, below)
    else:                                 # frame on the left, the steps in a column on the right
        col = P(520) if W > 1600 else P(430)
        fw = bx1 - bx0 - col - P(40)
        fh = round(fw * seq.height / seq.width)
        if fh > by1 - by0 - hh:
            fh = by1 - by0 - hh
            fw = round(fh * seq.width / seq.height)
        fx, fy = bx0, by0 + hh
        rx = fx + fw + P(40)
        card = (rx, fy, bx1, fy + P(160))
        cell = min(P(84), (bx1 - rx) // k)
        gx, gy = rx, card[3] + P(40)
        sum_xy = (gx, gy + k * cell + P(18))
        cnt_xy, ann_xy = (rx, card[3] + P(30)), (rx, card[3] + P(290))
    sx, sy = fw / gw, fh / gh                  # frame pixels per map cell, on screen
    base = cv2.cvtColor(cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    heat = cv2.cvtColor(base, cv2.COLOR_RGB2BGR)
    heat_overlay(heat, dmap, a.heat_max)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    wr = Writer(out, 25, W, H)

    def frame(img_arr, step, head_txt, body, extra=None):
        canvas = background(W, H)
        canvas[fy:fy + fh, fx:fx + fw] = img_arr
        img = Image.fromarray(canvas)
        dr = ImageDraw.Draw(img)
        header(dr, sh, "How a density map counts", "" if not sh.portrait else f"{a.seq}, frame {fr}",
               "" if sh.portrait else f"{a.seq}, frame {fr}")
        x0, y0, x1, y1 = card
        dr.rectangle([x0, y0, x1, y0 + 1], fill=T.LINE)        # the step between hairlines, no card
        dr.text((x0, y0 + P(22)), f"{step}", font=font("ExtraBold", P(40)), fill=T.TEXT_2)
        dr.text((x0 + P(42), y0 + P(26)), head_txt, font=font("Bold", P(34)), fill=T.TEXT)
        yy = y0 + P(82)
        lines = [" ".join(body)] if sh.portrait else body
        for line in lines:
            dr.text((x0, yy), line, font=font("SemiBold", P(22)), fill=T.TEXT_2)
            yy += P(30)
        dr.rectangle([x0, y1 - 1, x1, y1], fill=T.LINE)
        if extra:
            extra(dr, img)
        return img

    def lerp(x0, x1, u):
        return (x0 * (1 - u) + x1 * u).astype(np.uint8)

    body1 = ["The camera's frame, resized", "to 960 x 544 for the model."]
    body2 = [f"{gw} x {gh} cells. Each holds the", "share of a person on it."]
    for _ in range(50):
        wr.add(mark(frame(base, 1, "Frame in", body1), sh))
    for i in range(50):
        wr.add(mark(frame(lerp(base, heat, min(1, i / 30)), 2, "Density map", body2), sh))
    win = dmap[iy - r:iy + r + 1, ix - r:ix + r + 1]
    hx0, hy0 = fx + (ix - r) * sx, fy + (iy - r) * sy

    def head_extra(dr, img, shown):
        dr.rectangle([hx0 - 1, hy0 - 1, hx0 + k * sx + 1, hy0 + k * sy + 1], outline=T.INK, width=5)
        dr.rectangle([hx0, hy0, hx0 + k * sx, hy0 + k * sy], outline=T.TEXT, width=3)   # seen: bone, ink outside
        if not sh.portrait:          # in portrait the grid sits right under the card
            dr.line([(hx0 + k * sx, hy0), (gx, gy)], fill=T.TEXT, width=2)
        f = font("Bold", max(16, round(cell * 0.24)))
        run = 0.0
        for j in range(k * k):
            cyy, cxx = divmod(j, k)
            v = float(win[cyy, cxx])
            col = tuple(int(c) for c in heat_rgb(np.array([[min(v / a.heat_max, 1)]]))[0, 0][::-1]) \
                if v / a.heat_max > 0.04 else T.PETROL_LIT
            x, y = gx + cxx * cell, gy + cyy * cell
            dr.rectangle([x, y, x + cell - 3, y + cell - 3], fill=col if j < shown else T.PETROL_LIT)
            if j < shown:
                run += v
                s = f"{v:.2f}"
                tc = T.INK if v / a.heat_max > 0.25 else T.TEXT
                dr.text((x + (cell - 3) / 2, y + (cell - 3) / 2), s, font=f, fill=tc, anchor="mm")
        x, y = sum_xy
        dr.text((x, y), f"These {k * k} cells add up to", font=font("SemiBold", P(24)), fill=T.TEXT_2)
        dr.text((x, y + P(34)), f"{run:.2f} of a person", font=font("ExtraBold", P(40)), fill=T.TEXT)

    body3 = ["Around a head, the cells", "add up to about 1 person."]
    for i in range(110):
        shown = min(k * k, i * k * k // 70 + 1)
        wr.add(mark(frame(heat, 3, "Zoom in on a head", body3, lambda dr, img: head_extra(dr, img, shown)), sh))
    rows = np.cumsum(dmap.sum(axis=1))
    body4 = ["Add every cell of the map.", "No boxes: the sum is the count."]
    n_sweep = 125
    for i in range(n_sweep + 75):
        rr = min(gh, int(gh * (i + 1) / n_sweep))
        reveal = base.copy()
        cut = round(rr * sy)
        reveal[:cut] = heat[:cut]
        run = float(rows[rr - 1])

        def sweep_extra(dr, img, rr=rr, run=run, cut=cut):
            if rr < gh:
                dr.line([(fx, fy + cut), (fx + fw, fy + cut)], fill=T.INK, width=5)
                dr.line([(fx, fy + cut), (fx + fw, fy + cut)], fill=T.TEXT, width=3)
            x, y = cnt_xy
            dr.text((x, y), "People counted" if rr == gh else "Count so far", font=font("SemiBold", P(26)),
                    fill=T.TEXT_2)
            dr.text((x, y + P(36)), f"{run:.0f}", font=font("ExtraBold", P(120)),
                    fill=T.ACCENT if rr == gh else T.TEXT)        # the count, once whole: the key number
            dr.text((x, y + P(190)), f"rows 1 to {rr} of {gh}", font=font("SemiBold", P(22)), fill=T.TEXT_2)
            if rr == gh:
                x, y = ann_xy
                dr.text((x, y), "Annotated in this frame", font=font("SemiBold", P(26)), fill=T.TEXT_2)
                dr.text((x, y + P(36)), f"{gt}", font=font("ExtraBold", P(120 if sh.portrait else 72)),
                        fill=T.TEXT)
        wr.add(mark(frame(reveal, 4, "Count", body4, sweep_extra), sh))
    card = end_card(sh)
    if card:
        wr.add(card, repeat=50)
    wr.close()


def explain(a, shapes) -> None:
    seq = load_seq(a.seq)
    fr = a.frame
    bgr = cv2.imread(str(seq.frame_path(fr)))
    dmap = np.load(EVAL / "maps" / a.name / f"{fr:06d}.npy").astype(np.float32)
    gt = seq.count(fr)
    head = pick_head(seq, fr, dmap, 5)
    for sh in shapes:
        explain_clip(sh, sh.out(Path(a.out)), a, seq, bgr, dmap, gt, head)
    ix, iy, local, near = head
    summary = {"seq": a.seq, "frame": fr, "map": list(dmap.shape), "total": round(float(dmap.sum()), 1),
               "annotated": gt, "head_cell": [int(ix), int(iy)], "head_window": 5,
               "head_sum": round(float(local), 2), "nearest_other_head_cells": round(float(near), 1)}
    (MEDIA_RES / f"{Path(a.out).stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stock")
    p.add_argument("--video", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--subtitle", default="")
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--heat-max", type=float, default=0.25)
    p.add_argument("--cap", action="store_true", help="draw IMSDK's 50-box cap line")
    p.add_argument("--out", required=True)
    p.add_argument("--shapes", default="16x9")
    for name in ("race", "explain"):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True, help="run name in results/media and results/eval")
        p.add_argument("--seq", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--heat-max", type=float, default=0.25)
        p.add_argument("--shapes", default="16x9")
        if name == "race":
            p.add_argument("--title", required=True)
            p.add_argument("--speed", type=int, default=1)
        else:
            p.add_argument("--frame", type=int, required=True)
    a = ap.parse_args()
    shapes = [Shape(s) for s in a.shapes.split(",")]
    {"race": race, "explain": explain, "stock": stock}[a.cmd](a, shapes)


if __name__ == "__main__":
    main()
