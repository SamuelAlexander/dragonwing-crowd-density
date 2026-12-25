#!/usr/bin/env python3
"""README visuals from the evaluation runs (scripts/run_eval.sh must have run first).

    python scripts/render_visuals.py compare  --seq MOT20-05 --frame 1601
    python scripts/render_visuals.py scatter
    python scripts/render_visuals.py timeline --scene configs/mot20-02.yaml --start 40
    python scripts/render_visuals.py timeline-chart --scene configs/mot20-02.yaml --start 40

compare   one frame twice: YOLOX boxes on the left, the density map on the right, with
          each method's count and the ground truth. images/compare-<seq>.jpg
scatter   every evaluated frame: counted vs annotated people, both methods.
          images/counts-vs-truth.png
timeline  people in one zone over time (ground truth, density, detection), the zone's
          limit, and when the surge rule raised an alert from each.
          images/surge-timeline.png, results/timeline/<scene>.csv
timeline-chart  the same chart redrawn from results/timeline/<scene>.csv alone (no maps needed)

The pictures are drawn with the author's brand files, which are not in this repository. Without
them `timeline` still writes the numbers in results/timeline/, and the other commands stop.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Step 1 clones DM-Count into the repository folder; CKPT overrides the checkpoint.
CKPT_DEFAULT = os.environ.get("CKPT", str(Path(__file__).resolve().parents[1] / "DM-Count" / "pretrained_models" / "model_qnrf.pth"))
import mot  # noqa: E402
try:
    from brand_mark import SEED, F, L, T, boxes_on, mark_still, plate, typo  # noqa: E402
except SystemExit as e:      # the author's brand files are not in this repository
    BRAND_MISSING, T = str(e), None
from render import heat_overlay  # noqa: E402
from zones import Scene, SurgeRule  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "eval"
IMG = ROOT / "images"
SEQS = {
    "MOT20-01": "~/Datasets/crowd-density/mot20/MOT20/train/MOT20-01",
    "MOT20-02": "~/Datasets/crowd-density/mot20/MOT20/train/MOT20-02",
    "MOT20-03": "~/Datasets/crowd-density/mot20/MOT20/train/MOT20-03",
    "MOT20-05": "~/Datasets/crowd-density/mot20/MOT20/train/MOT20-05",
    "MOT17-04": "~/Datasets/mot/MOT16/train/MOT16-04",
}
GT17 = "~/Datasets/mot/MOT17Labels/train/MOT17-04-DPM/gt/gt.txt"


def load_seq(name: str) -> mot.Sequence:
    gt = Path(GT17).expanduser() if name == "MOT17-04" else None
    return mot.load(Path(SEQS[name]).expanduser(), gt)


def side_by_side(bgr, boxes, dmap, heat_max, left_label, right_label, foot=None) -> Image.Image:
    """One frame twice, on an ink gutter: the detector's boxes on the left (azure, counted),
    the density map on the right; each half's count on an ink plate, top left. foot: the
    annotated count, in the strip under the pair (layouts.with_strip, which places the mark),
    so it covers nobody's box; without it, the corner bug bottom right."""
    h, w = bgr.shape[:2]
    rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    k = 1.5 * w / 1600            # strokes and labels for the pair, read at README width (two frames wide)
    left = boxes_on(rgb, boxes, s=k)
    right = bgr.copy()
    heat_overlay(right, dmap, heat_max)
    gap = 16
    img = Image.new("RGB", (2 * w + gap, h), T.INK)
    img.paste(left, (0, 0))
    img.paste(Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB)), (w + gap, 0))
    d = ImageDraw.Draw(img)
    s = round(36 * k)                           # the headline size: 36 px words, a 1.25 x figure
    m = round(28 * k)
    for x0, (name, n) in ((0, left_label), (w + gap, right_label)):
        plate(d, x0 + m, m, [(name, "SemiBold", T.TEXT), (f"{n:.0f}", "Bold", T.TEXT, 1.25),
                             ("people", "SemiBold", T.TEXT)], s)
    if foot:
        name, n, info = foot
        return L.with_strip(img, f"{name}: {n} people", info)
    return mark_still(img)


# ----------------------------------------------------------------------------- compare
def compare(seq_name: str, frame: int, eval_name: str | None = None) -> Path:
    eval_name = eval_name or seq_name
    seq = load_seq(seq_name)
    bgr = cv2.imread(str(seq.frame_path(frame)))
    boxes = json.loads((EVAL / "boxes" / eval_name / f"{frame:06d}.json").read_text())[:50]
    dmap = np.load(EVAL / "maps" / eval_name / f"{frame:06d}.npy").astype(np.float32)
    gt = seq.count(frame)
    img = side_by_side(bgr, boxes, dmap, 0.25, ("Detection (YOLOX)", len(boxes)),
                       ("Density map (DM-Count)", float(dmap.sum())), foot=("Annotated in this frame", gt, f"{seq_name}, frame {frame}"))
    out = IMG / f"compare-{seq_name.lower()}.jpg"
    IMG.mkdir(exist_ok=True)
    img.save(out, quality=88)
    print(out.relative_to(ROOT), f"gt {gt}, yolox {len(boxes)}, density {dmap.sum():.1f}")
    return out


# ----------------------------------------------------------------------------- charts
CHART = (1600, 900)                 # the brand's README chart


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for w in ("SemiBold", "Bold", "ExtraBold"):
        font_manager.fontManager.addfont(T.FONT[w])
    plt.rcParams.update({"font.family": "Montserrat", "font.weight": "semibold"})
    return plt


def hexc(rgb) -> str:
    return T.hexcode(tuple(rgb))


PT = 72 / 100                       # matplotlib points per px at dpi 100


def brand_chart(out: Path, title: str, caption: str, foot, plot, left: int = 150, bottom_pad: int = 110,
                right: int = 30) -> None:
    """A README chart on the brand's low ground (layouts' chart head and footnote: a 56 px
    statement, its caption, the footnote under a hairline with the mark on it); plot(fig,
    ax) draws the data into a transparent matplotlib axes set into the space between them.
    left / bottom_pad / right: px kept for the tick labels and the axis names."""
    W, H = CHART
    img = L.ground(CHART, "low", seed=SEED)
    d = ImageDraw.Draw(img)
    p = L.pal()
    m = round(W * 0.0525)
    top = L._chart_head(d, W, H, m, None, [title], caption, p)
    hair_y, fy = L._chart_foot(d, W, H, m, foot, p)
    x0, y0, x1, y1 = m, round(top + 34), W - m, round(hair_y - 16)
    plt = mpl()
    fig = plt.figure(figsize=((x1 - x0) / 100, (y1 - y0) / 100), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([left / (x1 - x0), bottom_pad / (y1 - y0),
                       1 - (left + right) / (x1 - x0), 1 - (bottom_pad + 10) / (y1 - y0)])
    ax.set_facecolor("none")
    for k, sp in ax.spines.items():
        sp.set_visible(k == "bottom")
        sp.set_color(hexc(T.HAZE))
    ax.tick_params(colors=hexc(T.TEXT_2), labelsize=L.CHART_TICK * PT * 0.8, length=0, pad=12)
    ax.grid(axis="y", color=hexc(T.LINE), lw=1)
    ax.set_axisbelow(True)
    plot(fig, ax)
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=100)
    plt.close(fig)
    layer = Image.open(buf).convert("RGBA")
    img = img.convert("RGBA")
    img.alpha_composite(layer, (x0, y0))
    img = img.convert("RGB")
    L._sheet_mark(img, W, m, fy, False)
    img.save(out, optimize=True)


def axis_name(ax, text: str, which: str) -> None:
    kw = dict(color=hexc(T.TEXT_2), fontsize=L.CHART_TICK * PT * 0.8)
    (ax.set_xlabel if which == "x" else ax.set_ylabel)(text, labelpad=14, **kw)


def read_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def scatter() -> Path:
    gts, dens, dets = [], [], []
    for name in ["MOT17-04", "MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]:
        d, y = read_csv(EVAL / f"{name}_density.csv"), read_csv(EVAL / f"{name}_yolox.csv")
        gts.append(d[:, 1]), dens.append(d[:, 3]), dets.append(y[:, 3])
    gt, den, det = map(np.concatenate, (gts, dens, dets))
    mae_den = np.abs(den - gt).mean()
    mae_det = np.abs(det - gt).mean()
    top = 240
    name_pt = L.CHART_NAME * PT * 0.8

    def plot(fig, ax):
        ax.plot([0, top], [0, top], color=hexc(T.HAZE), lw=2 * PT, ls=(0, (4, 4)), zorder=1)
        ax.text(136, 140, "counted = annotated", color=hexc(T.TEXT_2), ha="center", va="bottom",
                fontsize=name_pt * 0.8, rotation=45, rotation_mode="anchor", transform_rotates_text=True)
        ax.axhline(50, color=hexc(T.HAZE), lw=1.5 * PT, zorder=1)
        ax.text(112, 57, "IMSDK's box cap (50)", color=hexc(T.TEXT_2), fontsize=name_pt * 0.8, ha="left")
        ax.scatter(gt, det, s=40, color=hexc(T.TEXT), alpha=0.75, lw=0, zorder=2)
        ax.scatter(gt, den, s=40, color=hexc(T.ACCENT), lw=0, zorder=3)
        ax.text(6, 150, f"Density map\nmean error {mae_den:.1f}", color=hexc(T.ACCENT), fontsize=name_pt,
                fontweight="bold", va="center")
        ax.text(top - 4, 80, f"Detection, mean error {mae_det:.1f}", color=hexc(T.TEXT), ha="right",
                fontsize=name_pt, fontweight="bold")
        ax.set_xlim(0, top), ax.set_ylim(0, top)
        ax.set_xticks(range(0, top + 1, 50)), ax.set_yticks(range(0, top + 1, 50))
        axis_name(ax, "People annotated in the frame", "x")
        axis_name(ax, "People counted", "y")
    out = IMG / "counts-vs-truth.png"
    brand_chart(out, "Counted against annotated, frame by frame",
                f"{len(gt)} frames from MOT17-04 and MOT20, sampled once a second",
                ["DM-Count (QNRF), YOLOX w8a8 capped at 50 boxes", "MOT17 and MOT20, CC BY-NC-SA 3.0"], plot,
                left=150, bottom_pad=120)
    print(out.relative_to(ROOT), f"frames {len(gt)}, MAE density {mae_den:.2f}, detection {mae_det:.2f}")
    return out


def zone_counts_from_points(scene: Scene, pts: np.ndarray, w: int, h: int) -> dict:
    out = {}
    for z in scene.zones:
        poly = np.array([[x * w, y * h] for x, y in z.polygon], np.float32)
        out[z.name] = sum(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
                          for x, y in pts)
    return out


def timeline(scene_path: str, seq_name: str = "MOT20-02", eval_name: str = "MOT20-02-5fps",
             zone: str | None = None, start: float = 0.0) -> Path:
    """start: seconds into the sequence where the scene clip starts (time counts from it)."""
    scene = Scene.load(scene_path)
    zone = zone or scene.zones[0].name
    zcfg = next(z for z in scene.zones if z.name == zone)
    seq = load_seq(seq_name)
    frames = read_csv(EVAL / f"{eval_name}_density.csv")[:, 0].astype(int)
    rules = {k: SurgeRule(Scene.load(scene_path)) for k in ("truth", "density", "detection")}
    rows, alerts = [], {k: [] for k in rules}
    zerr = {z.name: {"density": [], "detection": []} for z in scene.zones}
    for fr in frames:
        t = (fr - 1) / seq.fps - start
        if t < 0:
            continue
        dmap = np.load(EVAL / "maps" / eval_name / f"{fr:06d}.npy").astype(np.float32)
        boxes = np.array(json.loads((EVAL / "boxes" / eval_name / f"{fr:06d}.json").read_text()))
        heads = (np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1] + (boxes[:, 3] - boxes[:, 1]) / 8]
                 if len(boxes) else np.zeros((0, 2)))
        counts = {
            "truth": zone_counts_from_points(scene, seq.heads(fr), seq.width, seq.height),
            "density": {z.name: z.count(dmap) for z in scene.zones},
            "detection": zone_counts_from_points(scene, heads[:50], seq.width, seq.height),
        }
        for z in scene.zones:
            for k in ("density", "detection"):
                zerr[z.name][k].append(counts[k][z.name] - counts["truth"][z.name])
        row = [round(t, 2)]
        for k, r in rules.items():
            for e in r.update_counts(t, counts[k]):
                if e["zone"] == zone:
                    alerts[k].append(e)
            row += [counts[k][zone], round(r.st[zone].count, 1), r.st[zone].state]
        rows.append(row)
    tdir = ROOT / "results" / "timeline"
    tdir.mkdir(parents=True, exist_ok=True)
    with (tdir / f"{scene.name}.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t"] + [f"{k}_{c}" for k in rules for c in ("raw", "smoothed", "state")])
        wr.writerows(rows)
    (tdir / f"{scene.name}_alerts.json").write_text(json.dumps(alerts, indent=1))
    # Per zone, every sample, raw (unsmoothed) counts against the labels' head points.
    summary = {z: {k: {"mae": round(float(np.mean(np.abs(v))), 1), "bias": round(float(np.mean(v)), 1)}
                   for k, v in d.items()} | {"samples": len(d["density"])} for z, d in zerr.items()}
    (tdir / f"{scene.name}_zone_errors.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))

    summary = {k: [(e["event"], e["t"], e["count"]) for e in v] for k, v in alerts.items()}
    if T is None:
        print("no chart:", BRAND_MISSING, json.dumps(summary))
        return tdir
    out = timeline_chart(scene_path, seq_name, zone, start)
    print(out.relative_to(ROOT), json.dumps(summary))
    return out


# The rule's states as the reader needs them (brand round 5): amber while it counts toward an
# alert (climbing at half the surge rate, or over the limit for less than hold_s; it starts below
# the limit), red while an alert is on. The app raises one alert that escalates ("filling fast":
# a rise of `rise` people within `window_s`, then "over limit": over the limit for `hold_s`; no
# surge_end between them), so the red period is one band with one word.
BANDS = {"rising": ("warn", "Climbing"), "surge": ("alert", "Crowd alert"), "high": ("alert", "Crowd alert")}


def timeline_chart(scene_path: str, seq_name: str = "MOT20-02", zone: str | None = None,
                   start: float = 0.0) -> Path:
    """images/surge-timeline.png from results/timeline/<scene>.csv (written by timeline()): the
    three smoothed counts, the limit, and the density rule's states as bands behind the lines."""
    import charts as C
    scene = Scene.load(scene_path)
    zone = zone or scene.zones[0].name
    zcfg = next(z for z in scene.zones if z.name == zone)
    with (ROOT / "results" / "timeline" / f"{scene.name}.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["t"]) for r in rows])
    sm = {k: np.array([float(r[f"{k}_smoothed"]) for r in rows]) for k in ("truth", "density", "detection")}
    states = [r["density_state"] for r in rows]
    ytop = max(sm["truth"].max(), sm["density"].max()) * 1.2
    name = L.CHART_NAME * 0.8

    def plot(fig, ax):
        ax.set_xlim(t[0], t[-1])                  # before bands(): its words are placed in pixels
        ax.set_ylim(0, ytop)
        C.bands(ax, t, states, BANDS)
        ax.axhline(zcfg.limit, color=C.hexc(T.HAZE), lw=C.px(2), ls=(0, (6, 4)), zorder=1)
        ax.text(t[0] + 0.5, zcfg.limit + 1.5, f"Limit {zcfg.limit:.0f}", color=C.hexc(T.TEXT_2),
                fontsize=C.px(name * 0.8))
        ax.plot(t, sm["detection"], color=C.hexc(T.LAGOON), lw=C.px(3), ls=(0, (6, 3)), zorder=2)
        ax.plot(t, sm["truth"], color=C.hexc(T.TEXT), lw=C.px(3), zorder=3)
        ax.plot(t, sm["density"], color=C.hexc(T.ACCENT), lw=C.px(3.5), zorder=4)
        i = int(np.argmax(sm["truth"]))
        ax.annotate("Annotated", (t[i], sm["truth"][i]), xytext=(C.px(110), C.px(-4)), textcoords="offset points",
                    color=C.hexc(T.TEXT), fontsize=C.px(name), fontweight="bold")
        i = int(np.argmax(sm["density"]))
        j = int(np.argmin(np.abs(t - (t[i] - 8))))       # under both lines, in the empty floor, with a leader
        ax.annotate("Density map", (t[j], sm["density"][j]), xytext=(t[j] - 4, 34), textcoords="data",
                    color=C.hexc(T.ACCENT), fontsize=C.px(name), fontweight="bold", ha="center",
                    arrowprops=dict(arrowstyle="-", color=C.hexc(T.ACCENT), lw=C.px(1.5), shrinkB=3))
        e = len(t) - 1
        ax.annotate("Detection", (t[e], sm["detection"][e]), xytext=(C.px(-10), C.px(-40)), textcoords="offset points",
                    color=C.hexc(T.LAGOON), fontsize=C.px(name), fontweight="bold", ha="right")
        kw = dict(color=C.hexc(T.TEXT_2), fontsize=C.px(L.CHART_TICK * 0.8), labelpad=14)
        ax.set_xlabel("Seconds into the clip" + (f" ({seq_name} from {start:.0f} s)" if start else ""), **kw)
        ax.set_ylabel(f"People in the {zcfg.label.lower()} zone", **kw)
    out = IMG / "surge-timeline.png"
    C.chart(out, f"{scene.title}: the {zcfg.label.lower()} zone over time",
            f"{seq_name}, smoothed over {scene.smooth_s:.0f} s. Behind the lines, the density map's rule: "
            "amber while the count climbs, red from the alert (filling fast, then over the limit) until it clears",
            ["DM-Count (QNRF), YOLOX w8a8 capped at 50 boxes", "MOT20, CC BY-NC-SA 3.0"], plot,
            left=130, bottom=120, seed=SEED)
    print(out.relative_to(ROOT), [(round(a, 2), round(b, 2), k, w) for a, b, k, w in C.runs(t, states, BANDS)])
    return out


def still(video: str, t: float, name: str, heat_max: float = 0.25) -> Path:
    """A stock clip at time t: YOLOX boxes left, density map right (no ground truth)."""
    from detect_counts import YoloX
    from eval_counts import TorchCounter
    cap = cv2.VideoCapture(str(Path(video).expanduser()))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, bgr = cap.read()
    if not ok:
        raise SystemExit(f"no frame at {t} s in {video}")
    if bgr.shape[0] > 1080:
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    ckpt = Path(CKPT_DEFAULT)
    x = cv2.cvtColor(cv2.resize(bgr, (960, 544), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    dmap = TorchCounter(str(ckpt))(x.astype(np.float32) / 255)
    boxes = YoloX(str(ROOT / "models" / "yolox_w8a8" / "yolox.tflite"))(bgr, 0.30)[:50]
    img = side_by_side(bgr, boxes, dmap, heat_max, ("Detection (YOLOX)", len(boxes)),
                       ("Density map (DM-Count)", float(dmap.sum())))
    out = IMG / f"compare-{name}.jpg"
    img.save(out, quality=88)
    rec = {"video": Path(video).name, "t_s": t, "heat_max": heat_max, "frame": f"{w}x{h}",
           "yolox": len(boxes), "density": round(float(dmap.sum()), 1), "image": f"images/{out.name}",
           "command": f"python scripts/render_visuals.py still --video <stock>/{Path(video).name} "
                      f"--t {t:g} --name {name} --heat-max {heat_max:g}"}
    sdir = ROOT / "results" / "stills"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(out.relative_to(ROOT), f"yolox {len(boxes)}, density {dmap.sum():.1f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sl = sub.add_parser("still")
    sl.add_argument("--video", required=True)
    sl.add_argument("--t", type=float, required=True)
    sl.add_argument("--name", required=True)
    sl.add_argument("--heat-max", type=float, default=0.25)
    c = sub.add_parser("compare")
    c.add_argument("--seq", required=True)
    c.add_argument("--frame", type=int, required=True)
    c.add_argument("--eval-name")
    sub.add_parser("scatter")
    tl = sub.add_parser("timeline")
    tl.add_argument("--scene", required=True)
    tl.add_argument("--zone")
    tl.add_argument("--start", type=float, default=0.0,
                    help="seconds into the sequence where the scene clip starts")
    tc = sub.add_parser("timeline-chart", help="redraw images/surge-timeline.png from results/timeline/")
    tc.add_argument("--scene", required=True)
    tc.add_argument("--zone")
    tc.add_argument("--start", type=float, default=0.0)
    a = ap.parse_args()
    if T is None and a.cmd != "timeline":
        raise SystemExit(BRAND_MISSING)
    if a.cmd == "still":
        still(a.video, a.t, a.name, a.heat_max)
    elif a.cmd == "compare":
        compare(a.seq, a.frame, a.eval_name)
    elif a.cmd == "scatter":
        scatter()
    elif a.cmd == "timeline-chart":
        timeline_chart(a.scene, zone=a.zone, start=a.start)
    else:
        timeline(a.scene, zone=a.zone, start=a.start)


if __name__ == "__main__":
    main()
