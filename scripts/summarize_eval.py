#!/usr/bin/env python3
"""Per-sequence accuracy table from results/eval/*_density.csv and *_yolox.csv.

Mean absolute error (MAE) is the average, over frames, of |counted - annotated|.
"Annotated" counts every labeled person, hidden ones included; "visible" counts those
at least 25 % visible. A second table bins every frame by its annotated crowd size and
gives each method's MAE and mean miss as a share of the crowd (MAPE). Writes
results/eval/summary.md (and the same numbers as summary.json) and prints it.

    python scripts/summarize_eval.py
"""
import json
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1] / "results" / "eval"
SEQS = [("MOT17-04", "Street at night, from above"), ("MOT20-01", "Station concourse"),
        ("MOT20-02", "Station concourse, filling"), ("MOT20-03", "Stadium exit at night"),
        ("MOT20-05", "Square at night")]
BINS = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 10**6)]


def main() -> None:
    lines = ["| Sequence | Scene | Frames | Annotated | Density count | Density MAE | "
             "Detection count | Detection MAE |", "|---|---|---|---|---|---|---|---|"]
    tot = {"n": 0, "dm": 0.0, "ym": 0.0}
    frames, vis = [], []
    js = {"sequences": {}, "bins": [], "cap": {}}
    for name, scene in SEQS:
        d = np.loadtxt(E / f"{name}_density.csv", delimiter=",", skiprows=1, ndmin=2)
        y = np.loadtxt(E / f"{name}_yolox.csv", delimiter=",", skiprows=1, ndmin=2)
        dm, ym = np.abs(d[:, 3] - d[:, 1]).mean(), np.abs(y[:, 3] - y[:, 1]).mean()
        lines.append(f"| {name} | {scene} | {len(d)} | {d[:, 1].mean():.1f} | {d[:, 3].mean():.1f} | "
                     f"{dm:.1f} | {y[:, 3].mean():.1f} | {ym:.1f} |")
        frames.append(np.c_[d[:, 1], d[:, 3], y[:, 3]])
        vis.append(np.c_[np.abs(d[:, 3] - d[:, 2]), np.abs(y[:, 3] - y[:, 2])])
        js["sequences"][name] = {"frames": len(d), "annotated": round(d[:, 1].mean(), 1),
                                 "density": round(d[:, 3].mean(), 1), "density_mae": round(dm, 1),
                                 "detection": round(y[:, 3].mean(), 1), "detection_mae": round(ym, 1)}
        tot["n"] += len(d)
        tot["dm"] += dm * len(d)
        tot["ym"] += ym * len(d)
    lines.append(f"| All | | {tot['n']} | | | {tot['dm'] / tot['n']:.1f} | | {tot['ym'] / tot['n']:.1f} |")
    f = np.concatenate(frames)
    cap = []
    for name, _ in SEQS:
        y = np.loadtxt(E / f"{name}_yolox.csv", delimiter=",", skiprows=1, ndmin=2)
        hit = int((y[:, 3] >= 50).sum())
        js["cap"][name] = {"frames_at_cap": hit, "frames": len(y), "capped_mean": round(y[:, 3].mean(), 1),
                           "uncapped_mean": round(y[:, 4].mean(), 1)}
        if hit:
            cap.append(f"{name} {hit} of {len(y)} frames (capped mean {y[:, 3].mean():.1f}, "
                       f"uncapped {y[:, 4].mean():.1f})")
    ncap = sum(int(c.split()[1]) for c in cap)
    lines += ["", "| Annotated people in the frame | Frames | Density MAE | Density MAPE | "
              "Detection MAE | Detection MAPE |", "|---|---|---|---|---|---|"]
    for lo, hi in BINS:
        b = f[(f[:, 0] >= lo) & (f[:, 0] < hi)]
        de, ye = np.abs(b[:, 1] - b[:, 0]), np.abs(b[:, 2] - b[:, 0])
        label = f"{lo} to {hi - 1}" if hi < 10**6 else f"{lo} or more"
        js["bins"].append({"bin": label, "frames": len(b), "density_mae": round(de.mean(), 1),
                           "density_mape_pct": round(100 * (de / b[:, 0]).mean()),
                           "detection_mae": round(ye.mean(), 1),
                           "detection_mape_pct": round(100 * (ye / b[:, 0]).mean())})
        lines.append(f"| {label} | {len(b)} | {de.mean():.1f} | {100 * (de / b[:, 0]).mean():.0f} % | "
                     f"{ye.mean():.1f} | {100 * (ye / b[:, 0]).mean():.0f} % |")
    lines += ["", f"Detection frames at the 50-box cap: {ncap} of {len(f)}; " + "; ".join(cap) + "."]
    vd, vy = np.concatenate(vis).mean(axis=0)
    lines += ["", f"Against people at least 25 % visible, over all {len(f)} frames: density MAE {vd:.1f}, detection MAE {vy:.1f}."]
    js["all"] = {"frames": len(f), "frames_at_cap": ncap, "density_mae": round(tot["dm"] / tot["n"], 1),
                 "detection_mae": round(tot["ym"] / tot["n"], 1),
                 "density_mae_visible": round(vd, 1), "detection_mae_visible": round(vy, 1)}
    (E / "summary.json").write_text(json.dumps(js, indent=1) + "\n")
    text = "\n".join(lines)
    (E / "summary.md").write_text(
        "Made by `python scripts/summarize_eval.py` from the CSVs that `scripts/run_eval.sh` wrote.\n"
        "One frame a second (every 25th; every 30th for MOT17-04). Counts are means over frames.\n\n"
        + text + "\n")
    print(text)


if __name__ == "__main__":
    main()
