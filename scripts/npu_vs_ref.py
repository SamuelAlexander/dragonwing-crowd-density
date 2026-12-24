#!/usr/bin/env python3
"""Is the NPU right? Compare a TFLite's density maps against the PyTorch reference.

  prepare (on the Mac): copy 50 MOT frames (13, 13, 12 and 12 from MOT20-01, -02, -03 and
          -05, evenly spaced) into test-data/npu_check/ and save PyTorch's map for each.
  run     (anywhere):   run a .tflite on those frames (--qnn for the NPU) and write, per
          frame, the reference count, the model's count, the count error and the Pearson
          correlation of the two maps, plus a summary line.

    python scripts/npu_vs_ref.py prepare
    python3 scripts/npu_vs_ref.py run --model models/dmcount_qnrf_960x544_w8a8.tflite --qnn \\
        --out results/npu_vs_ref/w8a8_htp.csv

Pass: every frame's count within 5 % of the reference and every
map's correlation above 0.95.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Step 1 clones DM-Count into the repository folder; CKPT overrides the checkpoint.
CKPT_DEFAULT = os.environ.get("CKPT", str(Path(__file__).resolve().parents[1] / "DM-Count" / "pretrained_models" / "model_qnrf.pth"))
from eval_counts import TFLiteCounter, frame_rgb01  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "test-data" / "npu_check"
W, H = 960, 544


def prepare(ckpt: str, mot20: Path) -> None:
    import shutil
    import mot
    from eval_counts import TorchCounter
    base = mot20.expanduser()
    ref = TorchCounter(ckpt)
    DIR.mkdir(parents=True, exist_ok=True)
    for name, n in (("MOT20-01", 13), ("MOT20-02", 13), ("MOT20-03", 12), ("MOT20-05", 12)):
        seq = mot.load(base / name)
        for fr in np.linspace(1, seq.length, n + 2)[1:-1].astype(int):
            dst = DIR / f"{name}_{fr:06d}.jpg"
            shutil.copy(seq.frame_path(fr), dst)
            np.save(dst.with_suffix(".npy"), ref(frame_rgb01(dst, W, H)))
    print(f"{len(list(DIR.glob('*.jpg')))} frames and reference maps in {DIR}")


def run(model: str, qnn: bool, out: Path) -> None:
    net = TFLiteCounter(model, qnn)
    rows = []
    for jpg in sorted(DIR.glob("*.jpg")):
        ref = np.load(jpg.with_suffix(".npy")).astype(np.float64).ravel()
        got = net(frame_rgb01(jpg, W, H)).astype(np.float64).ravel()
        r = float(np.corrcoef(ref, got)[0, 1])
        err = (got.sum() - ref.sum()) / max(ref.sum(), 1e-6) * 100
        rows.append([jpg.stem, f"{ref.sum():.2f}", f"{got.sum():.2f}", f"{err:.2f}", f"{r:.4f}"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "ref_count", "count", "err_pct", "map_corr"])
        wr.writerows(rows)
    a = np.array([[float(x) for x in r[1:]] for r in rows])
    s = {"model": Path(model).name, "backend": "htp" if qnn else "cpu", "frames": len(rows),
         "mean_abs_err_pct": round(float(np.abs(a[:, 2]).mean()), 2),
         "max_abs_err_pct": round(float(np.abs(a[:, 2]).max()), 2),
         "mean_bias_pct": round(float(a[:, 2].mean()), 2),
         "min_corr": round(float(a[:, 3].min()), 4), "mean_corr": round(float(a[:, 3].mean()), 4)}
    s["pass"] = s["max_abs_err_pct"] <= 5 and s["min_corr"] > 0.95
    s["recorded"] = time.strftime("%Y-%m-%d")
    print(json.dumps(s))
    out.with_suffix(".json").write_text(json.dumps(s, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--ckpt", default=CKPT_DEFAULT, help="DM-Count checkpoint")
    p.add_argument("--mot20", type=Path, default=Path(os.environ.get(
        "MOT20", "~/Datasets/crowd-density/mot20/MOT20/train")), help="MOT20 train folder")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--qnn", action="store_true")
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    prepare(a.ckpt, a.mot20) if a.cmd == "prepare" else run(a.model, a.qnn, a.out)


if __name__ == "__main__":
    main()
