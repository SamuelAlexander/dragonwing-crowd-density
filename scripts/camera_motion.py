#!/usr/bin/env python3
"""Is the camera fixed? Check before drawing zones on a clip.

Zones are fractions of the frame, so they only stay on the same piece of floor if the
camera doesn't move. This samples the clip (default one frame a second), matches ORB
features on each sample to a reference frame (default the last one), fits a homography
with RANSAC (people walking through are outliers) and reports where the frame center
lands: the camera's offset in pixels. Needs no labels, so it works on your own footage.

    python scripts/camera_motion.py test-data/mot20-02/clip.mp4 --out results/camera_motion/mot20-02.csv

Prints the largest offset, and the time after which the camera stays within --tol pixels
of the reference (where a scene clip can start).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def frames(path: str, every_s: float):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(every_s * fps))
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i / fps, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        i += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between samples")
    ap.add_argument("--ref", default="last", help="'last', 'first' or a time in seconds")
    ap.add_argument("--tol", type=float, default=20.0, help="pixels counted as still")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    samples = list(frames(a.video, a.every))
    if a.ref == "last":
        ref_t, ref = samples[-1]
    elif a.ref == "first":
        ref_t, ref = samples[0]
    else:
        ref_t, ref = min(samples, key=lambda s: abs(s[0] - float(a.ref)))
    orb = cv2.ORB_create(3000)
    kr, dr = orb.detectAndCompute(ref, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    h, w = ref.shape
    center = np.float32([[[w / 2, h / 2]]])
    rows = []
    for t, g in samples:
        k, d = orb.detectAndCompute(g, None)
        ms = bf.match(d, dr)
        src = np.float32([k[m.queryIdx].pt for m in ms])
        dst = np.float32([kr[m.trainIdx].pt for m in ms])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        c = cv2.perspectiveTransform(center, H).reshape(2) - center.reshape(2)
        rows.append((t, float(c[0]), float(c[1]), int(inl.sum())))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["t", "dx_px", "dy_px", "inliers"])
            wr.writerows([(f"{t:.2f}", f"{x:.1f}", f"{y:.1f}", n) for t, x, y, n in rows])
    off = np.array([np.hypot(x, y) for _, x, y, _ in rows])
    i = int(off.argmax())
    print(f"{len(rows)} samples, reference at {ref_t:.1f} s, frame {w}x{h}")
    print(f"largest offset {off[i]:.0f} px at {rows[i][0]:.1f} s "
          f"({100 * off[i] / h:.0f} % of the frame height)")
    moving = np.nonzero(off > a.tol)[0]
    if len(moving) == 0:
        print(f"fixed: always within {a.tol:.0f} px")
    else:
        settle = rows[moving[-1] + 1][0] if moving[-1] + 1 < len(rows) else None
        print(f"last offset over {a.tol:.0f} px at {rows[moving[-1]][0]:.1f} s; "
              + (f"still from {settle:.1f} s" if settle is not None else "never settles"))


if __name__ == "__main__":
    main()
