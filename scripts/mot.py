"""MOT17 / MOT20 ground truth: per-frame people counts and head points.

gt.txt rows: frame, id, x, y, w, h, flag, class, visibility (MOTChallenge format).
People = classes 1 (pedestrian), 2 (person on vehicle) and 7 (static person) with
flag 1. `min_vis` drops people hidden
behind others (visibility is the visible fraction of the box, 0 to 1).
"""
from __future__ import annotations

import configparser
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PEOPLE = {1, 2, 7}


@dataclass
class Sequence:
    name: str
    img_dir: Path
    fps: float
    length: int
    width: int
    height: int
    boxes: dict[int, np.ndarray]  # frame -> (N, 5): x, y, w, h, visibility

    def frame_path(self, frame: int) -> Path:
        return self.img_dir / f"{frame:06d}.jpg"

    def count(self, frame: int, min_vis: float = 0.0) -> int:
        b = self.boxes.get(frame)
        if b is None:
            return 0
        return int((b[:, 4] >= min_vis).sum()) if min_vis > 0 else len(b)

    def heads(self, frame: int, min_vis: float = 0.0) -> np.ndarray:
        """Approximate head points (x, y) in pixels: top-center of each box, 1/8 down."""
        b = self.boxes.get(frame, np.zeros((0, 5)))
        if min_vis > 0:
            b = b[b[:, 4] >= min_vis]
        return np.stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 8], axis=1)


def load(seq_dir: Path, gt_file: Path | None = None) -> Sequence:
    """seq_dir holds seqinfo.ini and img1/; gt_file defaults to seq_dir/gt/gt.txt."""
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    gt_file = gt_file or seq_dir / "gt" / "gt.txt"
    rows = np.loadtxt(gt_file, delimiter=",", ndmin=2)
    keep = (rows[:, 6] == 1) & np.isin(rows[:, 7], list(PEOPLE))
    per: dict[int, list] = defaultdict(list)
    for r in rows[keep]:
        per[int(r[0])].append(r[[2, 3, 4, 5, 8]])
    boxes = {f: np.array(v, dtype=np.float32) for f, v in per.items()}
    return Sequence(s["name"], seq_dir / s.get("imDir", "img1"), float(s["frameRate"]),
                    int(s["seqLength"]), int(s["imWidth"]), int(s["imHeight"]), boxes)
