#!/usr/bin/env python3
"""Count people by detection (YOLOX w8a8 from AI Hub) on the same MOT frames.

This is the baseline the guide argues against: count the boxes. It mirrors what an
IMSDK detection pipeline does with `qtimlpostprocess module=yolov8`: letterbox to
640x640, person class only, confidence 30 %, NMS, then keep at most `results` boxes
(IMSDK's default is 5 and its maximum 50). Both the capped and the uncapped count are
written, so the cap's share of the miss is visible.

    python scripts/detect_counts.py --seq <MOT seq> --model yolox.tflite --every 25 \\
        --out results/eval/MOT20-02_yolox.csv [--boxes results/eval/boxes/MOT20-02]

Columns: frame, gt_all, gt_vis25, count (capped), count_uncapped, ms.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mot  # noqa: E402

PERSON = 0
SIZE = 640


class YoloX:
    def __init__(self, path: str, qnn: bool = False, threads: int = 8):
        try:
            from ai_edge_litert.interpreter import Interpreter, load_delegate
        except ImportError:
            from tflite_runtime.interpreter import Interpreter, load_delegate
        dl = [load_delegate("libQnnTFLiteDelegate.so", {"backend_type": "htp"})] if qnn else []
        self.it = Interpreter(model_path=path, experimental_delegates=dl, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.outs = {d["name"]: d for d in self.it.get_output_details()}

    def _get(self, name: str) -> np.ndarray:
        d = self.outs[name]
        y = self.it.get_tensor(d["index"])
        scale, zero = d["quantization"]
        return (y.astype(np.float32) - zero) * scale if scale else y.astype(np.float32)

    def __call__(self, bgr: np.ndarray, conf: float, iou: float = 0.45) -> np.ndarray:
        """People boxes (N, 5): x1, y1, x2, y2 in frame pixels, score. Sorted by score."""
        h, w = bgr.shape[:2]
        r = SIZE / max(h, w)
        canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
        canvas[: round(h * r), : round(w * r)] = cv2.resize(bgr, (round(w * r), round(h * r)))
        x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)[None]
        if self.inp["dtype"] != np.uint8:
            x = x.astype(np.float32) / 255.0
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        boxes, scores, cls = self._get("boxes")[0], self._get("scores")[0], self._get("class_idx")[0]
        keep = (cls.round() == PERSON) & (scores >= conf)
        boxes, scores = boxes[keep] / r, scores[keep]
        if not len(boxes):
            return np.zeros((0, 5), np.float32)
        xywh = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou)
        idx = np.array(idx, dtype=int).reshape(-1)
        out = np.c_[boxes[idx], scores[idx]]
        return out[np.argsort(-out[:, 4])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--gt", type=Path)
    ap.add_argument("--model", required=True, help="YOLOX .tflite from AI Hub")
    ap.add_argument("--qnn", action="store_true", help="run on the NPU (board)")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--results", type=int, default=50, help="box cap, as qtimlpostprocess")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
    ap.add_argument("--boxes", type=Path, help="folder for per-frame box JSON (visuals)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    seq = mot.load(a.seq, a.gt)
    det = YoloX(a.model, a.qnn)
    frames = list(range(a.start, seq.length + 1, a.every))[: a.limit or None]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.boxes:
        a.boxes.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "gt_all", "gt_vis25", "count", "count_uncapped", "ms"])
        for fr in frames:
            bgr = cv2.imread(str(seq.frame_path(fr)))
            t0 = time.perf_counter()
            b = det(bgr, a.conf)
            ms = (time.perf_counter() - t0) * 1000
            if a.boxes:
                (a.boxes / f"{fr:06d}.json").write_text(json.dumps(b.round(1).tolist()))
            wr.writerow([fr, seq.count(fr), seq.count(fr, 0.25), min(len(b), a.results), len(b),
                         f"{ms:.1f}"])
    rows = np.loadtxt(a.out, delimiter=",", skiprows=1, ndmin=2)
    print(f"{seq.name} yolox: {len(rows)} frames, gt {rows[:, 1].mean():.1f} "
          f"(vis25 {rows[:, 2].mean():.1f}), count {rows[:, 3].mean():.1f} "
          f"(uncapped {rows[:, 4].mean():.1f}), MAE {np.abs(rows[:, 3] - rows[:, 1]).mean():.1f} "
          f"(vis25 {np.abs(rows[:, 3] - rows[:, 2]).mean():.1f})")


if __name__ == "__main__":
    main()
