#!/usr/bin/env python3
"""Count people on MOT frames with DM-Count and write one CSV row per frame.

Backends:
  torch   the PyTorch checkpoint (reference), on Apple MPS or CPU
  tflite  an AI Hub .tflite on this computer's CPU (LiteRT), or on the board's NPU with
          --qnn (QNN delegate, run on the IQ-9075)

    python scripts/eval_counts.py --seq ~/Datasets/crowd-density/mot20/MOT20/train/MOT20-02 \\
        --backend torch --ckpt model_qnrf.pth --size 960x544 --every 25 --out results/eval/x.csv

Columns: frame, gt_all, gt_vis25 (people at least 25 % visible), count, ms (model only).
The density map of each frame can be saved with --save-maps for visuals and diffs.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mot  # noqa: E402


def frame_rgb01(path: Path, w: int, h: int) -> np.ndarray:
    bgr = cv2.imread(str(path))
    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


class TorchCounter:
    def __init__(self, ckpt: str):
        import torch
        import dmcount
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = dmcount.load(ckpt).to(self.dev)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        t = self.torch.from_numpy(x).permute(2, 0, 1)[None].to(self.dev)
        with self.torch.no_grad():
            return self.model(t)[0, 0].cpu().numpy()


class TFLiteCounter:
    """Runs any of our DM-Count TFLites; reads layout and quantization from the file."""

    def __init__(self, path: str, qnn: bool = False, threads: int = 8):
        try:
            from ai_edge_litert.interpreter import Interpreter, load_delegate
        except ImportError:  # board image: tflite_runtime
            from tflite_runtime.interpreter import Interpreter, load_delegate
        delegates = []
        if qnn:
            delegates = [load_delegate("libQnnTFLiteDelegate.so", {"backend_type": "htp"})]
        self.it = Interpreter(model_path=path, experimental_delegates=delegates,
                              num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        self.nchw = self.inp["shape"][1] == 3

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.transpose(2, 0, 1)[None] if self.nchw else x[None]
        scale, zero = self.inp["quantization"]
        if scale:
            info = np.iinfo(self.inp["dtype"])
            x = np.clip(np.round(x / scale + zero), info.min, info.max)
        self.it.set_tensor(self.inp["index"], x.astype(self.inp["dtype"]))
        self.it.invoke()
        y = self.it.get_tensor(self.out["index"])
        scale, zero = self.out["quantization"]
        if scale:
            y = (y.astype(np.float32) - zero) * scale
        return np.squeeze(y).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seq", type=Path, required=True, help="MOT sequence folder")
    ap.add_argument("--gt", type=Path, help="gt.txt if not in <seq>/gt (MOT17 labels)")
    ap.add_argument("--backend", choices=["torch", "tflite"], required=True)
    ap.add_argument("--ckpt", help="torch: DM-Count .pth")
    ap.add_argument("--model", help="tflite: model file")
    ap.add_argument("--qnn", action="store_true", help="tflite: run on the NPU (board)")
    ap.add_argument("--size", default="960x544", help="WxH fed to the model")
    ap.add_argument("--every", type=int, default=25, help="use every Nth frame")
    ap.add_argument("--limit", type=int, default=0, help="stop after N frames (0: all)")
    ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
    ap.add_argument("--save-maps", type=Path, help="folder for <frame>.npy density maps")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    w, h = map(int, a.size.lower().split("x"))
    seq = mot.load(a.seq, a.gt)
    run = TorchCounter(a.ckpt) if a.backend == "torch" else TFLiteCounter(a.model, a.qnn)
    if a.save_maps:
        a.save_maps.mkdir(parents=True, exist_ok=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    frames = list(range(a.start, seq.length + 1, a.every))[: a.limit or None]
    run(frame_rgb01(seq.frame_path(frames[0]), w, h))  # warm-up (graph prep on the NPU)
    with a.out.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "gt_all", "gt_vis25", "count", "ms"])
        for fr in frames:
            x = frame_rgb01(seq.frame_path(fr), w, h)
            t0 = time.perf_counter()
            dmap = run(x)
            ms = (time.perf_counter() - t0) * 1000
            if a.save_maps:
                np.save(a.save_maps / f"{fr:06d}.npy", dmap.astype(np.float16))
            wr.writerow([fr, seq.count(fr), seq.count(fr, 0.25), f"{dmap.sum():.2f}", f"{ms:.1f}"])
    rows = np.loadtxt(a.out, delimiter=",", skiprows=1, ndmin=2)
    mae_all = np.abs(rows[:, 3] - rows[:, 1]).mean()
    mae_vis = np.abs(rows[:, 3] - rows[:, 2]).mean()
    print(f"{seq.name} {a.backend} {Path(a.ckpt or a.model).name} {a.size}: {len(rows)} frames, "
          f"gt {rows[:, 1].mean():.1f} (vis25 {rows[:, 2].mean():.1f}), "
          f"count {rows[:, 3].mean():.1f}, MAE {mae_all:.1f} (vis25 {mae_vis:.1f}), "
          f"{np.median(rows[:, 4]):.0f} ms median")


if __name__ == "__main__":
    main()
