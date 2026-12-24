#!/usr/bin/env python3
"""Time one model on one backend: 5 warm-up runs, 50 timed, mean, p50 and p90.

Invoke-only (set the input tensor, invoke): no decode, resize or drawing. The first
NPU inference in a process prepares the graph and is timed separately as `prep_ms`.
Each run appends one row to results/bench_log.csv with the CPU governor and the HTP
performance mode, so every number in the README traces to a row.

    python3 scripts/bench.py --model models/dmcount_qnrf_960x544_w8a8.tflite --backend htp
    python3 scripts/bench.py --model ... --backend htp --perf 1     # high-performance mode
    python3 scripts/bench.py --model ... --backend cpu --threads 8  # the CPU baseline
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter, load_delegate
except ImportError:
    from tflite_runtime.interpreter import Interpreter, load_delegate

ROOT = Path(__file__).resolve().parents[1]


def governor() -> str:
    try:
        return Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["htp", "cpu"], required=True)
    ap.add_argument("--perf", default="default",
                    help="htp_performance_mode: default (delegate default) or 0..8")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    delegates = []
    if a.backend == "htp":
        opts = {"backend_type": "htp"}
        if a.perf != "default":
            opts["htp_performance_mode"] = a.perf
        delegates = [load_delegate("libQnnTFLiteDelegate.so", opts)]
    t0 = time.perf_counter()
    it = Interpreter(model_path=a.model, experimental_delegates=delegates, num_threads=a.threads)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = (np.random.rand(*inp["shape"]) * (255 if inp["dtype"] != np.float32 else 1)).astype(inp["dtype"])
    it.set_tensor(inp["index"], x)
    it.invoke()
    prep_ms = (time.perf_counter() - t0) * 1000
    for _ in range(a.warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    ms = []
    for _ in range(a.runs):
        t = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        ms.append((time.perf_counter() - t) * 1000)
    ms = np.array(ms)
    row = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": a.label, "model": os.path.basename(a.model), "backend": a.backend,
        "perf_mode": a.perf if a.backend == "htp" else "", "threads": a.threads if a.backend == "cpu" else "",
        "governor": governor(), "runs": a.runs, "mean_ms": f"{ms.mean():.2f}",
        "p50_ms": f"{np.percentile(ms, 50):.2f}", "p90_ms": f"{np.percentile(ms, 90):.2f}",
        "fps": f"{1000 / ms.mean():.1f}", "prep_ms": f"{prep_ms:.0f}",
    }
    print(" ".join(f"{k}={v}" for k, v in row.items()))
    log = ROOT / "results" / "bench_log.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
