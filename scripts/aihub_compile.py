#!/usr/bin/env python3
"""Compile DM-Count for the IQ-9075 with Qualcomm AI Hub: float or w8a8 TFLite.

DM-Count is not in the AI Hub model zoo, so this goes through AI Hub's raw API:
trace the PyTorch model, compile it to ONNX in the cloud, quantize it with our own
calibration frames (w8a8 only), compile that to TFLite, download it, and optionally
run a profile job on a farm IQ-9075 (good for layer placement and relative speed,
never quoted as board latency).

    python scripts/aihub_compile.py --ckpt model_qnrf.pth --height 544 --width 960 \\
        --precision w8a8 --calib calib/ --out models/

Needs an AI Hub account (`qai-hub configure --api_token ...`) and an arm64 Python.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import qai_hub as hub
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dmcount  # noqa: E402

DEVICE = hub.Device(attributes="chipset:qualcomm-qcs9075")


def calibration(folder: Path, limit: int, width: int, height: int) -> list[np.ndarray]:
    """RGB frames in [0, 1], 1x3xHxW each. Normalization happens inside the model."""
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit(f"no calibration images in {folder}")
    step = max(1, len(paths) // limit)
    out = []
    for p in paths[::step][:limit]:
        img = Image.open(p).convert("RGB").resize((width, height), Image.BILINEAR)
        out.append(np.asarray(img, np.float32).transpose(2, 0, 1)[None] / 255.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True, help="DM-Count .pth checkpoint")
    ap.add_argument("--height", type=int, default=544, help="multiple of 16")
    ap.add_argument("--width", type=int, default=960, help="multiple of 16")
    ap.add_argument("--precision", choices=["float", "w8a8", "w8a16"], default="w8a8")
    ap.add_argument("--calib", type=Path, help="folder of calibration frames (w8a8, w8a16)")
    ap.add_argument("--limit", type=int, default=32, help="calibration frames to use")
    ap.add_argument("--name", help="output stem (default dmcount_<ckpt>_<WxH>_<precision>)")
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--profile", action="store_true", help="also run a farm profile job")
    ap.add_argument("--nchw", action="store_true",
                    help="keep PyTorch's NCHW layout (default: NHWC, what IMSDK's "
                         "qtimlvconverter feeds and the stock zoo models use)")
    ap.add_argument("--quantize-io", action="store_true",
                    help="w8a8: 8-bit input and output too (input scale 1/255), so IMSDK "
                         "can feed the frame's bytes without a float conversion")
    a = ap.parse_args()
    if a.height % 16 or a.width % 16:
        raise SystemExit("height and width must be multiples of 16")

    ck = Path(a.ckpt).stem.replace("model_", "")
    stem = a.name or (f"dmcount_{ck}_{a.width}x{a.height}_{a.precision}"
                      + ("_qio" if a.quantize_io else "") + ("_nchw" if a.nchw else ""))
    model = dmcount.load(a.ckpt)
    spec = {"image": ((1, 3, a.height, a.width), "float32")}
    traced = torch.jit.trace(model, torch.rand(1, 3, a.height, a.width), check_trace=False)
    jobs: dict[str, str] = {}

    print("[1] compile -> ONNX")
    onnx_job = hub.submit_compile_job(model=traced, input_specs=spec, device=DEVICE,
                                      name=f"{stem}-onnx",
                                      options="--target_runtime onnx --output_names density")
    jobs["onnx"] = onnx_job.job_id
    source = onnx_job.get_target_model()
    if source is None:
        raise SystemExit(f"ONNX compile failed: {onnx_job.url}")

    if a.precision != "float":
        if not a.calib:
            raise SystemExit("--calib is required for quantized precisions")
        frames = calibration(a.calib, a.limit, a.width, a.height)
        print(f"[2] quantize -> {a.precision} with {len(frames)} frames")
        act = hub.QuantizeDtype.INT8 if a.precision == "w8a8" else hub.QuantizeDtype.INT16
        q = hub.submit_quantize_job(model=source, calibration_data={"image": frames},
                                    weights_dtype=hub.QuantizeDtype.INT8,
                                    activations_dtype=act, name=f"{stem}-quantize")
        jobs["quantize"] = q.job_id
        source = q.get_target_model()
        if source is None:
            raise SystemExit(f"quantize failed: {q.url}")

    print("[3] compile -> TFLite")
    opts = "--target_runtime tflite"
    if not a.nchw:
        # The output has one channel, so NCHW and NHWC are the same bytes: only the
        # input needs converting.
        opts += " --force_channel_last_input image"
    if a.quantize_io:
        opts += " --quantize_io"
    tfl = hub.submit_compile_job(model=source, device=DEVICE, name=stem,
                                 input_specs=spec if a.precision == "float" else None,
                                 options=opts)
    jobs["tflite"] = tfl.job_id
    target = tfl.get_target_model()
    if target is None:
        raise SystemExit(f"TFLite compile failed: {tfl.url}")
    a.out.mkdir(parents=True, exist_ok=True)
    # A finished job's file can take a few seconds to appear ("Model file has not yet
    # been uploaded"), so retry the download for a while.
    for attempt in range(12):
        try:
            path = Path(target.download(str(a.out / f"{stem}.tflite")))
            break
        except hub.client.UserError as e:
            if attempt == 11 or "not yet been uploaded" not in str(e):
                raise
            time.sleep(10)
    print(f"    {path} ({path.stat().st_size / 1e6:.1f} MB)")

    if a.profile:
        print("[4] farm profile (relative only, not board latency)")
        prof = hub.submit_profile_job(model=target, device=DEVICE, name=f"{stem}-profile")
        jobs["profile"] = prof.job_id
        summary = prof.download_profile()["execution_summary"]
        units: dict[str, int] = {}
        for layer in prof.download_profile().get("execution_detail", []):
            units[layer.get("compute_unit", "?")] = units.get(layer.get("compute_unit", "?"), 0) + 1
        info = {"farm_ms": summary["estimated_inference_time"] / 1000,
                "peak_mem_mb": summary["estimated_inference_peak_memory"] / 1e6,
                "layers_per_unit": units}
        print("    " + json.dumps(info))
        jobs["profile_summary"] = info

    log = a.out / f"{stem}.jobs.json"
    log.write_text(json.dumps({"stem": stem, "ckpt": a.ckpt, "precision": a.precision,
                               "input": [1, 3, a.height, a.width], "options": opts, "jobs": jobs}, indent=2))
    print(f"    jobs in {log}")


if __name__ == "__main__":
    main()
