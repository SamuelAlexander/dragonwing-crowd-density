#!/usr/bin/env python3
"""Crowd density per zone, with surge alerts, from a video file or a USB webcam.

    # on the IQ-9075, inside the QIM SDK 2.1 container (decode, resize and the model in IMSDK)
    python3 scripts/crowd_app.py --scene configs/mot20-02.yaml --input test-data/mot20-02/clip.mp4 \\
        --backend imsdk --model models/dmcount_qnrf_960x544_w8a8_qio.tflite --out results/mot20-02

    # anywhere, with LiteRT (add --qnn on the board for the NPU), or PyTorch on a Mac
    python3 scripts/crowd_app.py ... --backend litert --model models/dmcount_qnrf_960x544_w8a8.tflite
    python3 scripts/crowd_app.py ... --backend torch --ckpt model_qnrf.pth --every 5

What it does per frame: the model turns the frame into a density map (one cell per 8x8
input pixels, the cells sum to the number of people), each zone sums its share of the
map, and the surge rule (scripts/zones.py) decides whether a zone is calm, filling, over
its limit or filling fast. Out: an annotated video, `frames.csv` (time, total, each
zone's count and state), `events.jsonl` (alert start and end), and the same events over
MQTT with --mqtt HOST.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render import Renderer  # noqa: E402
from zones import Scene, SurgeRule  # noqa: E402

QNN_LIB = "libQnnTFLiteDelegate.so"


# ----------------------------------------------------------------------------- sources
def litert_frames(path: str, every: int, infer):
    """(t, frame, density map) for each frame; the model runs on every `every`th one."""
    cap = cv2.VideoCapture(int(path) if path.isdigit() else path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i, dmap = 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if dmap is None or i % every == 0:
            dmap = infer(frame)
        yield i / fps, frame, dmap
        i += 1


def make_litert(model: str, qnn: bool, w: int, h: int):
    from eval_counts import TFLiteCounter
    run = TFLiteCounter(model, qnn)

    def infer(bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return run(x.astype(np.float32) / 255.0)
    return infer


def make_torch(ckpt: str, w: int, h: int):
    from eval_counts import TorchCounter
    run = TorchCounter(ckpt)

    def infer(bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return run(x.astype(np.float32) / 255.0)
    return infer


IMSDK_PUB: dict = {}  # "send": publish one event through the pipeline's qtimsgpub


def imsdk_frames(src: str, model: str, cpu: bool, map_hw: tuple[int, int],
                 mqtt: tuple[str, int, str] | None = None):
    """IMSDK pipeline: hardware decode, qtimlvconverter (resize, color, quantize),
    qtimltflite on the NPU, raw density map out through an appsink; a second branch
    hands Python the frame to draw on. Joined on the buffer timestamp.
    With mqtt=(host, port, topic), events go out through IMSDK's own MQTT client
    (qtimsgpub's add-publish action signal), which needs no Python MQTT package in the container."""
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import GLib, Gst
    Gst.init(None)
    dlg = "" if cpu else (f"delegate=external external-delegate-path={QNN_LIB} "
                          "external-delegate-options=QNNExternalDelegate,backend_type=htp;")
    if src.startswith("/dev/video"):
        head = (f"v4l2src device={src} ! video/x-raw,width=1280,height=720,framerate=30/1 "
                "! qtivtransform ! video/x-raw,format=NV12")
    else:
        head = (f"filesrc location={os.path.abspath(src)} ! qtdemux ! queue ! h264parse "
                "! v4l2h264dec capture-io-mode=dmabuf output-io-mode=dmabuf "
                "! video/x-raw,format=NV12")
    desc = f"""{head} ! queue ! tee name=t
t. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
   ! qtimltflite model={os.path.abspath(model)} {dlg} ! queue
   ! appsink name=dens emit-signals=true sync=false async=false max-buffers=0
t. ! queue ! qtivtransform ! video/x-raw,format=BGR ! queue
   ! appsink name=video emit-signals=true sync=false async=false max-buffers=0
"""
    if mqtt:
        host, port, topic = mqtt
        conf = "/tmp/crowd_mqtt.conf"
        with open(conf, "w") as f:
            f.write(f"mqtt_version = MQTTV311\nid = crowd-{os.getpid()}\nqos = 1\n")
        desc += (f"appsrc name=msgsrc is-live=true do-timestamp=true format=time "
                 f"caps=text/x-raw,format=utf8 ! queue ! qtimsgpub name=msgpub protocol=mqtt host={host} "
                 f"port={port} topic={topic} config={conf} sync=false async=false\n")
    pipe = Gst.parse_launch(desc)
    msgsrc = pipe.get_by_name("msgsrc")
    if msgsrc is not None:
        msgpub, topic = pipe.get_by_name("msgpub"), mqtt[2]

        def send(e):
            # The element's own action signal. Pushing
            # the JSON as a buffer through the appsrc published nothing once the video
            # branch was in the pipeline (two full runs on the IQ-9075, 2026-12-10); the
            # appsrc stays only to give qtimsgpub a linked input and an end of stream.
            msgpub.emit("add-publish", topic, json.dumps(e))
        IMSDK_PUB["send"] = send
        ended = set()

        def on_eos(sink):  # the live appsrc must end too, or the pipeline never posts EOS
            ended.add(sink.get_name())
            if len(ended) == 2:
                msgsrc.emit("end-of-stream")
        for name in ("dens", "video"):
            pipe.get_by_name(name).connect("eos", on_eos)
    maps: dict[int, np.ndarray] = {}
    frames: dict[int, np.ndarray] = {}
    ready: list[int] = []
    shape = {}

    def on_dens(sink):
        try:
            s = sink.emit("pull-sample")
            buf = s.get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            maps[buf.pts] = np.frombuffer(m.data, np.float32).copy().reshape(map_hw)
            buf.unmap(m)
            if buf.pts in frames:
                ready.append(buf.pts)
        except Exception:
            import traceback
            traceback.print_exc()
        return Gst.FlowReturn.OK

    def on_video(sink):
        try:
            s = sink.emit("pull-sample")
            # From the caps string: newer GStreamer Python bindings wrap the structure
            # (StructureWrapper) and drop get_value.
            cs = s.get_caps().to_string()
            w = int(re.search(r"width=\(int\)(\d+)", cs).group(1))
            h = int(re.search(r"height=\(int\)(\d+)", cs).group(1))
            shape["wh"] = (w, h)
            buf = s.get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            a = np.frombuffer(m.data, np.uint8)
            stride = len(a) // h
            frames[buf.pts] = a.reshape(h, stride)[:, : w * 3].reshape(h, w, 3).copy()
            buf.unmap(m)
            if buf.pts in maps:
                ready.append(buf.pts)
        except Exception:
            import traceback
            traceback.print_exc()
        return Gst.FlowReturn.OK

    pipe.get_by_name("dens").connect("new-sample", on_dens)
    pipe.get_by_name("video").connect("new-sample", on_video)
    bus = pipe.get_bus()
    pipe.set_state(Gst.State.PLAYING)
    ctx = GLib.MainContext.default()
    done = False
    t0 = None
    while not done or ready:
        while ctx.pending():
            ctx.iteration(False)
        msg = bus.pop()
        while msg:
            if msg.type == Gst.MessageType.EOS:
                done = True
            elif msg.type == Gst.MessageType.ERROR:
                pipe.set_state(Gst.State.NULL)
                raise SystemExit(f"pipeline error: {msg.parse_error()}")
            msg = bus.pop()
        if not ready:
            if not done:
                time.sleep(0.001)
            continue
        ready.sort()
        pts = ready.pop(0)
        t0 = pts if t0 is None else t0
        try:
            yield (pts - t0) / 1e9, frames.pop(pts), maps.pop(pts)
        except GeneratorExit:  # the caller stopped early (--seconds on a webcam)
            break
    pipe.set_state(Gst.State.NULL)


# ----------------------------------------------------------------------------- outputs
class Mqtt:
    """paho-mqtt, for the litert and torch backends (the imsdk backend uses qtimsgpub)."""

    def __init__(self, host: str, port: int, topic: str):
        import paho.mqtt.client as mqtt
        try:  # paho-mqtt 2.x needs the callback API version; 1.x has no such argument
            self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        except AttributeError:
            self.c = mqtt.Client()
        self.c.connect(host, port)
        self.c.loop_start()
        self.topic = topic

    def send(self, e: dict):
        self.c.publish(self.topic, json.dumps(e), qos=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--input", required=True, help="video file, or /dev/videoN (webcam)")
    ap.add_argument("--backend", choices=["imsdk", "litert", "torch"], default="imsdk")
    ap.add_argument("--model", help="imsdk, litert: the .tflite")
    ap.add_argument("--ckpt", help="torch: the DM-Count .pth")
    ap.add_argument("--qnn", action="store_true", help="litert: run on the NPU")
    ap.add_argument("--cpu", action="store_true", help="imsdk: run the model on the CPU")
    ap.add_argument("--size", default="960x544", help="model input WxH")
    ap.add_argument("--every", type=int, default=1, help="litert, torch: model every Nth frame")
    ap.add_argument("--out", type=Path, help="folder for video, frames.csv, events.jsonl")
    ap.add_argument("--no-video", action="store_true", help="skip drawing (throughput runs)")
    ap.add_argument("--show", action="store_true", help="also show the annotated video")
    ap.add_argument("--seconds", type=float, help="stop after this many seconds (a webcam runs until then)")
    ap.add_argument("--mqtt", metavar="HOST[:PORT]",
                    help="MQTT broker; events go to crowd/<scene>/events")
    a = ap.parse_args()

    scene = Scene.load(a.scene)
    w, h = map(int, a.size.lower().split("x"))
    mq = None
    if a.mqtt:
        host, _, port = a.mqtt.partition(":")
        mq = (host, int(port or 1883), f"crowd/{scene.name}/events")
    if a.backend == "imsdk":
        src = imsdk_frames(a.input, a.model, a.cpu, (h // 8, w // 8), mq)
    elif a.backend == "litert":
        src = litert_frames(a.input, a.every, make_litert(a.model, a.qnn, w, h))
    else:
        src = litert_frames(a.input, a.every, make_torch(a.ckpt, w, h))

    rule = SurgeRule(scene)
    mqtt = Mqtt(*mq) if mq and a.backend != "imsdk" else None
    out = a.out
    if out:
        out.mkdir(parents=True, exist_ok=True)
        fcsv = (out / "frames.csv").open("w", newline="")
        wr = csv.writer(fcsv)
        wr.writerow(["t", "total"] + [f"{z.name}_{k}" for z in scene.zones
                                      for k in ("count", "state")])
        fev = (out / "events.jsonl").open("w")
    vw = renderer = None
    n, t_start = 0, time.perf_counter()
    for t, frame, dmap in src:
        if a.seconds and t >= a.seconds:
            src.close()
            break
        events = rule.update(t, dmap)
        snap = rule.snapshot()
        for e in events:
            e["scene"] = scene.name
            print(json.dumps(e), flush=True)
            if out:
                fev.write(json.dumps(e) + "\n")
            if mqtt:
                mqtt.send(e)
            elif mq and "send" in IMSDK_PUB:
                IMSDK_PUB["send"](e)
        if out:
            wr.writerow([f"{t:.3f}", f"{dmap.sum():.1f}"] +
                        [v for z in scene.zones for v in (snap[z.name]["count"], snap[z.name]["state"])])
        if not a.no_video and (out or a.show):
            if renderer is None:
                fh, fw = frame.shape[:2]
                renderer = Renderer(fw, fh, scene.heat_max)
                if out:
                    vw = cv2.VideoWriter(str(out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 25, (fw, fh))
            renderer.draw(frame, dmap, scene, snap, clock=f"{int(t) // 60}:{int(t) % 60:02d}")
            if vw:
                vw.write(frame)
            if a.show:
                cv2.imshow("crowd density", frame)
                if cv2.waitKey(1) == 27:
                    break
        n += 1
    wall = time.perf_counter() - t_start
    if vw:
        vw.release()
    summary = {"frames": n, "wall_s": round(wall, 2), "fps": round(n / max(wall, 1e-9), 2),
               "backend": a.backend, "model": Path(a.model or a.ckpt).name, "every": a.every,
               "video": not a.no_video, "frame": f"{frame.shape[1]}x{frame.shape[0]}" if n else None,
               "governor": _governors()}
    print(json.dumps(summary))
    if out:
        fcsv.close()
        fev.close()
        (out / "run.json").write_text(json.dumps(summary, indent=2))


def _governors() -> str | None:
    """The CPU frequency governors in use when the run ended (Linux only), e.g. 'schedutil'."""
    gs = sorted({g.read_text().strip() for g in Path("/sys/devices/system/cpu").glob(
        "cpu[0-9]*/cpufreq/scaling_governor")})
    return ",".join(gs) or None


if __name__ == "__main__":
    main()
