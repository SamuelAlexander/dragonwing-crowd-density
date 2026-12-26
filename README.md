# Crowd density with Qualcomm IMSDK: count the people a detector can't see

On the densest MOT20 scene a person detector finds 37 of 195 people a frame. A density map counts 188, and alerts when a zone fills.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04; a USB webcam for the live mode  
**Software:** Qualcomm IMSDK 2.1 (the Docker image with its Python App Builder), Qualcomm AI Hub  
**Model:** DM-Count (VGG-19, UCF-QNRF weights) compiled by AI Hub to float and w8a8 TFLite, no training  
**Difficulty:** Intermediate  
**Time:** About 3 hours, most of it downloads  
**Repository:** https://github.com/SamuelAlexander/dragonwing-crowd-density

![Ten seconds of a station concourse filling up, in four numbered panels. 1 Frame: the camera view from above the concourse, people walking toward the camera. 2 Density map: the model's output, a grid of aqua to lime cells on dark ink with a dot where each person's head is, and the lines "cells add up to 64 people" and "56 + 5 in the zones, 3 outside", rising to 77. 3 People per zone: the frame with a soft aqua glow over each person's head and two zones, each a colored band along its edge fading inwards, Walkway and Kiosk side, each with its count; the walkway zone is red while its alert is on, its count on a large solid red chip going from 56 to 66, and the kiosk zone stays aqua. 4 Rule: a copper line of the walkway count over time with a dashed limit line at 55, with the rule's states as bands behind it over the chart's height: an amber band labeled "Climbing" from about 17 s, while the count climbs from about 41 toward the limit, then a red band labeled "Crowd alert" from about 21 s while the alert is on, and a tag above the chart that changes from "Walkway: Filling fast" to "Walkway: Over limit", the state in red](images/hero.gif)

## The problem

Stations, stadium exits and squares at events need to know when a zone fills faster than people can leave it. I wanted one fixed camera to give that number, and the usual tool, a person detector, falls behind exactly when the crowd grows.

A person detector counts boxes. In a crowd that stops working: heads overlap, bodies hide each other, and people far from the camera are a few pixels tall. On a busy station concourse it finds about two people in five, on a packed square one in five, and it doesn't get better as the crowd grows, when you need the number most.

Crowd counting research has a different kind of model for this. Instead of drawing a box around each person, a density model turns the frame into a heat map where every person adds up to 1, spread over a few cells around their head. Sum the map and you have the count; sum it inside a zone and you have the zone's count. No boxes, no box limit, no tracker.

This guide runs DM-Count, a density model from NeurIPS 2020, on the IQ-9075's NPU through Qualcomm's Intelligent Multimedia SDK (IMSDK), and builds an app around it: per-zone counts from a YAML file, a heat map overlay, and an alert when a zone stays over its limit or fills too fast, sent over MQTT.

What you'll learn:

- Why detection undercounts crowds, measured on MOT20 against labeled ground truth
- Compiling a PyTorch model that isn't in the AI Hub zoo for the IQ-9075, as float and w8a8 TFLite
- Getting a raw output tensor out of IMSDK with `qtimltflite ! appsink`, when no post-processing module fits
- Turning a density map into zone counts, and a count into an alert that doesn't flicker
- Checking a compiled model against its PyTorch original before trusting it

The alerts in this guide are advisory. This is a counting demo, not a certified crowd safety system, and the limits in its scene files are examples, not safe densities.

## See it in action

The pictures in this guide come from the PyTorch reference model on my computer, with the MOT labels beside them. The NPU's 8-bit build counts within 0.58 % of it on average (Step 4).

![The same night-time frame of a crowded square from above, twice. Left, labeled "Detection (YOLOX) 34 people": azure boxes on 34 people, mostly the ones standing apart, while groups in between have none; the strip under both reads "Annotated in this frame: 207 people". Right, labeled "Density map (DM-Count) 197 people": an aqua glow over most heads in the square, including the people packed together in the middle](images/compare-mot20-05.jpg)

MOT20-05, a square at night, frame 1601. The detector boxes 34 of the 207 people annotated in this frame; the density map counts 197. Look at the groups in the middle of the square: the detector gives them a box or two, the density map a glow on most heads.

![A stadium exit at night from above, twice. Left, "Detection (YOLOX) 38 people": boxes on people in the foreground, almost none on the crowd further back or behind the pillar. Right, "Density map (DM-Count) 153 people": an aqua glow over the whole crowd, back to the crossing at the top. The strip under both reads "Annotated in this frame: 171 people"](images/compare-mot20-03.jpg)

MOT20-03, a stadium exit at night, frame 2001: 171 annotated, 38 boxes (a bronze statue at the bottom left got one of them), 153 from the density map. The density map also misses some here, mostly people hidden behind others, who are labeled in MOT20 but not visible in the frame (Results).

![The stadium exit at four times speed, twice side by side, with a chart underneath. Left, "Detection (YOLOX)" with azure boxes, its count at or just under 50. Right, "Density map (DM-Count)" with an aqua glow on most heads, its count rising from about 130 to 160. In the chart, which runs over the whole sequence, the bone-white "Annotated" line and the copper "Density" line rise together from about 75 at the start; by the end the annotated line reaches 197 and the density line about 160, while the light blue "Detection" line runs at or just under the dashed line of IMSDK's 50-box cap.](images/stadium-exit-race.gif)

The same exit from 1:00 to 1:36 of the sequence, four times faster. Over the whole 96 s (every fourth frame, 602 frames; `results/media/race-mot20-03.json`) the detector sits at IMSDK's cap of 50 boxes in 297 frames while the annotated crowd grows from 78 to 199; the density count follows the crowd, 16.5 people off on average.

## How this works

![The same moment of the station concourse in four numbered panels: 1 Frame, the camera view; 2 Density map, a grid of aqua to lime cells on dark ink with a dot for each head, and the lines "cells add up to 85 people" and "72 + 8 in the zones, 5 outside"; 3 People per zone, the frame with a glow on each head, the walkway zone banded in red with "Walkway 72" on a large solid red chip and the kiosk zone in aqua with "Kiosk side 8"; 4 Rule, the walkway count over the first 36 seconds of the clip as a copper line, flat near 35 and then climbing past the dashed limit line at 55, with the rule's states as bands behind it: amber, labeled "Climbing", from about 17 s, while the count climbs from about 41, and red, labeled "Crowd alert", from about 21 s, once the zone fills fast, over the limit from about 27 s; and the tag "Walkway: Over limit" with the state in red](images/pipeline-strip.jpg)

This is a single frame of the clip at the top. The model turns the frame (1) into a grid of 120 x 68 cells (2), one cell for every 8 x 8 pixels of its 960 x 544 input. Each cell holds a fraction of a person; a person in the open puts about one person's worth into the few cells around their head, which is why panel 2 looks like scattered dots where people stand apart and a bright cloud where they are packed. The app adds up the cells inside each zone (3), and the rule (4) watches each zone's count over time.

![A frame of the night square with the density map over it. A small square outlines one person standing apart from the crowd, and a line leads to a magnified 5 by 5 grid of the map's cells next to the frame: most are empty, and three cells at the head hold nearly all of it. Under the grid: "These 25 cells add up to 1.13 of a person".](images/explain-one-head.jpg)

Zoomed in on MOT20-05 frame 1601: the person standing farthest from anyone else. The 25 cells around their head add up to 1.13 people. Add every cell of the map and you get 197, against 207 people annotated in the frame.

![How the app runs on the Dragonwing IQ-9075, in three panels. Left, the camera: a frame of the station concourse, from a video file or a USB webcam, and under it the density map that frame becomes, whose cells add up to 85 people. Middle, the board, inside Qualcomm IMSDK, one card per step with where it runs: v4l2h264dec decodes the H.264 video on the video codec (or v4l2src captures the webcam). Then two lanes: qtimlvconverter resizes each frame to 960 x 544 on the GPU, qtimltflite runs DM-Count on the NPU and an appsink hands the 120 x 68 cells to Python; beside them qtivtransform converts the frame to BGR on the GPU. Both lanes meet in crowd_app.py, tagged as your code, which adds up the cells in each zone and watches every count, its rule written in amber and red: "Climbing", then "+15 in 10 s, or over 55 for 3 s: alert". After it, all on the CPU, qtimsgpub publishes each alert's start and end over MQTT (a red arrow), render.py draws the map, the zones and their counts, and OpenCV writes the annotated MP4. Right, the board run's MQTT messages, newest first: a green-framed "All clear, walkway back to 47" at 57.8 s, then two solid red cards, "Crowd alert, walkway 61, over the limit" at 27.1 s and "Crowd alert, walkway 48, filling fast" at 20.4 s; under them the screen at 36 s, framed in red, its walkway zone red with the count of 72 on a solid red chip](images/how-it-works.png)

| Element | Runs on | Job |
|---|---|---|
| `v4l2h264dec` or `v4l2src` | video codec, USB | Decodes an H.264 file into hardware buffers, or captures the webcam |
| `qtimlvconverter` | GPU | Resizes each frame to the model's 960 x 544 input |
| `qtimltflite` | NPU | Runs DM-Count through the QNN delegate |
| `appsink` | CPU | Hands the raw density map to Python, 8,160 numbers per frame, already as floats: with the 8-bit build, `qtimltflite` converts the int8 output back to people per cell |
| `qtivtransform` | GPU | Converts the frame to BGR for the overlay |
| `zones.py`, `render.py` | CPU | Zone counts, the alert rule, the heat map overlay |

IMSDK has post-processing modules for boxes, poses and segmentation masks, but none for a density map. So the app stops the pipeline at the model's output with an `appsink` and does the rest in NumPy: summing 8,160 numbers per zone is cheap.

### A scene is a YAML file

```yaml
name: mot20-02
title: Station concourse
camera: MOT20-02        # shown top right on the overlay
smooth_s: 1.0           # counts are smoothed over this many seconds
heat_max: 0.12          # people per map cell drawn at full color
zones:
  - name: walkway
    label: Walkway
    polygon: [[0.26, 0.0], [0.66, 0.0], [0.66, 0.45], [0.72, 1.0], [0.0, 1.0],
              [0.0, 0.55], [0.07, 0.38], [0.14, 0.22], [0.26, 0.15]]
    limit: 55           # people
    hold_s: 3           # over the limit this long: "Over limit"
    rise: 15            # this many more people ...
    window_s: 10        # ... within this many seconds: "Filling fast"
  # the kiosk side zone follows in configs/mot20-02.yaml
```

Coordinates are fractions of the frame, so the same file works at any resolution. A zone goes **over limit** when its smoothed count stays at or above `limit` for `hold_s` seconds, and **filling fast** when its count rose by `rise` people within `window_s` seconds, even below the limit. Before either, the overlay turns the zone amber, "Climbing", when the count has risen by half of `rise`, or has just passed the limit. An alert clears only once the count has dropped under 85 % of the limit and stopped rising fast, so a count hovering at the limit doesn't flicker the alert on and off. A zone that fills fast and then passes its limit is one alert: `surge_start`, then `high_start`, then `high_end`.

Limits are in people. If you know a zone's floor area, add `area_m2` and the events also carry people per square meter. The limits in `configs/` are mine, picked to show the rule on this clip; a real site sets its own from its floor plan and crowd plan.

## What you need

- A Dragonwing IQ-9075 EVK running Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device), and SSH access to it
- A computer with Python 3.12 for compiling and checking the model. Clone this repository there too, and set up its environment in the repository folder:

  ```bash
  git clone https://github.com/SamuelAlexander/dragonwing-crowd-density.git
  cd dragonwing-crowd-density
  python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
  ```

  `requirements.txt` pins the versions that worked. **Gotcha:** keep PyTorch at 2.15. DM-Count's checkpoint is in PyTorch's old file format, and 2.16 refuses to open it ("Cannot use `weights_only=True` with a checkpoint that is not in the zipfile format")

- A free [Qualcomm AI Hub](https://aihub.qualcomm.com) account. Its Python client comes with `requirements.txt`; give it your API token with `qai-hub configure --api_token YOUR_TOKEN`
- DM-Count's code and weights, cloned inside this repository's folder (git ignores it): `git clone https://github.com/cvlab-stonybrook/DM-Count.git`. The UCF-QNRF checkpoint, `pretrained_models/model_qnrf.pth` (86 MB), is in the repository
- MOT20's training set (5 GB) from https://motchallenge.net/data/MOT20/, unzipped to `~/Datasets/crowd-density/mot20/`, for Steps 2, 5 and 7. Steps 1 and 7 also need MOT16's training set (`~/Datasets/mot/MOT16/train/`: Step 1's calibration frames, and MOT17-04's frames in `MOT16-04/`) and MOT17's labels for MOT17-04 (`~/Datasets/mot/MOT17Labels/train/MOT17-04-DPM/gt/gt.txt`), from https://motchallenge.net/data/MOT16/ and https://motchallenge.net/data/MOT17/. Other places work: the scripts read `MOT20`, `MOT16` and `MOT17L` from the environment (`scripts/run_eval.sh`)
- For the detection comparison in Step 7, YOLOX w8a8 from AI Hub's model zoo: on https://huggingface.co/qualcomm/Yolo-X, download the pre-exported TFLITE w8a8 file (`yolox-tflite-w8a8.zip`, QAIRT 2.51 like the build I used; the page listed release v0.68.0 on 2026-12-10), unzip it and put its `yolox.tflite` in `models/yolox_w8a8/`
- `ffmpeg` on the computer, to make the scene clip in Step 5
- About 5 GB of free disk on the board for the container image

**Licenses.** DM-Count's code is MIT, but its weights were trained on UCF-QNRF, a research dataset whose page gives no license for other use, so treat them as non-commercial. MOT16, MOT17 and MOT20 are [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Fine for learning and for this guide; for a product, train on data you may use commercially.

## Step 1: compile DM-Count with AI Hub

DM-Count isn't in the AI Hub model zoo, so `scripts/aihub_compile.py` goes through AI Hub's own API: it loads the checkpoint into a PyTorch copy of the network (`scripts/dmcount.py`), traces it at 960 x 544, and submits it. AI Hub compiles the trace to ONNX, quantizes it if asked, and compiles that to TFLite for the IQ-9075. The repository doesn't ship the compiled models: DM-Count's weights were trained on a research dataset, so you compile your own from the original checkpoint, under its authors' terms.

The w8a8 build needs calibration frames first: 20 to 40 frames (`.jpg` or `.png`) like the ones you will count, in a folder `calib/` in the repository folder, none of them from your test set. I used four evenly spaced frames from each of MOT16-02, -05, -09, -10, -11 and -13, which the evaluation never sees, plus 3 frames each from three stock clips (`test-data/SOURCES.md`): 33 in all, hence `--limit 33` (the default is 32). This makes the 24 MOT16 frames; add a few frames of your own scenes the same way:

```bash
mkdir -p calib
for s in MOT16-02 MOT16-05 MOT16-09 MOT16-10 MOT16-11 MOT16-13; do
  n=$(ls ~/Datasets/mot/MOT16/train/$s/img1 | wc -l)
  for k in 1 2 3 4; do f=$(printf %06d $((n * k / 5))); cp ~/Datasets/mot/MOT16/train/$s/img1/$f.jpg calib/${s}_$f.jpg; done
done
```

```bash
python scripts/aihub_compile.py --ckpt DM-Count/pretrained_models/model_qnrf.pth \
  --height 544 --width 960 --precision float --out models/
python scripts/aihub_compile.py --ckpt DM-Count/pretrained_models/model_qnrf.pth \
  --height 544 --width 960 --precision w8a8 --calib calib/ --limit 33 --out models/
```

You get `models/dmcount_qnrf_960x544_float.tflite` and `..._w8a8.tflite`, each with a `.jobs.json` that records its AI Hub job IDs.

The w8a8 build still takes and returns float32, so something has to convert every frame to floats and back. Add `--quantize-io` for a build whose input and output are 8-bit too, `..._w8a8_qio.tflite`: its input scale is 1/255 with a zero point of -128, so each pixel byte maps to one input value with a shift of 128 and no division. That is the build the app uses on the board. My two w8a8 builds share one AI Hub quantize job on the same 33 frames (`results/aihub/`), which is why their accuracy matches exactly in Step 4.

```bash
python scripts/aihub_compile.py --ckpt DM-Count/pretrained_models/model_qnrf.pth \
  --height 544 --width 960 --precision w8a8 --calib calib/ --limit 33 --quantize-io --out models/
```

Two changes to the model make it fit IMSDK. The ImageNet normalization moves inside the network, so the input is plain RGB scaled to 0 to 1, and the input is channels-last (NHWC), which is what `qtimlvconverter` produces.

**Gotcha:** AI Hub's raw compile path returns a channels-first model (1 x 3 x 544 x 960) unless you ask otherwise. The script passes `--force_channel_last_input image`. The output needs nothing: with one channel, both layouts are the same bytes.

**Gotcha:** right after a compile job finishes, downloading its model can fail with "Model file has not yet been uploaded". It is a race, not a failed job; the script waits and retries.

**Gotcha:** the script sends AI Hub a traced TorchScript model. The client (0.53.0) warns that this is deprecated and will be removed in a future release, in favor of `torch.export`. It works today; if a newer client refuses it, go back to the pinned version.

AI Hub can also profile the model on a farm IQ-9075 (`--profile`). I profiled my first float and w8a8 builds, which still had channels-first input: every layer landed on the NPU (28 of 28 float, 30 of 30 w8a8), and the farm timed w8a8 at 11.2 ms against 85.8 ms for float. Farm timings are only good for comparing builds; Step 4 measures the board.

## Step 2: check the model on your computer

Before the board, check that the compiled model counts what PyTorch counts. `scripts/npu_vs_ref.py prepare` copies 50 MOT20 frames into `test-data/npu_check/` and saves the PyTorch density map for each; `run` counts the same frames with a TFLite model and compares, frame by frame, the count and the whole map:

```bash
python scripts/npu_vs_ref.py prepare
python scripts/npu_vs_ref.py run --model models/dmcount_qnrf_960x544_w8a8_qio.tflite \
  --out results/npu_vs_ref/w8a8_qio_maccpu.csv
```

On my computer's CPU, the w8a8 build with 8-bit input and output was 0.58 % off PyTorch's count on average and 2.39 % at worst, and every map correlated at 0.993 or better with PyTorch's. Yours will differ a little: when I rebuilt the model from these steps on 2026-12-24, with the pinned versions, it came out 0.59 % off on average and 2.89 % at worst (`results/npu_vs_ref/w8a8_qio_maccpu_rebuild.json`). The pass mark is every frame within 5 % and every map above 0.95. I had expected 8-bit activations to flatten the small density values and bias the count; on the CPU they don't. The NPU has its own 8-bit kernels, so the same check runs there in Step 4.

## Step 3: run IMSDK on Ubuntu in Docker

This guide uses Qualcomm's QIM SDK 2.1 container, `qimsdk-python:2.1.0`. I pulled it on 2026-12-10 as `latest`, a tag that has since moved to 2.2.0. On the board:

1. Install Docker, the MQTT broker, git, and Python's `venv` for Step 4:

   ```bash
   sudo apt update
   sudo apt install docker.io mosquitto mosquitto-clients git curl python3-venv
   ```

2. Add Qualcomm's device and environment files for the IQ-9075 from [Qualcomm's Docker page](https://imsdkdocs.qualcomm.com/advanced/docker), and pull the image (3.99 GB as docker reported it on my board, `results/board_facts/`):

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0
   ```

3. Clone this repository and start the container:

   ```bash
   git clone https://github.com/SamuelAlexander/dragonwing-crowd-density.git ~/projects/dragonwing-crowd-density
   cd ~/projects/dragonwing-crowd-density
   ./scripts/start_container.sh
   ```

   The script runs Qualcomm's documented `docker run` as a container named `qimsdk-crowd`, with this folder at `/home/qimsdk/crowd`, any USB webcam, and the board's `libmosquitto`, which IMSDK's MQTT publisher needs and the image lacks.

## Step 4: check the NPU against PyTorch

Copy `models/` and `test-data/npu_check/` from your computer into the repository on the board, then, on the board itself (not in the container):

```bash
./scripts/board_run.sh
```

It makes a Python environment with LiteRT on first use, runs Step 2's check on the NPU for each build through Qualcomm's QNN delegate, then pins the CPU governor to `performance` and times each build: on the NPU in the delegate's default mode and with `htp_performance_mode` set to 1, and float and w8a8 on 8 CPU threads. The delegate, `/usr/lib/libQnnTFLiteDelegate.so`, is in the package `qairt-libs`, which comes along when you install `libqnn1` from Qualcomm's package archive. Each timing is 5 warm-up runs and 50 timed invokes, logged with the governor and mode to `results/bench_log.csv`. The governor goes back to `schedutil` at the end.

On my board every build passed (`results/npu_vs_ref/*_htp.json`). Float, which the NPU runs as 16-bit floats, was 0.03 % off PyTorch's count on average and its maps correlated at 1.00. Both w8a8 builds were 0.58 % off on average and 3.09 % at worst, with every map correlating at 0.991 or better: the same mean error as on my computer's CPU (worst frame 2.39 % there), well inside the 5 % mark. The timings are in Results.

## Step 5: run a scene

MOT20 ships JPEG frames, so first make a clip of MOT20-02 on your computer, in the repository folder, and copy it to the same place on the board. It starts at frame 1001, 40 s in: before that the camera tilts (Step 6).

```bash
mkdir -p test-data/mot20-02
ffmpeg -framerate 25 -start_number 1001 \
  -i ~/Datasets/crowd-density/mot20/MOT20/train/MOT20-02/img1/%06d.jpg \
  -c:v libx264 -profile:v high -pix_fmt yuv420p \
  -bsf:v h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1 \
  test-data/mot20-02/clip.mp4
```

**Gotcha:** the `-bsf:v h264_metadata=...` part writes bt709 color information into the stream. A clip made from JPEG frames has none, and the board's hardware decoder refuses it: the pipeline stops before the first frame with "not-negotiated". The fix needs no re-encode, so it also works on a clip you already have (`-c:v copy` plus the same `-bsf:v`).

The container image has no Pillow, which the overlay uses for its text. Install it once in the container:

```bash
sudo docker exec -u root qimsdk-crowd sh -c "apt-get update && apt-get install -y python3-pil"
```

Then, on the board, run the app on it inside the container:

```bash
sudo docker exec qimsdk-crowd python3 /home/qimsdk/crowd/scripts/crowd_app.py \
  --scene /home/qimsdk/crowd/configs/mot20-02.yaml \
  --input /home/qimsdk/crowd/test-data/mot20-02/clip.mp4 \
  --backend imsdk --model /home/qimsdk/crowd/models/dmcount_qnrf_960x544_w8a8_qio.tflite \
  --out /home/qimsdk/crowd/results/mot20-02
```

You get `annotated.mp4` with the heat map and zones drawn on, `frames.csv` with each zone's count and state per frame, `events.jsonl` with every alert's start and end, and `run.json` with the run's speed.

On my board the 71 s clip ran at 7.01 FPS with the overlay drawn and written to the MP4, and at 47.8 FPS with `--no-video`, with the CPU governor pinned to `performance` (`results/board-app/pinned/`; on the default `schedutil` it was 6.95 and 46.9). It raised "filling fast" on the walkway at 20.4 s and "over limit" from 27.1 to 57.8 s, within 0.4 s of the surge timeline in Results, which comes from the same model in PyTorch (`results/timeline/`). The same app runs on a computer with `--backend torch` or `litert`.

## Step 6: draw your own zones

Copy `configs/mot20-02.yaml`, grab a frame from your camera, and draw each zone as a polygon in fractions of the frame. My first zones on MOT20-02 were wrong in three ways, and a review on real frames against the labels caught them:

- **Check the camera is fixed first.** `scripts/camera_motion.py <clip>` matches features on each second of the clip to one reference frame and reports how far the view moves. MOT20-02's camera tilts by 213 px (20 % of the frame height) in its first seconds and settles in stages: still 72 to 90 px off from 10 to 20 s, then a last slide of about 45 px that ends near 38 s. From 40 s on it stays within about 50 px of the view at 40 s, 5 % of the frame height (`results/camera_motion/`). My first zones, drawn on one frame, sat on the wrong floor early in the clip, and two of their "filling fast" alerts, at 10 and 29 s (`results/timeline/mot20-02-first-zones-full_alerts.json`), were the camera moving, not people arriving. So the scene clip starts at 40 s.
- **Draw in head space.** The density map puts each person on their head, so a zone must contain the heads of the people standing on its floor, which sit well above their feet in the picture. Where nobody's head can be (the ceiling, beyond the far door), extend the zone to the frame edge rather than stopping at the last row of heads: it costs nothing and absorbs a little camera drift.
- **Put edges in empty bands, and leave out people who aren't on your floor.** An edge through a stream of people splits them between two zones and makes both counts wobble. The divider here runs along the right side of the information pillar, the emptiest column. The kiosk zone's top edge runs between the café staff behind their counter and the floor, which took its average overcount against the labels on the same 71 s from 3.9 people to 0.6, and its mean absolute error from 4.0 to 1.6 (`results/timeline/mot20-02-first-zones_zone_errors.json` against `mot20-02_zone_errors.json`).

Set `heat_max` so the overlay is readable: it is the density, in people per map cell, drawn at full color. A camera close to the crowd wants a low value (MOT20-02 uses 0.12), a wide view of a distant crowd a high one (0.7 for the crossing in Limits).

## Step 7: check the counts against MOT20

MOT20 labels every person in every frame, hidden ones included, which makes it a counting test as well as a tracking one. On your computer, `scripts/run_eval.sh` counts one frame a second of each sequence with DM-Count (PyTorch) and with YOLOX, the person detector Qualcomm's IMSDK samples use, and `scripts/summarize_eval.py` writes the table in Results:

```bash
./scripts/run_eval.sh
python scripts/summarize_eval.py
```

YOLOX runs the way an IMSDK detection pipeline would: the frame letterboxed to 640 x 640, people only, confidence 0.30, overlapping boxes merged, at most 50 boxes: the most `qtimlpostprocess` allows (its `results` property, range 0 to 50, default 5; `results/board_facts/`). The CSVs keep the uncapped count too. The zone timeline in Results comes from the same run: `python scripts/render_visuals.py timeline --scene configs/mot20-02.yaml --start 40` writes its counts, alerts and per-zone errors to `results/timeline/`.

## Step 8: send the alerts over MQTT

Start a subscriber in a second shell on the board, then add `--mqtt 127.0.0.1` to Step 5's command. With the IMSDK backend the app publishes through IMSDK's own MQTT element, `qtimsgpub`, by calling its `add-publish` signal with each event, so the container needs no Python MQTT package; on a computer it uses `paho-mqtt`.

```bash
mosquitto_sub -h 127.0.0.1 -t 'crowd/#' -v
```

Each alert start and end goes to `crowd/<scene>/events` as one JSON object, the same lines as `events.jsonl`. From my board, during the Step 5 run (`results/board-app/mosquitto_sub.log`):

```
crowd/mot20-02/events {"t": 20.44, "zone": "walkway", "event": "surge_start", "count": 48.3, "limit": 55, "rise": 15.1, "scene": "mot20-02"}
crowd/mot20-02/events {"t": 27.12, "zone": "walkway", "event": "high_start", "count": 60.6, "limit": 55, "rise": 17.7, "scene": "mot20-02"}
crowd/mot20-02/events {"t": 57.8, "zone": "walkway", "event": "high_end", "count": 46.7, "limit": 55, "rise": 0.0, "scene": "mot20-02"}
```

**Gotcha:** publish with `qtimsgpub`'s `add-publish` signal, not by pushing buffers into it from an `appsrc`. My first version pushed each event as a buffer: without the video branch it worked, once each payload ended in a NUL byte (qtimsgpub reads a C string), but with the video branch in the pipeline nothing arrived in two full runs, though the app raised the same three events and a `mosquitto_pub` test message reached the subscriber at once. With `add-publish` every event arrives, with or without the video (`results/board-app/README.md`).

## Step 9: go live with a webcam

Plug the webcam in and run `./scripts/start_container.sh` again, because the container only sees cameras that were there when it started. That makes a new container, so repeat Step 5's Pillow install too. Then pass its device as the input: `--input /dev/video2` (with IMSDK installed, the first USB webcam is `/dev/video2`). Draw the zones for your own view (Step 6). On my board a Logitech MX Brio at 1280x720 and 30 FPS ran end to end (`results/board-webcam/`, `configs/webcam.yaml`, one zone over the whole view): without drawing it took 600 frames, 20 s of camera time, in 23.3 s including start-up, so it kept pace with the camera; with the overlay it drew 14.5 FPS, so its lag grew. Both with the governor on `schedutil` and the NPU in its default mode. Add `--seconds 60` to stop a live run cleanly; Ctrl-C leaves the MP4 unfinished.

**Gotcha:** don't test it by walking up to a desk webcam. In the last 0.4 s of my run someone came close to the lens, and the count climbed from 0 to 2.7 and fell back within a few frames, for one person (`results/board-webcam/run/frames.csv`; the video stays private, it shows my office). The model was trained on crowds, where heads are small; a face close to the lens is outside what it knows. Mount the camera high and far enough that heads are small, as on a platform or concourse, and test it on people walking through the view.

## Results

Density count and detection count against MOT's labels, one frame a second (`results/eval/summary.md`, PyTorch reference on my computer):

| Sequence | Scene | Frames | Annotated | Density count | Density error | Detection count | Detection error |
|---|---|---|---|---|---|---|---|
| MOT17-04 | Street at night, from above | 35 | 45.1 | 36.1 | 9.0 | 20.7 | 24.4 |
| MOT20-01 | Station concourse | 18 | 46.1 | 52.1 | 5.9 | 19.8 | 26.3 |
| MOT20-02 | Station concourse, filling | 112 | 55.4 | 57.0 | 4.1 | 22.2 | 33.2 |
| MOT20-03 | Stadium exit at night | 97 | 130.4 | 113.8 | 16.9 | 46.8 | 83.6 |
| MOT20-05 | Square at night | 133 | 194.9 | 188.3 | 9.4 | 37.1 | 157.8 |
| All | | 395 | | | 9.6 | | 86.4 |

Counts are means over frames; the error is the mean absolute difference from the annotated count, in people.

![A scatter chart of 395 frames: people counted against people annotated, from 30 to 220. The density map's copper dots follow the diagonal where counted equals annotated, sagging below it between about 120 and 185 annotated people, with mean error 9.6. The detection's bone-white dots stay between 12 and 50 whatever the crowd, flattening against a line marked "IMSDK's box cap (50)", with mean error 86.4](images/counts-vs-truth.png)

Every evaluated frame. The density map follows the crowd, reading low on part of the stadium exit; detection stops rising at about 50 people in view. The 50-box cap is not the main reason: 54 of the 395 frames hit it, and without the cap the detector finds 49.2 people a frame on MOT20-03 instead of 46.8, against 130.4 annotated, and 37.2 instead of 37.1 on MOT20-05 (`results/eval/summary.md`). The detector doesn't see most of a dense crowd.

The same 395 frames, grouped by how many people are annotated in them (`results/eval/summary.md`). MAPE is the miss as a share of the crowd, averaged over frames:

| Annotated people in the frame | Frames | Density MAE | Density MAPE | Detection MAE | Detection MAPE |
|---|---|---|---|---|---|
| 0 to 49 | 106 | 5.9 | 14 % | 22.2 | 51 % |
| 50 to 99 | 83 | 4.9 | 7 % | 45.3 | 61 % |
| 100 to 149 | 38 | 14.3 | 12 % | 70.2 | 59 % |
| 150 to 199 | 128 | 13.6 | 8 % | 144.4 | 78 % |
| 200 or more | 40 | 11.6 | 6 % | 171.8 | 83 % |

I expected detection to hold up on the sparse frames. It doesn't: even under 50 people it misses about half of them. Part of that is people nobody could box, hidden behind others, but not most of it: counted against only the people at least a quarter visible, detection still misses 10.3, 11.4 and 17.0 a frame on the three sparsest sequences (MOT20-01, MOT20-02 and MOT17-04, with 30 to 38 visible people a frame), a third to almost half of them (`results/eval/run_eval.log`). The density map's miss stays between 6 and 14 % at every size.

The density map undercounts where people are hidden. MOT20's labels include people behind others; DM-Count can only count what is in the picture. On MOT20-03, 115.5 people a frame are at least a quarter visible, and the density map counts 113.8. On the two concourse sequences and the square it does the opposite and counts more than the visible people, close to everyone annotated (on MOT20-05, 188.3 against 159.2 visible). Scored only against people at least a quarter visible, over all 395 frames, the density map is off by 19.5 people a frame and the detector by 63.2.

![A chart of the walkway zone's count over the 71 seconds of the scene clip, MOT20-02 from 40 s. The annotated count in bone white starts at 43, dips to 33, climbs to 86 and falls back to 22; the density map in copper follows it closely and peaks about 8 people lower; the detection in dashed light blue stays between 14 and 22 throughout. A dashed line marks the limit of 55. Behind the lines, the density map's rule as bands over the chart's height: amber, labeled "Climbing", from about 17 seconds while the count climbs from about 41 people, then red, labeled "Crowd alert", from about 21 seconds to 58 seconds: filling fast, then over the limit from 27 seconds](images/surge-timeline.png)

The surge rule on the walkway, run on three counts of the same 71 s: the labels, the density map, and the detector. From the labels, the rule raises "filling fast" at 17.4 s and the zone is over its limit from 24.8 to 56.0 s. From the density map: "filling fast" at 20.6 s and over the limit from 26.8 to 58.0 s. The alerts start 3.2 and 2.0 s later than the labels' because on the way up the density map counts a few people fewer (51.8 against 55.7 at 22 s), and the alert ends 2.0 s later because on the way down it counts a few more (53.5 against 46.6 at 56 s). From the detector: nothing, ever, because its count stays under 23 after smoothing (`results/timeline/`). Per zone, against the labels' head points, the density count is off by 4.9 people on the walkway (3.1 under on average) and by 1.6 on the kiosk side (0.6 over); the detector is 34.8 under on the walkway.

| On the IQ-9075 | float | w8a8 | w8a8, 8-bit input and output |
|---|---|---|---|
| NPU count vs PyTorch, mean / worst error | 0.03 % / 0.12 % | 0.58 % / 3.09 % | 0.58 % / 3.09 % |
| NPU invoke, default mode | 143.9 ms | 21.3 ms | 20.0 ms |
| NPU invoke, `htp_performance_mode` 1 | 102.4 ms | 15.5 ms | 14.6 ms |
| CPU invoke, 8 threads | 2,264 ms | 482 ms | not run |

Timings ran with the CPU governor pinned to performance; the accuracy row comes from Step 4, before pinning. Invoke times are the mean of 50 runs after 5 warm-up runs: setting the input and running the model, nothing else (`results/bench_log.csv`). In the NPU's default mode, the w8a8 column is 6.7 times faster than float and 23 times faster than the same model on all eight CPU cores; with `htp_performance_mode` 1, 6.6 and 31 times. Preparing the graph on the NPU takes 1.5 to 1.6 s once per process, outside these times.

The whole app on the board, w8a8 with 8-bit input and output, the NPU in its default mode, on the 71 s MOT20-02 clip at 1080p: 47.8 FPS end to end without drawing (decode, resize, model, zones, rule and MQTT), and 7.01 FPS when Python also draws the overlay and writes every 1080p frame to an MP4, with the governor pinned to `performance` (`results/board-app/pinned/`). On `schedutil` the same runs gave 46.9 and 6.95 FPS (`results/board-app/schedutil/`): the governor barely matters here. The drawing is the slow part, not the model.

## Limits

Three stock clips with no ground truth, one frame each; the counts, frame times and overlay settings are in `results/stills/`.

![A station plaza from high up, twice. Left, "Detection (YOLOX) 10 people": ten small boxes on a plaza of a few hundred people. Right, "Density map (DM-Count) 203 people": an aqua glow on the walkers across the plaza, and a bright lime and white blob on the left over a café terrace where people sit close together](images/compare-plaza.jpg)

**Everyone counts, not only the people you mean.** The brightest blob on this plaza, on the left, is a café terrace: people sitting close together at small tables. The map is right to count them, but they aren't part of the flow. If a zone is about people walking through, draw it around seating and queues.

![A busy road crossing at night from a high building, twice. Left, "Detection (YOLOX) 0 people". Right, "Density map (DM-Count) 659 people": the crowd on the crossing washed in aqua and lime](images/compare-crossing.jpg)

**Small people in a wide frame.** At this distance people are a few pixels tall after the detector shrinks the 1080p frame to 640 x 640, and it finds none. Cutting the frame into tiles would help the detector; I compare against the stock IMSDK pipeline, which doesn't. I have no ground truth for this clip, so the 659 is unchecked.

![Commuters waiting at a train door at eye level, twice. Left, "Detection (YOLOX) 12 people": large overlapping boxes on the people nearest the camera. Right, "Density map (DM-Count) 31 people": aqua glows on most heads, none on the two people closest to the camera](images/compare-platform.jpg)

**Close up, at eye level.** DM-Count was trained on photos of large crowds, where a head is small. On this platform the two people closest to the camera get nothing, while some of the next largest heads count as more than one person each. A density camera belongs high up, looking down at the crowd.

- **Hidden people.** A density map counts what the camera sees. Where many people stand behind others, it reads low against a label count that includes them (MOT20-03 in Results).
- **No identities.** The app knows how many, not who, and it doesn't track anyone. For per-person questions (how long did they wait, which way did they go) you want detection and tracking, on scenes sparse enough for them.
- **Advisory only.** The limits in `configs/` are examples. This is not a certified crowd safety system.

## Project structure

```
dragonwing-crowd-density/
├── configs/                scene files: MOT20-02's zones, limits and overlay, and a webcam starter
├── scripts/
│   ├── crowd_app.py        the app: IMSDK, LiteRT or PyTorch, file or webcam in
│   ├── zones.py            zone counts and the surge rule
│   ├── render.py           the heat map overlay and zone tags
│   ├── brand_tokens.py     the overlay's colors and fonts
│   ├── dmcount.py          DM-Count in PyTorch, with the normalization inside
│   ├── aihub_compile.py    trace, compile and quantize with AI Hub
│   ├── npu_vs_ref.py       a TFLite's maps against PyTorch's, frame by frame
│   ├── bench.py            invoke timing, each run logged in results/bench_log.csv
│   ├── board_run.sh        the NPU check and every timing, on the board
│   ├── pinned_run.sh       the app's two speed runs, governor pinned or not, on the board
│   ├── camera_motion.py    is the camera fixed? run it before drawing zones
│   ├── eval_counts.py      density counts on MOT frames
│   ├── detect_counts.py    YOLOX counts on the same frames
│   ├── run_eval.sh         both, on every sequence in Results
│   ├── summarize_eval.py   the Results table
│   ├── mot.py              MOT frames and labels
│   ├── render_visuals.py   the comparison frames and charts in this guide
│   ├── hero_pipeline.py    the four-panel clip at the top
│   ├── render_diagram.sh   the how-it-works diagram, from images/src/
│   ├── media_runs.sh       dense runs for the video clips (every 2nd to 4th frame)
│   ├── render_media.py     the video clips: detection against density, how the map counts
│   ├── brand_mark.py       the author's brand for the pictures and clips (its files are not in this repository)
│   ├── brand_photos.py     the cover photo: the night square with its density map
│   ├── media_render.sh     every clip, into media/
│   ├── gif_swatch.py       the brand colors a README GIF's palette must keep
│   ├── start_container.sh  starts the IMSDK container for this project
│   └── tests/              the surge rule on synthetic maps, no board needed
├── test-data/SOURCES.md    where every clip and dataset comes from, and its license
├── results/                the runs behind this guide's numbers
├── images/                 the pictures in this guide; src/ holds the diagram's pages, hackster/ the tables as pictures
├── requirements.txt        Python packages for the computer side
├── verify                  tests, the regenerated Results table, the NPU check, the README and brand checks
├── LICENSE                 Apache-2.0
├── licenses/               DM-Count's MIT license
└── assets/fonts/           the overlay's font
```

## Going further

- **A smaller input per zone.** At 960 x 544 the model sees the whole frame. Cropping each zone and running the model on the crop puts more pixels on far-away people.
- **People per square meter.** Measure each zone's floor area and add `area_m2`: the events then carry a density a crowd plan can use.
- **Detection and density together.** Use the detector where people are large and apart, and the density map where they aren't.

## Credits

- DM-Count: B. Wang, H. Liu, D. Samaras, M. Hoai, "Distribution Matching for Crowd Counting", NeurIPS 2020; code MIT, https://github.com/cvlab-stonybrook/DM-Count; weights trained on UCF-QNRF (research use)
- UCF-QNRF: H. Idrees et al., "Composition Loss for Counting, Density Map Estimation and Localization in Dense Crowds", ECCV 2018, https://www.crcv.ucf.edu/data/ucf-qnrf/. None of its images are in this repository
- MOT20: P. Dendorfer et al., "MOT20: A benchmark for multi object tracking in crowded scenes", arXiv:2003.09003, CC BY-NC-SA 3.0, https://motchallenge.net/data/MOT20/. The MOT20 frames in `images/` are resized or cropped, with overlays added; they and the charts drawn from MOT20 and MOT17-04 are under the same license
- MOT17 and MOT16: A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831, CC BY-NC-SA 3.0, https://motchallenge.net/data/MOT17/
- YOLOX (Megvii, Apache-2.0), in Qualcomm's w8a8 build from AI Hub
- Stock footage from Pexels under the Pexels license; every clip and page is in `test-data/SOURCES.md`
- The IQ-9075 EVK photo in the diagram is Qualcomm's [product image](https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk), cut out and toned down
- Montserrat by Julieta Ulanovsky and contributors, SIL Open Font License 1.1 (`assets/fonts/OFL.txt`)

## License

The code is Apache-2.0, see `LICENSE`, except the network layers in `scripts/dmcount.py`, which come from DM-Count (MIT, `licenses/DM-Count-MIT.txt`). It doesn't cover the pictures: those made from MOT20 and MOT17 are [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), the three from stock clips fall under the Pexels license, and the board photo is Qualcomm's (Credits). The DM-Count weights and the datasets are not in this repository.
