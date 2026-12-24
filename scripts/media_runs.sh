#!/bin/bash
# Dense runs for the media clips (scripts/render_media.py): density (PyTorch reference,
# QNRF, 960x544) and YOLOX counts on consecutive frames, not one a second.
#   MOT20-03 (stadium exit): every 4th frame over the whole 96 s, for a 4x time-lapse.
#   MOT20-05 (square): every 2nd frame for 10 s from frame 1601, shown in real time.
#   MOT17-04 (street, moderate crowd): every 3rd frame over the whole 35 s, real time.
# Writes results/media/*.csv; maps and boxes go to results/eval/{maps,boxes}/<name>.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MOT20=${MOT20:-$HOME/Datasets/crowd-density/mot20/MOT20/train}
MOT16=${MOT16:-$HOME/Datasets/mot/MOT16/train}
MOT17L=${MOT17L:-$HOME/Datasets/mot/MOT17Labels/train}
CKPT=${CKPT:-DM-Count/pretrained_models/model_qnrf.pth}
YOLOX=${YOLOX:-models/yolox_w8a8/yolox.tflite}
M=results/media E=results/eval
run() {  # name seq_dir every start limit [gt]
  local name=$1 seq=$2 every=$3 start=$4 limit=$5 gt=${6:-}
  local g=(); [ -n "$gt" ] && g=(--gt "$gt")
  $PY scripts/eval_counts.py --seq "$seq" ${g[@]+"${g[@]}"} --backend torch --ckpt "$CKPT" --size 960x544 \
      --every "$every" --start "$start" --limit "$limit" --out $M/${name}_density.csv --save-maps $E/maps/$name
  $PY scripts/detect_counts.py --seq "$seq" ${g[@]+"${g[@]}"} --model "$YOLOX" --every "$every" --start "$start" \
      --limit "$limit" --out $M/${name}_yolox.csv --boxes $E/boxes/$name 2>&1 | grep -v INFO
}
[ "${ONLY:-}" = "" ] || [ "$ONLY" = MOT20 ] && {
  run MOT20-03-every4 "$MOT20/MOT20-03" 4 1 0
  run MOT20-05-1601 "$MOT20/MOT20-05" 2 1601 125
}
[ "${ONLY:-}" = "" ] || [ "$ONLY" = MOT17 ] && run MOT17-04-every3 "$MOT16/MOT16-04" 3 1 0 "$MOT17L/MOT17-04-DPM/gt/gt.txt"
