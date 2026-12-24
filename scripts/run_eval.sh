#!/bin/bash
# Density (PyTorch reference, QNRF checkpoint, 960x544) and YOLOX detection counts on
# every MOT sequence used in the guide, one frame a second; MOT20-02 also at 5 frames a
# second for the surge timeline. Writes results/eval/*.csv and the maps and boxes the
# visuals are drawn from (results/eval/maps, results/eval/boxes; not committed).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
MOT20=${MOT20:-$HOME/Datasets/crowd-density/mot20/MOT20/train}
MOT16=${MOT16:-$HOME/Datasets/mot/MOT16/train}
MOT17L=${MOT17L:-$HOME/Datasets/mot/MOT17Labels/train}
CKPT=${CKPT:-DM-Count/pretrained_models/model_qnrf.pth}
YOLOX=${YOLOX:-models/yolox_w8a8/yolox.tflite}
E=results/eval
run() {  # name seq_dir every [gt]
  local name=$1 seq=$2 every=$3 gt=${4:-}
  local gtarg=(); [ -n "$gt" ] && gtarg=(--gt "$gt")
  $PY scripts/eval_counts.py --seq "$seq" ${gtarg[@]+"${gtarg[@]}"} --backend torch --ckpt "$CKPT" \
      --size 960x544 --every "$every" --out $E/${name}_density.csv --save-maps $E/maps/$name
  $PY scripts/detect_counts.py --seq "$seq" ${gtarg[@]+"${gtarg[@]}"} --model "$YOLOX" \
      --every "$every" --out $E/${name}_yolox.csv --boxes $E/boxes/$name 2>&1 | grep -v INFO
}
for s in MOT20-01 MOT20-02 MOT20-03 MOT20-05; do run $s $MOT20/$s 25; done
run MOT17-04 $MOT16/MOT16-04 30 $MOT17L/MOT17-04-DPM/gt/gt.txt
run MOT20-02-5fps $MOT20/MOT20-02 5
