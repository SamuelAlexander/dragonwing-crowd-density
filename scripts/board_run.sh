#!/bin/bash
# Every board measurement in the README, in one pass, on the IQ-9075 (run from the repo).
#   1. NPU vs PyTorch on the 50 check frames, each build, default HTP mode
#      -> results/npu_vs_ref/<build>_htp.{csv,json,log}
#   2. invoke timing, governor pinned to performance: each build on the HTP in the default
#      and the high-performance mode, and float and w8a8 on 8 CPU threads
#      -> one row each in results/bench_log.csv, raw output in results/bench/
# The governor goes back to schedutil on exit, also after an error.
#
#   ./scripts/board_run.sh            (needs test-data/npu_check/ and models/ copied over)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-venv/bin/python}
if [ ! -x "$PY" ]; then
  python3 -m venv venv
  venv/bin/pip install -q ai-edge-litert numpy opencv-python-headless
fi
gov() { echo "$1" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; }
trap 'gov schedutil' EXIT
M=models/dmcount_qnrf_960x544
mkdir -p results/npu_vs_ref results/bench

for b in float w8a8 w8a8_qio; do
  $PY scripts/npu_vs_ref.py run --model ${M}_$b.tflite --qnn --out results/npu_vs_ref/${b}_htp.csv \
    2>&1 | grep -v "^INFO" | tee results/npu_vs_ref/${b}_htp.log
done

gov performance
for b in float w8a8 w8a8_qio; do
  for p in default 1; do
    $PY scripts/bench.py --model ${M}_$b.tflite --backend htp --perf $p 2>&1 \
      | tee results/bench/${b}_htp_perf-${p}.log
  done
done
for b in float w8a8; do
  $PY scripts/bench.py --model ${M}_$b.tflite --backend cpu --threads 8 2>&1 \
    | tee results/bench/${b}_cpu8.log
done
echo "board_run: done"
