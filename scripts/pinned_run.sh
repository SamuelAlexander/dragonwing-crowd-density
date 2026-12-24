#!/bin/bash
# The app's two speed runs on the board, without and with the overlay, for one CPU governor.
#
# Usage (on the board, container started): ./scripts/pinned_run.sh [performance|schedutil]
# Writes results/board-app/pinned/ (performance, the default) or results/board-app/schedutil/.
# The governor goes back to schedutil at the end, also after an error.
set -euo pipefail
cd "$(dirname "$0")/.."
GOV=${1:-performance}
OUT=results/board-app/pinned; [ "$GOV" = performance ] || OUT=results/board-app/$GOV
mkdir -p "$OUT"
C=/home/qimsdk/crowd
CPUS=/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
SUB=
finish() { [ -z "$SUB" ] || kill "$SUB" 2>/dev/null || true; echo schedutil | sudo tee $CPUS >/dev/null; }
trap finish EXIT
echo "$GOV" | sudo tee $CPUS >/dev/null
sort $CPUS | uniq -c > "$OUT/governor_during.txt"
{ date -u +"%Y-%m-%dT%H:%M:%SZ"; uptime; echo "hottest sensor, milli-C: $(sort -n /sys/class/thermal/thermal_zone*/temp 2>/dev/null | tail -1)"; } > "$OUT/before.txt"

app() { # subscriber log, app log, app arguments
  mosquitto_sub -h 127.0.0.1 -t 'crowd/#' -v > "$OUT/$1" & SUB=$!
  sudo docker exec qimsdk-crowd python3 $C/scripts/crowd_app.py --scene $C/configs/mot20-02.yaml \
    --input $C/test-data/mot20-02/clip.mp4 --backend imsdk \
    --model $C/models/dmcount_qnrf_960x544_w8a8_qio.tflite --mqtt 127.0.0.1 "${@:3}" > "$OUT/$2" 2>&1
  sleep 1; kill $SUB; SUB=
}
app mosquitto_sub_novideo.log novideo_stdout.log --no-video
app mosquitto_sub.log stdout.log --out "$C/$OUT/mot20-02"

finish; trap - EXIT
sort $CPUS | uniq -c > "$OUT/governor_after.txt"
echo done
