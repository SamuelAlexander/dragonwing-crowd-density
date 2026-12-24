#!/bin/bash
# Start (or recreate) the QIM SDK 2.1 Python container for the crowd-density app.
#
# Adds three things to Qualcomm's documented `docker run`:
#   1. every USB (UVC) webcam node found right now, passed with --device
#      (Qualcomm's CDI file only lists the on-board /dev/video32 and /dev/video33);
#   2. this project folder, mounted at /home/qimsdk/crowd;
#   3. the host's libmosquitto, for MQTT tools inside the container.
# Plug the webcam in BEFORE running this; a camera plugged in later needs a restart.
#
# Usage (on the board): ./scripts/start_container.sh [project_dir]
set -euo pipefail

NAME=${NAME:-qimsdk-crowd}
IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:latest
PROJECT=${1:-$HOME/projects/dragonwing-crowd-density}

DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo docker)

CAM_ARGS=()
for dev in /sys/class/video4linux/video*; do
  [ -e "$dev" ] || continue
  node=/dev/$(basename "$dev")
  name=$(cat "$dev/name" 2>/dev/null || true)
  case "$name" in cam-req-mgr|cam_sync|"") continue ;; esac
  case "$node" in /dev/video32|/dev/video33) continue ;; esac
  echo "webcam node: $node ($name)"
  CAM_ARGS+=(--device "$node")
done

MQTT_ARGS=()
LIBMOSQ=/usr/lib/aarch64-linux-gnu/libmosquitto.so.1
if [ -e "$LIBMOSQ" ]; then
  MQTT_ARGS=(-v "$(readlink -f "$LIBMOSQ")":"$LIBMOSQ":ro)
fi

"${DOCKER[@]}" rm -f "$NAME" >/dev/null 2>&1 || true
"${DOCKER[@]}" run -it -d --net host -e WAYLAND_DISPLAY=wayland-0 \
  --env-file /etc/docker/env/qimsdk.env \
  -v "$PROJECT":/home/qimsdk/crowd \
  --device qualcomm.com/device=qimsdk ${CAM_ARGS[@]+"${CAM_ARGS[@]}"} \
  ${MQTT_ARGS[@]+"${MQTT_ARGS[@]}"} \
  -h "$NAME" --name "$NAME" "$IMAGE"
echo "started $NAME; enter with: ${DOCKER[*]} exec -it $NAME bash"
