The guide's speeds come from pinned/ and schedutil/ (2026-12-24, the app as published), both by
scripts/pinned_run.sh, NPU in the delegate's default mode, on the scene clip described below:

| Governor | --no-video | With the overlay and MP4 |
|---|---|---|
| performance (pinned/) | 47.75 FPS | 7.01 FPS |
| schedutil (schedutil/) | 46.9 FPS | 6.95 FPS |

All four runs published the same three events (mosquitto_sub*.log). before.txt holds the start time,
load and hottest sensor; governor_during.txt and governor_after.txt the governor of all 8 cores.
annotated.mp4 is not committed.

The files next to this one are the first runs, with an earlier overlay. They stay because they show
how publishing over MQTT failed and was fixed.

The app on the IQ-9075, inside the QIM SDK 2.1 container, 2026-12-10, on the scene clip
(MOT20-02 from frame 1001, 71.3 s, 1782 frames, 1080p), model
dmcount_qnrf_960x544_w8a8_qio.tflite on the NPU, delegate default mode.

With the overlay (zones filled at 25 %), stdout.log, mot20-02/ and mosquitto_sub.log
(run.json records the frame size and the CPU governor, schedutil):

    sudo docker exec qimsdk-crowd python3 /home/qimsdk/crowd/scripts/crowd_app.py \
      --scene /home/qimsdk/crowd/configs/mot20-02.yaml \
      --input /home/qimsdk/crowd/test-data/mot20-02/clip.mp4 --backend imsdk \
      --model /home/qimsdk/crowd/models/dmcount_qnrf_960x544_w8a8_qio.tflite \
      --out /home/qimsdk/crowd/results/board-app/mot20-02 --mqtt 127.0.0.1
    mosquitto_sub -h 127.0.0.1 -t 'crowd/#' -v > mosquitto_sub.log   # second shell

6.85 FPS; all three events arrived over MQTT, each as it happened. annotated.mp4 is not
committed. The same command with --no-video instead of --out (governor not pinned):
novideo_signal_stdout.log, 46.08 FPS, the three events in mosquitto_sub_novideo.log.

How the app publishes matters. It now calls qtimsgpub's own action signal,
`add-publish` (topic, JSON string). Before, it pushed each
event as a NUL-terminated buffer through an appsrc linked to qtimsgpub. That worked without
the video branch (mosquitto_sub_buffer_novideo.log, from novideo_stdout.log: 47.64 FPS,
governor pinned to performance, reset to schedutil after) and published nothing with it:
two full --out runs (7.43 and 6.83 FPS) raised the three events and
mosquitto_sub_buffer_with_video.log stayed empty, while a mosquitto_pub test message reached
the same subscriber at once.
