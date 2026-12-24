Step 9 on the IQ-9075, 2026-12-10: Logitech MX Brio at /dev/video2 (NV12, 1280x720, 30 FPS),
inside the QIM SDK 2.1 container, model dmcount_qnrf_960x544_w8a8_qio.tflite on the NPU,
delegate default mode, governor schedutil. The camera looked at an empty office.

With the overlay, stdout.log and run/ (annotated.mp4 stayed on the board):

    sudo docker exec qimsdk-crowd python3 /home/qimsdk/crowd/scripts/crowd_app.py \
      --scene /home/qimsdk/crowd/configs/webcam.yaml --input /dev/video2 --backend imsdk \
      --model /home/qimsdk/crowd/models/dmcount_qnrf_960x544_w8a8_qio.tflite \
      --out /home/qimsdk/crowd/results/board-webcam/run --mqtt 127.0.0.1 --seconds 30

901 frames (30 s of camera time) in 62.0 s: 14.53 FPS, so with drawing the app falls behind
a 30 FPS camera and its lag grows. The count stayed near zero (mean 0.03 people per frame);
it rose to 2.7 about 0.3 s before the end. The video shows why: a person walked up
to the lens at the end; with only a torso in view the overlay read 0, and with the face filling
part of the frame it read 0, 1 or 3 from frame to frame (checked from the video's last 1.2 s at
10 frames a second; the video is not committed, it shows the office and a person). No zone crossed its limit,
so there were no events and mosquitto_sub.log is empty, as expected.

Without drawing, novideo_stdout.log: the same command with --no-video instead of --out and
--seconds 20. 600 frames (20 s of camera time) in 23.29 s of wall time including start-up:
the app keeps pace with the camera.
