# Test data sources and terms

No dataset or stock clip is committed: they stay outside the repo; the guide's images are derived from them. This file
says where each one comes from, its license, and whether its frames may be shown.

## MOT20 (ground truth for dense crowds)

https://motchallenge.net/data/MOT20/ , training sequences, downloaded 2026-12-10 as
MOT20.zip (5.0 GB). License: CC BY-NC-SA 3.0 (attribution, non-commercial, share alike;
the page notes that third-party sequences keep their original terms). Citation:
P. Dendorfer, H. Rezatofighi, A. Milan, J. Shi, D. Cremers, I. Reid, S. Roth,
K. Schindler, L. Leal-Taixé, "MOT20: A benchmark for multi object tracking in crowded
scenes", arXiv:2003.09003.

| Sequence | Scene | Length | People per frame (ground truth) | Shown? |
|---|---|---|---|---|
| MOT20-01 | Train station concourse, elevated | 17 s, 25 FPS, 1920x1080 | 36 to 55 | Yes, with attribution |
| MOT20-02 | Same concourse, filling after an event | 111 s, 25 FPS, 1920x1080 | 29 to 97 | Yes, with attribution |
| MOT20-03 | Stadium exit at night, elevated | 96 s, 25 FPS, 1173x880 | 78 to 199 | Yes, with attribution |
| MOT20-05 | Square at night, elevated | 133 s, 25 FPS, 1654x1080 | 163 to 220 | Yes, with attribution |

The benchmark page lists no third-party source for any of the four (read 2026-12-10), so
they are shown with attribution.
Ground truth counts people of classes 1, 2 and 7 (`scripts/mot.py`).

## MOT17-04

https://motchallenge.net/data/MOT17/ , CC BY-NC-SA 3.0. Frames from MOT16.zip, labels from
MOT17Labels.zip. Pedestrian street at night from above, 35 s, 30 FPS. Shown with
attribution (no third-party source listed). Citation: A. Milan, L. Leal-Taixé, I. Reid,
S. Roth, K. Schindler, "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831.

## w8a8 calibration frames

33 frames: 24 from MOT16-02, -05, -09, -10, -11 and -13 (four evenly spaced per sequence),
none of which is evaluated, and 9 from the Pexels clips 19743475, 4553743 and 6093091 (at
3, 9 and 15 s each; rejected as scenes, listed below the Stock video table). Used only inside the AI Hub quantize job,
never shown.

## Stock video

Pexels license, https://www.pexels.com/license/ : free to use and modify, no attribution
required; not allowed to show identifiable people in a bad light or to redistribute
unaltered copies. Overlays therefore use neutral words ("zone over 60 people"), never
"dangerous" or "unsafe". Downloaded 2026-12-10 from `https://www.pexels.com/download/video/<id>/`.

| Clip | Page | Length | Use |
|---|---|---|---|
| Station plaza from high up, fixed | https://www.pexels.com/video/37439460/ | 13 s, 4K, 30 FPS | Still and clip: station plaza (Limits) |
| Shibuya crossing from above, fixed | https://www.pexels.com/video/5544073/ | 13 s, 1080p, 29.97 FPS | Still and clip: road crossing (Limits) |
| Commuter platform at a train door, eye level | https://www.pexels.com/video/39649035/ | 11 s, 1440p, 25 FPS | Hard case: close range, heavy overlap |

Rejected after viewing contact sheets: 1647126 (handheld, sparse), 30935166 (drone
drifting), 6093091 (eye level, shop logos), 19743475 (vertical, billboards dominate),
4553743 (drone straight down at night; kept as a possible failure case only).
