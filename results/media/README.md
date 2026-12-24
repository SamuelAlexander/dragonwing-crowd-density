Video clips for the guide's video, mined from the datasets before they are archived
(2026-12-10). The MP4s live in media/ (not committed; they ship as release assets). Each
clip's numbers are in results/media/<clip>.json and the per-frame counts in the CSVs here.

    ./scripts/media_runs.sh     # dense DM-Count and YOLOX runs on MOT20 (Mac, PyTorch reference)
    ./scripts/media_render.sh   # every clip below; the stock clips run both models themselves

Every clip comes in four shapes, each laid out again rather than
cropped: 16:9 1920x1080 (YouTube; the file name without a suffix), 4:3 1440x1080 (README;
-4x3), 4:5 1080x1350 (feeds; -4x5) and 9:16 1080x1920 (Reels, Shorts; -9x16). The hero is
media/hero-pipeline-*.mp4, and its 4:3 is results/hero-pipeline.mp4. Portrait race clips
show one frame split down the middle, boxes on the left half and the density map on the
right, with the whole-frame counts as big numbers under it. 9:16 keeps everything inside
60..940 x 220..1480 px (checked with the studio's safezone-sheet). Docs cuts (4:3) run 30 s
or less, since they become GIFs.

The look is the creator's brand (v4, petrol and copper, since 2026-12-14), imported live from
his studio folder by scripts/brand_mark.py: the panels sit on a brand ground with the small
mark in the bottom-right corner (inside the safe zone on 9:16); detection boxes are azure,
the density heat runs from deep aqua through lime to bone; in the charts the density count is
copper, the annotated count bone and detection light blue. The 4:5 and 9:16 cuts end on a 2 s
title card that the studio's render.py makes from media/brand.json. Re-rendered in v4 on
2026-12-15; the clips keep their frames, timing and numbers.

All counts are the PyTorch float reference of DM-Count (QNRF, 960x544) and YOLOX w8a8 on
the Mac's CPU, capped at 50 boxes as IMSDK does, not board runs. 1920x1080, 25 FPS, H.264.

| Clip | What it shows | Source and license |
|---|---|---|
| race-mot20-03.mp4 | Stadium exit, whole 96 s at 4x: the crowd grows from 78 to 199 annotated people; detection sits at the 50-box cap in 297 of 602 frames (mean error 83.8), density follows the crowd (mean error 16.5, mostly people hidden behind others) | MOT20, CC BY-NC-SA 3.0, with attribution |
| race-mot20-05.mp4 | Square at night, 10 s in real time from frame 1601: 203 to 220 annotated; density mean error 7.8, detection 175.2 | MOT20, CC BY-NC-SA 3.0, with attribution |
| race-mot17-04.mp4 | Street at night, the whole 35 s at 2x speed (every 3rd frame): 40 to 52 annotated; even below the cap, detection boxes about half (mean error 24.5), density 9.3 | MOT17-04, CC BY-NC-SA 3.0, with attribution |
| explain-density.mp4 | One frame step by step: frame in, the 120 x 68 density map, the most isolated person's 5 x 5 cells adding up to 1.13, then every row added into the count (197 against 207 annotated) | MOT20-05 frame 1601, as above |
| scene-plaza.mp4 | Station plaza from high up, 13 s: density 179 to 244, detection 1 to 23 | Pexels 37439460, Pexels license |
| scene-crossing.mp4 | Road crossing at night from a tower, 13 s: density 422 to 720, detection 0 to 3 | Pexels 5544073, Pexels license |
| scene-platform.mp4 | Train door at eye level, 11 s, the hard case: density 25 to 41, detection 10 to 20 | Pexels 39649035, Pexels license |

The head in explain-density is chosen as the annotated head farthest from any other (7.8
cells), with the window centered on the map's peak next to it; its sum is shown as it
comes out, not picked to be close to one. Stock clips carry no annotations, so they show
the two counts only; captions stay neutral (Pexels license: no people shown in a bad light).
