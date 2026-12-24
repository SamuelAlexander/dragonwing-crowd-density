Made by `python scripts/summarize_eval.py` from the CSVs that `scripts/run_eval.sh` wrote.
One frame a second (every 25th; every 30th for MOT17-04). Counts are means over frames.

| Sequence | Scene | Frames | Annotated | Density count | Density MAE | Detection count | Detection MAE |
|---|---|---|---|---|---|---|---|
| MOT17-04 | Street at night, from above | 35 | 45.1 | 36.1 | 9.0 | 20.7 | 24.4 |
| MOT20-01 | Station concourse | 18 | 46.1 | 52.1 | 5.9 | 19.8 | 26.3 |
| MOT20-02 | Station concourse, filling | 112 | 55.4 | 57.0 | 4.1 | 22.2 | 33.2 |
| MOT20-03 | Stadium exit at night | 97 | 130.4 | 113.8 | 16.9 | 46.8 | 83.6 |
| MOT20-05 | Square at night | 133 | 194.9 | 188.3 | 9.4 | 37.1 | 157.8 |
| All | | 395 | | | 9.6 | | 86.4 |

| Annotated people in the frame | Frames | Density MAE | Density MAPE | Detection MAE | Detection MAPE |
|---|---|---|---|---|---|
| 0 to 49 | 106 | 5.9 | 14 % | 22.2 | 51 % |
| 50 to 99 | 83 | 4.9 | 7 % | 45.3 | 61 % |
| 100 to 149 | 38 | 14.3 | 12 % | 70.2 | 59 % |
| 150 to 199 | 128 | 13.6 | 8 % | 144.4 | 78 % |
| 200 or more | 40 | 11.6 | 6 % | 171.8 | 83 % |

Detection frames at the 50-box cap: 54 of 395; MOT20-03 50 of 97 frames (capped mean 46.8, uncapped 49.2); MOT20-05 4 of 133 frames (capped mean 37.1, uncapped 37.2).

Against people at least 25 % visible, over all 395 frames: density MAE 19.5, detection MAE 63.2.
