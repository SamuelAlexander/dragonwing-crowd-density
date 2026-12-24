The surge timeline on MOT20-02, from 40 s (frame 1001), at 5 frames a second:

    python scripts/render_visuals.py timeline --scene configs/mot20-02.yaml --start 40

writes mot20-02.csv, mot20-02_alerts.json, mot20-02_zone_errors.json and
images/surge-timeline.png. Zone errors compare each zone's count against the MOT20 labels'
head points inside the same polygon.

mot20-02-first-zones_*: the same run on the first zones (foot space, drawn on one frame
before the camera-motion check), kept for comparison. Their config is
`git show 265f928^:configs/mot20-02.yaml` with name set to mot20-02-first-zones; the run
used --start 40 like the current one, and images/surge-timeline.png was restored after it.

mot20-02-first-zones-full_alerts.json: the first zones' alerts over the whole sequence from
0 s, before the scene clip moved to 40 s; restored unchanged from
`git show 265f928^:results/timeline/mot20-02_alerts.json`. Its density "surge_start" alerts
at 10.0 and 28.6 s are the camera settling (Step 6).
