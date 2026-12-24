#!/bin/bash
# Render every media clip into media/ (not committed; they ship as release assets), in every
# shape: 16x9 (YouTube), 4x3 (README), 4x5 (feeds) and 9x16 (Reels, Shorts), then cut the
# README GIFs, the walkthrough still and the three launch cuts from them.
# Needs scripts/media_runs.sh first for the MOT clips; the stock clips run the models once.
# The look is the creator's brand (v4), imported live from $STUDIO/brand (scripts/brand_mark.py);
# its render.py makes the cards and covers in media/brand.json first (the 4:5 and 9:16 clips end
# on the cards). x264 and ffmpeg use THREADS (4) threads: an even load beside other jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
STUDIO=${STUDIO:-$HOME/Projects/studio}
export THREADS=${THREADS:-4}
"$STUDIO/brand/tools/render.py" media/brand.json
STOCK=${STOCK:-$HOME/Datasets/crowd-density/stock}
R="$PY scripts/render_media.py"
ALL=16x9,4x3,4x5,9x16
$PY scripts/hero_pipeline.py --scene configs/mot20-02.yaml --start 18 --end 42 \
    --out results/hero-pipeline.mp4 --shapes 4x3,16x9,4x5,9x16 --diagram-assets images/src/assets
scripts/render_diagram.sh             # the how-it-works diagram, from the strip moment's photos
$R race --name MOT20-03-every4 --seq MOT20-03 --title "Stadium exit" --speed 4 --heat-max 0.16 --out media/race-mot20-03.mp4 --shapes $ALL
$R race --name MOT20-05-1601 --seq MOT20-05 --title "Square at night" --speed 1 --out media/race-mot20-05.mp4 --shapes $ALL
$R race --name MOT17-04-every3 --seq MOT17-04 --title "Street at night" --speed 2 --heat-max 0.12 --out media/race-mot17-04.mp4 --shapes $ALL
$R explain --name MOT20-05-1601 --seq MOT20-05 --frame 1601 --out media/explain-density.mp4 --shapes $ALL
$R stock --video "$STOCK/pexels_37439460.mp4" --title "Station plaza" --subtitle "Pexels stock clip, no annotations" --cap --out media/scene-plaza.mp4 --shapes $ALL
$R stock --video "$STOCK/pexels_5544073.mp4" --title "Road crossing" --subtitle "Pexels stock clip, no annotations" --heat-max 0.7 --out media/scene-crossing.mp4 --shapes $ALL
$R stock --video "$STOCK/pexels_39649035.mp4" --title "Train door, eye level" --subtitle "A hard case: Pexels stock clip, no annotations" --out media/scene-platform.mp4 --shapes $ALL

# README GIFs (8 FPS, two-pass palette, under 10 MB) and the walkthrough's one-head still
FF=${FF:-/opt/homebrew/bin/ffmpeg}
SWATCH=/tmp/crowd-swatch.png
$PY scripts/gif_swatch.py "$SWATCH"     # the brand's colors under every palette frame, so amber and copper survive
gif() { # in start seconds width out [colors]
  $FF -v error -threads "$THREADS" -ss "$2" -t "$3" -i "$1" -loop 1 -i "$SWATCH" -filter_complex \
      "[0:v]fps=8,scale=$4:-1:flags=lanczos[x];[1:v]scale=$4:48:flags=neighbor[s];[x][s]vstack=shortest=1,palettegen=max_colors=${6:-128}" \
      -y /tmp/crowd-pal.png
  $FF -v error -threads "$THREADS" -ss "$2" -t "$3" -i "$1" -i /tmp/crowd-pal.png \
      -lavfi "fps=8,scale=$4:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" -y "$5"
}
gif results/hero-pipeline.mp4 6 10 720 images/hero.gif 200   # 200 colors: at 128 the station's blue boards snap to v1's blue
gif media/race-mot20-03-4x3.mp4 15 9 800 images/stadium-exit-race.gif
$FF -v error -ss 7.5 -i media/explain-density.mp4 -frames:v 1 -q:v 3 -y images/explain-one-head.jpg

# The launch cuts (media/launch.md): the stadium-exit race (its first 26.08 s, without the
# portrait cuts' end card), then the whole hero pipeline; silent.
cut() { # race hero out
  $FF -v error -i "$1" -i "$2" -filter_complex \
    "[0:v]trim=0:26.08,setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]" \
    -map "[v]" -c:v libx264 -crf 18 -preset medium -threads "$THREADS" -pix_fmt yuv420p -movflags +faststart -y "$3"
}
cut media/race-mot20-03.mp4 media/hero-pipeline-16x9.mp4 media/crowd-density.mp4
cut media/race-mot20-03-4x5.mp4 media/hero-pipeline-4x5.mp4 media/crowd-density-4x5.mp4
cut media/race-mot20-03-9x16.mp4 media/hero-pipeline-9x16.mp4 media/crowd-density-short.mp4
