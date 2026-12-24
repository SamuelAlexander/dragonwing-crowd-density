#!/bin/bash
# The README's how-it-works diagram (images/how-it-works.png, 1600 x 1200, also the Hackster
# one) and its phone variant (images/how-it-works-phone.png, 1080 x 1350), from
# images/src/how-it-works*.html: the brand's grounds, a headless Chrome shot of each page, then
# the corner mark. The photos in images/src/assets come from scripts/hero_pipeline.py
# --diagram-assets images/src/assets (scripts/media_render.sh runs it).
set -euo pipefail
cd "$(dirname "$0")/.."
STUDIO=${STUDIO:-$HOME/Projects/studio}
NODE=${NODE:-/opt/homebrew/bin/node}
mkdir -p masters/diagram
"$STUDIO/brand/tools/render.py" images/src/brand.json
"$NODE" "$STUDIO/brand/tools/shoot.mjs" images/src/shots.json
"$STUDIO/brand/tools/render.py" images/src/marks.json
