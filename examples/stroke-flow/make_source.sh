#!/bin/sh
# Draw examples/stroke-flow/mug.png with pixelcanvas's own hand tools: no reference, no image model.
# Run from anywhere with this checkout installed (python -m pip install -e .):
#   sh examples/stroke-flow/make_source.sh
# Coordinates are pixelcanvas's 0-1000 canvas units; stroke --size is in pixels.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
cat > steps.txt <<'STEPS'
# tiled wall, table edge and table top
shape rect 0,0,1000,640 --color "#2e8a86" --layer flat
stroke "0,140 1000,140" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "0,330 1000,330" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "0,520 1000,520" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "130,0 130,140" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "520,0 520,140" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "910,0 910,140" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "330,140 330,330" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "720,140 720,330" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "130,330 130,520" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "760,330 760,520" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "330,520 330,640" --size 3 --brush liner --color "#1f6f6b" --layer flat
stroke "940,520 940,640" --size 3 --brush liner --color "#1f6f6b" --layer flat
shape rect 0,640,1000,1000 --color "#9fd3c7" --layer flat
shape rect 0,630,1000,650 --color "#1f6f6b" --layer flat
# cast shadow on the table
shape ellipse 320,770,940,885 --color "#74aa9f" --layer flat
# handle: a thick C loop on the right, with a darker inner edge
stroke "660,415 760,392 838,440 862,540 830,640 750,688 660,672" --size 24 --brush liner --smooth 2 --color "#e0631c" --layer flat
stroke "690,440 770,428 820,470 836,545 812,620 752,652 690,648" --size 6 --brush liner --smooth 2 --color "#b8470f" --layer flat
# body with a rounded foot
shape rect 180,300,680,820 --color "#e0631c" --layer flat
shape ellipse 180,770,680,870 --color "#e0631c" --layer flat
# shaded right side and a glossy highlight on the left
shape poly "565,300 680,300 680,820 660,840 620,852 565,863" --color "#b8470f" --layer flat
shape ellipse 228,360,288,720 --color "#ffb07a" --layer flat
shape ellipse 244,380,268,520 --color "#fff1e0" --layer flat
# rim and cream interior
shape ellipse 180,255,680,345 --color "#f07a32" --layer flat
shape ellipse 198,267,662,333 --color "#f4e6c8" --layer flat
shape ellipse 222,290,638,334 --color "#d9c29a" --layer flat
STEPS
pixelcanvas new mug --mode free --size 512x512 --request "an orange enamel mug with a C handle on a tiled teal wall" >/dev/null
pixelcanvas do @steps.txt >/dev/null
pixelcanvas export mug.png >/dev/null
cp mug.png "$HERE/mug.png"
echo "wrote $HERE/mug.png"
