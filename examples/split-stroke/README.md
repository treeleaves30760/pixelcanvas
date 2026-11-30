# Colour the tabletop, not the cup

In [`input.json`](input.json), one dark stroke runs **down the right wall of a cup, then right along a tabletop**. Recolouring that ID would change both. The corner is 84 pixels down and the tabletop extends another 84 pixels. Cut at `.5` of the stroke's **length**, not halfway through its seven vertices.

From the repository root, install this checkout in the Python interpreter you'll use. Use that same interpreter for every command below (including `demo.py`):

```sh
python -m pip install -e .
cd examples/split-stroke
python -m pixelcanvas strokes pick input.json --near 625,786.46 --radius 1 --json
```

The click is at the corner `(180, 151)` in source pixels: `--near` uses 0–1000 on each axis; the radius is one source pixel. Both `cup-body` and `wall-and-ledge` are there. The cup body **ends** here (`at: 1.0`, `can_split: false`); choose `wall-and-ledge` because this is its **interior** (`at: 0.5`, `can_split: true`).

```sh
out=../../outputs/split-stroke
python -m pixelcanvas strokes split input.json --id wall-and-ledge --new-id ledge --at .5 --out "$out/split.json"
python -m pixelcanvas strokes edit "$out/split.json" --ids ledge --color '#D26A39' --width-scale 2 --out "$out/amber.json"
python -m pixelcanvas strokes render "$out/amber.json" --background '#FFFAEF' --out "$out/amber.png"
```

Open `amber.png`: the dark cup wall still meets the foot of the cup, but the tabletop is now a thicker amber rule. The vertical prefix keeps `wall-and-ledge`; the new `ledge` starts at the same corner `(180, 151)` and paints immediately after it. To remove the tabletop instead, branch from `split.json`:

```sh
python -m pixelcanvas strokes edit "$out/split.json" --ids ledge --hide --out "$out/no-ledge.json"
```

**Run and check the example** from the repository root:

```sh
python examples/split-stroke/demo.py outputs/split-stroke
```

Compare `before.png`, `split.png` and `amber.png` in the output directory. Splitting creates two independently rasterized strokes: sampling and antialiasing can differ at the cut and along the fragments. The script therefore measures the **restyle against the unstyled split**, checking for a visible change away from the join and zero changed pixels outside the tabletop window. It also checks both input files stayed byte-identical during their respective edits, all eight unrelated path records kept their values and order, and the prefix was untouched by the restyle. No reference image is needed.
