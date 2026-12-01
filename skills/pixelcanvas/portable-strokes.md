# Extract, inspect and edit portable strokes

You are here when the deliverable is editable stroke paths (a JSON file), not a layered painting. Look after
every command as SKILL.md's loop says: open the `VIEW:` / preview before the next change.

Use `pixelcanvas strokes` when the deliverable is **editable line paths** rather than a finished, layered painting. Each call names its input and output. No current project, stages or session state are needed. `pixelcanvas help strokes edit` shows the edit syntax. `NEXT:` uses POSIX shell quoting on Unix and Windows `cmd.exe` quoting for ordinary paths (including spaces). For names with `cmd.exe` expansion or operator characters, `NEXT:` offers the command's help instead of interpolating the name. Scripts can pass an argument list without a shell.

## Add detail from a source-pixel window

Keep your base drawing and spend a second trace budget on a small area. For an image at least 160×96 pixels:

```bash
pixelcanvas strokes trace reference.png --out base.json
pixelcanvas strokes trace reference.png --window-px 80,32,160,96 --max-paths 80 --out patch.json
pixelcanvas strokes append base.json --detail patch.json --prefix detail- --out combined.json --preview combined.png
```

`--window-px` takes **integer source pixels**, left/top inclusive and right/bottom exclusive. Unlike a `list --box` selection, this traces only the pixels inside the window. `patch.json` still has the full image dimensions and its paths are already in place. `append` keeps all base strokes, then paints the patch strokes above them; it does not replace overlapping lines. Use an unused prefix for the added IDs. Both JSON inputs are kept.

## From a picture to an edited ink layer

```bash
pixelcanvas strokes trace reference.png --out ink.json --preview traced.png
pixelcanvas strokes list ink.json --box 0,0,500,1000 --limit 12 --preview left-ids.png
```

1. Open `traced.png`: the extracted strokes on white paper, at the source size. The report gives paths, visible paths, points and mean absolute RGB difference from the source (0 = identical). The tracer measures lines, not fills. It analyzes up to 512 pixels on the long side and maps the paths back to source size. `--max-paths 300` caps the number of paths; the default is 1000.
2. Open `left-ids.png`: this page's visible paths are highlighted in teal and labelled at their anchors. The list gives ID, anchor, point count, minimum/maximum diameter in pixels, colour and visibility. `--offset` counts **matching** paths from zero, in paint order. `NEXT:` pages through the rest. Omit the box to see the whole document.
3. Target an ID from the list (here `p0001`), several IDs separated by commas, a box, a grayscale selection mask, or explicitly `--all`. Start a new branch from `ink.json` for each alternative. To accumulate edits, take the previous output as the next input.

```bash
pixelcanvas strokes edit ink.json --ids p0001 --color "#175d76" --width-scale 1.4 --move 20,-10 --out blue.json --preview blue.png
pixelcanvas strokes edit blue.json --ids p0001 --hide --out hidden.json
pixelcanvas strokes edit hidden.json --ids p0001 --show --out visible.json
pixelcanvas strokes render visible.json --out ink-layer.png --background transparent
pixelcanvas strokes render visible.json --out proof.png --overlay reference.png
```

Open the edited `VIEW:` before choosing the next change. Its report compares the edited strokes on white with the input drawing on white: changed pixels and mean absolute RGB difference. A transparent render reports the number of nontransparent pixels. An overlay reports how many pixels differ from the supplied background and by how much; the reference must have the same dimensions. Plain `render` uses white, or use `--background "#f1dfb3"` for coloured paper. Outputs are PNG. Omit `--preview` on trace or edit to write just the JSON.

## Bend a centerline instead of moving the whole stroke

```bash
pixelcanvas strokes edit ink.json --ids p0001 --bend 0,-100 --out bent.json --preview bent.png
```

This pulls the middle of `p0001` up by 10% of the canvas height. `--bend DX,DY`, like `--move`, uses **1000 units per canvas axis** (right, down); JSON coordinates and diameters are **source pixels**. Change the pull location with `--at` (fraction of current path length, default `.5`, strictly between 0 and 1). Change its reach on either side with `--radius` (fraction of path length, default `.3`, greater than 0 and at most 1). Displacement eases to zero at the edges of that interval, keeping both endpoints pinned. Original station widths stay intact; new bend stations interpolate their neighbours' widths. Single-point and zero-length strokes have no middle to bend. Other edits such as an explicit `--move` apply to the same selection **after** the bend.

The source checkout includes a two-command example with a pinned cord in `examples/bend-stroke/`.

## Pick a point on a path, then split it into two editable pieces

```bash
pixelcanvas strokes pick ink.json --near 500,300 --radius 8 --json
```

`pick` measures distance to each **visible centerline**, not its ink edge or list anchor. `--near X,Y` uses **0–1000 on each canvas axis** (right, down); `--radius` uses **source pixels** (default 8). It reports the nearest hits first, up to `--limit` (default 8), without changing the drawing. `--json` returns `{"hits":[...]}` with an ID, projected `point_px`, `distance_px`, unrounded `at` fraction of path length, and `can_split` for each hit. No matches gives `{"hits":[]}`. Use hits with `can_split: true`: the split must produce two nonzero pieces and reproduce the picked position and diameter within `1e-10` source pixels. Endpoints and dots return `false`, as can distinct stations so close that the same `at` would cut at a different width.

Choose a hit and pass its **exact `id` and `at`** to `split`, or choose a fraction yourself. For example, if `p0001` is the chosen path and the cut is halfway along it:

```bash
pixelcanvas strokes split ink.json --id p0001 --new-id tail --at 0.5 --out pieces.json --preview split.png
pixelcanvas strokes edit pieces.json --ids tail --color "#147d87" --out tinted.json --preview tinted.png
```

`--at` must be strictly between 0 and 1. The head keeps `p0001`, and the tail gets the unused ID `tail` immediately after it in paint order. Both share the cut point and its diameter; a cut between stations interpolates the diameter. Both keep the original colour and visibility. The source JSON stays unchanged. A split preserves the centerline, **not necessarily identical pixels**: two independently rasterized strokes can change antialiasing, even before either piece is edited. The split preview report measures those differences against the input drawing.

## Start from a recorded painting step instead

To work with the **original trajectories**, not lines detected in a PNG, use an applied step number from the project's history. For a project named `pic.pixelcanvas` whose step 7 recorded paint strokes:

```bash
pixelcanvas strokes from-step pic.pixelcanvas --step 7 --geometry-only --out step7.json --preview step7.png
pixelcanvas strokes list step7.json --limit 12 --preview step7-ids.png
```

This reads the native Stroke/Streak paths of **only that step**. `from-step` divides both point coordinates and stroke diameters in working pixels by the step's `work_scale`, so the exported geometry is in delivered-canvas pixels. The report counts included and omitted operation types. The portable rendering uses liner strokes with one colour per path; it does not store the native brush, per-station pigment, clipping, other operations, or the project's full raster. Choose output and preview paths outside the source project, in a directory you control. Leave the project and output directories in place until export finishes; don't move them or retarget symlinks during the command. Reopen `step7.json` with the same `list`, `edit` and `render` commands as a trace.

## Selection and replay

- **CLI geometry:** `--box x0,y0,x1,y1` and `--move dx,dy` use 0–1000 units **on each axis**, x right, y down. A box selects a whole stroke if the point halfway along its length is inside. The top/left edges count; the bottom/right edges do not. Hidden paths can be selected. Moving a path can move its anchor out of a subsequent box: use IDs to keep tracking it.
- **Mask selector:** For `list` or `edit`, use `--mask MASK.png` instead of `--ids`, `--box` or `--all`. Supply a single opaque 8-bit grayscale PNG at the exact document dimensions. A value of **128 or higher** at `(floor(anchor_x), floor(anchor_y))` in source pixels selects the **whole path**, even parts that extend outside the mask. Off-canvas anchors never match. There is no resizing, raster clipping or mask stored in the JSON. Inspect the matches first with `pixelcanvas strokes list ink.json --mask selection.png --json`.
- **File geometry:** JSON has `format: "pixelcanvas.stroke-paths"`, `version: 1`, `width`, `height` and an ordered `paths` array. Points and variable diameters (`widths`) are in **source pixels**. There is no bitmap or reference path inside. Copy the JSON alone, reopen it with `list` or `render`, and the same visible paths paint in the same order.
- **Edits:** `--width-scale` multiplies every selected diameter; `--color` replaces the stroke colour. `--hide` keeps a path in the file so `--show` can restore it. `--delete` removes it from the output and must be used alone. Other IDs keep their values. The input is never an edit destination. Explicitly named output files can be replaced: give variants distinct names.
- **Scripts:** `list --json` writes one JSON object to stdout, with all matches unless paginated. `paths`, `visible`, `points`, `width` and `height` summarize the document; `matched` is the filtered count; `strokes` contains this page. Read its `id` strings instead of parsing rounded coordinates or relying on row numbers. For example, to make several versions from the same selection:

```bash
ids=$(pixelcanvas strokes list ink.json --box 0,0,500,1000 --json | python -c 'import json,sys; print(",".join(s["id"] for s in json.load(sys.stdin)["strokes"]))')
if [ -n "$ids" ]; then
  pixelcanvas strokes edit ink.json --ids "$ids" --width-scale 0.75 --out fine.json
  pixelcanvas strokes edit ink.json --ids "$ids" --color "#544575" --out violet.json
fi
```
