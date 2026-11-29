# Trace the package label without retracing the board

A whole-board trace can capture the package outline but merge three fine parallel lines into one gray bar. This example generates a 2048 × 896 board with a seven-segment package code and three 2-pixel-wide lines, plus a matching *unlabeled* board to stand in for a drawing you already have.

## Run and compare

From the checkout root, use a Python environment with **this checkout** installed (`python -m pip install -e .`). Give the script a new directory outside the checkout:

```sh
python examples/detail-window/demo.py ../detail-proof/my-board --append
```

Open `comparison.png` in that directory. Each column shows the whole canvas above the **same 2× close-up**: labeled source, whole-image trace, saved base, window trace, then base + detail. `source.png` and `base-source.png` are the full-size original inputs; each trace also has its own full-size PNG and editable JSON. Omit `--append` to stop with the standalone detail document.

The whole-image close-up shows one broad, pale bar; the window trace shows three separate lines. The lettering is **not** accurately reconstructed: compare the `A` with the original. This is a line tracer, not OCR.

To check the lines rather than rely on one sample column, the script counts contiguous dark runs (mean RGB < 128) down each column from `x=1224` through `1362`, rows 388–412. In this run, exactly three runs appeared in **0/139** columns of the whole-image trace and **139/139** of the local and merged renders, matching the source count. This measures separation in the middle of these lines, not their endpoints, shape fidelity or text quality. The script also reloaded the merged JSON: all 29 base records were unchanged and in order, followed by 15 detail paths.

## Replay with the CLI

From the generated output directory, using the same Python environment:

```sh
python -m pixelcanvas strokes trace source.png --window-px 1200,350,1392,434 --out local.json
python -m pixelcanvas strokes append base.json --detail local.json --prefix label_ --out combined.json --preview combined.png
```

- **`--window-px` chooses source pixels to analyze.** Supply integer `left,top,right,bottom` inside the image. Left/top count; right/bottom do not. This window is 192 × 84 pixels; the large package edge at `x=1192` stays outside. Leave a margin around the marks you want: cutting through a line removes the tracer's view of its continuation. The window is not a paint mask; a stroke's width can extend beyond it.
- The tracer analyzes up to 512 pixels on the long side. The window lets it use the original label pixels instead of shrinking the entire board. It does not restore missing or subpixel information. `local.json` still has the **full canvas dimensions and original coordinates**; no resizing or manual offset is needed.
- **`strokes list/edit --box` selects existing paths**, not pixels to retrace. It uses 0–1000 per axis and tests each path's half-length anchor, not every point it crosses. To inspect the corresponding region in the coarse trace, run `python -m pixelcanvas strokes list whole.json --box 585.9375,390.625,679.6875,484.375 --preview candidates.png`.
- **Append adds ink; it does not replace or deduplicate.** It keeps the base, then paints detail in its own order on the same-size canvas. The prefix is literal (`label_` + `p0001` → `label_p0001`); choose one that yields unused IDs. This demo starts from a separate unlabeled base. To fix a previous label pass instead, inspect the candidate IDs, then `strokes edit` that drawing with `--ids` and `--hide` (reversible) or `--delete`, writing a new base file. Append to that file, not to the unedited pass. If an unwanted path crosses the region but its anchor is outside, inspect the unfiltered list instead.

[demo.py](demo.py) uses `pixelcanvas.stroke_region.trace_region(rgb, box=(1200, 350, 1392, 434))` and `append_paths(base, detail, prefix="label_")` directly. It does not invoke a separate CLI executable.
