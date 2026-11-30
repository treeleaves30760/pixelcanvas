# An enamel mug, in strokes

![Three aligned views: a drawn orange mug, its traced contours on cream paper, and the same contours with a cobalt handle](comparison.jpg)

Change the handle's **ink**, not the glaze. The middle and right panels render editable paths on the same flat paper. The orange body, tiled wall, table edge and cast shadow are described by contours; none of the source picture sits beneath them. To change the surface of the mug while keeping its shading, see [Recolor a region](../recolor-region/).

## Run the study

From the repository root, with this checkout installed (`python -m pip install -e .`):

```bash
python examples/stroke-flow/demo.py
```

Open `examples/stroke-flow/generated/comparison.png`. The script reads `mug.png` without changing it. Pass `--out DIR` to regenerate elsewhere. All three views in the comparison use the same vertical crop with no resizing; each standalone render is the full 512 × 512 canvas.

| In `generated/` | What to use it for |
| --- | --- |
| `traced.json`, `cobalt.json` | The original path document and an edited copy, in paint order. |
| `trace.png`, `cobalt.png` | Before/after on cream paper. These are the images used for the difference check. |
| `overlay.png`, `accent.png` | Transparent PNGs of all edited ink, or only the selected cobalt marks. |
| `on-photo.png` | The isolated accent rendered over the original RGB image. |
| `proof.json` | Selected IDs, measured change bounds, counts, file hashes and replay results. |

[`cobalt.json`](cobalt.json) is a ready-to-open snapshot. Replay it from the repository root without the reference or a project:

```bash
pixelcanvas strokes render examples/stroke-flow/cobalt.json --background transparent --out examples/stroke-flow/generated/replay.png
```

## Session excerpt: pick the handle, keep the wall

Decision notes from making this example; the numbers below are from the included reference and snapshot.

1. **Inspect the trace.** The tracer returned 66 paths and 2,562 points. The tile joints, table edge and the mug's rim read clearly against cream; keep the source colours and geometry. Use no extra ink to complete broken contours.
2. **Inspect the handle box.** `pixelcanvas strokes list generated/traced.json --box 690,360,870,680 --json` (from this directory) returns 7 half-arclength anchors. The CLI box is in 0–1000 canvas units; the Python selection box is `(353.28, 184.32, 445.44, 348.16)` in source pixels. A box selects **whole paths**, not clipped fragments. Four hits are cool-toned: tile joints of the wall, including the one seen through the opening. Keep those marks unchanged.
3. **Try the ink.** Retain only candidate paths whose source red channel exceeds both green and blue. This yields 3 IDs from the computed document, not a hard-coded ID range. Replace their colour with `#304EA1` and multiply their diameters by 1.8. The handle's inner edge turns into a cobalt arc; the wall joint seen through the opening stays teal. The colour rule is a decision for *this orange mug*, not an object detector.
4. **Check the print.** All 63 unselected records match, as do the RGBA pixels when rendering those records alone. Between the two paper renders, 2,257 pixels changed, bounded by `[347,215,430,358)` in x0,y0,x1,y1 order. Zero differences fell outside the separately specified handle window `[340,180,452,366)`. The script repeats the trace in the running environment, then reloads the edited JSON from disk and verifies identical RGB and RGBA pixels. Use saved JSON for replay rather than assuming a retrace with different image libraries assigns the same IDs.

**Source.** pixelcanvas drew `mug.png` itself, with no reference and no image model: [`make_source.sh`](make_source.sh) runs `pixelcanvas new --mode free`, a batch of `shape` and `stroke` commands on the flat layer, and `pixelcanvas export`. Rerun it to rebuild the identical file (SHA-256 `07e89d0cd0ee910c75c0021f87c75f7a8e2c523ea67bc9565c4954aa3ca76a5d`):

```bash
sh examples/stroke-flow/make_source.sh
```
