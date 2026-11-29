# An enamel mug, in strokes

![Three aligned views: an orange mug, its traced contours on cream paper, and the same contours with a cobalt handle](comparison.jpg)

Change the handle's **ink**, not the glaze. The middle and right panels render editable paths on the same flat paper. The orange body, turquoise horizon and cast shadow are described by contours; none of the photograph sits beneath them. To change the surface of the mug while keeping its photographic shading, see [Recolor a region](../recolor-region/).

## Run the study

From the repository root, with this checkout installed (`python -m pip install -e .`):

```bash
python examples/stroke-flow/demo.py
```

Open `examples/stroke-flow/generated/comparison.png`. The script reads `mug.jpg` without changing it. Pass `--out DIR` to regenerate elsewhere. All three views in the comparison use the same vertical crop with no resizing; each standalone render is the full 512 × 512 canvas.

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

## Session excerpt: pick the handle, keep the horizon

Decision notes from making this example; the numbers below are from the included reference and snapshot.

1. **Inspect the trace.** The tracer returned 112 paths and 1,781 points. The thin side wall and table edge read clearly against cream; keep the core's source colours and geometry. Use no extra ink to complete its broken contours.
2. **Inspect the handle box.** `pixelcanvas strokes list generated/traced.json --box 690,360,870,680 --json` (from this directory) returns 38 half-arclength anchors. The CLI box is in 0–1000 canvas units; the Python selection box is `(353.28, 184.32, 445.44, 348.16)` in source pixels. A box selects **whole paths**, not clipped fragments. Five hits are cool-toned, including the table seen through the opening. Keep those marks unchanged.
3. **Try the ink.** Retain only candidate paths whose source red channel exceeds both green and blue. This yields 33 IDs from the computed document, not a hard-coded ID range. Replace their colour with `#304EA1` and multiply their diameters by 1.8. The handle keeps the small gaps between marks rather than becoming a solid blue ring. The colour rule is a decision for *this orange mug*, not an object detector.
4. **Check the print.** All 79 unselected records match, as do the RGBA pixels when rendering those records alone. Between the two paper renders, 4,051 pixels changed, bounded by `[346,187,441,351)` in x0,y0,x1,y1 order. Zero differences fell outside the separately specified handle window `[340,180,447,358)`. The script repeats the trace in the running environment, then reloads the edited JSON from disk and verifies identical RGB and RGBA pixels. Use saved JSON for replay rather than assuming a retrace with different image libraries assigns the same IDs.

**Source.** `mug.jpg` is a downsample of an original, generated product photograph made for this example, not a user's photograph. The 1,254 px square source was converted to RGB, downsampled with Lanczos and exported as JPEG without EXIF, comments or a colour profile. SHA-256 of the supplied JPEG: `66ac20bea749a16e7e1f1b542ecb91cba9c64c378cfbd33d83172bd7aba8943c`. After that fixture was made, the path selection, edits and renders used the local `pixelcanvas.stroke_flow` API. No image-generation service is needed to rerun the study.
