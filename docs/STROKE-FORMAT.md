# Portable stroke paths v1

A stroke file describes opaque liner strokes on one canvas. The `paths` array is in paint order: later visible strokes paint over earlier ones. No project, brush settings, background image or reference file is needed.

## Write a file

Save this two-path drawing as `flag.json`. The first path paints a pole; the second paints a tapered pennant over its tip.

```json
{
  "format": "pixelcanvas.stroke-paths",
  "version": 1,
  "width": 32,
  "height": 24,
  "paths": [
    {"id": "pole", "points": [[6.5, 20.5], [6.5, 4.5]], "widths": [2.0, 2.0], "color": [35, 48, 62], "hidden": false},
    {"id": "pennant", "points": [[6.5, 4.5], [12.5, 4.5], [24.5, 4.5]], "widths": [5.0, 4.0, 0.5], "color": [216, 71, 54], "hidden": false}
  ]
}
```

`pixelcanvas strokes render flag.json --out flag.png` paints it on white. See the [CLI guide](../skills/pixelcanvas/portable-strokes.md) for selection, edits and transparent renders.

- Write exactly the fields shown, including `hidden`. IDs are unique within the document: 1–64 ASCII letters, digits, `_` or `-`. `paths` may be empty.
- Each point is `[x,y]` in **canvas pixels**, measured right and down from the top-left corner. The first pixel centre is `[0.5,0.5]`. Off-canvas points are preserved; rendering clips to the canvas. Each coordinate is in −16,384..16,384.
- Write **one diameter in pixels per point**, in the same order, even for constant width. Each diameter is in 1/64..128. A single-point path is valid. `color` is `[red,green,blue]`, each an integer in 0..255. A hidden path stays in the file but does not paint.
- **Reader compatibility:** `color` also accepts a `"#RRGGBB"` string (case-insensitive hex digits); the canonical writer emits only the RGB array. The writer emits compact ASCII JSON, with floating-point coordinates and diameters. Object key order and whitespace are not significant on input.

## Anchors and selection

The anchor is computed, not stored. Walk halfway along the current polyline's Euclidean length and interpolate within that segment. For a zero-length path use its only location. The pennant's anchor is `[15.5,4.5]`, not its middle vertex. A box selects the **whole path**, including a hidden one, when `x0 <= anchor.x < x1` and `y0 <= anchor.y < y1`. JSON and the core API use pixels; CLI `--box`, `--move` and listed anchors use 0–1000 per axis (`x * 1000 / width`, `y * 1000 / height`).

## Validate before rendering

The [Draft 2020-12 JSON Schema](../pixelcanvas/stroke_paths.v1.schema.json) checks the canonical field names, types and local bounds. Also enforce the following checks from the [v1 reader](../pixelcanvas/stroke_flow_doc.py):

| Budget (inclusive) | Per path | Whole document |
| --- | ---: | ---: |
| Points | 1–4,096 | ≤65,536 |
| Polyline length (px) | ≤16,384 | ≤600,000 |
| Padded box area (px²) | ≤1,048,576 | ≤16,777,216 |

For each path, let `d = max(widths)`. Box area is `ceil(max(x) - min(x) + d + 8) * ceil(max(y) - min(y) + d + 8)`. Sum costs across **all** paths, even hidden, overlapping or off-canvas ones, without clipping. Check unique IDs and equal point/width counts. Allow at most 4,096 paths; canvas sides are 1–4,096 px and `width * height` must not exceed 4,194,304.

At the wire boundary, cap UTF-8 input at 8 MiB, reject duplicate object keys and require finite numbers. The reader caps integer tokens at 20 characters and floating-point tokens at 64, and checks delimiter counts before parsing. Emit `version`, canvas dimensions and RGB channels as integer tokens (`1`, not `1.0` or `1e0`): JSON Schema considers all three numerically integral, but the reader distinguishes their spellings.
