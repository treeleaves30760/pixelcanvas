# Pixelcanvas Strokes for CodefyUI

Trace an image once, inspect its path IDs, and recolor or move just the strokes you choose. The intermediate drawing is a portable JSON string, not a filename or a reference to a running project. This **offline** pack also includes a procedural scene generator and a photo-region recolor tool. The eight nodes run on CPU without model weights, network calls, credentials, or shell commands.

For direct GitHub installation, see [codefyui-pixelcanvas](https://github.com/treeleaves30760/codefyui-pixelcanvas): its manifest is at the repository root. The optional [OpenAI image source](https://github.com/treeleaves30760/codefyui-pixelcanvas-openai) is a separate repository with a separate install and capability review.

## Install from a local checkout

Use **CodefyUI 3.5.0** and the matching **Pixelcanvas source checkout**. The public Pixelcanvas 0.8.0 release does not contain the stroke, scene and photo APIs used here. Installing only the pack folder is not a substitute for installing the engine in the backend Python environment.

From your existing **CodefyUI checkout root** on macOS/Linux, use the backend's own Python, not a global interpreter. Keep the same user-data directory as the host that will run the graph. With the host stopped:

```sh
export CDU="$PWD"                  # CodefyUI 3.5.0 checkout with backend/.venv
export PX=/absolute/path/to/pixelcanvas
export PACK="$PX/integrations/codefyui-pixelcanvas"
uv pip install --python "$CDU/backend/.venv/bin/python" "$PX"
"$CDU/backend/.venv/bin/python" -c 'from pixelcanvas.stroke_flow import trace_paths, edit_paths, render_paths; from pixelcanvas.stroke_sculpt import select_mask, bend_paths'
"$CDU/cdui" plugin install "$PX/integrations/codefyui-pixelcanvas"
./cdui plugin info pixelcanvas
```

The installer reviews the local folder, scans its Python sources and records a local copy under the plugin ID `pixelcanvas`. No capability grants or `--trust-author` are needed. Start CodefyUI after installation.

**Plugin Center alternative:** after installing the engine, start the host. Instead of the last two CLI commands, go to **Custom & Plugins → Plugin Center → Install from a source**, enter the absolute path to the **pack folder** (not the whole repository), then **Review → Install**.

After an exact backend `uv sync` or a backend rebuild, repeat the local engine install and import check: the engine is not a host lockfile dependency. To refresh the pack copy, use `./cdui plugin install --force "$PACK"` and reload/restart. To remove it, use `./cdui plugin uninstall pixelcanvas`. The host does not remove the separately installed Python engine.

## First run: edit a digit

Choose **Templates → Template Gallery**, select **Re-ink the upper half of a digit**, then **Open in new tab**. Alternatively, import its [graph.json](examples/Pixelcanvas/Ink-Edit/graph.json). Run it on CPU. `ImageReader` reads `test_digit.png`, the 28×28 digit shipped in CodefyUI 3.5.0's `backend/data/images`, and resizes it to 128×128. The graph selects the paths anchored in the top half and changes them to red. `Print` lists their IDs, `Visualize` previews the drawing, and `ImageWriter` writes `output/pixelcanvas/ink-edit.png` under the host's data root. Change the writer's filename before rerunning to keep both versions.

```text
ImageReader.image → TraceStrokes.image
                       ├ document → InspectStrokes.document → report → Print.value
                       └ document → EditStrokes.document → document → RenderStrokes.document
                                                                        ├ image → Visualize.data
                                                                        └ image → ImageWriter.image
```

To edit just one stroke, run the example, copy an ID from **Upper-half path IDs** in the log, switch `EditStrokes.selection` to `ids`, and paste it into `ids`. Set `operation` to `resize widths` and `width_scale` to `2`. To keep the source pixels beneath the ink, also wire `ImageReader.image` to `RenderStrokes.background`. Trace IDs refer to this drawing: inspect again after changing the source or trace settings.

### Other ready-to-import graphs

| Goal | Example | What to change |
| --- | --- | --- |
| Generate an offline illustration from scratch | [Night Corridor: from scene to ink study](examples/Pixelcanvas/Generate-Scene/graph.json) | Switch `kit`, `time` or camera `framing`. Compare the scene and the ink preview. See [Generate Scene](docs/GenerateScene.md). |
| Cut a connected line and edit just its second part | [Split one stroke](examples/Pixelcanvas/Split-One-Stroke/graph.json) | Runs from an embedded drawing. Split once, then point the next Edit at the suffix's new ID. |
| Edit a portable drawing without the source image | [Edit one path from portable JSON](examples/Pixelcanvas/Edit-Portable-JSON/graph.json) | `TextInput.value` holds a two-path drawing. Edit translates `sun` while `ridge` stays put. Replace the value with JSON from a Pixelcanvas `strokes trace` command. |
| Recolor an area of a photo rather than its lines | [Swap a mug's glaze](examples/Pixelcanvas/Recolor-Region/graph.json) | Upload the checkout's [mug.jpg](../../examples/stroke-flow/mug.jpg) using `ImageReader` and select it. The example changes the glaze to violet and previews the binary mask. For another picture, choose a new seed and tolerance. |
| Keep the mug linework but change just the glaze strokes | [Re-ink only the mug's glaze lines](examples/Pixelcanvas/Glaze-Linework/graph.json) | Upload the same `mug.jpg`. `TraceStrokes` traces the original while `RecolorRegion.mask` drives `EditStrokes.mask`. Compare the two thumbnails; `ImageWriter` saves the full-size edited drawing at `output/pixelcanvas/glaze-linework.png`. Change the writer path to keep another version. |

**Thumbnails vs. saved images:** `AdaptiveAvgPool2d` feeds `Visualize` 96×60 thumbnails of the corridor scene and ink, and a 96×96 thumbnail of the recolored mug. This keeps the Execution Log previews small without resizing the `ImageWriter` input. To inspect fine detail, open `output/pixelcanvas/night-corridor-ink.png` (288×180) or `output/pixelcanvas/region-after.png` (512×512) under the host data root. The mug's binary mask goes directly to its own `Visualize`.

Already using a **text-to-image** node? Connect its RGB `IMAGE` output to `pixelcanvas:TraceStrokes.image`, or read a previously saved result using `ImageReader` so repeated edits don't run generation again. None of these offline examples requires a provider.

### Return the whole drawing to another tool

The Inspector shows a summary; long strings in its preview may be shortened. To get the actual document, work on a copy of your **offline** graph. Connect `EditStrokes.document` (or `TraceStrokes.document` for the original) to the stock `GraphOutput.value`; set its `name` to `drawing`. Save the graph under a new name. A client using CodefyUI's normal authenticated graph-as-a-function API can check `GET /api/graph/contract/{name}`, then call `POST /api/graph/run/{name}` with `{"inputs":{},"device":"cpu"}` for a graph without required inputs. On success, save the returned `outputs.drawing` **string itself** to a new `.json` file, not the surrounding HTTP response or the inspection report. `pixelcanvas strokes render drawing.json --out replay.png` should work with no original photo. Calling this endpoint **runs** the graph; replace any paid generator with an approved saved image before doing so.

## Node reference

Use the qualified IDs below in saved graphs. All `document` inputs and outputs are **STRING** ports carrying `pixelcanvas.stroke-paths` v1 JSON. IDs, paint order, geometry, per-vertex diameters, colors and hidden state survive transport through a graph. Do not wire an inspection report into a document port.

| Node | Ports | Controls |
| --- | --- | --- |
| `pixelcanvas:TraceStrokes` | `image` IMAGE → `document` | `max_paths`: 1–4096 (default 1000). A blank image yields an empty drawing with the original dimensions. |
| `pixelcanvas:InspectStrokes` | `document` → `report` STRING | `selection`, `offset`, `limit` (1–100). The JSON summary gives width, height, total/selected counts, and a page in paint order, including hidden paths. Each record includes `id`, `anchor_px` (x,y halfway along the line, rounded to 0.001 px), centerline `bounds_px`, `width_range_px`, point count, color and visibility. |
| `pixelcanvas:PickStroke` | `document` → `report`, `path_id`, `at` | Query by `x`, `y` and `radius` in source pixels. Read the candidate report before using its closest hit. A miss returns an empty ID; the `at` socket returns 0 for a miss or when the closest hit isn't a usable cut. The report still includes the measured fraction for each hit. A wired cut must not silently fall through to a more distant line. The query is read-only. |
| `pixelcanvas:SplitStroke` | `document` → new `document` | `path_id` is the original path to cut; `new_id` must be unused. `at` is a fraction of **path length** strictly between 0 and 1, not a vertex number. The prefix keeps its ID, the new suffix follows it in paint order. |
| `pixelcanvas:EditStrokes` | `document`, optional `mask` IMAGE → new `document` | `selection` plus one `operation`: `recolor` (`color`), `resize widths` (`width_scale`), `translate` or `bend` (`dx`,`dy` in pixels), `hide`, `show`, `delete`. Chain edits or branch the document to retain the original. |
| `pixelcanvas:RenderStrokes` | `document`, optional `background` IMAGE → `image` IMAGE | `paper` (`#rrggbb`, white by default); a wired background takes its place and must match the document size. |
| `pixelcanvas:GenerateScene` | no input → `image` IMAGE | Draw one of the scene kits with chosen lighting, perspective and dimensions. No reference, credentials, or prompt required. |
| `pixelcanvas:RecolorRegion` | `image` IMAGE → `image`, `mask` IMAGE | Pick `seed_x`, `seed_y` in **0–1000**, target color, Lab `tolerance`, and `contiguous`. The mask is one channel, 1 where selected. |

**Stroke selections** are `all`, `ids` (comma-separated IDs), or `box` (`x0,y0,x1,y1` in source **pixels**, x right/y down). A box selects whole paths by their current anchor, inclusive at the top/left, exclusive at the bottom/right. It does not clip strokes or select the underlying pixels. Translations and diameters also use pixels. These units differ from RecolorRegion's seed controls.

**Masked edits:** Wire a segmentation or `RecolorRegion.mask` into `EditStrokes.mask` with `selection=all`, or combine it with `ids` or `box` to narrow the edit. The mask must be a one-channel IMAGE, `1,H,W` or `1,1,H,W`, at the exact document size. No RGB, rescaling or byte conversion: true or a finite normalized float **≥ 0.5** selects. Edit tests the pixel at `[floor(y),floor(x)]` of the current half-length anchor (off-canvas misses), changes the whole matching stroke and leaves all other records intact. An all-black mask changes nothing.

**Bow a line:** Inspect the drawing, set `selection=ids` to one reported ID, choose `operation=bend`, `dx=0`, `dy=-8`. Render to see its middle move up eight source pixels without shifting either end. Like ComfyUI's `move_x`/`move_y`, `dx`/`dy` run `bend_paths(doc, ids=..., delta=(dx,dy))`, centered at half length (`at=.5`) with `radius=.3` of path length on either side. Disconnect the mask to select from anywhere in the drawing.

**Images:** consume dense Torch `C,H,W` or `1,C,H,W`, with 1, 3 or 4 channels. Float inputs must be finite in `[0,1]`; `uint8` inputs use `[0,255]`. Grayscale is repeated, RGBA is composited onto white. Image dimensions are checked before copying to CPU: at most 4096 per side and 4,194,304 pixels. The stroke engine validates documents (8 MiB JSON limit) and bounds path count, points and render work. Rendered images are contiguous RGB float32 `3,H,W` in `[0,1]`. Multiple images in one batch are rejected rather than silently dropping all but the first.

**Agent skill:** enabling the pack exposes [edit-pixelcanvas-strokes](skills/edit-pixelcanvas-strokes/SKILL.md) under `plugin:pixelcanvas` in CodefyUI's skill catalog. If Graph Copilot is installed, select `/edit-pixelcanvas-strokes` to guide inspection and selective edits. Manual graph execution does not require a Copilot or any LLM provider.

## Isolated development verification

Use a disposable checkout of CodefyUI 3.5.0 so that dependency installation and image outputs do not touch your working backend. From that checkout root, run `export CODEFYUI_USER_DATA_DIR="$(mktemp -d)"` and `(cd backend && uv sync --frozen --extra dev --python 3.11)`, then perform the local installation above in the same shell. Use an unused `CODEFYUI_PORT` when another server is running. To exercise the installed graph and tests without starting a server:

```sh
backend/.venv/bin/python -B backend/run_graph.py "$CODEFYUI_USER_DATA_DIR/plugins/pixelcanvas/examples/Pixelcanvas/Ink-Edit/graph.json"
(cd backend && .venv/bin/python -B -m pytest -q -p no:cacheprovider "$PACK/tests")
```

The graph executes the host's `ImageReader`, qualified plugin nodes, `Print`, `Visualize` and `ImageWriter`. Tests load the examples through the installed gallery and validate them, resolve the installed nodes from the real registry, compare document bytes and rendered pixels with `pixelcanvas.stroke_flow`, and check tensor layouts, selection errors, immutable edits and size guards. No host source patches, plugin links, or import-validator exceptions are required.
