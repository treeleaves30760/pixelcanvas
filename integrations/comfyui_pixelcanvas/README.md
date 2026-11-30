# PixelCanvas nodes for ComfyUI

Turn an `IMAGE` into individually editable lines. Branch the drawing, recolor or move a few strokes, and render an `IMAGE` and a paint-coverage `MASK`. The drawing itself is portable JSON: it has points, widths and colors, not a reference to an input image. For a color change on the original photo rather than its extracted lines, use **Recolor Photo Region**.

For a Git plugin checkout, use [ComfyUI-PixelCanvas](https://github.com/treeleaves30760/ComfyUI-PixelCanvas). Its `requirements.txt` pins the compatible core revision. Use **either** that repository **or** the copy method below, not both in the same `custom_nodes` directory.

## Install from this checkout

Stop ComfyUI. Keep the PixelCanvas checkout **outside** `custom_nodes`. From the root of the PixelCanvas checkout, use **the Python that starts ComfyUI**, not a system `pip`:

```sh
HOST_PYTHON=/absolute/path/to/ComfyUI/.venv/bin/python
CUSTOM_NODES=/absolute/path/to/ComfyUI/custom_nodes
"$HOST_PYTHON" -m pip install .
"$HOST_PYTHON" -m pixelcanvas install-comfyui --to "$CUSTOM_NODES"
```

For ComfyUI Windows portable, the same two commands in PowerShell are:

```powershell
$py = 'C:\ComfyUI_windows_portable\python_embeded\python.exe'
& $py -m pip install .
& $py -m pixelcanvas install-comfyui --to 'C:\ComfyUI_windows_portable\ComfyUI\custom_nodes'
```

The first command installs the Python package `pixelcanvas` with `pixelcanvas.stroke_flow`, `pixelcanvas.stroke_sculpt` and `pixelcanvas.photo_flow`. The second creates `custom_nodes/comfyui_pixelcanvas/__init__.py` and its sibling adapter modules and examples. If installing manually, copy just this `integrations/comfyui_pixelcanvas` directory to that location **after** installing the core in the host interpreter. Use one copy only. The adapter uses normal package imports, not `sys.path` changes; it uses the host's existing PyTorch. For an update, move the old node directory **out of** `custom_nodes`, then repeat the two commands.

Restart ComfyUI and search for **PixelCanvas** in the node picker. If nodes are absent, read the server startup log and run `"$HOST_PYTHON" -c "import torch, pixelcanvas.stroke_flow, pixelcanvas.stroke_sculpt, pixelcanvas.photo_flow"` in a directory outside the checkout.

## Run the example

1. Drag **[Trace and edit strokes.json](example_workflows/Trace%20and%20edit%20strokes.json)** into the ComfyUI editor. This is a GUI workflow, not an API prompt.
2. In **Load Image**, replace `example.png` with your own photo or line drawing from the input list or upload button. Queue the graph. **Trace to Strokes** extracts ink and edges; **Edit Strokes** colors them teal, widens them and shifts them three pixels right. **Render Strokes** paints them on warm paper. Connect Trace directly to a second Render to compare the unedited branch.
3. Read the IDs in **Preview as Text**, which is connected to `Inspect.summary`. In Edit, change `selection` to `ids`, enter an ID from that image, and queue again. The other strokes retain their original colors and positions.
4. For the full drawing, connect `Inspect.json` instead of `summary` to **Preview as Text**. Copy the JSON and paste it into **Import Strokes** in another workflow. Connect Import to Render or Edit; no original image is needed. A single frame's text can also be saved as `drawing.json` for `pixelcanvas strokes render drawing.json --out proof.png`.

To color a region **on the photo itself**, open **[Recolor a photo region.json](example_workflows/Recolor%20a%20photo%20region.json)**. Upload your photo (the `mug.png` name is an example), pick `seed_x` and `seed_y` inside the desired object, then queue. One preview shows the edit and the other shows its selection mask. Reduce `tolerance` if the selection spills into the background.

To re-ink **lines on the mug, not the pixels of the glaze**, open **[Re-ink the mug glaze.json](example_workflows/Re-ink%20the%20mug%20glaze.json)** and upload the checkout's [mug.png](../../examples/stroke-flow/mug.png). Load Image feeds both Trace and Recolor Photo Region. The graph uses only `Recolor.mask` from the photo edit: `Edit.mask` tests where each traced line is halfway along its length. Queue to render the matching lines in violet on cream; the other lines retain their original ink. You can substitute a segmentation `MASK` of the same size. To bow just one line instead, inspect Trace, enter its ID in Edit (`selection=ids`), select `bend`, and set `move_y=-8`. Disconnect the mask if you want to pick from the whole drawing. The middle moves up eight source pixels; the ends stay fixed.

For the API, **[trace_edit_api.json](api_prompts/trace_edit_api.json)** is a complete `POST /prompt` body for a running local server. Set `prompt["1"].inputs.image` to the name of a file already in the host's input list. From this directory, `curl --json @api_prompts/trace_edit_api.json http://127.0.0.1:8188/prompt` queues it. Use `GET /history/<prompt_id>`: `outputs["5"].images` identifies the host preview and `outputs["6"].text[0]` is the portable JSON. Render's outputs also connect to Comfy's normal Save Image and mask-processing nodes.

### Use a generated image

The examples start with **Load Image** and need no model, credentials or service. An existing local generator that returns **RGB** can feed `Trace.image` or `Recolor.image` directly (use the decoded `IMAGE`, not a `LATENT`). With no local checkpoint, generate an RGB PNG with PixelCanvas's procedural scene kit, then load it in the same workflow. For example, using the Python environment above:

```sh
"$HOST_PYTHON" -c "from PIL import Image; from pixelcanvas.scene_flow import generate_scene; Image.fromarray(generate_scene(kit='corridor', time='sunset')).save('corridor.png')"
```

**Optional partner-node wiring (ComfyUI v0.46.4):** On a host where the operator has separately authorized generation, **OpenAI GPT Image** (`OpenAIGPTImageNodeV2`) outputs **RGBA** even for `background=opaque`. For an opaque result, connect its `IMAGE` (output 0) → **Split Image with Alpha** (`SplitImageWithAlpha`). Connect the splitter's **IMAGE** (output 0), *not* its MASK (output 1), to `Trace.image` or `Recolor.image`. Start with `n=1`, `size=1024x1024`. The [pinned node definition](https://github.com/Comfy-Org/ComfyUI/blob/4fcb66254e833ef1f22a81f8bcdd033b57579618/comfy_api_nodes/nodes_openai.py#L588-L653) offers `gpt-image-2.6-flare`, `gpt-image-2.6-sunburst`, `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`, `gpt-image-2` and `gpt-image-1.5`; there is no bare `gpt-image-2.5` choice. This is a billed partner node, not a local model or a required dependency. No provided workflow calls it.

[Split Image with Alpha](https://github.com/Comfy-Org/ComfyUI/blob/4fcb66254e833ef1f22a81f8bcdd033b57579618/comfy_extras/nodes_compositing.py#L165-L186) **drops** alpha; it does not composite onto paper. For a transparent image, first composite onto the intended opaque background and pass the resulting RGB. To iterate offline without regenerating, save the approved RGB image once, then use **Load Image** in the shipped graph. Copy `Inspect.json` to give an agent editable paths without transferring the source image. PixelCanvas nodes run on the CPU and do not open projects, write files, call subprocesses, or download anything.

To separate two parts of one connected line, load **[Split one stroke](example_workflows/Split%20one%20stroke.json)**. It starts with an embedded document; no image upload or checkpoint is required. Split a nonzero-length path by its ID and give the suffix a new ID. Edit that ID without re-tracing the input.

## Node reference

| Node | Input → output | What to set |
|---|---|---|
| Trace to Strokes | `IMAGE` → `PIXELCANVAS_DOCUMENT` | `max_paths` caps paths **per frame** (1–4096). Blank frames are valid empty drawings. |
| Select Strokes | documents → documents | Isolate all paths, specific IDs, a box, or IDs in a box. Preserves canvas, IDs and paint order. Useful to render just the selection's mask. |
| Pick Stroke (`PixelCanvasPick`) | one document → report, path ID, `at` | Query centerlines near `(x,y)` in **source pixels**. Inspect the candidate report at crossings. The ID names the closest candidate (empty on a miss); the `at` socket returns 0 on a miss or an ineligible cut. The report includes the measured fraction. Picking never edits. |
| Split Stroke (`PixelCanvasSplit`) | one document → documents | `path_id`, an unused `new_id`, and `at` (fraction of path length, strictly between 0 and 1). Preserves prefix ID, and puts the suffix immediately after it. Splitting is a geometry edit, not a promise of pixel-identical antialiasing. |
| Edit Strokes | documents, optional `mask` MASK → documents | `bend` moves the middle by (`move_x`, `move_y`) pixels with fixed endpoints.  `style` applies `color` (`#RRGGBB`, blank preserves color), `width_scale` (multiplier), `move_x`, `move_y` (pixels) together. `hide`, `show`, `delete` ignore style widgets. Hide preserves the record; delete removes it from the new drawing. |
| Render Strokes | documents → `IMAGE`, `MASK` | Set a `#RRGGBB` background, or connect the source `IMAGE` to the optional `reference` port to paint over the original. Reference must match the document batch count and canvas exactly; no resize or broadcast. Coverage is zero on paper and positive on visible strokes, even if their color matches the background. |
| Inspect Strokes | documents → `STRING` json, `STRING` summary | First 16 IDs per frame in the summary; all IDs in JSON. The node also returns the JSON in the host execution history. |
| Import Strokes | `STRING` → documents | Paste JSON text, not a filename. Imports the same versioned format as the core and CLI. |
| Recolor Photo Region | `IMAGE` → `IMAGE`, `MASK` | Pick `seed_x`, `seed_y` on **0–1000** axes. Set target color and Lab-distance tolerance. `contiguous` follows the connected region; off includes matching colors elsewhere. White in this mask means selected pixels, not stroked pixels. |

**Selection units:** In the stroke nodes (unlike the photo seed or the CLI's 0–1000 selectors), box edges and translations are in **source pixels**. For `box` enter `x0,y0,x1,y1`; a whole path is selected when the point halfway along its length lies inside `[x0,x1) × [y0,y1)`. Hidden paths can be selected and shown. For `ids` separate IDs by commas. For `ids in box` both filters apply. IDs belong to one drawing: `p0001` in another frame is a different stroke. ID selectors accept **one frame only**. Use a host image-from-batch node before Trace, or Import one frame's JSON object. `all` and `box` operate independently on every frame. Branches never modify their input documents.

**Masked edits:** A wired `mask` intersects the existing selection (use `all` for mask alone). Edit samples `[floor(y),floor(x)]` at the current half-arclength anchor, including hidden paths. An off-canvas anchor misses. This is selection of whole paths, not clipping or per-pixel blending. Supply a dense bool or supported normalized float `[B,H,W]` mask; `true` or values **≥ 0.5** select. Batch count, height and width must match the documents exactly. An all-black mask changes nothing. Both host adapters call the same `bend_paths(doc, ids=..., delta=(dx,dy))` as the core, with `at=.5`, `radius=.3` in fractions of current path length; `bend` ignores color and width controls.

**Tensor and document contract:**

- `IMAGE` is a strided torch tensor in **BHWC RGB** order, including the batch axis for a single image. Supported floats: `float16`, `bfloat16`, `float32`, `float64`, finite and normalized to `[0,1]`; the engine uses nearest 8-bit RGB. Recolor retains the original float samples (at output float32 precision) wherever the edit did not change the quantized RGB. `uint8` is used directly. Grayscale, RGBA, channels-first, non-finite and out-of-range inputs are rejected rather than guessed.
- 1–8 frames; width and height 1–4096; at most **4,194,304 pixels across the entire batch**. PixelCanvas traces at up to 512 pixels on the long side, then maps coordinates to the input canvas. There is one drawing per input frame, in order. The opaque document port is one immutable batch, **not** a Comfy list. Returned images are contiguous CPU `float32` RGB `[B,H,W,3]`; masks are contiguous CPU `float32` `[B,H,W]` with values in `[0,1]`.
- A single exported frame is exactly the native `pixelcanvas.stroke-paths` v1 object. Multiple frames produce a JSON array of these objects, with equal canvas dimensions. Import allows up to 8 MiB per document and 16 MiB per batch; the core validates IDs, geometry, paint order and raster work budgets before rendering. One v1 path stores `id`, `points` (pixel x/y), `widths` (diameters per point), `color` (8-bit RGB) and `hidden`.

## Test the adapter

From the root of the checkout, run `python -m pytest -q integrations/comfyui_pixelcanvas/tests` with a Python environment containing PixelCanvas, torch and pytest. These CPU tests compare the adapter's output against the real tracing and painting engine and check the editor/API wiring. The node classes implement ComfyUI's [stable custom-node interface](https://docs.comfy.org/custom-nodes/backend/server_overview).
