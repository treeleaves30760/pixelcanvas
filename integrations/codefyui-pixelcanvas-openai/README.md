# PixelCanvas — OpenAI Images for CodefyUI

`pixelcanvas-openai:GenerateImage` turns a text prompt into one RGB image on a credentialed CodefyUI worker. Connect `image` to `ImageWriter.image` to save a PNG, or to `pixelcanvas:TraceStrokes.image` to start editing paths. The optional [offline PixelCanvas pack](../codefyui-pixelcanvas/) installs separately and does **not** require these permissions or a provider account.

## Install and try without spending anything

From a CodefyUI 3.5.0 checkout, with `PX` set to the absolute path of this PixelCanvas checkout:

```sh
./cdui plugin install "$PX/integrations/codefyui-pixelcanvas-openai"
./cdui plugin info pixelcanvas-openai
```

Review the source and the installer's two grants: `network` permits outbound connections; `process-env` gives the pack access to the worker's environment. These are broad, pack-wide permissions, **not** a sandbox scoped to one host and key. Neither `--trust-author` nor a change to CodefyUI is required. Leave this companion uninstalled on workers that only edit images.

Open **Generate one image (paid; off by default)** in the gallery, or load [graph.json](examples/PixelCanvas/Generate-One-Image/graph.json). It wires `Start → GenerateImage → ImageWriter`. The example's switch is off. Run it unchanged to see the refusal without reading a key or contacting OpenAI.

### Generate, edit, and save both versions

[Generate then ink (requires both packs; paid OFF)](examples/PixelCanvas/Generate-Then-Ink/graph.json) fans a single generated `IMAGE` out to an `ImageWriter`, `TraceStrokes`, and the background of `RenderStrokes`. `EditStrokes` recolors the traced paths cobalt before `RenderStrokes` overlays them on the original. The two writers save **`output/pixelcanvas/generated-source.png`** and **`output/pixelcanvas/generated-ink.png`** under the host data root. Change the filenames to keep multiple versions.

Install the [offline pack and its matching engine](../codefyui-pixelcanvas/README.md#install-from-a-local-checkout) separately before running this example. Importing the graph does not install plugins or grant permissions: with only this companion installed, CodefyUI 3.5.0 validation reports the unknown `pixelcanvas:TraceStrokes`, `pixelcanvas:EditStrokes`, and `pixelcanvas:RenderStrokes` types. **Generate one image** works without that pack.

To keep editing without generating again, make a copy of the graph. Upload `generated-source.png` in `ImageReader`, set RGB with no resize, **remove `GenerateImage`** and the original-source writer, wire `Start.trigger → ImageReader`, then wire `ImageReader.image` to `TraceStrokes.image` and `RenderStrokes.background`. This copy needs only the offline pack. Adjust `EditStrokes` and save further versions locally.

## Enable a live request (manual, billable)

1. On a **trusted execution worker**, use your service's secret manager to inject an OpenAI project key into `PIXELCANVAS_OPENAI_IMAGE_KEY`. Restart the worker so it inherits the variable. The node does not consult `OPENAI_API_KEY`, the browser, CodefyUI's chat provider configuration, or a graph-supplied key. Never put a credential in a graph, prompt, command line, or shared `.env` file.
2. Review the prompt and model. The default is [`gpt-image-2.5-flare`](https://developers.openai.com/api/docs/models/gpt-image-2.5-flare); you can enter [`gpt-image-2.5-sunburst`](https://developers.openai.com/api/docs/models/gpt-image-2.5-sunburst) or another exact model ID your account supports for the request below. A connected STRING `prompt` replaces the prompt parameter. Prompts are graph data and are sent to OpenAI; do not use confidential inputs.
3. Check [provider pricing and account limits](https://developers.openai.com/api/docs/pricing), enable `allow_paid_request`, and run **once**. The example writes `pixelcanvas-generated.png` under the host's output directory. Inspect the PNG, then turn the switch off **before saving or sharing**. Use `ImageReader` on the saved PNG for repeated local edits instead of re-running generation.

A different node or new graph run can incur another charge. Within the same loaded worker, revisiting the **same run/node pair** in a loop, even after success, refuses to send again. The graph switch is not an authorization boundary: anyone allowed to submit graphs to a credentialed worker can enable it. Use only a dedicated private, single-process worker and a restricted project key. Do not run this graph across distributed ranks. To disable live generation, remove the worker variable and restart; to remove the pack, use `./cdui plugin uninstall pixelcanvas-openai`.

**Worker budget and retries.** For a single manual check, set `PIXELCANVAS_OPENAI_MAX_CALLS=1` in the execution worker's environment. The default is 8 attempted calls per loaded worker process; accepted limits are 1–256. Before sending, the node reserves one slot for the public `(execution_id, current_node_id)` pair. CodefyUI's **Retry** setting can re-invoke a failed node, but the same pair will not send another POST from this loaded worker, even after a timeout or image-decoding error. A slot is consumed even if the request fails before a billable image is produced. Use **Fail fast / 0 retries** for a clearer error message. A different node or new run can spend another slot.

The counter and claims are in memory, not account-wide, durable, or a currency limit. A new worker process, plugin reload, or restart starts a fresh budget; agent modes that spawn a process per run also start fresh each run. Do not reload during a paid run. Check the provider's usage before retrying an ambiguous result or resetting the worker.

## Wire and graph contracts

- One authenticated `POST https://api.openai.com/v1/images/generations`. JSON fields: `model`, `prompt` (1–8192 characters, not blank), `size: "1024x1024"`, `quality: "low"`, `output_format: "png"`, `n: 1`. No SDK, custom endpoint, proxy, redirect, remote result download, or transport retry. An HTTP failure is reported by status only, without provider bodies, request headers or the key.
- Only an uncompressed JSON response with one inline `data[0].b64_json` image is used. Reads are capped at 8 MiB + 64 KiB even when `Content-Length` is missing. The decoded file must be a single-frame 1024×1024 PNG within 6 MiB. The socket timeout is 180 s; elapsed time is checked between body reads, not a guarantee of a hard wall-clock cutoff during DNS or response headers. After a timeout the provider may still have billed the request; check before rerunning.
- `image` is an actual CodefyUI `IMAGE`: a contiguous CPU `torch.float32` RGB tensor `(3, 1024, 1024)` in `[0, 1]`, not a path, URL, or preview string. The node is non-cacheable. No other output contains the request or response.

The request and inline response follow OpenAI's [Create image reference](https://developers.openai.com/api/reference/resources/images/methods/generate) and [image generation guide](https://developers.openai.com/api/docs/guides/image-generation). In [CodefyUI 3.5.0](https://github.com/CodefyUI/CodefyUI/tree/e9da5a00b6a5d26dcedf8202d419093642ec935f), `backend/app/nodes/llm/llm_chat_node.py` returns chat **text**, and `backend/app/api/routes_images.py` manages image **files**. Neither is an image-generation provider; this companion uses the host's consented Tier-1 plugin API instead.

## Offline verification

With pytest, pytest-asyncio, and the CodefyUI backend environment available, run from the CodefyUI checkout:

```sh
PYTHONPATH="$PWD/backend" PYTHONDONTWRITEBYTECODE=1 \
  backend/.venv/bin/python -m pytest -q -p no:cacheprovider \
  "$PX/integrations/codefyui-pixelcanvas-openai/tests"
```

The tests replace the worker environment lookup and HTTPS transport, use a synthetic PNG in the documented JSON envelope, and check the outgoing request, pixel values, refusal paths and resource caps. A real CodefyUI `execute_graph` test runs two nodes with two retries each, then runs the graph again: 12 node invocations produce just four mock POSTs. To include the two-pack CPU test, repeat the command with `PIXELCANVAS_TEST_BOTH_PACKS=1` in a disposable CodefyUI user-data directory where both packs are installed and the offline engine imports. That test validates the shipped **Generate then ink** graph, supplies an inline PNG of a patterned tile, and checks that one simulated POST produces nonempty traced paths, changed ink pixels, and two different PNGs. These tests use no real credentials or billable requests; they do not verify model access, production latency, provider billing, or live output.
