"""PixelCanvas path tools for ComfyUI's stable INPUT_TYPES / NODE_CLASS_MAPPINGS interface."""
from __future__ import annotations

import math
import re

import numpy as np
import torch
from pixelcanvas.stroke_flow import StrokeDocument, edit_paths, path_anchor, render_with_coverage, select_paths, trace_paths

from pixelcanvas.stroke_sculpt import bend_paths, select_mask

from .bridge import DOCUMENT, decode_batch, encode_batch, image_frames, import_text, mask_frames, portable_text
from .photo_node import PixelCanvasRecolorRegion


def _selectors(selection, path_ids, box, frame_count):
    if selection not in ("all", "ids", "box", "ids in box"):
        raise ValueError("Select all, ids, box, or ids in box")
    ids = area = None
    if selection in ("ids", "ids in box"):
        if frame_count != 1:
            raise ValueError("Path IDs are local to one frame. Split the IMAGE batch before Trace for ID-based edits, "
                             "or Import a single frame's document; use all or box to edit the whole batch.")
        ids = [s.strip() for s in path_ids.split(",")]
        if not all(ids):
            raise ValueError("path_ids needs one or more comma-separated path IDs from Inspect")
    if selection in ("box", "ids in box"):
        try:
            area = tuple(float(v.strip()) for v in box.split(","))
        except ValueError:
            area = ()
        if len(area) != 4 or not all(map(math.isfinite, area)) or area[2] <= area[0] or area[3] <= area[1]:
            raise ValueError("box needs pixel edges x0,y0,x1,y1, with x1>x0 and y1>y0")
    return {"ids": ids, "box": area}


def _selector_ports():
    return {
        "documents": (DOCUMENT,),
        "selection": (["all", "ids", "box", "ids in box"],),
        "path_ids": ("STRING", {"default": "", "tooltip": "Comma-separated IDs from Inspect."}),
        "box": ("STRING", {"default": "0,0,512,512", "tooltip": "Half-open pixel box x0,y0,x1,y1; tests path midpoint by length."}),
    }


def _rgb(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[a-fA-F0-9]{6}", value.strip()):
        raise ValueError("Expected an RGB hex color such as #186e79")
    return tuple(bytes.fromhex(value.strip()[1:]))


class PixelCanvasTrace:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Trace an RGB image batch into editable, ordered PixelCanvas strokes. One drawing per frame."
    RETURN_TYPES = (DOCUMENT,)
    RETURN_NAMES = ("documents",)
    FUNCTION = "trace"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "max_paths": ("INT", {"default": 1000, "min": 1, "max": 4096})}}

    def trace(self, image, max_paths):
        return (encode_batch(trace_paths(frame, max_paths=max_paths) for frame in image_frames(image)),)


class PixelCanvasSelect:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Keep matching paths in paint order. Branch the drawing first to keep the other paths as well."
    RETURN_TYPES = (DOCUMENT,)
    RETURN_NAMES = ("documents",)
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _selector_ports()}

    def select(self, documents, selection, path_ids, box):
        docs = decode_batch(documents)
        selectors = _selectors(selection, path_ids, box, len(docs))

        def subset(doc):
            ids = set(select_paths(doc, **selectors))
            return StrokeDocument(doc.width, doc.height, tuple(p for p in doc.paths if p.id in ids))

        return (encode_batch(subset(d) for d in docs),)


class PixelCanvasEdit:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Edit whole strokes. A wired mask narrows the selection by stroke midpoint. Bend moves the middle but pins both ends."
    RETURN_TYPES = (DOCUMENT,)
    RETURN_NAMES = ("documents",)
    FUNCTION = "edit"

    @classmethod
    def INPUT_TYPES(cls):
        ports = _selector_ports()
        ports.update({
            "operation": (["style", "hide", "show", "delete", "bend"],),
            "color": ("STRING", {"default": "", "tooltip": "Style: #RRGGBB, or blank to keep stroke colors."}),
            "width_scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01}),
            "move_x": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.5}),
            "move_y": ("FLOAT", {"default": 0.0, "min": -4096.0, "max": 4096.0, "step": 0.5}),
        })
        return {"required": ports, "optional": {"mask": ("MASK", {
            "tooltip": "Keep matches whose half-length anchor lands on a mask value >= 0.5. One mask per frame."
        })}}

    def edit(self, documents, selection, path_ids, box, operation, color, width_scale, move_x, move_y, mask=None):
        docs = decode_batch(documents)
        selectors = _selectors(selection, path_ids, box, len(docs))
        if operation == "style":
            changes = dict(color=_rgb(color) if color.strip() else None, width_scale=width_scale, translate=(move_x, move_y))
        elif operation in ("hide", "show"):
            changes = {"hidden": operation == "hide"}
        elif operation == "delete":
            changes = {"delete": True}
        elif operation != "bend":
            raise ValueError("Choose a PixelCanvas edit operation")

        def apply(doc, frame):
            if frame is None and operation != "bend":
                return edit_paths(doc, **selectors, **changes)
            ids = select_paths(doc, **selectors)
            if frame is not None:
                allowed = set(select_mask(doc, frame))
                ids = tuple(i for i in ids if i in allowed)
            if operation == "bend":
                return bend_paths(doc, ids=ids, delta=(move_x, move_y))
            return edit_paths(doc, ids=ids, **changes)

        masks = (None,) * len(docs) if mask is None else mask_frames(mask, (len(docs), docs[0].height, docs[0].width))
        return (encode_batch(apply(d, m) for d, m in zip(docs, masks)),)


class PixelCanvasRender:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Paint visible paths on solid paper or a same-size reference batch. Mask is paint coverage: white where strokes land."
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "coverage")
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"documents": (DOCUMENT,), "background": ("STRING", {"default": "#ffffff"})},
            "optional": {"reference": ("IMAGE", {"tooltip": "Same-size RGB batch. Paint over this instead of the solid background."})},
        }

    def render(self, documents, background, reference=None):
        docs = decode_batch(documents)
        batch = (len(docs), docs[0].height, docs[0].width)
        if reference is None:
            bases = iter([_rgb(background)] * len(docs))
        else:
            if not isinstance(reference, torch.Tensor) or tuple(reference.shape) != (*batch, 3):
                raise ValueError("Reference IMAGE must match the document batch count, height, width and RGB channels")
            bases = image_frames(reference)
        images = np.empty((*batch, 3), dtype=np.float32)
        masks = np.empty(batch, dtype=np.float32)
        for i, (doc, base) in enumerate(zip(docs, bases)):
            # Core paints each footprint once; RGB rounds exactly as in the standalone CLI.
            images[i], masks[i] = render_with_coverage(doc, background=base)
        images /= 255.0
        masks /= 255.0
        return torch.from_numpy(images), torch.from_numpy(masks)


class PixelCanvasInspect:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Export portable JSON and a short path index. Connect a STRING to Preview as Text to read or copy it."
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("json", "summary")
    FUNCTION = "inspect"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"documents": (DOCUMENT,)}}

    def inspect(self, documents):
        docs = decode_batch(documents)
        text = portable_text(documents)
        rows = []
        for i, doc in enumerate(docs):
            rows.append(f"Frame {i + 1}: {doc.width} x {doc.height}, {len(doc.paths)} paths")
            for path in doc.paths[:16]:
                x, y = path_anchor(path)
                hidden = "  hidden" if path.hidden else ""
                rows.append(f"  {path.id}  anchor=({x:.1f},{y:.1f}) px  #{bytes(path.color).hex()}"
                            f"  width={min(path.widths):.2f}..{max(path.widths):.2f} px{hidden}")
            if len(doc.paths) > 16:
                rows.append("  … (full path index in json)")
        return {"ui": {"text": [text]}, "result": (text, "\n".join(rows))}


class PixelCanvasImport:
    CATEGORY = "PixelCanvas/strokes"
    DESCRIPTION = "Paste a stroke-path document or JSON array of equal-size documents to continue editing without the source image."
    RETURN_TYPES = (DOCUMENT,)
    RETURN_NAMES = ("documents",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": False})}}

    def load(self, text):
        return (import_text(text),)


_CLASSES = (PixelCanvasTrace, PixelCanvasSelect, PixelCanvasEdit, PixelCanvasRender, PixelCanvasInspect,
            PixelCanvasImport, PixelCanvasRecolorRegion)
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in _CLASSES}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelCanvasTrace": "Trace to Strokes · PixelCanvas",
    "PixelCanvasSelect": "Select Strokes · PixelCanvas",
    "PixelCanvasEdit": "Edit Strokes · PixelCanvas",
    "PixelCanvasRender": "Render Strokes · PixelCanvas",
    "PixelCanvasInspect": "Inspect Strokes · PixelCanvas",
    "PixelCanvasImport": "Import Strokes · PixelCanvas",
    "PixelCanvasRecolorRegion": "Recolor Photo Region · PixelCanvas",
}
