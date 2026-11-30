"""Trace selected source pixels as full-canvas v1 strokes, and layer them onto a drawing."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import stroke_flow_doc as schema
from .stroke_flow import StrokeDocument, _rgb, trace_paths

__all__ = ["trace_region", "append_paths"]


def trace_region(rgb: np.ndarray, *, box, max_paths=1000) -> StrokeDocument:
    """Trace only the half-open integer source-pixel box (x0, y0, x1, y1).

    The bounded tracer spends its analysis resolution and path budget on this
    crop. It sees only source pixels, with no matte or rectangle drawn around
    them. The returned canvas is the full size of ``rgb``; points use original
    image coordinates and widths remain in source pixels. This is not a clip
    mask: a stroke's footprint can extend past the box when painted.
    """
    rgb = _rgb(rgb)  # validate the entire source before taking even a tiny slice
    h, w = rgb.shape[:2]
    box = schema._seq(box, 4, 4, "box")
    x0, y0, x1, y1 = (schema._int(v, 0, side, label) for v, side, label in
                      zip(box, (w, h, w, h), ("box x0", "box y0", "box x1", "box y1")))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("box needs x0 < x1 and y0 < y1")
    crop = trace_paths(rgb[y0:y1, x0:x1], max_paths=max_paths)
    if (crop.width, crop.height) == (w, h):
        return crop
    paths = crop.paths
    if x0 or y0:
        paths = tuple(replace(p, points=tuple((x + x0, y + y0) for x, y in p.points)) for p in paths)
    return StrokeDocument(w, h, paths)


def append_paths(base: StrokeDocument, detail: StrokeDocument, *, prefix: str) -> StrokeDocument:
    """Append detail above base on the same canvas. Neither input is modified.

    ``prefix`` is a nonempty v1 ID fragment, used literally: ``'rim_'`` and
    ``'p0001'`` give ``'rim_p0001'``. A collision, an invalid/overlong ID, or
    an exceeded document budget is an error. No path is dropped, replaced or
    deduplicated, including hidden paths and coincident geometry.
    """
    schema._document(base)
    schema._document(detail)
    if (base.width, base.height) != (detail.width, detail.height):
        raise ValueError("base and detail must have the same canvas dimensions")
    schema._id(prefix)
    if len(base.paths) + len(detail.paths) > schema.MAX_PATHS:
        raise ValueError(f"combined path count exceeds {schema.MAX_PATHS}")
    if not detail.paths:
        return base
    existing = {p.id for p in base.paths}
    ids = tuple(schema._id(prefix + p.id) for p in detail.paths)
    for name in ids:
        if name in existing:
            raise ValueError(f"prefixed path id already exists in base: {name}")
    added = tuple(replace(p, id=name) for p, name in zip(detail.paths, ids))
    return StrokeDocument(base.width, base.height, base.paths + added)
