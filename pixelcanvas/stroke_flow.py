"""Trace a reference into portable, independently editable strokes. Pure, in-memory API.

    doc = trace_paths(rgb)
    ids = select_paths(doc, box=(20, 10, 80, 60))
    ink = edit_paths(doc, ids=ids, color="#14688a", width_scale=1.5)
    overlay = render_paths(loads_paths(dumps_paths(ink)), background=None)

Geometry is in pixels of the original canvas: x increases right, y down, pixel centres at
+0.5. Point widths are diameters, not radii. The v1 renderer paints opaque liner strokes
in document order, skipping hidden paths. Neither JSON nor rendering needs the source photo.
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import brush, stroke_flow_doc as schema
from .lines import extract_lines
from .ops import Stroke, apply_ops, stroke_length
from .stroke_flow_doc import (MAX_JSON_BYTES, MAX_PATHS, MAX_PIXELS, MAX_POINTS, MAX_SIDE,
                              StrokeDocument, StrokePath, dumps_paths, loads_paths)
from .trace import edge_map, skeleton_polylines, smooth_polyline

__all__ = ["StrokeDocument", "StrokePath", "trace_paths", "select_paths", "edit_paths", "render_paths",
           "path_anchor", "render_with_coverage", "loads_paths", "dumps_paths", "MAX_JSON_BYTES", "MAX_PIXELS",
           "MAX_SIDE", "MAX_PATHS", "MAX_POINTS"]


def _rgb(a):
    if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("expected a uint8 RGB array [height,width,3]")
    schema._size(a.shape[1], a.shape[0])
    return np.asarray(a)


def _extract(rgb):
    """Trace ink ridges, then the remaining step edges (important in continuous-tone photos)."""
    h, w = rgb.shape[:2]
    pieces, _ = extract_lines(rgb) if min(w, h) >= 2 else ([], None)
    ink = [Stroke(p.pts, p.width, p.color, brush="liner") for p in pieces]
    # Do not draw both sides of a narrow ink line that already has a centre stroke.
    covered = np.zeros((h, w), np.uint8)
    for op in ink:
        center = np.rint(op.pts - .5).astype(np.int32)
        cv2.polylines(covered, [center], False, 1, int(np.ceil(np.max(op.width))) + 3)
    # On a two-row strip, reflected Sobel neighbours would be identical on both sides.
    # Extend the edge pixels before differentiating, then trace in the true canvas.
    if min(w, h) < 8:
        padded = cv2.copyMakeBorder(rgb, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
        edges = edge_map(padded)[4:4 + h, 4:4 + w]
    else:
        edges = edge_map(rgb)
    edges = edges & ~covered.astype(bool)
    paths = skeleton_polylines(edges, min_len=3)
    for pts, widths, _ in paths:
        if len(pts) < 3:
            continue
        # For a step edge use the darker bank, not a colour averaged with the sky/paper.
        x, y = pts.astype(int).T
        ring = rgb[np.clip(y[:, None] + [-1, 0, 0, 0, 1], 0, h - 1),
                   np.clip(x[:, None] + [0, -1, 0, 1, 0], 0, w - 1)]
        luma = ring @ np.array([.2126, .7152, .0722])
        color = np.median(ring[np.arange(len(pts)), luma.argmin(axis=1)], axis=0)
        q, widths = smooth_polyline(pts, widths, window=3)
        idx = np.unique(np.r_[np.arange(0, len(q), 2), len(q) - 1])
        ink.append(Stroke(q[idx], widths[idx], tuple(np.rint(color)), brush="liner"))
    return ink


def _diameter_scale(pts, axes):
    if axes[0] == axes[1]:
        return axes[0]
    # A strip transforms in area by det(A), and in length by |A t|/|t|.
    # Their quotient is the transformed thickness *perpendicular* to its tangent.
    # A point has no tangent: use the area-equivalent circular diameter there.
    equivalent = np.sqrt(axes.prod())
    if len(pts) == 1:
        return equivalent
    t = np.gradient(pts.astype(np.float64), axis=0)
    degenerate = ~(t != 0).any(axis=1)
    t[degenerate] = (np.roll(pts, -1, axis=0) - pts)[degenerate]
    den = np.hypot(*(t * axes).T)
    return np.divide(axes.prod() * np.hypot(*t.T), den, where=den > 0, out=np.full(len(t), equivalent))


def trace_paths(rgb: np.ndarray, *, max_paths=1000) -> StrokeDocument:
    """Trace uint8 RGB to measured centre/edge paths with source-derived widths and colours.

    Analyse at up to 512 px on the long side and map both axes back to the original canvas.
    Longer strokes have priority under the path/point/work budgets. A blank yields no paths.
    """
    rgb = _rgb(rgb)
    limit = schema._int(max_paths, 1, MAX_PATHS, "max_paths")
    h, w = rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    sw, sh = max(min(8, w), round(w * scale)), max(min(8, h), round(h * scale))
    small = np.ascontiguousarray(rgb) if scale == 1 else cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    if np.all(small == small[0, 0]):
        return StrokeDocument(w, h, ())
    ops = _extract(small)
    # Long contours are painted in consecutive pulls; shared endpoints prevent gaps.
    # Each pull has its own address, so a local selection does not move a whole silhouette.
    axes = np.array([w / sw, h / sh])
    paths = []
    n = area = 0
    length = 0.0
    for op in sorted(ops, key=stroke_length, reverse=True):
        pts = np.round(op.pts.astype(np.float64) * axes, 3)
        widths = np.broadcast_to(op.width, (len(pts),)).astype(np.float64)
        widths = np.round(np.clip(widths * _diameter_scale(op.pts, axes), 1/64, schema.MAX_WIDTH), 3)
        color = tuple(int(v) for v in op.color)
        for start in range(0, max(1, len(pts) - 1), 48):
            sl = slice(start, start + 49)
            p = StrokePath(f"p{len(paths) + 1:04d}", pts[sl].tolist(), widths[sl].tolist(), color)
            k, arc, box = schema._cost(p)
            if (box > schema.MAX_BOX_AREA or area + box > schema.MAX_TOTAL_AREA * .8
                    or n + k > MAX_POINTS or length + arc > schema.MAX_LENGTH):
                continue
            paths.append(p)
            n, length, area = n + k, length + arc, area + box
            if len(paths) == limit:
                return StrokeDocument(w, h, paths)
    return StrokeDocument(w, h, paths)


def _stroke(p):
    return Stroke(np.asarray(p.points, np.float32), np.asarray(p.widths, np.float32), p.color, brush="liner")


def path_anchor(path: StrokePath) -> tuple:
    """Return the half-arclength point in source pixels, independent of traversal direction."""
    from fractions import Fraction
    from math import dist

    if type(path) is not StrokePath:
        raise ValueError("expected a StrokePath")
    pts = path.points
    if len(pts) == 1:
        return pts[0]

    # Measured lengths are binary64, so their denominators are powers of two.
    # A common tick unit lets us sum them exactly, without direction-dependent
    # prefix rounding or a tolerance that could move a genuine subpixel anchor.
    ratios = [dist(a, b).as_integer_ratio() for a, b in zip(pts, pts[1:])]
    unit = max(d for _, d in ratios)
    ticks = [n * (unit // d) for n, d in ratios]
    remaining = sum(ticks)  # distance to the midpoint, in half-ticks
    for i, length in enumerate(ticks):
        if remaining == 0:
            return pts[i]
        if remaining < 2 * length:
            # Round once per output coordinate. Swapping endpoints and weights
            # gives the same float even if the midpoint is near a pixel edge.
            t = Fraction(remaining, 2 * length)
            return tuple(float((1 - t) * Fraction(a) + t * Fraction(b))
                         for a, b in zip(pts[i], pts[i + 1]))
        remaining -= 2 * length
    return pts[-1]


def select_paths(doc: StrokeDocument, *, ids=None, box=None) -> tuple:
    """Return IDs in paint order (including hidden paths). None means no filter, [] means none.

    The ID and rectangle filters intersect. A box [x0,x1) x [y0,y1) selects whole paths
    by their current half-arclength anchor, just as the painting engine assigns region ownership.
    """
    schema._document(doc)
    allowed = None
    if ids is not None:
        allowed = {schema._id(i) for i in schema._seq(ids, 0, MAX_PATHS, "ids")}
        unknown = allowed.difference(p.id for p in doc.paths)
        if unknown:
            raise ValueError(f"unknown path id: {min(unknown)}")
    if box is not None:
        x0, y0, x1, y1 = schema._coords(box, 4, "box")
        if x1 <= x0 or y1 <= y0:
            raise ValueError("box needs x0 < x1 and y0 < y1")
    out = []
    for p in doc.paths:
        if allowed is not None and p.id not in allowed:
            continue
        if box is not None:
            x, y = path_anchor(p)
            if not (x0 <= x < x1 and y0 <= y < y1):
                continue
        out.append(p.id)
    return tuple(out)


def edit_paths(doc: StrokeDocument, *, ids=None, box=None, color=None, width_scale=1.0,
               translate=(0., 0.), hidden=None, delete=False) -> StrokeDocument:
    """Edit a selection once, atomically. IDs/order stay fixed; unselected records are shared.

    Move by (dx,dy) pixels, scale all selected diameters, replace colour, hide or reveal.
    Delete removes selected records instead and cannot be combined with other edits.
    Off-canvas points are preserved and clipped only on render. No edit history is accumulated.
    """
    selected = set(select_paths(doc, ids=ids, box=box))
    color = None if color is None else schema._color(color)
    scale = schema._number(width_scale, 1/8192, 8192, "width_scale")
    dx, dy = schema._coords(translate, 2, "translate")
    if type(delete) is not bool or (hidden is not None and type(hidden) is not bool):
        raise ValueError("delete and hidden flags must be boolean")
    if delete and (color is not None or scale != 1 or dx or dy or hidden is not None):
        raise ValueError("delete cannot be combined with other edits")
    paths = []
    for p in doc.paths:
        if p.id not in selected:
            paths.append(p)
        elif not delete:
            points = [(x + dx, y + dy) for x, y in p.points] if dx or dy else p.points
            widths = [v * scale for v in p.widths] if scale != 1 else p.widths
            paths.append(replace(p, color=p.color if color is None else color, widths=widths, points=points,
                                 hidden=p.hidden if hidden is None else hidden))
    return StrokeDocument(doc.width, doc.height, paths)


def _canvas(doc, background):
    schema._document(doc)
    if isinstance(background, np.ndarray):
        bg = _rgb(background)
        if bg.shape[:2] != (doc.height, doc.width):
            raise ValueError("background must be the size of the document")
    else:
        bg = None if background is None else np.array(schema._color(background), np.uint8)
    layer = np.zeros((doc.height, doc.width, 4), np.float32)
    if bg is not None:
        np.multiply(bg, np.float32(1/255), out=layer[..., :3])
        layer[..., 3] = 1
    return layer


def _bytes(pixels):
    pixels *= 255
    np.rint(pixels, out=pixels)
    return pixels.astype(np.uint8)


def render_paths(doc: StrokeDocument, *, background=(255, 255, 255)) -> np.ndarray:
    """Rasterize to uint8 RGB on a colour or same-size uint8 RGB image, or straight RGBA on None."""
    layer = _canvas(doc, background)
    apply_ops(layer, (_stroke(p) for p in doc.paths if not p.hidden))
    return _bytes(layer if background is None else layer[..., :3])


def render_with_coverage(doc: StrokeDocument, *, background=(255, 255, 255)) -> tuple:
    """Return uint8 RGB and a uint8 HxW coverage mask from the very same brush footprints.

    The mask is exactly the alpha of a transparent render; the RGB is painted directly on
    the supplied background for the same rounding at antialiased overlaps as render_paths.
    """
    if background is None:
        raise ValueError("render_with_coverage expects an RGB background")
    layer = _canvas(doc, background)
    coverage = np.zeros(layer.shape[:2], np.float32)
    for path in doc.paths:
        if path.hidden:
            continue
        footprint = brush.render_stroke(_stroke(path), layer.shape)
        if footprint is None:
            continue
        x, y, alpha, rgb = footprint
        brush._composite(layer, x, y, alpha, rgb, False, False, None)
        sub = coverage[y:y + alpha.shape[0], x:x + alpha.shape[1]]
        sub[:] = alpha + sub * (1 - alpha)
    return _bytes(layer[..., :3]), _bytes(coverage)
