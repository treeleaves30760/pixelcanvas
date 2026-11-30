"""Whole-path mask selection and local centerline edits for v1 stroke documents.

    ids = select_mask(doc, host_alpha >= 128)  # threshold in the host, before selection
    bent = bend_paths(doc, ids=ids, delta=(0, -20), at=.4, radius=.2)

Render or serialize ``bent`` with pixelcanvas.stroke_flow, just like ``doc``.
"""
from __future__ import annotations

import math
from dataclasses import replace
from itertools import accumulate

import numpy as np

from . import stroke_flow_doc as schema
from .stroke_flow import StrokeDocument, path_anchor, select_paths

__all__ = ["select_mask", "bend_paths"]


def select_mask(doc: StrokeDocument, mask: np.ndarray) -> tuple:
    """Return whole-path IDs in paint order, hidden included, without clipping geometry.

    Sample mask[floor(y), floor(x)] at the current half-arclength anchor in source
    pixels. Off-canvas anchors miss. The mask must already be a boolean HxW array.
    """
    schema._document(doc)
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (doc.height, doc.width):
        raise ValueError("mask must be a bool array of shape (document height, document width)")
    selected = []
    for path in doc.paths:
        x, y = map(math.floor, path_anchor(path))
        if 0 <= x < doc.width and 0 <= y < doc.height and mask[y, x]:
            selected.append(path.id)
    return tuple(selected)


def _ticks(values):
    """Express binary floats in a shared unit without losing short segments in a sum."""
    ratios = [v.as_integer_ratio() for v in values]
    unit = max(d for _, d in ratios)  # denominators are powers of two
    return [n * (unit // d) for n, d in ratios]


def _bend(path, at, radius, one, dx, dy, room):
    if len(path.points) < 2:
        return path
    lengths = _ticks(math.dist(a, b) for a, b in zip(path.points, path.points[1:]))
    total = sum(lengths)
    if total == 0:
        return path

    # Compare arc fractions on one integer scale. This keeps distinct stations
    # distinct even when a short segment follows a much longer one, and keeps
    # both sides of a tiny support pinned when float(at +/- radius) equals at.
    stations = list(accumulate((k * one * 8 for k in lengths), initial=0))
    left = max(0, at - radius) * total * 8
    right = min(one, at + radius) * total * 8
    at = at * total * 8
    # Eight chords per shoulder, independent of path length or sample density.
    # Only add missing stations; never collapse originals sharing a position.
    knots = {left + j * ((at - left) // 8) for j in range(9)}
    knots.update(at + j * ((right - at) // 8) for j in range(1, 9))
    extra = sorted(knots.difference(stations))
    if len(extra) > room or len(stations) + len(extra) > schema.MAX_PATH_POINTS:
        raise ValueError("bend exceeds point budget")

    points, widths = [], []

    def append(s, point, width):
        if left < s < right:
            u = (s - left) / (at - left) if s <= at else (right - s) / (right - at)
            weight = u * u * (3 - 2 * u)  # cubic smoothstep: zero slope at both joins
            point = (point[0] + dx * weight, point[1] + dy * weight)
        points.append(point)
        widths.append(width)

    j = 0
    for i, s in enumerate(stations):
        # Every extra station falls strictly between two distinct originals.
        while j < len(extra) and extra[j] < s:
            t = extra[j]
            a, b = i - 1, i
            # Interpolate from the nearer endpoint so a tiny remaining distance
            # is not rounded away as a fraction indistinguishable from 1.0.
            if s - t < t - stations[a]:
                a, b = b, a
            f = (t - stations[a]) / (stations[b] - stations[a])
            x, y = path.points[a]
            x1, y1 = path.points[b]
            w = path.widths[a]
            append(t, (x + f * (x1 - x), y + f * (y1 - y)), w + f * (path.widths[b] - w))
            j += 1
        append(s, path.points[i], path.widths[i])
    return replace(path, points=points, widths=widths)


def bend_paths(doc: StrokeDocument, *, ids, delta, at=.5, radius=.3) -> StrokeDocument:
    """Displace selected paths by (dx,dy) source pixels at fraction ``at`` of current arc.

    ``ids`` is an explicit list/tuple of known IDs (empty selects none). ``0 < at < 1``;
    ``0 < radius <= 1`` is the half-width on each side, in fractions of path length.
    Each shoulder eases smoothly from zero at the clipped support edge to full delta
    at ``at``. Endpoints stay fixed even when the requested support reaches them.
    At most 17 new stations per path sample the shoulders, with linearly interpolated
    diameters. Existing widths, paint order, IDs, color and visibility never change.
    One-point and zero-length paths are skipped. Invalid inputs or over-budget output
    raise ValueError without partial edits.
    """
    if ids is None:
        raise ValueError("bend requires explicit ids")
    selected = set(select_paths(doc, ids=ids))
    dx, dy = schema._coords(delta, 2, "delta")
    at = schema._number(at, 0., 1., "at")
    radius = schema._number(radius, 0., 1., "radius")
    if not 0 < at < 1 or radius == 0:
        raise ValueError("bend requires 0 < at < 1 and 0 < radius <= 1")
    if not selected or not (dx or dy):
        return doc

    at, radius, one = _ticks((at, radius, 1.))
    room = schema.MAX_POINTS - sum(len(p.points) for p in doc.paths)
    paths = []
    changed = False
    for p in doc.paths:
        q = _bend(p, at, radius, one, dx, dy, room) if p.id in selected else p
        changed |= q is not p
        room -= len(q.points) - len(p.points)
        paths.append(q)
    # v1 validates the final length and raster-work budgets as well as the counts.
    return StrokeDocument(doc.width, doc.height, paths) if changed else doc
