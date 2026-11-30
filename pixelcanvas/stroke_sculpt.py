"""Whole-path mask selection and local centerline edits for v1 stroke documents.

    ids = select_mask(doc, host_alpha >= 128)  # threshold in the host, before selection
    bent = bend_paths(doc, ids=ids, delta=(0, -20), at=.4, radius=.2)

Render or serialize ``bent`` with pixelcanvas.stroke_flow, just like ``doc``.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import replace
from fractions import Fraction
from itertools import accumulate

import numpy as np

from . import stroke_flow_doc as schema
from .stroke_flow import StrokeDocument, path_anchor, select_paths

__all__ = ["select_mask", "bend_paths", "split_path"]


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


def _split_station(path, at):
    """Return prefix stop, suffix start, and the point/width to join onto both."""
    pts, widths = path.points, path.widths
    if len(pts) < 2:
        raise ValueError("cannot split a zero-length path")
    arc = list(accumulate(_ticks(math.dist(a, b) for a, b in zip(pts, pts[1:])), initial=0))
    total = arc[-1]
    if not total:
        raise ValueError("cannot split a zero-length path")
    num, den = at.as_integer_ratio()
    target = num * total
    hi = next(i for i, s in enumerate(arc) if s * den >= target)
    lo = hi - 1

    if arc[hi] * den == target:
        return hi, hi + 1, pts[hi], widths[hi]  # first station at that exact distance
    # A normalized vertex fraction need not be binary-exact (e.g. 1/3).
    # Reuse a matching endpoint, unless both ends of a tiny segment round to
    # `at`: then only the exact arc target distinguishes the requested position.
    matches = [i for i in (lo, hi) if arc[i] / total == at]
    if len(matches) == 1:
        j = bisect_left(arc, arc[matches[0]])
        return j, j + 1, pts[j], widths[j]

    t = Fraction(target - arc[lo] * den, (arc[hi] - arc[lo]) * den)

    def lerp(a, b):
        return float((1 - t) * Fraction(a) + t * Fraction(b))

    cut = tuple(lerp(a, b) for a, b in zip(pts[lo], pts[hi]))
    width = lerp(widths[lo], widths[hi])
    for j in (lo, hi):
        if (cut, width) == (pts[j], widths[j]):  # no extra identical station after rounding
            return j, j + 1, cut, width
    return hi, hi, cut, width


def split_path(doc: StrokeDocument, *, path_id, new_id, at) -> StrokeDocument:
    """Split one path at ``0 < at < 1`` of its current Euclidean arclength.

    The prefix keeps ``path_id``; the suffix takes the unused ``new_id`` immediately
    after it in paint order. Both share a cut point and diameter, interpolated on
    the containing segment. At an existing normalized station, reuse its point and
    diameter. If both ends of the cut segment round to the requested fraction,
    exact accumulated distance decides the cut. In a co-located run the first
    station is shared; subsequent width changes stay on the suffix. All other
    stations retain order and widths.
    Invalid IDs, zero-length input or output halves, and over-budget documents raise
    ValueError without changing the source. Geometry is split, not raster coverage.
    """
    schema._document(doc)
    path_id, new_id = schema._id(path_id), schema._id(new_id)
    at = schema._number(at, 0., 1., "at")
    if not 0 < at < 1:
        raise ValueError("split requires 0 < at < 1")
    indices = {p.id: i for i, p in enumerate(doc.paths)}
    if path_id not in indices:
        raise ValueError(f"unknown path id: {path_id}")
    if new_id in indices:
        raise ValueError(f"path id already in use: {new_id}")
    if len(doc.paths) >= schema.MAX_PATHS:
        raise ValueError("split exceeds path budget")

    i = indices[path_id]
    p = doc.paths[i]
    stop, start, cut, width = _split_station(p, at)
    prefix = p.points[:stop] + (cut,)
    suffix = (cut,) + p.points[start:]
    if all(pt == cut for pt in prefix) or all(pt == cut for pt in suffix):
        raise ValueError("split would produce a zero-length path")
    a = replace(p, points=prefix, widths=p.widths[:stop] + (width,))
    b = replace(p, id=new_id, points=suffix, widths=(width,) + p.widths[start:])
    return StrokeDocument(doc.width, doc.height, doc.paths[:i] + (a, b) + doc.paths[i + 1:])
