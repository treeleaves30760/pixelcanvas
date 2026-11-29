"""Find nearby portable stroke centerlines and the arclength fraction for a split."""
from __future__ import annotations

import math
from fractions import Fraction
from itertools import chain

from . import stroke_flow_doc as schema

__all__ = ["nearest_paths"]


def _grid(values):
    # Every validated float is dyadic. A common integer grid gives exact projection,
    # radius and tie tests even on a retraced segment or a subpixel-length path.
    ratios = [x.as_integer_ratio() for x in values]
    scale = max(d for _, d in ratios)
    return scale, [n * (scale // d) for n, d in ratios]


def _hit(path, point, radius_sq):
    scale, coords = _grid(chain(point, chain.from_iterable(path.points)))
    qx, qy = coords[:2]
    ax, ay = coords[2] - qx, coords[3] - qy
    # All vertices below are relative to the query. Start from the first vertex,
    # so even a dot is a candidate; equal distances never displace an earlier hit.
    best_n, best_d = ax * ax + ay * ay, 1
    station, tn, td = 0, 0, 1
    sx, sy = ax, ay  # nearest displacement in units of 1/(scale * td)
    for j in range(4, len(coords), 2):
        bx, by = coords[j] - qx, coords[j + 1] - qy
        dx, dy = bx - ax, by - ay
        dot = -(ax * dx + ay * dy)
        norm = dx * dx + dy * dy
        if dot <= 0:  # includes a repeated vertex
            n, d, u, v = ax * ax + ay * ay, 1, 0, 1
        elif dot >= norm:
            n, d, u, v = bx * bx + by * by, 1, 1, 1
        else:
            n, d, u, v = (ax * dy - ay * dx) ** 2, norm, dot, norm
        if n * best_d < best_n * d:
            best_n, best_d = n, d
            station, tn, td = (j - 4) // 2, u, v
            sx, sy = ax * v + dx * u, ay * v + dy * u
        ax, ay = bx, by

    distance_sq = Fraction(best_n, best_d * scale * scale)
    if distance_sq > radius_sq:
        return None
    unit = scale * td
    hit_point = [(qx * td + sx) / unit, (qy * td + sy) / unit]
    distance = math.hypot(sx / unit, sy / unit)
    at = 0.0
    if len(path.points) > 1:
        # Same Euclidean segment lengths as split_path. Sum their binary values
        # exactly, dividing just once to round the public fraction to float.
        _, lengths = _grid(math.dist(a, b) for a, b in zip(path.points, path.points[1:]))
        total = sum(lengths)
        if total:
            at = (sum(lengths[:station]) * td + lengths[station] * tn) / (total * td)
    projected_width = path.widths[station]
    if tn:
        # Interpolate on the picked segment, independent of the rounded whole-path at.
        projected_width += (tn / td) * (path.widths[station + 1] - projected_width)
    return distance_sq, path, projected_width, {"id": path.id, "point_px": hit_point, "distance_px": distance, "at": at}


def _can_split(path, projected_width, record):
    at = record["at"]
    if not 0.0 < at < 1.0:
        return False
    # Split uses this same station and interpolation rule. An interior fraction
    # alone isn't enough: the interpolated cut can round right onto an endpoint.
    from .stroke_sculpt import _split_station
    stop, start, cut, width = _split_station(path, at)
    # Distinct stations can map to the same binary64 fraction. Keep the hit,
    # but don't recommend a cut with the wrong diameter or position. 1e-10 px
    # accommodates ordinary interpolation roundoff on the bounded v1 canvas.
    if math.dist(record["point_px"], cut) > 1e-10 or abs(width - projected_width) > 1e-10:
        return False
    return any(p != cut for p in path.points[:stop]) and any(p != cut for p in path.points[start:])


def nearest_paths(doc: schema.StrokeDocument, *, point, radius, limit=8, include_hidden=False) -> tuple:
    """Return up to ``limit`` hits within ``radius`` of ``point`` in source pixels.

    Project onto the finite segments of each centerline; widths, clipping and raster
    coverage are ignored. At most one hit per path, earliest along its arc on ties.
    Sort by distance, breaking ties by paint order (topmost first). Radius is inclusive;
    zero tests exact incidence. Point components must be in ±MAX_COORD, radius in
    [0, MAX_COORD], limit an integer in [1, MAX_PATHS], include_hidden a bool.

    Each record has ``id``, ``point_px`` (projected [x,y]), ``distance_px``, ``at``
    (unrounded Euclidean arclength fraction, 0 for dots/zero length) and ``can_split``
    (two nonzero pieces with the picked position and diameter reproduced to 1e-10 px;
    not a check of IDs or document work budgets).
    """
    schema._document(doc)
    point = schema._coords(point, 2, "point")
    radius = schema._number(radius, 0, schema.MAX_COORD, "radius")
    limit = schema._int(limit, 1, schema.MAX_PATHS, "limit")
    if type(include_hidden) is not bool:
        raise ValueError("include_hidden must be boolean")
    radius_sq = Fraction(radius) ** 2
    hits = []
    for path in reversed(doc.paths):  # stable sort leaves the later paint first for exact ties
        if include_hidden or not path.hidden:
            hit = _hit(path, point, radius_sq)
            if hit is not None:
                hits.append(hit)
    hits.sort(key=lambda hit: hit[0])
    # Check geometric eligibility only for retained hits; do not allocate child
    # paths, choose a future ID, or revalidate all geometry in the document.
    return tuple(dict(record, can_split=_can_split(path, projected_width, record))
                 for _, path, projected_width, record in hits[:limit])
