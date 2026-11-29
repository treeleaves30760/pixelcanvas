"""The v1 stroke-path interchange format: ordered, self-contained liner strokes, no raster data."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np

FORMAT = "pixelcanvas.stroke-paths"
MAX_SIDE = 4096
MAX_PIXELS = 4_194_304
MAX_PATHS = 4096
MAX_POINTS = 65_536
MAX_PATH_POINTS = 4096
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_COORD = 16_384
MAX_WIDTH = 128
# A zigzag of very few vertices can still resample to millions of brush stations.
# The brush also supersamples the bounding box, not just the stroke footprint.
MAX_LENGTH = 600_000
MAX_PATH_LENGTH = 16_384
MAX_BOX_AREA = 1_048_576
MAX_TOTAL_AREA = 16_777_216


def _int(v, lo, hi, name):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or not lo <= v <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}")
    return int(v)


def _number(v, lo, hi, name):
    if (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            or not lo <= v <= hi):
        raise ValueError(f"{name} must be a finite number in {lo}..{hi}")
    return float(v) or 0.0  # canonical positive zero, including extended-precision underflow


def _seq(v, lo, hi, name):
    if not isinstance(v, (tuple, list)) or not lo <= len(v) <= hi:
        raise ValueError(f"{name} needs {lo}..{hi} entries")
    return v


def _color(c):
    if isinstance(c, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", c):
        return tuple(bytes.fromhex(c[1:]))
    return tuple(_int(v, 0, 255, "RGB channel") for v in _seq(c, 3, 3, "color"))


def _id(v):
    if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v):
        raise ValueError("path id must be 1..64 ASCII letters, digits, underscores or hyphens")
    return v


def _coords(v, n, name):
    return tuple(_number(x, -MAX_COORD, MAX_COORD, name) for x in _seq(v, n, n, name))


def _size(width, height):
    w = _int(width, 1, MAX_SIDE, "width")
    h = _int(height, 1, MAX_SIDE, "height")
    if w * h > MAX_PIXELS:
        raise ValueError(f"canvas exceeds {MAX_PIXELS} pixels")
    return w, h


@dataclass(frozen=True)
class StrokePath:
    """One opaque liner stroke. Points are (x,y) pixel positions, widths are diameters in px."""
    id: str
    points: tuple
    widths: tuple
    color: tuple
    hidden: bool = False

    def __post_init__(self):
        _id(self.id)
        pts = _seq(self.points, 1, MAX_PATH_POINTS, "points")
        widths = _seq(self.widths, len(pts), len(pts), "widths")
        if type(self.hidden) is not bool:
            raise ValueError("hidden must be boolean")
        object.__setattr__(self, "points", tuple(_coords(p, 2, "point") for p in pts))
        object.__setattr__(self, "widths", tuple(_number(w, 1/64, MAX_WIDTH, "diameter") for w in widths))
        object.__setattr__(self, "color", _color(self.color))


def _cost(path):
    # Conservative even after translation off the canvas. Padding covers the brush's AA margins.
    p = np.asarray(path.points, dtype=np.float64)
    w, h = np.ceil(np.ptp(p, axis=0) + max(path.widths) + 8).astype(int)
    return len(p), float(np.hypot(*np.diff(p, axis=0).T).sum()), int(w) * int(h)


@dataclass(frozen=True)
class StrokeDocument:
    """Validated immutable drawing, in back-to-front paint order. IDs are unique within it."""
    width: int
    height: int
    paths: tuple

    def __post_init__(self):
        w, h = _size(self.width, self.height)
        paths = tuple(_seq(self.paths, 0, MAX_PATHS, "paths"))
        if not all(type(p) is StrokePath for p in paths):
            raise ValueError("paths must contain StrokePath records")
        if len({p.id for p in paths}) != len(paths):
            raise ValueError("duplicate path id")
        n = area = 0
        length = 0.0
        for p in paths:
            k, arc, box = _cost(p)
            n += k
            length += arc
            area += box
            if (n > MAX_POINTS or arc > MAX_PATH_LENGTH or length > MAX_LENGTH
                    or box > MAX_BOX_AREA or area > MAX_TOTAL_AREA):
                raise ValueError("document exceeds point, length or raster work budget")
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "paths", paths)


def _document(doc):
    if type(doc) is not StrokeDocument:
        raise ValueError("expected a StrokeDocument")


def dumps_paths(doc: StrokeDocument) -> str:
    """Canonical compact ASCII JSON. All geometry is explicit, portable numeric arrays."""
    _document(doc)
    paths = [{"id": p.id, "points": p.points, "widths": p.widths, "color": p.color, "hidden": p.hidden}
             for p in doc.paths]
    data = {"format": FORMAT, "version": 1, "width": doc.width, "height": doc.height, "paths": paths}
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def _object(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate JSON field")
    return d


def _json_int(s):
    if len(s) > 20:
        raise ValueError("JSON integer too long")
    return int(s)


def _json_float(s):
    if len(s) > 64 or not math.isfinite(float(s)):
        raise ValueError("invalid JSON number")
    return float(s)


def _keys(d, keys):
    if not isinstance(d, dict) or set(d) != set(keys):
        raise ValueError(f"expected fields: {', '.join(keys)}")


def loads_paths(text) -> StrokeDocument:
    """Parse v1 JSON text or UTF-8 bytes. Malformed/unsupported/oversize documents raise ValueError."""
    if not isinstance(text, (str, bytes)) or len(text) > MAX_JSON_BYTES:
        raise ValueError(f"expected JSON text or bytes, at most {MAX_JSON_BYTES} bytes")
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    elif not text.isascii() and len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("document exceeds JSON byte budget")
    # A few MB of empty arrays or tiny numbers expand into millions of Python objects.
    # These are upper bounds even for a full v1 document (one nested array per point,
    # four arrays/objects per path, two coordinate commas + one width comma per point).
    # All v1 IDs and field names exclude these delimiters.
    if (text.count("[") + text.count("{") > MAX_POINTS + 4 * MAX_PATHS + 2
            or text.count(",") > 3 * MAX_POINTS + 8 * MAX_PATHS + 4):
        raise ValueError("document exceeds JSON structure budget")
    try:
        data = json.loads(text, object_pairs_hook=_object, parse_int=_json_int,
                          parse_float=_json_float, parse_constant=_json_float)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    _keys(data, ("format", "version", "width", "height", "paths"))
    if data["format"] != FORMAT or type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported stroke-path format or version")
    w, h = _size(data["width"], data["height"])
    paths = []
    count = 0
    for d in _seq(data["paths"], 0, MAX_PATHS, "paths"):
        _keys(d, ("id", "points", "widths", "color", "hidden"))
        count += len(_seq(d["points"], 1, MAX_PATH_POINTS, "points"))
        if count > MAX_POINTS:
            raise ValueError("document exceeds point budget")
        paths.append(StrokePath(**d))
    return StrokeDocument(w, h, paths)
