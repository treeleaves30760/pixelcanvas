"""In-memory seed selection and recoloring for RGB photographs."""
from __future__ import annotations

import re
from numbers import Integral, Real

import numpy as np

from . import change_ops, regions
from .coords import point_to_px

MAX_SIDE = 4096
MAX_PIXELS = 4_194_304


def _number(value, name, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [0, {maximum}]")
    return float(value)


def _vector(value, size):
    if isinstance(value, np.ndarray):
        return value.shape == (size,)
    return isinstance(value, (list, tuple)) and len(value) == size


def _color(target):
    if isinstance(target, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", target):
        return tuple(bytes.fromhex(target[1:]))
    if _vector(target, 3):
        if all(isinstance(c, Integral) and not isinstance(c, bool) and 0 <= c <= 255 for c in target):
            return tuple(int(c) for c in target)
    raise ValueError("target must be #RRGGBB or three integer RGB bytes")


def recolor_seed(rgb: np.ndarray, seed, target, tolerance: float = 32.0,
                 contiguous: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return a new RGB uint8 image and the exact H×W bool wand selection (not a diff).

    ``rgb`` is H×W×3 uint8, sides 1..4096 and at most 4,194,304 pixels. Seed (x, y)
    is in 0..1000 canvas units; 1000 picks the last pixel. ``tolerance`` (0..200)
    is Lab distance from the wand's smoothed local seed color. By default it takes
    the 8-connected patch at the seed and closes small pinholes; False takes all
    matches. This is a color selection, not an object detector.

    Target (#RRGGBB or RGB byte triple) steers the main hue and chroma, keeping
    the original Lab lightness before RGB gamut clipping. Outside the selection
    the original bytes are retained. Targeting the seed's own RGB is a no-op.
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 array of shape (height, width, 3)")
    h, w = rgb.shape[:2]
    if min(h, w) < 1 or max(h, w) > MAX_SIDE or h * w > MAX_PIXELS:
        raise ValueError(f"Image sides must be 1..{MAX_SIDE} with at most {MAX_PIXELS} pixels")
    if not _vector(seed, 2):
        raise ValueError("seed must be an (x, y) pair in 0..1000 canvas units")
    xy = tuple(_number(v, "seed coordinate", 1000) for v in seed)
    px, py = point_to_px(xy, w, h)
    x, y = min(w - 1, int(px)), min(h - 1, int(py))
    color = _color(target)
    tol = _number(tolerance, "tolerance", 200)
    if not isinstance(contiguous, (bool, np.bool_)):
        raise ValueError("contiguous must be a boolean")

    mask = regions.wand(rgb, (x, y), tol, contiguous)
    if not mask.any() or tuple(rgb[y, x]) == color:
        return rgb.copy(), mask
    # A hard selection: zero feather makes the engine keep the original RGB
    # outside the mask rather than round-trip it through Lab.
    result, _ = change_ops.recolor(rgb, mask, color, light=0, feather=0)
    return result, mask
