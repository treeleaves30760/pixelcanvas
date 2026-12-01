"""Stroke decomposition data model: packed brush strokes, line-art polylines and a residual that add back to the
original picture exactly.

Rendering is per item inside its own bounding box (4x supersampled ``cv2`` raster, area-downsampled), so tens of
thousands of strokes on a 1536x1024 canvas stay fast. Nothing here touches the disk except ``save`` / ``load``.

Full picture = ``clip(compose(render_strokes(...), *render_lines(...)) + residual)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

__all__ = ["Strokes", "Lines", "Decomp", "render_strokes", "render_lines", "compose", "make_residual",
           "reconstruct", "save", "load"]

_SS = 4          # supersampling factor of the coverage raster
_SHIFT = 4       # cv2 sub-pixel bits on top of that


# ------------------------------------------------------------------------------------------------ packing
def _f32(a):
    return np.asarray(a, np.float32)


def _concat_packed(a, b, names):
    """Concatenate two packed containers; ``start`` of ``b`` is shifted by ``len(a.pts)``."""
    out = {}
    for n in names:
        x, y = getattr(a, n), getattr(b, n)
        out[n] = np.concatenate([x, y + len(a.pts)]) if n == "start" else np.concatenate([x, y])
    return out


def _take_packed(obj, idx, per_item, per_point):
    idx = np.asarray(idx, np.int64).reshape(-1)
    starts, counts = obj.start[idx], obj.count[idx]
    sel = (np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)])
           if len(idx) else np.zeros(0, np.int64))
    out = {n: getattr(obj, n)[idx] for n in per_item}
    out.update({n: getattr(obj, n)[sel] for n in per_point})
    out["start"] = (np.cumsum(counts) - counts).astype(np.int32)
    out["count"] = counts.astype(np.int32)
    return out


@dataclass
class Strokes:
    level: np.ndarray    # int16 [n]
    radius: np.ndarray   # float32 [n] px
    rgb: np.ndarray      # float32 [n,3] 0..1
    alpha: np.ndarray    # float32 [n]
    start: np.ndarray    # int32 [n] offset into pts
    count: np.ndarray    # int32 [n]
    pts: np.ndarray      # float32 [m,2] (x, y) px

    def __post_init__(self):
        self.level = np.asarray(self.level, np.int16).reshape(-1)
        self.radius = _f32(self.radius).reshape(-1)
        self.rgb = _f32(self.rgb).reshape(-1, 3)
        self.alpha = _f32(self.alpha).reshape(-1)
        self.start = np.asarray(self.start, np.int32).reshape(-1)
        self.count = np.asarray(self.count, np.int32).reshape(-1)
        self.pts = _f32(self.pts).reshape(-1, 2)

    @classmethod
    def empty(cls) -> "Strokes":
        return cls(np.zeros(0, np.int16), np.zeros(0), np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int32),
                   np.zeros(0, np.int32), np.zeros((0, 2)))

    @classmethod
    def concat(cls, a: "Strokes", b: "Strokes") -> "Strokes":
        return cls(**_concat_packed(a, b, ["level", "radius", "rgb", "alpha", "start", "count", "pts"]))

    def take(self, idx) -> "Strokes":
        return Strokes(**_take_packed(self, idx, ["level", "radius", "rgb", "alpha"], ["pts"]))

    def __len__(self) -> int:
        return len(self.level)

    def path(self, i: int) -> np.ndarray:
        return self.pts[self.start[i]:self.start[i] + self.count[i]]


@dataclass
class Lines:
    width: np.ndarray    # float32 [m] per point, px
    rgb: np.ndarray      # float32 [n,3]
    alpha: np.ndarray    # float32 [n]
    start: np.ndarray    # int32 [n]
    count: np.ndarray    # int32 [n]
    pts: np.ndarray      # float32 [m,2]

    def __post_init__(self):
        self.width = _f32(self.width).reshape(-1)
        self.rgb = _f32(self.rgb).reshape(-1, 3)
        self.alpha = _f32(self.alpha).reshape(-1)
        self.start = np.asarray(self.start, np.int32).reshape(-1)
        self.count = np.asarray(self.count, np.int32).reshape(-1)
        self.pts = _f32(self.pts).reshape(-1, 2)

    @classmethod
    def empty(cls) -> "Lines":
        return cls(np.zeros(0), np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int32), np.zeros(0, np.int32),
                   np.zeros((0, 2)))

    @classmethod
    def concat(cls, a: "Lines", b: "Lines") -> "Lines":
        return cls(**_concat_packed(a, b, ["width", "rgb", "alpha", "start", "count", "pts"]))

    def take(self, idx) -> "Lines":
        return Lines(**_take_packed(self, idx, ["rgb", "alpha"], ["pts", "width"]))

    def __len__(self) -> int:
        return len(self.alpha)


@dataclass
class Decomp:
    W: int
    H: int
    n_levels: int
    strokes: Strokes = field(default_factory=Strokes.empty)
    lines: Lines = field(default_factory=Lines.empty)
    residual: Optional[np.ndarray] = None   # float16 [H,W,3]

    def __post_init__(self):
        if self.residual is None:
            self.residual = np.zeros((self.H, self.W, 3), np.float16)


# ------------------------------------------------------------------------------------------------ raster
def _crop_box(pts: np.ndarray, pad: float, W: int, H: int):
    x0 = max(int(np.floor(pts[:, 0].min() - pad)), 0)
    y0 = max(int(np.floor(pts[:, 1].min() - pad)), 0)
    x1 = min(int(np.ceil(pts[:, 0].max() + pad)) + 1, W)
    y1 = min(int(np.ceil(pts[:, 1].max() + pad)) + 1, H)
    return x0, y0, x1, y1


def _hires(p: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Image px (pixel centres at integers) -> fixed-point coords in the supersampled crop."""
    q = np.empty(p.shape, np.float64)
    q[:, 0] = (p[:, 0] - x0 + 0.5) * _SS - 0.5
    q[:, 1] = (p[:, 1] - y0 + 0.5) * _SS - 0.5
    return np.round(q * (1 << _SHIFT)).astype(np.int32)


def _thick(w: float) -> int:
    return max(int(round(w * _SS)), 1)


def _down(big: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)


def _disc(big, q, diameter: float):
    cv2.circle(big, (int(q[0]), int(q[1])), int(round(0.5 * diameter * _SS * (1 << _SHIFT))), 255, -1,
               cv2.LINE_AA, _SHIFT)


def _stroke_coverage(path: np.ndarray, radius: float, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    big = np.zeros((h * _SS, w * _SS), np.uint8)
    q = _hires(path, x0, y0)
    if len(q) == 1:
        _disc(big, q[0], 2.0 * radius)
    else:
        cv2.polylines(big, [q.reshape(-1, 1, 2)], False, 255, _thick(2.0 * radius), cv2.LINE_AA, _SHIFT)
    return _down(big, w, h)


def _line_coverage(path: np.ndarray, widths: np.ndarray, box) -> np.ndarray:
    """Segment by segment at the mean width of the segment's end points."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    big = np.zeros((h * _SS, w * _SS), np.uint8)
    q = _hires(path, x0, y0)
    if len(q) == 1:
        _disc(big, q[0], float(widths[0]))
    else:
        for i in range(len(q) - 1):
            wi = 0.5 * (float(widths[i]) + float(widths[i + 1]))
            cv2.line(big, (int(q[i, 0]), int(q[i, 1])), (int(q[i + 1, 0]), int(q[i + 1, 1])), 255, _thick(wi),
                     cv2.LINE_AA, _SHIFT)
    return _down(big, w, h)


# ------------------------------------------------------------------------------------------------ rendering
def render_strokes(s: Strokes, W: int, H: int, level_w: Optional[np.ndarray] = None,
                   base=None) -> np.ndarray:
    """Paint strokes in array order over ``base`` (default black). Effective alpha = alpha * coverage * level_w."""
    out = np.zeros((H, W, 3), np.float32) if base is None else np.array(base, np.float32).reshape(H, W, 3)
    skip = None
    if level_w is not None:
        skip = [not np.any(level_w[k]) for k in range(len(level_w))]
    for i in range(len(s)):
        a0 = float(s.alpha[i])
        if a0 <= 0 or s.count[i] == 0:
            continue
        lv = int(s.level[i])
        if skip is not None and skip[lv]:
            continue
        path = s.path(i)
        box = _crop_box(path, float(s.radius[i]) + 1.0, W, H)
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            continue
        a = _stroke_coverage(path, float(s.radius[i]), box) * a0
        if level_w is not None:
            a *= level_w[lv][y0:y1, x0:x1]
        reg = out[y0:y1, x0:x1]
        reg += (s.rgb[i] - reg) * a[..., None]
    return out


def render_lines(l: Lines, W: int, H: int, width_mul: Optional[np.ndarray] = None,
                 alpha_mul: Optional[np.ndarray] = None):
    """Variable-width polylines -> (rgb [H,W,3], a [H,W]). ``width_mul`` [H,W] is read at each point (lines thin
    out, never blur); ``alpha_mul`` [H,W] scales opacity per pixel."""
    prem = np.zeros((H, W, 3), np.float32)
    acc = np.zeros((H, W), np.float32)
    for i in range(len(l)):
        n = int(l.count[i])
        if n == 0 or l.alpha[i] <= 0:
            continue
        sl = slice(int(l.start[i]), int(l.start[i]) + n)
        path, wid = l.pts[sl], l.width[sl].copy()
        if width_mul is not None:
            xi = np.clip(np.round(path[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(path[:, 1]).astype(int), 0, H - 1)
            wid = wid * width_mul[yi, xi]
        if not np.any(wid > 0):
            continue
        box = _crop_box(path, float(wid.max()) * 0.5 + 1.0, W, H)
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            continue
        a = _line_coverage(path, wid, box) * float(l.alpha[i])
        if alpha_mul is not None:
            a *= alpha_mul[y0:y1, x0:x1]
        pa, pp = acc[y0:y1, x0:x1], prem[y0:y1, x0:x1]
        pp *= (1.0 - a)[..., None]
        pp += l.rgb[i] * a[..., None]
        pa *= (1.0 - a)
        pa += a
    rgb = np.where(acc[..., None] > 1e-6, prem / np.maximum(acc[..., None], 1e-6), 0.0).astype(np.float32)
    return rgb, acc


def compose(base_rgb: np.ndarray, line_rgb: np.ndarray, line_a: np.ndarray) -> np.ndarray:
    return (base_rgb * (1.0 - line_a[..., None]) + line_rgb * line_a[..., None]).astype(np.float32)


def make_residual(original_u8: np.ndarray, composed: np.ndarray) -> np.ndarray:
    """What strokes + lines (float 0..1) miss of the original: ``original/255 - composed`` as float16."""
    return (np.asarray(original_u8, np.float32) / 255.0 - composed).astype(np.float16)


def reconstruct(d: Decomp) -> np.ndarray:
    """Full picture with focus 1 and no pins: uint8 [H,W,3]."""
    base = render_strokes(d.strokes, d.W, d.H)
    lrgb, la = render_lines(d.lines, d.W, d.H)
    full = compose(base, lrgb, la) + d.residual.astype(np.float32)
    return np.round(np.clip(full, 0.0, 1.0) * 255.0).astype(np.uint8)


# ------------------------------------------------------------------------------------------------ focus
def level_weights(focus: np.ndarray, n_levels: int, keep: int = 1) -> np.ndarray:
    """Per-level weights [L,H,W] from a focus map: levels < keep always 1; level k >= keep fades in over 0.25 of
    focus above t_k = (k - keep) / (n_levels - keep). Focus 1 keeps every level, focus 0 only the first ``keep``."""
    focus = np.asarray(focus, np.float32)
    out = np.ones((n_levels,) + focus.shape, np.float32)
    span = max(n_levels - keep, 1)
    for k in range(keep, n_levels):
        out[k] = np.clip((focus - (k - keep) / span) / 0.25, 0.0, 1.0)
    return out


def render(d: Decomp, focus: Optional[np.ndarray] = None, pins=None, keep: int = 1) -> np.ndarray:
    """Picture float32 [H,W,3] in 0..1. ``focus`` [H,W] (None = 1 everywhere, equal to ``reconstruct``): away from
    focus fine strokes drop, the residual fades and lines thin (still crisp). ``pins`` = (rgb [H,W,3], a [H,W])
    are composited over the result."""
    W, H = d.W, d.H
    if focus is None:
        base = render_strokes(d.strokes, W, H)
        lrgb, la = render_lines(d.lines, W, H)
        res_w = 1.0
    else:
        f = np.clip(np.asarray(focus, np.float32), 0.0, 1.0)
        base = render_strokes(d.strokes, W, H, level_w=level_weights(f, d.n_levels, keep))
        lrgb, la = render_lines(d.lines, W, H, width_mul=0.6 + 0.4 * f, alpha_mul=0.5 + 0.5 * f)
        res_w = (f ** 1.5)[..., None]
    out = np.clip(compose(base, lrgb, la) + d.residual.astype(np.float32) * res_w, 0.0, 1.0)
    if pins is not None:
        prgb, pa = pins
        pa = np.asarray(pa, np.float32)[..., None]
        out = out * (1.0 - pa) + np.asarray(prgb, np.float32) * pa
    return out.astype(np.float32)


# ------------------------------------------------------------------------------------------------ disk
def save(d: Decomp, folder) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    s, l = d.strokes, d.lines
    np.savez_compressed(
        folder / "strokes.npz", W=d.W, H=d.H, n_levels=d.n_levels,
        s_level=s.level, s_radius=s.radius, s_rgb=s.rgb, s_alpha=s.alpha, s_start=s.start, s_count=s.count,
        s_pts=s.pts, l_width=l.width, l_rgb=l.rgb, l_alpha=l.alpha, l_start=l.start, l_count=l.count,
        l_pts=l.pts)
    np.save(folder / "residual.npy", d.residual.astype(np.float16))


def load(folder) -> Decomp:
    folder = Path(folder)
    with np.load(folder / "strokes.npz") as z:
        s = Strokes(z["s_level"], z["s_radius"], z["s_rgb"], z["s_alpha"], z["s_start"], z["s_count"], z["s_pts"])
        l = Lines(z["l_width"], z["l_rgb"], z["l_alpha"], z["l_start"], z["l_count"], z["l_pts"])
        W, H, nl = int(z["W"]), int(z["H"]), int(z["n_levels"])
    return Decomp(W, H, nl, s, l, np.load(folder / "residual.npy"))
