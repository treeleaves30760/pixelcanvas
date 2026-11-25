"""Fit a picture as line art + coarse-to-fine brush strokes (+ the residual that makes it exact).

``decompose`` runs: lines (``fit_lines``) -> lines painted out of the picture (``remove_lines``) -> Hertzmann layered
painting of the clean picture (``fit_strokes``) -> residual = picture - compose(strokes, lines).

Stroke fit (Hertzmann 1998, layered painting), per level k with radius r:

- target = picture Gaussian-blurred with sigma 0.5 r; grid step r;
- a grid cell gets a stroke when the mean Lab Delta E between the current canvas and the target over the cell exceeds
  ``err[k]`` (checked against the canvas as it is when the cell's turn comes, cells in seeded random order); level 0
  paints every cell from its centre, so it covers the whole canvas;
- a stroke starts at the cell's worst pixel and follows the isophote direction (perpendicular to the gradient of the
  target) for up to ``max_len`` steps of length r; it stops when the target colour at the next point is more than
  ``stop[k]`` Delta E from the stroke colour (``stop`` = ``err``, with level 0 using level 1's value, since 0 would
  give only dabs);
- colour = target colour at the start; alpha 1 at level 0, 0.9 above.

The canvas is kept incrementally (each stroke painted into its own box, exactly as ``render_strokes`` paints it).

Lines: ``trace.line_map`` (max_width 9, contrast auto) -> ``skeleton_polylines`` (min_len 12, spur 4); each point
is re-centred on the ink across the line and its width is the ink integral across it (capped at max(2 med, med + 2)
of the polyline's median width); a polyline is kept when its mean ink is >= 0.7 and it is >= max(12, 4 x median
width) px long, so stains and specks stay in the strokes.

Final defaults (tuned on rooftop.png, 1536x1024, 2026-11-25): radii (32, 16, 8, 4, 1.5), err (0, 10, 8, 6, 5),
max_len 8. Radius 2 at the finest level gave 26.6 dB strokes+lines PSNR; 1.5 gives 27.4 dB (62k finest strokes,
12 s). Radius 1 reaches 28.8 dB but its 160k strokes are pixels, not brush strokes.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import trace
from .strokes import (Decomp, Lines, Strokes, _crop_box, _stroke_coverage, compose, make_residual, render_lines)

__all__ = ["fit_lines", "remove_lines", "fit_strokes", "decompose"]

_LINE_MAX_WIDTH = 9.0
_LINE_CONTRAST = 0.0
_LINE_MIN_LEN = 12.0
_LINE_SPUR = 4.0
_LINE_MIN_INK = 0.7
_LINE_BLOB = 4.0


# ------------------------------------------------------------------------------------------------ lines
def _refine(strength: np.ndarray, pts: np.ndarray, wid: np.ndarray):
    """Centre each skeleton point on the ink across the line and measure the width as the ink integral across it
    (the skeleton alone is biased by half a pixel and by 1 px in width for even widths)."""
    n = len(pts)
    if n < 2:
        return pts, wid
    p = pts.astype(np.float64)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    R = float(min(max(2.0, wid.max() * 0.5 + 2.0), 8.0))
    o = np.arange(-R, R + 1e-6, 0.25)
    q = p[:, None, :] + o[None, :, None] * nrm[:, None, :]           # [n, k, 2] (x, y)
    s = ndi.map_coordinates(strength, [q[..., 1].ravel(), q[..., 0].ravel()], order=1, mode="constant")
    s = s.reshape(n, len(o))
    c = len(o) // 2
    on = s > 0.02
    conn = np.zeros_like(on)
    conn[:, c:] = np.cumprod(on[:, c:], axis=1)
    conn[:, :c + 1] = np.cumprod(on[:, c::-1], axis=1)[:, ::-1]
    sw = s * conn
    tot = sw.sum(1)
    ok = tot > 1e-6
    shift = np.where(ok, (sw * o[None]).sum(1) / np.maximum(tot, 1e-6), 0.0)
    shift = np.clip(shift, -1.0, 1.0)
    w = np.where(ok, tot * 0.25, wid)
    p = p + shift[:, None] * nrm
    return p.astype(np.float32), np.maximum(w, 0.8).astype(np.float32)


def fit_lines(img_u8: np.ndarray, *, max_width: float = _LINE_MAX_WIDTH, contrast: float = _LINE_CONTRAST,
              min_len: float = _LINE_MIN_LEN, spur: float = _LINE_SPUR, min_ink: float = _LINE_MIN_INK,
              blob: float = _LINE_BLOB):
    """Line art as variable-width polylines (colour = median picture colour under the line) and its pixel mask.

    A polyline is kept when it is at least ``min_len`` px and ``blob`` times its median width long (stains and dots
    are not lines) and its mean ink strength along the skeleton is at least ``min_ink``."""
    img = np.asarray(img_u8, np.uint8)
    H, W = img.shape[:2]
    lm = trace.line_map(img, max_width=max_width, contrast=contrast)
    if not lm.mask.any():
        return Lines.empty(), np.zeros((H, W), bool)
    polys = trace.skeleton_polylines(lm.mask, min_len=min_len, spur=spur)
    pts_l, wid_l, rgb_l = [], [], []
    for pts, wid, _ in polys:
        pts = pts - 0.5    # skeleton gives pixel centres at +0.5; strokes.py has them at integers
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, H - 1)
        if float(lm.strength[yi, xi].mean()) < min_ink:
            continue
        pts, wid = _refine(lm.strength, pts, wid)
        med = float(np.median(wid))
        wid = np.minimum(wid, max(2.0 * med, med + 2.0))   # no lollipops where a line runs into a dark spot
        seg = float(np.sqrt((np.diff(pts, axis=0) ** 2).sum(1)).sum()) if len(pts) > 1 else 0.0
        if seg < max(min_len, blob * med):
            continue
        rgb_l.append(np.median(img[yi, xi].astype(np.float32), 0) / 255.0)
        pts_l.append(pts)
        wid_l.append(wid)
    if not pts_l:
        return Lines.empty(), np.zeros((H, W), bool)
    count = np.array([len(p) for p in pts_l], np.int32)
    start = (np.cumsum(count) - count).astype(np.int32)
    lines = Lines(np.concatenate(wid_l), np.array(rgb_l), np.ones(len(pts_l)), start, count, np.concatenate(pts_l))
    _, a = render_lines(lines, W, H)
    drawn = a > 0.05
    mask = drawn | (lm.mask & ndi.binary_dilation(drawn, iterations=2))
    return lines, mask


def remove_lines(img_u8: np.ndarray, line_mask: np.ndarray) -> np.ndarray:
    """Paint the line pixels out of the picture (Telea inpainting over the mask dilated by 1 px)."""
    img = np.ascontiguousarray(np.asarray(img_u8, np.uint8))
    m = np.asarray(line_mask, bool)
    if not m.any():
        return img.copy()
    m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.inpaint(img, m * 255, 3, cv2.INPAINT_TELEA)


# ------------------------------------------------------------------------------------------------ strokes
def _lab(rgb01: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb01, dtype=np.float32), cv2.COLOR_RGB2Lab)


def _cell_means(de: np.ndarray, step: int):
    """Mean of ``de`` over grid cells of size ``step`` (partial cells at the right / bottom edge)."""
    H, W = de.shape
    ii = cv2.integral(de.astype(np.float64))
    ys = np.arange(0, H, step)
    xs = np.arange(0, W, step)
    y1 = np.minimum(ys + step, H)
    x1 = np.minimum(xs + step, W)
    s = ii[y1][:, x1] - ii[ys][:, x1] - ii[y1][:, xs] + ii[ys][:, xs]
    area = (y1 - ys)[:, None] * (x1 - xs)[None, :]
    return s / area, ys, xs


def _fit(img_u8: np.ndarray, radii, err, max_len: int, seed: int):
    img = np.asarray(img_u8, np.float32) / 255.0
    H, W = img.shape[:2]
    canvas = np.zeros((H, W, 3), np.float32)
    rng = np.random.default_rng(seed)
    lv_l, rad_l, rgb_l, al_l, pts_l = [], [], [], [], []
    for k, r in enumerate(radii):
        r = float(r)
        step = max(int(round(r)), 1)
        e_k = float(err[k])
        stop = e_k if e_k > 0 else (float(err[1]) if len(err) > 1 and err[1] > 0 else 10.0)
        alpha = 1.0 if k == 0 else 0.9
        target = cv2.GaussianBlur(img, (0, 0), 0.5 * r) if r > 0 else img.copy()
        tlab = _lab(target)
        tx, ty, _ = trace.orientation_field(np.round(target * 255).astype(np.uint8), sigma=max(1.0, 0.5 * r))
        if k == 0:
            _, ys, xs = _cell_means(np.zeros((H, W), np.float32), step)
            cand = np.stack(np.meshgrid(np.arange(len(ys)), np.arange(len(xs)), indexing="ij"), -1).reshape(-1, 2)
        else:
            de = np.sqrt(((_lab(canvas) - tlab) ** 2).sum(-1))
            means, ys, xs = _cell_means(de, step)
            cand = np.argwhere(means > e_k)
        cand = cand[rng.permutation(len(cand))]
        for ci, cj in cand:
            cy0, cx0 = int(ys[ci]), int(xs[cj])
            cy1, cx1 = min(cy0 + step, H), min(cx0 + step, W)
            if k == 0:
                sx, sy = 0.5 * (cx0 + cx1 - 1), 0.5 * (cy0 + cy1 - 1)
                px, py = int(round(sx)), int(round(sy))
            else:
                d = np.sqrt(((_lab(canvas[cy0:cy1, cx0:cx1]) - tlab[cy0:cy1, cx0:cx1]) ** 2).sum(-1))
                if d.mean() <= e_k:
                    continue
                wy, wx = np.unravel_index(int(np.argmax(d)), d.shape)
                py, px = cy0 + int(wy), cx0 + int(wx)
                sx, sy = float(px), float(py)
            col = target[py, px].copy()
            clab = tlab[py, px]
            path = [(sx, sy)]
            x, y = sx, sy
            dx0 = dy0 = 0.0
            for _ in range(max_len):
                xi, yi = int(round(x)), int(round(y))
                dx, dy = float(tx[yi, xi]), float(ty[yi, xi])
                if dx * dx0 + dy * dy0 < 0:
                    dx, dy = -dx, -dy
                nx, ny = x + r * dx, y + r * dy
                if not (0 <= nx <= W - 1 and 0 <= ny <= H - 1):
                    break
                nxi, nyi = int(round(nx)), int(round(ny))
                if float(np.sqrt(((tlab[nyi, nxi] - clab) ** 2).sum())) > stop:
                    break
                path.append((nx, ny))
                x, y, dx0, dy0 = nx, ny, dx, dy
            path = np.asarray(path, np.float32)
            box = _crop_box(path, r + 1.0, W, H)
            bx0, by0, bx1, by1 = box
            a = _stroke_coverage(path, r, box) * alpha
            reg = canvas[by0:by1, bx0:bx1]
            reg += (col - reg) * a[..., None]
            lv_l.append(k)
            rad_l.append(r)
            rgb_l.append(col)
            al_l.append(alpha)
            pts_l.append(path)
    if not pts_l:
        return Strokes.empty(), canvas
    count = np.array([len(p) for p in pts_l], np.int32)
    start = (np.cumsum(count) - count).astype(np.int32)
    s = Strokes(np.array(lv_l), np.array(rad_l), np.array(rgb_l), np.array(al_l), start, count,
                np.concatenate(pts_l))
    return s, canvas


def fit_strokes(img_u8: np.ndarray, radii=(32, 16, 8, 4, 1.5), err=(0, 10, 8, 6, 5), max_len: int = 8,
                seed: int = 0) -> Strokes:
    """Hertzmann layered painting of the picture, coarse to fine (see the module docstring)."""
    return _fit(img_u8, radii, err, max_len, seed)[0]


# ------------------------------------------------------------------------------------------------ all
def decompose(img_u8: np.ndarray, n_levels: int = 5, seed: int = 0, radii=(32, 16, 8, 4, 1.5),
              err=(0, 10, 8, 6, 5), max_len: int = 8):
    """Picture -> (Decomp, stats). Lines, then lines removed, then strokes, then the exact residual."""
    t0 = time.perf_counter()
    img = np.ascontiguousarray(np.asarray(img_u8, np.uint8)[..., :3])
    H, W = img.shape[:2]
    radii, err = tuple(radii)[:n_levels], tuple(err)[:n_levels]
    lines, lmask = fit_lines(img)
    clean = remove_lines(img, lmask)
    strokes, canvas = _fit(clean, radii, err, max_len, seed)
    lrgb, la = render_lines(lines, W, H)
    comp = compose(canvas, lrgb, la)
    d = Decomp(W, H, len(radii), strokes, lines, make_residual(img, comp))
    mse = float(np.mean((np.clip(comp, 0, 1) * 255.0 - img.astype(np.float32)) ** 2))
    stats = {
        "n_strokes_per_level": [int((strokes.level == k).sum()) for k in range(len(radii))],
        "n_lines": len(lines),
        "psnr_strokes_lines": float(10 * np.log10(255.0 ** 2 / max(mse, 1e-10))),
        "seconds": time.perf_counter() - t0,
    }
    return d, stats
