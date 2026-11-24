"""Structural repairs on a finished picture (over mode): pure functions on uint8 RGB arrays, no disk.

- ``paintout``: fill a hole from its surroundings. ``patch`` finds the best donor window around the hole (the ring of
  pixels around it matched with ``cv2.matchTemplate``), copies it and blends it in; ``smooth`` is a Telea inpaint.
- ``clone``: copy a source box onto a target box (flip, scale), blended at the seam; ``keep="dark"|"light"`` copies
  only the source's strokes (wire, lines) over the target's own background.
- ``nudge``: move / rotate / scale the content of a mask with a smooth falloff (a local liquify, no hole left).
- ``straighten``: find the edge near a segment and warp it onto the segment.

Every function returns ``(rgb_float32 0..255, alpha 0..1)``: the new pixels and where they apply, so the caller puts
them on a layer above the picture.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def _f(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, np.float32)


def _bbox(mask: np.ndarray, pad: int, W: int, H: int) -> Optional[Box]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
            min(W, int(xs.max()) + 1 + pad), min(H, int(ys.max()) + 1 + pad))


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask.astype(bool)
    return cv2.dilate(mask.astype(np.uint8), _disk(r)) > 0


def feather_alpha(mask: np.ndarray, feather: float) -> np.ndarray:
    """1 deep inside the mask, a smooth ramp over ``feather`` px at its edge, 0 outside."""
    m = mask.astype(np.uint8)
    if feather <= 0.5:
        return m.astype(np.float32)
    d = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    a = np.clip(d / float(feather), 0.0, 1.0)
    return (a * a * (3 - 2 * a)).astype(np.float32)


def _fill_field(field: np.ndarray, known: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Spread a per-pixel field from ``known`` pixels over ``region`` (Telea inpaint per channel, float)."""
    out = field.copy()
    hole = (region & ~known).astype(np.uint8)
    if not hole.any() or not known.any():
        if not known.any():
            out[region] = 0
        return out
    r = 3
    for c in range(field.shape[2]):
        ch = np.where(known, field[..., c], 0).astype(np.float32)
        out[..., c] = cv2.inpaint(ch, hole, r, cv2.INPAINT_TELEA)
    return out


def blend_in(img: np.ndarray, patch: np.ndarray, mask: np.ndarray, feather: float = 4.0,
             match: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """``patch`` over ``img`` inside ``mask``: a feathered edge and, with ``match``, a low-frequency colour correction
    measured on the feather band and spread over the mask (a cheap membrane / Poisson blend)."""
    img = _f(img)
    patch = _f(patch)
    H, W = mask.shape
    a = feather_alpha(mask, feather)
    out = patch.copy()
    if match and mask.any():
        bb = _bbox(mask, int(feather * 3) + 4, W, H)
        x0, y0, x1, y1 = bb
        m = mask[y0:y1, x0:x1]
        band = m & (a[y0:y1, x0:x1] < 0.999)
        if not band.any():
            band = m & ~cv2.erode(m.astype(np.uint8), _disk(1)).astype(bool)
        diff = img[y0:y1, x0:x1] - patch[y0:y1, x0:x1]
        # only where the two agree in kind (a colour shift, not another object): an edge of skin or hair in the
        # band must not tint the patch
        band = band & (np.abs(diff).max(-1) < 36.0)
        s = max(1.0, feather)
        bw = band.astype(np.float32)
        num = cv2.GaussianBlur(diff * bw[..., None], (0, 0), s)
        den = cv2.GaussianBlur(bw, (0, 0), s)[..., None]
        lp = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0).astype(np.float32)
        known = band & (den[..., 0] > 1e-3)
        corr = _fill_field(lp, known, m)
        corr = cv2.GaussianBlur(corr, (0, 0), s)
        out[y0:y1, x0:x1] += corr * m[..., None]
    out = np.clip(out, 0, 255)
    return out, a


# ------------------------------------------------------------------------------------------------ paint out

def _donor(img: np.ndarray, hole: np.ndarray, ring: int, search: Optional[Box], reach: int) -> Optional[Tuple[int, int]]:
    """Offset (dx, dy) of the window whose ring of pixels best matches the ring around ``hole``."""
    H, W = hole.shape
    bb = _bbox(hole, ring, W, H)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    tpl = _f(img[y0:y1, x0:x1])
    hm = hole[y0:y1, x0:x1]
    rm = _dilate(hm, ring) & ~hm
    if not rm.any():
        return None
    if search is None:
        sx0, sy0 = max(0, x0 - reach), max(0, y0 - reach)
        sx1, sy1 = min(W, x1 + reach), min(H, y1 + reach)
    else:
        sx0, sy0, sx1, sy1 = search
        sx0, sy0 = min(sx0, x0), min(sy0, y0)       # the search must hold at least one window
        sx1, sy1 = max(sx1, x1), max(sy1, y1)
    src = _f(img[sy0:sy1, sx0:sx1])
    th, tw = tpl.shape[:2]
    if src.shape[0] < th or src.shape[1] < tw:
        return None
    msk = np.repeat(rm[..., None].astype(np.float32), 3, axis=2)
    res = cv2.matchTemplate(src, tpl, cv2.TM_SQDIFF, mask=msk)
    res = np.nan_to_num(res, nan=np.inf, posinf=np.inf)
    # a donor window must not take pixels from the hole itself (nor from right next to it)
    hy, hx = np.nonzero(hm)
    hb = (hx.min(), hy.min(), hx.max() + 1, hy.max() + 1)
    oy, ox = np.mgrid[0:res.shape[0], 0:res.shape[1]]
    dx = ox + sx0 - x0
    dy = oy + sy0 - y0
    gap = 2
    clash = (np.abs(dx) < (hb[2] - hb[0]) + gap) & (np.abs(dy) < (hb[3] - hb[1]) + gap)
    if search is not None:
        # a donor named by the user: its hole-shaped part must sit inside the named box
        bx0, by0, bx1, by1 = search
        inside = (x0 + hb[0] + dx >= bx0) & (y0 + hb[1] + dy >= by0) & (x0 + hb[2] + dx <= bx1) & \
                 (y0 + hb[3] + dy <= by1)
        res = np.where(inside, res, np.inf)
    res = np.where(clash, np.inf, res)
    # prefer near donors a little: same light, same perspective
    dist = np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2)
    res = res * (1.0 + 0.15 * dist / max(1.0, float(reach)))
    if not np.isfinite(res).any():
        return None
    k = int(np.argmin(res))
    iy, ix = divmod(k, res.shape[1])
    return int(ix + sx0 - x0), int(iy + sy0 - y0)


def paintout(img: np.ndarray, mask: np.ndarray, method: str = "patch", feather: float = 3.0,
             donor: Optional[Box] = None, grow: int = 2) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Paint the masked area out of ``img`` from its surroundings. Returns (rgb, alpha, info)."""
    img = np.asarray(img, np.uint8)
    H, W = mask.shape
    hole = _dilate(mask, grow)
    info = {"method": method}
    if not hole.any():
        return _f(img), np.zeros((H, W), np.float32), info
    bb = _bbox(hole, 1, W, H)
    side = max(bb[2] - bb[0], bb[3] - bb[1])
    if method == "smooth":
        r = int(np.clip(side / 6, 3, 15))
        fill = cv2.inpaint(img, hole.astype(np.uint8), r, cv2.INPAINT_TELEA)
        patch = _f(fill)
        region = _dilate(hole, int(round(feather)))
        rgb, a = blend_in(img, patch, region, feather, match=False)
        return rgb, a, info
    ring = int(np.clip(side * 0.35, 4, 24))
    reach = int(np.clip(side * 4, 48, 400))
    off = _donor(img, hole, ring, donor, reach)
    if off is None:
        return paintout(img, mask, "smooth", feather, None, grow)
    dx, dy = off
    info["donor"] = (dx, dy)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    patch = cv2.warpAffine(_f(img), M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
    region = _dilate(hole, int(round(feather)) + 1)
    rgb, a = blend_in(img, patch, region, feather, match=True)
    return rgb, a, info


# ------------------------------------------------------------------------------------------------ clone

def _lineness(rgb: np.ndarray, keep: str, size: float) -> np.ndarray:
    L = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = cv2.GaussianBlur(L, (0, 0), max(1.5, size))
    d = (bg - L) if keep == "dark" else (L - bg)
    s = max(4.0, float(np.percentile(np.abs(d), 98)) * 0.35)
    return np.clip(d / s, 0, 1).astype(np.float32)


def clone(img: np.ndarray, src: Box, dst, flip: str = "", feather: float = 4.0, match: bool = True,
          keep: str = "all", src_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Copy ``src`` (pixel box) onto ``dst``: a pixel box (the copy is resized to it) or four corners
    [(x,y) top-left, top-right, bottom-right, bottom-left] (the copy is warped onto them: perspective, shear).
    ``flip``: h / v / hv. ``keep``: all (the whole box, colour-matched at the seam), detail (only the source's
    fine structure over the target's own colours: wire, lines, texture), dark / light (only the strokes darker /
    lighter than their surroundings)."""
    img = np.asarray(img, np.uint8)
    H, W = img.shape[:2]
    sx0, sy0, sx1, sy1 = src
    sw, sh = sx1 - sx0, sy1 - sy0
    crop = _f(img[sy0:sy1, sx0:sx1])
    cm = np.ones((sh, sw), np.float32) if src_mask is None else src_mask[sy0:sy1, sx0:sx1].astype(np.float32)
    if "h" in flip:
        crop, cm = crop[:, ::-1], cm[:, ::-1]
    if "v" in flip:
        crop, cm = crop[::-1], cm[::-1]
    if len(dst) == 4 and np.ndim(dst[0]) == 0:
        dx0, dy0, dx1, dy1 = dst
        quad = np.float32([[dx0, dy0], [dx1, dy0], [dx1, dy1], [dx0, dy1]])
    else:
        quad = np.float32(dst).reshape(4, 2)
    srcq = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    Hm = cv2.getPerspectiveTransform(srcq, quad)
    flags = cv2.INTER_CUBIC if cv2.contourArea(quad) > sw * sh else cv2.INTER_LINEAR
    warped = cv2.warpPerspective(crop, Hm, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    wm = cv2.warpPerspective(cm, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = wm > 0.5
    if not mask.any():
        return _f(img), np.zeros((H, W), np.float32)
    patch = np.where(mask[..., None], warped, _f(img))
    if keep == "detail":
        bb = _bbox(mask, 0, W, H)
        side = max(bb[2] - bb[0], bb[3] - bb[1])
        sig = float(np.clip(side / 25.0, 3.0, 12.0))
        hp_src = warped - cv2.GaussianBlur(warped, (0, 0), sig)
        rgb = _f(img) + hp_src
        return np.clip(rgb, 0, 255), feather_alpha(mask, feather)
    if keep in ("dark", "light"):
        bb = _bbox(mask, 0, W, H)
        side = max(bb[2] - bb[0], bb[3] - bb[1])
        a = feather_alpha(mask, feather)
        ln = _lineness(warped, keep, 2.0 + 0.004 * side)
        return np.clip(patch, 0, 255), a * ln
    return blend_in(img, patch, mask, feather, match=match)


# ------------------------------------------------------------------------------------------------ warps

def _remap(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return cv2.remap(_f(img), mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT)


def nudge(img: np.ndarray, mask: np.ndarray, dx: float = 0.0, dy: float = 0.0, rotate: float = 0.0,
          scale: float = 1.0, falloff: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Move the masked content by (dx, dy) px, rotated by ``rotate`` degrees and scaled about its centre, with a
    smooth falloff of ``falloff`` px around it: the surroundings stretch, nothing is left empty."""
    img = np.asarray(img, np.uint8)
    H, W = mask.shape
    bb = _bbox(mask, 0, W, H)
    if bb is None:
        return _f(img), np.zeros((H, W), np.float32)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    if falloff is None:
        falloff = max(6.0, 0.6 * max(bw, bh), 2.5 * max(abs(dx), abs(dy)))
    cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
    # the moved shape (destination) plus the source: both carry full weight
    A = cv2.getRotationMatrix2D((cx, cy), -rotate, scale)
    A[0, 2] += dx
    A[1, 2] += dy
    moved = cv2.warpAffine(mask.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST) > 0
    core = mask | moved
    pad = int(falloff) + 2
    x0, y0, x1, y1 = _bbox(core, pad, W, H)
    sub = core[y0:y1, x0:x1].astype(np.uint8)
    dist = cv2.distanceTransform(1 - sub, cv2.DIST_L2, 5)
    t = np.clip(1.0 - dist / float(falloff), 0.0, 1.0)
    w = t * t * (3 - 2 * t)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    Ai = cv2.invertAffineTransform(A)
    sx = Ai[0, 0] * xx + Ai[0, 1] * yy + Ai[0, 2]
    sy = Ai[1, 0] * xx + Ai[1, 1] * yy + Ai[1, 2]
    mx = xx + w * (sx - xx)
    my = yy + w * (sy - yy)
    out = _f(img).copy()
    full_x = np.tile(np.arange(W, dtype=np.float32), (H, 1))
    full_y = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, W))
    full_x[y0:y1, x0:x1] = mx
    full_y[y0:y1, x0:x1] = my
    out[y0:y1, x0:x1] = _remap(img, full_x, full_y)[y0:y1, x0:x1]
    alpha = np.zeros((H, W), np.float32)
    alpha[y0:y1, x0:x1] = (w > 1e-3).astype(np.float32)
    return np.clip(out, 0, 255), alpha


def edge_offsets(img: np.ndarray, p0, p1, width: float) -> Tuple[np.ndarray, np.ndarray]:
    """Signed offsets (px, along the left normal) of the strongest edge across the segment p0-p1, per sample."""
    g = cv2.cvtColor(np.asarray(img, np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    p0, p1 = np.float32(p0), np.float32(p1)
    d = p1 - p0
    L = float(np.hypot(*d))
    n_s = max(4, int(L))
    u = d / max(L, 1e-6)
    nrm = np.float32([-u[1], u[0]])
    ts = np.linspace(0, 1, n_s, dtype=np.float32)
    ss = np.arange(-int(width), int(width) + 1, dtype=np.float32)
    px = p0[0] + ts[:, None] * d[0] + ss[None, :] * nrm[0]
    py = p0[1] + ts[:, None] * d[1] + ss[None, :] * nrm[1]
    prof = cv2.remap(g, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT)          # n_s x n_ss x 3
    grad = np.linalg.norm(np.diff(prof, axis=1), axis=2)  # n_s x (n_ss-1)
    grad = cv2.GaussianBlur(grad, (0, 0), sigmaX=0.8, sigmaY=2.0)
    # the edge is one line: weight the profile by its median position so that a second edge nearby is not taken
    k = np.argmax(grad, axis=1)
    off = (ss[:-1] + 0.5)[k]
    med = float(np.median(off))
    prior = np.exp(-0.5 * ((ss[None, :-1] + 0.5 - med) / max(2.0, width / 2.0)) ** 2)
    k = np.argmax(grad * prior, axis=1)
    off = (ss[:-1] + 0.5)[k].astype(np.float32)
    strength = grad[np.arange(n_s), k]
    off = cv2.GaussianBlur(off.reshape(1, -1), (0, 0), sigmaX=max(1.0, n_s / 60.0)).reshape(-1)
    return off, strength


def straighten(img: np.ndarray, p0, p1, width: float = 8.0) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Warp the edge that runs near the segment p0-p1 (within ``width`` px) onto the segment."""
    img = np.asarray(img, np.uint8)
    H, W = img.shape[:2]
    off, strength = edge_offsets(img, p0, p1, width)
    info = {"max_shift": float(np.abs(off).max()) if len(off) else 0.0, "mean_shift": float(np.abs(off).mean())}
    p0, p1 = np.float32(p0), np.float32(p1)
    d = p1 - p0
    L = float(np.hypot(*d))
    u = d / max(L, 1e-6)
    nrm = np.float32([-u[1], u[0]])
    reach = 2.5 * width
    xs = [p0[0], p1[0]]
    ys = [p0[1], p1[1]]
    x0, x1 = int(max(0, min(xs) - reach - 2)), int(min(W, max(xs) + reach + 3))
    y0, y1 = int(max(0, min(ys) - reach - 2)), int(min(H, max(ys) + reach + 3))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    t = ((xx - p0[0]) * u[0] + (yy - p0[1]) * u[1]) / max(L, 1e-6)
    s = (xx - p0[0]) * nrm[0] + (yy - p0[1]) * nrm[1]
    tc = np.clip(t, 0, 1)
    o = np.interp(tc.ravel(), np.linspace(0, 1, len(off)), off).reshape(tc.shape).astype(np.float32)
    # full shift on the line, fading to 0 at `reach` across it and over a short run past the ends
    across = np.clip(1.0 - np.abs(s) / reach, 0, 1)
    along_px = np.where(t < 0, -t * L, np.where(t > 1, (t - 1) * L, 0))
    along = np.clip(1.0 - along_px / max(4.0, width), 0, 1)
    w = across * along
    w = w * w * (3 - 2 * w)
    mx = xx + nrm[0] * o * w
    my = yy + nrm[1] * o * w
    warped = _f(img).copy()
    warped[y0:y1, x0:x1] = _remap(img, mx, my)
    alpha = np.zeros((H, W), np.float32)
    alpha[y0:y1, x0:x1] = (w > 1e-3).astype(np.float32)
    return np.clip(warped, 0, 255), alpha, info
