"""Painterly repairs on a finished picture (over mode): pure functions on uint8 RGB arrays, no disk.

- ``flatten``: photographic grime and stains -> a few clean painted planes (mean-shift + edge-preserving smoothing,
  the values grouped into N soft bands, hue kept), big shapes and strong edges kept.
- ``unshadow``: lift a wrong cast shadow: the lit colour is spread in from the ring around the area and the shadowed
  pixels are divided by their own smooth illumination, so the surface texture and its colour variation survive.
- ``castshadow``: paint a shadow: a soft multiply in a cool shadow tint, optionally fading away from a contact point.
- ``hairmass``: spaghetti strands -> a few clean locks: thin dark gaps and thin glossy streaks closed, smoothing along
  the strand flow (a line integral along the orientation field), the strongest lock separations kept.
- ``calm_folds``: over-busy zigzag folds: minor fold wedges (small, shallow) pulled back to the cloth's base shading,
  the N major folds kept.

Every function returns ``(rgb_float32 0..255, alpha 0..1)`` like ``over_ops``: the new pixels and where they apply.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .over_ops import _bbox, _disk, _fill_field, feather_alpha


def _lab(rgb_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb_u8, np.float32) / 255.0), cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB) * 255.0, 0, 255)


def _mblur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of x over the pixels of m only (normalised convolution)."""
    mf = m.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigma), 1e-4)
    num = cv2.GaussianBlur(np.ascontiguousarray(x * (mf[..., None] if x.ndim == 3 else mf)), (0, 0), sigma)
    return num / (den[..., None] if x.ndim == 3 else den)


def _crop(img, mask, pad):
    H, W = mask.shape
    bb = _bbox(mask, int(pad), W, H)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    return bb, np.asarray(img[y0:y1, x0:x1]), mask[y0:y1, x0:x1]


def _paste(img, bb, crop_rgb, crop_alpha):
    H, W = img.shape[:2]
    out = np.asarray(img, np.float32).copy()
    al = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = bb
    out[y0:y1, x0:x1] = crop_rgb
    al[y0:y1, x0:x1] = crop_alpha
    return out, al


def _soft_bands(L: np.ndarray, m: np.ndarray, n: int) -> np.ndarray:
    """L pulled onto n values (1D k-means of the area's L), with smooth transitions between neighbouring bands."""
    v = L[m].astype(np.float32).reshape(-1, 1)
    if len(v) < n * 4:
        return L
    n = max(1, min(int(n), 8))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    init = np.quantile(v, np.linspace(0.08, 0.92, n)).reshape(-1, 1).astype(np.float32)
    lab0 = np.argmin(np.abs(v - init.T), 1).astype(np.int32).reshape(-1, 1)
    _, _, c = cv2.kmeans(v, n, lab0, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
    c = np.sort(c.ravel())
    gap = float(np.diff(c).min()) if n > 1 else 20.0
    s = max(1.0, 0.16 * gap)
    d = L[..., None] - c[None, None, :]
    w = np.exp(-0.5 * (d / s) ** 2) + 1e-9
    return (w * c).sum(-1) / w.sum(-1)


# ------------------------------------------------------------------------------------------------ flatten

def flatten(img: np.ndarray, mask: np.ndarray, values: int = 3, radius: float = 8.0, amount: float = 0.9,
            feather: float = 6.0, keep_lines: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Grime and stains inside ``mask`` -> ``values`` clean painted planes (radius: the stain size in px it
    removes); strong edges and (keep_lines) long drawn lines survive."""
    c = _crop(img, mask, 3 * radius + 8)
    if c is None:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32)
    bb, crop, m = c
    crop = np.ascontiguousarray(crop, np.uint8)
    r = max(2.0, float(radius))
    ms = cv2.pyrMeanShiftFiltering(crop, sp=int(round(min(r, 24))), sr=22)
    base = cv2.edgePreservingFilter(ms, flags=cv2.RECURS_FILTER, sigma_s=float(min(200, 4 * r)), sigma_r=0.3)
    base = cv2.edgePreservingFilter(base, flags=cv2.RECURS_FILTER, sigma_s=float(min(200, 2 * r)), sigma_r=0.2)
    lab = _lab(base)
    L = lab[..., 0]
    Lq = _soft_bands(L, m, values)
    # plane edges drawn with a soft brush, not the mean-shift's stair steps
    q8 = np.clip(Lq * 2.55, 0, 255).astype(np.uint8)
    q8 = cv2.edgePreservingFilter(cv2.merge([q8, q8, q8]), flags=cv2.RECURS_FILTER,
                                  sigma_s=float(min(200, 1.5 * r)), sigma_r=0.12)[..., 0]
    Lq = q8.astype(np.float32) / 2.55
    Lq = cv2.GaussianBlur(Lq.astype(np.float32), (0, 0), max(1.0, 0.25 * r))
    lab_out = lab.copy()
    lab_out[..., 0] = L + 0.85 * (Lq - L)
    # paint-like colour: the hue of each plane, not the stain's
    ab = _mblur(lab[..., 1:], m, 0.75 * r)
    lab_out[..., 1:] = 0.45 * lab[..., 1:] + 0.55 * ab
    out = _rgb(lab_out)
    if keep_lines:
        L0 = _lab(crop)[..., 0]
        k = 5
        bh = cv2.morphologyEx(L0, cv2.MORPH_BLACKHAT, _disk(k // 2 + 1))
        ln = bh > 14
        n, cc, st, _ = cv2.connectedComponentsWithStats(ln.astype(np.uint8), connectivity=8)
        long_ = np.maximum(st[:, 2], st[:, 3]) >= max(12, 4 * r)
        long_[0] = False
        keep = long_[cc]
        kw = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.8)[..., None]
        out = out * (1 - kw) + crop.astype(np.float32) * kw
    a = feather_alpha(m, feather) * float(np.clip(amount, 0, 1))
    return _paste(img, bb, out, a)


# ------------------------------------------------------------------------------------------------ shadows

def _surface_fit(f: np.ndarray, known: np.ndarray) -> np.ndarray:
    """A smooth (quadratic) colour field fitted to the ``known`` pixels per channel, robust to outliers: the lit
    surface's illumination under the whole area."""
    H, W = known.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    xn, yn = xx / max(W, 1) - 0.5, yy / max(H, 1) - 0.5
    A = np.stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn], -1)
    Ak = A[known]
    out = np.empty_like(f)
    for ch in range(3):
        v = f[..., ch][known]
        ok = np.ones(len(v), bool)
        co = np.zeros(6, np.float32)
        for _ in range(3):
            if ok.sum() < 8:
                break
            co, *_ = np.linalg.lstsq(Ak[ok], v[ok], rcond=None)
            res = v - Ak @ co
            mad = float(np.median(np.abs(res[ok]))) + 1e-3
            ok = np.abs(res) < 2.5 * mad + 2.0
        out[..., ch] = A @ co
    return np.clip(out, 0, 255)


def unshadow(img: np.ndarray, mask: np.ndarray, amount: float = 1.0, feather: float = 6.0,
             texture: float = 3.0, ring: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Lift the shadow inside ``mask`` to the lit colour around it, keeping the texture: out = in * lit / low, with
    ``low`` the area's own smooth colour (sigma ``texture`` px) and ``lit`` the ring's colour spread into the area.
    Only lightens (a darker object in the area keeps its relative darkness, scaled with the surface)."""
    m0 = mask.astype(bool)
    area = float(m0.sum())
    if area < 4:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32)
    rw = float(ring) if ring else float(np.clip(0.18 * np.sqrt(area), 6, 60))
    c = _crop(img, m0, 2 * rw + 4 * texture + 8)
    bb, crop, m = c
    f = crop.astype(np.float32)
    grown = cv2.dilate(m.astype(np.uint8), _disk(2)) > 0
    known = (cv2.dilate(m.astype(np.uint8), _disk(int(rw))) > 0) & ~grown
    if known.sum() < 8:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32)
    # the lit surface: the brighter part of the ring (objects and other shadows in the ring do not count)
    Lr = _lab(crop)[..., 0]
    thr = np.quantile(Lr[known], 0.45)
    known = known & (Lr >= thr)
    lit = _surface_fit(f, known)
    # the fit's local error measured on the ring and carried in, so a lit pixel inside the area stays as it is;
    # never beyond the ring's own colours (no extrapolated glow where the area meets the picture's edge)
    corr = np.where(known[..., None], f / np.maximum(lit, 2.0), 1.0).astype(np.float32)
    corr = _fill_field(cv2.GaussianBlur(corr, (0, 0), 2.0) * known[..., None] + (1 - known[..., None]),
                       known, np.ones(known.shape, bool))
    lit = lit * cv2.GaussianBlur(np.clip(corr, 0.7, 1.4), (0, 0), max(2.0, rw / 4))
    lo, hi = np.quantile(f[known], 0.05, axis=0), np.quantile(f[known], 0.95, axis=0)
    lit = np.clip(lit, lo, hi)
    # the area's own smooth colour, edge-aware: a lit pixel beside the shadow's edge is not averaged with it
    d = int(max(3, round(2 * texture))) | 1
    low = cv2.bilateralFilter(f, d, 28.0, max(1.0, texture))
    low = _mblur(low, m, 0.6 * texture) * 0.5 + low * 0.5
    lum = lambda x: 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]  # noqa: E731
    g = lum(lit) / np.maximum(lum(low), 2.0)
    gc = np.clip((lit / np.maximum(low, 2.0)) / np.maximum(g, 1e-3)[..., None], 0.85, 1.15)
    g = np.clip(g, 1.0, 5.0)
    g = 1.0 + np.clip((g - 1.06) / 0.1, 0, 1) * (g - 1.0)      # a lit pixel's small fit error is no shadow
    # things darker than the shadow itself (a shoe, a line) are objects: they keep their darkness
    sh = m & (g > 1.15)
    if sh.any():
        lvl = float(np.median(lum(low)[sh]))
        obj = np.clip((lum(low) - 0.45 * lvl) / max(0.2 * lvl, 1.0), 0, 1)
        g = 1.0 + (g - 1.0) * obj
    gain = cv2.GaussianBlur((g[..., None] * np.where(g[..., None] > 1.01, gc, 1.0)).astype(np.float32), (0, 0), 1.0)
    out = f * gain
    # never brighter than the lit surface plus the pixel's own texture (a penumbra pixel averaged with the shadow
    # beside it would overshoot into a bright seam)
    cap = lum(lit) * 1.03 + np.maximum(0.0, lum(f) - lum(low))
    over_ = lum(out) / np.maximum(cap, 1.0)
    out = out / np.maximum(over_, 1.0)[..., None]
    out = np.clip(out, 0, 255)
    # the old shadow's edge (where the gain steps) leaves a thin dark / light seam: a median over that band only
    gm = np.hypot(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1))
    band = cv2.dilate((gm > 0.25).astype(np.uint8), _disk(max(2, int(round(texture))))) > 0
    k = 2 * int(max(2, round(1.5 * texture))) + 1
    med = cv2.medianBlur(np.clip(out, 0, 255).astype(np.uint8), k).astype(np.float32)
    bw = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 1.0)[..., None]
    out = out * (1 - bw) + med * bw
    a = feather_alpha(m, feather) * float(np.clip(amount, 0, 1))
    return _paste(img, bb, out, a)


def castshadow(img: np.ndarray, mask: np.ndarray, strength: float = 0.45, softness: float = 6.0,
               tint: Optional[Tuple[int, int, int]] = None, fade_from: Optional[Tuple[float, float]] = None,
               fade: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    """A cast shadow over ``mask``: the pixels multiplied toward a cool shadow tint (or ``tint``), soft at the edge
    (``softness`` px), and with ``fade_from`` (px) weaker away from that contact point by ``fade``."""
    m0 = mask.astype(bool)
    c = _crop(img, m0, 3 * softness + 4)
    if c is None:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32)
    bb, crop, m = c
    x0, y0 = bb[0], bb[1]
    f = crop.astype(np.float32)
    a = m.astype(np.float32)
    if softness > 0.3:
        a = cv2.GaussianBlur(a, (0, 0), float(softness))
    if fade_from is not None and fade > 0:
        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
        d = np.hypot(xx - (fade_from[0] - x0), yy - (fade_from[1] - y0))
        dm = float(d[m].max()) if m.any() else 1.0
        a = a * (1.0 - float(fade) * np.clip(d / max(dm, 1.0), 0, 1))
    if tint is None:
        t = np.array([0.86, 0.9, 1.08], np.float32)          # a cool, slightly violet shadow
    else:
        t = np.asarray(tint, np.float32) / 255.0
    lum = float(0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2])
    M = np.clip((1.0 - float(strength)) * t / max(lum, 1e-3), 0, 1.5)
    out = f * M[None, None, :]
    return _paste(img, bb, np.clip(out, 0, 255), np.clip(a, 0, 1))


# ------------------------------------------------------------------------------------------------ hair

def orientation(L: np.ndarray, sigma: float = 6.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit flow vectors (along the strands: across the dominant gradient) and their coherence 0..1."""
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)               # the gradient's direction
    tmp = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coh = tmp / np.maximum(jxx + jyy, 1e-6)
    fx, fy = -np.sin(th), np.cos(th)                        # perpendicular: along the strands
    return fx.astype(np.float32), fy.astype(np.float32), np.clip(coh, 0, 1).astype(np.float32)


def flow_smooth(x: np.ndarray, fx: np.ndarray, fy: np.ndarray, length: float, step: float = 1.0) -> np.ndarray:
    """Average of x along the streamlines of (fx, fy), ``length`` px each way (a line integral convolution)."""
    H, W = x.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    acc = x.astype(np.float32).copy()
    wsum = np.ones((H, W), np.float32)
    n = max(1, int(round(length / step)))
    for sgn in (1.0, -1.0):
        px, py = xx.copy(), yy.copy()
        dx, dy = fx * sgn, fy * sgn
        for i in range(n):
            # follow the field, keeping the sense of travel (the field is a direction without a sign)
            vx = cv2.remap(fx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            vy = cv2.remap(fy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            s = np.sign(vx * dx + vy * dy)
            s[s == 0] = 1
            dx, dy = vx * s, vy * s
            px = np.clip(px + dx * step, 0, W - 1)
            py = np.clip(py + dy * step, 0, H - 1)
            w = float(np.exp(-0.5 * ((i + 1) / (0.6 * n + 1e-6)) ** 2))
            acc += w * cv2.remap(x, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            wsum += w
    return acc / (wsum[..., None] if x.ndim == 3 else wsum)


def hairmass(img: np.ndarray, mask: np.ndarray, merge: float = 3.0, length: float = 10.0, amount: float = 1.0,
             gloss: float = 0.6, keep: float = 0.08, feather: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """Group thin strands into locks inside ``mask``: gaps and streaks thinner than ``merge`` px closed, smoothed
    along the strand flow over ``length`` px, the strongest ``keep`` share of the separations kept as clean lines;
    ``gloss`` 0 keeps every thin highlight streak, 1 merges them too."""
    c = _crop(img, mask, length + 4 * merge + 8)
    if c is None:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32)
    bb, crop, m = c
    crop = np.ascontiguousarray(crop, np.uint8)
    f = crop.astype(np.float32)
    k = _disk(max(1, int(round(merge / 2))))
    closed = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, k).astype(np.float32)
    opened = cv2.morphologyEx(closed.astype(np.uint8), cv2.MORPH_OPEN, k).astype(np.float32)
    g = float(np.clip(gloss, 0, 1))
    merged = closed * (1 - g) + opened * g
    L0 = _lab(crop)[..., 0]
    fx, fy, coh = orientation(cv2.GaussianBlur(L0, (0, 0), 1.0), sigma=max(3.0, 1.5 * merge + 2))
    sm = flow_smooth(merged, fx, fy, length)
    # the lock separations worth keeping: the darkest, longest thin lines of the original
    bh = cv2.morphologyEx(L0, cv2.MORPH_BLACKHAT, _disk(max(2, int(round(merge)))))
    v = bh[m]
    out = sm
    if keep > 0 and v.size:
        thr = max(10.0, float(np.quantile(v, 1.0 - float(keep))))
        ln = bh > thr
        n, cc, st, _ = cv2.connectedComponentsWithStats(ln.astype(np.uint8), connectivity=8)
        ok = np.maximum(st[:, 2], st[:, 3]) >= max(8, 1.5 * length)
        ok[0] = False
        sep = ok[cc].astype(np.float32)
        # drawn cleanly: the original line smoothed along the flow as well
        line_rgb = flow_smooth(f, fx, fy, max(2.0, 0.4 * length))
        sw = cv2.GaussianBlur(flow_smooth(sep, fx, fy, max(2.0, 0.4 * length)), (0, 0), 0.6)
        sw = np.clip(sw * 1.6, 0, 1)[..., None]
        out = out * (1 - sw) + np.minimum(line_rgb, out) * sw
    # only the hair: pixels of another colour (a face, an eye, the sky between strands) keep theirs, and where the
    # strands have no clear flow (a tangle the field cannot follow) it is smoothed less
    lab0 = _lab(crop)
    hv = lab0[m]
    ref_ab = np.median(hv[:, 1:], 0)
    dab = np.hypot(lab0[..., 1] - ref_ab[0], lab0[..., 2] - ref_ab[1])
    spread = max(6.0, float(np.quantile(np.hypot(hv[:, 1] - ref_ab[0], hv[:, 2] - ref_ab[1]), 0.6)))
    hair_w = np.exp(-0.5 * (np.maximum(dab - spread, 0) / 6.0) ** 2)
    hair_w = cv2.erode(hair_w.astype(np.float32), _disk(1))
    cw = np.clip((coh - 0.15) / 0.35, 0, 1)
    a = feather_alpha(m, feather) * float(np.clip(amount, 0, 1)) * hair_w * (0.35 + 0.65 * cw)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    return _paste(img, bb, np.clip(out, 0, 255), a)


# ------------------------------------------------------------------------------------------------ folds

FOLD_CLOTH_AB = 10.0       # calm_folds: the cloth = the area's pixels within this a,b distance of its median colour
FOLD_CLOTH_MIN = 0.5       # below this share of the area in one material, calm_folds leaves it (a box over trims)


def calm_folds(img: np.ndarray, mask: np.ndarray, keep: int = 4, amount: float = 1.0, scale: float = 12.0,
               feather: float = 3.0, min_depth: float = 3.0) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Minor fold wedges inside ``mask`` (dark and light shapes against the cloth's smooth shading over ``scale`` px,
    except the ``keep`` biggest dark ones and ``keep // 2`` light ones) painted over with the cloth tone around each
    wedge, a flat cel fill with a crisp edge; buttons, prints and other colours (another hue) stay."""
    c = _crop(img, mask, 3 * scale + 8)
    if c is None:
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32), {}
    bb, crop, m = c
    f = crop.astype(np.float32)
    lab = _lab(crop)
    L = lab[..., 0]
    s = max(2.0, float(scale))
    # one material: the cloth is the area's main colour (its median a,b); trims, skin, prints and anything else of
    # another colour are neither painted nor used as a source, so nothing of theirs smears into the cloth
    med = np.median(lab[m][:, 1:], 0)
    cloth = m & (np.hypot(lab[..., 1] - med[0], lab[..., 2] - med[1]) < FOLD_CLOTH_AB)
    # drawn lines (seams, the outline) are neutral like white or grey cloth but are not cloth: kept, never a source
    from .over_ops import line_pixels
    ink = line_pixels(crop, 22.0) & (L < float(np.median(L[cloth])) - 35.0) if cloth.any() else np.zeros_like(m)
    cloth &= ~(cv2.dilate(ink.astype(np.uint8), _disk(1)) > 0)
    info = {"dark": 0, "light": 0, "kept": 0, "cloth": float(cloth.sum()) / max(1, int(m.sum()))}
    if info["cloth"] < FOLD_CLOTH_MIN:
        info["refused"] = True
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32), info
    other = cv2.dilate((m & ~cloth).astype(np.uint8), _disk(2)) > 0
    base = _mblur(lab, cloth, s)
    det = L - base[..., 0]
    paint = np.zeros(L.shape, bool)
    for sign, key, nkeep in ((-1, "dark", int(keep)), (1, "light", max(0, int(keep) // 2))):
        blob = (sign * det > min_depth) & cloth
        blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0
        n, cc, st, _ = cv2.connectedComponentsWithStats(blob.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        depth = np.bincount(cc.ravel(), weights=(sign * det).ravel().clip(0), minlength=n)
        dab = np.hypot(lab[..., 1] - base[..., 1], lab[..., 2] - base[..., 2])
        hue_off = np.bincount(cc.ravel(), weights=dab.ravel(), minlength=n) / np.maximum(st[:, 4], 1)
        # a component cut by the area's edge continues outside: not a wedge to judge here
        edge = np.zeros(n, bool)
        border = m & ~(cv2.erode(m.astype(np.uint8), _disk(1)) > 0)
        edge[np.unique(cc[border])] = True
        edge[np.unique(cc[other])] = True          # touches another material (a trim, skin): not a cloth wedge
        # beside a strongly coloured thing (a button, a print): its halo, not a fold
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        near_col = cv2.dilate((chroma > np.median(chroma[cloth]) + 18).astype(np.uint8), _disk(4)) > 0
        hue_off = np.maximum(hue_off, 100.0 * np.bincount(cc.ravel(), weights=near_col.ravel().astype(float),
                                                          minlength=n) / np.maximum(st[:, 4], 1))
        score = depth.copy()
        score[0] = -1
        order = [int(i) for i in np.argsort(-score) if score[i] > 0]
        major = set(order[:nkeep])
        minor = np.zeros(n, bool)
        for i in range(1, n):
            if i in major or hue_off[i] > 10.0 or edge[i] or st[i, 4] > 0.15 * cloth.sum():
                continue
            minor[i] = True
        info[key] = int(minor.sum())
        info["kept"] += len(major)
        paint |= minor[cc]
    if not paint.any():
        return np.asarray(img, np.float32), np.zeros(mask.shape, np.float32), info
    hole = (cv2.dilate(paint.astype(np.uint8), _disk(2)) > 0) & cloth
    known = cloth & ~hole
    fill = _fill_field(f, known, hole | known)
    # each wedge takes one flat tone (the cloth around it), not a gradient smear
    n, cc = cv2.connectedComponents(hole.astype(np.uint8), connectivity=8)
    flat = f.copy()
    for i in range(1, n):
        sel = cc == i
        ring = (cv2.dilate(sel.astype(np.uint8), _disk(3)) > 0) & known
        col = np.median(f[ring], 0) if ring.sum() >= 4 else np.median(fill[sel], 0)
        flat[sel] = 0.25 * col + 0.75 * fill[sel]
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.7) * float(np.clip(amount, 0, 1))
    a = a * feather_alpha(m, feather)
    rgb, al = _paste(img, bb, flat, a)
    return rgb, al, info
