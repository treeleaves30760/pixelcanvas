"""Structural repairs on a finished picture (over mode): pure functions on uint8 RGB arrays, no disk.

- ``paintout``: fill a hole from its surroundings. ``patch`` finds the best donor window around the hole (the ring of
  pixels around it matched with ``cv2.matchTemplate``), copies it and blends it in (skipping windows with edges the
  surroundings lack); ``smooth`` is a membrane fill through the border colours, ``texture`` adds the grain of the
  surroundings (large areas), ``telea`` / ``ns`` are OpenCV inpainting.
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

def line_pixels(img: np.ndarray, thr: float = 16.0) -> np.ndarray:
    """Thin dark strokes (line art, outlines): pixels clearly darker than the median of their neighbourhood."""
    L = cv2.cvtColor(np.asarray(img, np.uint8), cv2.COLOR_RGB2GRAY)
    med = cv2.medianBlur(L, 7).astype(np.float32)
    return (med - L.astype(np.float32)) > thr


def harmonic_fill(field: np.ndarray, known: np.ndarray, iters: int = 40) -> np.ndarray:
    """Fill the unknown pixels of a float field (H x W x C) with the smoothest surface through the known ones
    (a membrane / Laplace fill solved coarse to fine): a large hole gets a smooth gradient fitted to its whole
    border, never a blocky smear."""
    f = np.asarray(field, np.float32)
    if f.ndim == 2:
        return harmonic_fill(f[..., None], known, iters)[..., 0]
    k = np.asarray(known, bool)
    H, W = k.shape
    if k.all() or not k.any():
        return f.copy()
    if min(H, W) > 12 and (~k).sum() > 64:
        kf = k.astype(np.float32)
        size = ((W + 1) // 2, (H + 1) // 2)
        num = cv2.resize(f * kf[..., None], size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], -1)
        den = cv2.resize(kf, size, interpolation=cv2.INTER_AREA)
        ks = den > 0.2
        small = np.where(ks[..., None], num / np.maximum(den, 1e-6)[..., None], 0).astype(np.float32)
        small = harmonic_fill(small, ks, iters)
        init = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR).reshape(H, W, -1)
    else:
        mean = f[k].mean(0)
        init = np.broadcast_to(mean, f.shape).astype(np.float32)
    out = np.where(k[..., None], f, init).astype(np.float32)
    unk = ~k
    kern = np.float32([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]])
    for _ in range(iters):
        avg = cv2.filter2D(out, -1, kern, borderType=cv2.BORDER_REPLICATE).reshape(out.shape)
        out[unk] = avg[unk]
    return out


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(_f(rgb) / 255.0, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)


MINOR_MAX_SHARE = 0.4      # border colours held by less than this share of the ring, and far from the main
MINOR_MIN_DE = 18.0        # colour (Lab), are another object (a frame, a trim, a rib): not a fill source


def border_split(img: np.ndarray, hole: np.ndarray, ring: int = 3) -> Optional[dict]:
    """The colours of the ring just outside ``hole`` in two clusters (Lab k-means). Returns {"major": Lab,
    "minor": Lab, "share": minority share, "de": distance} when a minority colour is clearly another object (less than
    40% of the ring and at least 18 Lab units from the main colour), else None (one colour, or a hole across an edge
    whose two sides both continue)."""
    rm = _dilate(hole, ring) & ~hole
    if rm.sum() < 12:
        return None
    L = _lab(img)
    lab = L[rm].reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(1)
    _, lbl, cen = cv2.kmeans(lab, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    n1 = int(lbl.sum())
    n0 = len(lbl) - n1
    if min(n0, n1) == 0:
        return None
    de = float(np.linalg.norm(cen[0] - cen[1]))
    if de < MINOR_MIN_DE:
        return None
    major, minor = (0, 1) if n0 >= n1 else (1, 0)
    # the hole's own dominant colour (the ground the marks sit on): the side of the border it belongs to is the
    # surface to fill with, even when the hole touches a frame along most of its edge
    hl = L[hole].reshape(-1, 3).astype(np.float32)
    if len(hl) >= 8:
        _, hlab, hcen = cv2.kmeans(hl, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        dom = hcen[int(np.bincount(hlab.ravel(), minlength=2).argmax())]
        d = [float(np.linalg.norm(dom - c)) for c in cen]
        near, far = (0, 1) if d[0] <= d[1] else (1, 0)
        n_near = n0 if near == 0 else n1
        if d[near] < 12.0 and d[far] > 25.0 and n_near >= 0.25 * len(lbl):
            major, minor = near, far
            share = 1.0 - n_near / float(len(lbl))
            return {"major": cen[major], "minor": cen[minor], "share": share, "de": de, "by": "hole"}
    share = min(n0, n1) / float(len(lbl))
    if share >= MINOR_MAX_SHARE:
        return None
    return {"major": cen[major], "minor": cen[minor], "share": share, "de": de, "by": "ring"}


def smooth_fill(img: np.ndarray, hole: np.ndarray, lines: Optional[np.ndarray] = None,
                info: Optional[dict] = None) -> np.ndarray:
    """The hole filled with a membrane through the colours around it; line art next to the hole is not a source
    (a fill never smears an outline into a grey blob), nor are pixels of a minority border colour that is clearly
    another object (a frame edge, a gold trim beside a smudge: ``border_split``): the hole takes the colour of the
    surface it sits in. Pixels outside the hole keep their own colours."""
    img = _f(img)
    H, W = hole.shape
    ys, xs = np.nonzero(hole)
    side = max(int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1)
    pad = int(np.clip(side * 0.5, 8, 64))
    x0, y0, x1, y1 = _bbox(hole, pad, W, H)
    hm = hole[y0:y1, x0:x1]
    crop = img[y0:y1, x0:x1]
    known = ~hm
    if lines is not None:
        lm = _dilate(lines[y0:y1, x0:x1], 1)
        if (known & ~lm).sum() > 0.3 * known.sum():
            known = known & ~lm
    split = border_split(crop, hm, 3)
    if split is not None:
        lab = _lab(crop)
        d_maj = np.linalg.norm(lab - split["major"], axis=-1)
        d_min = np.linalg.norm(lab - split["minor"], axis=-1)
        other0 = (d_min < d_maj) & (d_maj > 0.5 * split["de"])
        other = _dilate(other0, 1)          # its anti-aliased rim as well
        near = _dilate(hm, 4) & ~hm
        if (known & ~other & near).sum() >= max(12, 0.2 * (known & near).sum()):
            known = known & ~other
            # the other surface reaching into the hole (a frame edge the box overlaps, the dark beside a sign the
            # box overhangs) keeps its own pixels: only what matches it closely and joins it outside the hole
            from scipy import ndimage
            out_o = other0 & ~hm
            dist, (iy, ix) = ndimage.distance_transform_edt(~out_o, return_indices=True)
            cont = np.linalg.norm(lab - lab[iy, ix], axis=-1)
            same = hm & (d_min < d_maj) & (dist <= 3) & (cont < 10.0)
            n, lab_cc = cv2.connectedComponents((same | out_o).astype(np.uint8), connectivity=8)
            if n > 1 and same.any():
                touch = np.unique(lab_cc[out_o])
                touch = touch[touch > 0]
                keep_in = hm & np.isin(lab_cc, touch)
                keep_in = hm & (cv2.morphologyEx(keep_in.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)) > 0)
                if keep_in.sum() < 0.6 * hm.sum():
                    hm = hm & ~keep_in          # kept as they are, but not a source for the fill
                    if info is not None:
                        info["kept_edge_px"] = int(keep_in.sum())
            if info is not None:
                info["left_out"] = round(100.0 * split["share"])
    out = img.copy()
    hole_c = hole[y0:y1, x0:x1]
    filled = harmonic_fill(crop, known & ~hole_c)
    w = hm.astype(np.float32)
    if (hole_c & ~hm).any():             # a soft edge where the fill meets the kept pixels of the other surface
        soft = cv2.GaussianBlur(w, (0, 0), 1.0)
        w = np.where(_dilate(hole_c & ~hm, 2) & hole_c, soft, w)
    out[y0:y1, x0:x1] = crop + (filled - crop) * w[..., None]
    return out


def seam_step(before: np.ndarray, after: np.ndarray, hole: np.ndarray) -> float:
    """How much a fill stands out from what surrounds it: the median Lab distance between the result just inside
    the hole (its outer 2 px) and the picture just outside it (2-4 px out, the nearest pixel), counted where the
    outside is the surface the hole sits in (a minority border colour, a frame or trim, is left out)."""
    from scipy import ndimage
    hole = np.asarray(hole, bool)
    if not hole.any():
        return 0.0
    H, W = hole.shape
    x0, y0, x1, y1 = _bbox(hole, 8, W, H)
    hm = hole[y0:y1, x0:x1]
    inner = hm & ~(cv2.erode(hm.astype(np.uint8), _disk(2)) > 0)
    outer = _dilate(hm, 4) & ~_dilate(hm, 1)
    if not inner.any() or not outer.any():
        return 0.0
    lab_b = _lab(np.asarray(before)[y0:y1, x0:x1])
    lab_a = _lab(np.asarray(after)[y0:y1, x0:x1])
    split = border_split(np.asarray(before)[y0:y1, x0:x1], hm, 3)
    if split is not None:
        d_maj = np.linalg.norm(lab_b - split["major"], axis=-1)
        d_min = np.linalg.norm(lab_b - split["minor"], axis=-1)
        keep = outer & ~((d_min < d_maj) & (d_maj > 0.5 * split["de"]))
        if keep.sum() >= 6:
            outer = keep
    _, (iy, ix) = ndimage.distance_transform_edt(~outer, return_indices=True)
    ys, xs = np.nonzero(inner)
    d = np.linalg.norm(lab_a[ys, xs] - lab_b[iy[ys, xs], ix[ys, xs]], axis=-1)
    return float(np.median(d)) if d.size else 0.0


def _edge_energy(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(np.asarray(img, np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy) * 0.25, (0, 0), 1.0)


def texture_fill(img: np.ndarray, hole: np.ndarray, source: Optional[np.ndarray] = None,
                 lines: Optional[np.ndarray] = None, seed: int = 0) -> Tuple[np.ndarray, dict]:
    """A smooth membrane through the border colours plus the grain (fine texture) of ``source`` (default: the
    surroundings without line art and strong edges), laid in overlapping random tiles: large areas keep the
    material's grain instead of a flat smear."""
    img = np.asarray(img, np.uint8)
    H, W = hole.shape
    base = smooth_fill(img, hole, lines)
    ys, xs = np.nonzero(hole)
    side = max(int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1)
    info: dict = {}
    if source is None:
        source = _dilate(hole, int(np.clip(side * 0.6, 12, 80)))
    src = np.asarray(source, bool) & ~_dilate(hole, 1)
    if lines is not None:
        src &= ~_dilate(lines, 1)
    E = _edge_energy(img)
    if src.sum() > 50:
        thr = max(float(np.percentile(E[src], 80)), 12.0)
        src_q = src & (E < thr * 1.5)
        if src_q.sum() > 0.3 * src.sum():
            src = src_q
    det = _f(img) - cv2.GaussianBlur(_f(img), (0, 0), 3.0)
    t = int(np.clip(side / 3, 10, 32))
    valid = None
    while t >= 6:
        valid = cv2.erode(src.astype(np.uint8), np.ones((t, t), np.uint8), anchor=(0, 0),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        valid[H - t + 1:, :] = False
        valid[:, W - t + 1:] = False
        if valid.any():
            break
        t = t // 2
    if valid is None or not valid.any():
        info["grain"] = False
        return base, info
    rng = np.random.default_rng(seed)
    vy, vx = np.nonzero(valid)
    x0, y0, x1, y1 = _bbox(hole, 2, W, H)
    acc = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    wsum = np.zeros((y1 - y0, x1 - x0), np.float32)
    win = (np.outer(np.hanning(t + 2)[1:-1], np.hanning(t + 2)[1:-1]) + 1e-3).astype(np.float32)
    step = max(2, t // 2)
    for ty in range(y0 - t // 2, y1, step):
        for tx in range(x0 - t // 2, x1, step):
            k = int(rng.integers(len(vy)))
            sy, sx = int(vy[k]), int(vx[k])
            ay0, ax0 = max(ty, y0), max(tx, x0)
            ay1, ax1 = min(ty + t, y1), min(tx + t, x1)
            if ay1 <= ay0 or ax1 <= ax0:
                continue
            py0, px0 = ay0 - ty, ax0 - tx
            ph, pw = ay1 - ay0, ax1 - ax0
            w = win[py0:py0 + ph, px0:px0 + pw]
            acc[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] += det[sy + py0:sy + py0 + ph, sx + px0:sx + px0 + pw] * w[..., None]
            wsum[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] += w
    grain = acc / np.maximum(wsum, 1e-6)[..., None]
    # overlapping random tiles average down: bring the grain back to the source's own strength
    s_src = float(np.std(det[src])) if src.any() else 0.0
    hm = hole[y0:y1, x0:x1]
    s_g = float(np.std(grain[hm])) if hm.any() else 0.0
    if s_g > 1e-3:
        grain *= min(2.5, s_src / s_g)
    out = base.copy()
    out[y0:y1, x0:x1] += grain
    info["grain"] = True
    info["tile"] = t
    return np.clip(out, 0, 255), info


def _donor(img: np.ndarray, hole: np.ndarray, ring: int, search: Optional[Box], reach: int) -> dict:
    """The window whose ring of pixels best matches the ring around ``hole`` and whose inside holds no strong edge
    the surroundings do not have (no boot pasted onto a floor, no crest into a gap). ``search``: a box named by the
    user; the moved hole must lie in it (a few px of overhang allowed). Returns {"off": (dx, dy), "err": rms colour
    error on the ring, "edges": edge excess} or {"why": reason} when nothing qualifies."""
    H, W = hole.shape
    bb = _bbox(hole, ring, W, H)
    if bb is None:
        return {"why": "empty hole"}
    x0, y0, x1, y1 = bb
    tpl = _f(img[y0:y1, x0:x1])
    hm = hole[y0:y1, x0:x1]
    rm = _dilate(hm, ring) & ~hm
    if not rm.any():
        return {"why": "no ring around the hole"}
    hy, hx = np.nonzero(hm)
    hw, hh = int(hx.max() - hx.min() + 1), int(hy.max() - hy.min() + 1)
    tol = 2 + int(0.1 * max(hw, hh))
    if search is None:
        sx0, sy0 = max(0, x0 - reach), max(0, y0 - reach)
        sx1, sy1 = min(W, x1 + reach), min(H, y1 + reach)
    else:
        bx0, by0, bx1, by1 = search
        # every window whose hole part lies in the box (with a small overhang); the ring may hang outside it
        sx0 = max(0, bx0 - tol - int(hx.min()))
        sy0 = max(0, by0 - tol - int(hy.min()))
        sx1 = min(W, bx1 + tol + (x1 - x0) - int(hx.max()) - 1)
        sy1 = min(H, by1 + tol + (y1 - y0) - int(hy.max()) - 1)
    src = _f(img[sy0:sy1, sx0:sx1])
    th, tw = tpl.shape[:2]
    if src.shape[0] < th or src.shape[1] < tw:
        if search is not None:
            return {"why": f"the --from box ({search[2] - search[0]}x{search[3] - search[1]} px) cannot hold the "
                           f"hole ({hw}x{hh} px) with its ring of {ring} px"}
        return {"why": "the search area is smaller than the hole with its ring"}
    # the ring in 8 sectors around the hole's centre; the error is the mean of the best 6: a part of the ring that
    # belongs to another object (an arm beside the hole) does not decide where the donor is
    cy, cx = float(hy.mean()), float(hx.mean())
    gy, gx = np.mgrid[0:hm.shape[0], 0:hm.shape[1]]
    sector = ((np.arctan2(gy - cy, gx - cx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    errs = []
    for k in range(8):
        sm = rm & (sector == k)
        if sm.sum() < 3:
            continue
        msk = np.repeat(sm[..., None].astype(np.float32), 3, axis=2)
        r = cv2.matchTemplate(src, tpl, cv2.TM_SQDIFF, mask=msk)
        errs.append(np.nan_to_num(r, nan=1e12, posinf=1e12) / (3.0 * float(sm.sum())))
    errs = np.sort(np.stack(errs), axis=0)
    keep = max(1, int(round(len(errs) * 0.75)))
    res = errs[:keep].mean(0)
    oy, ox = np.mgrid[0:res.shape[0], 0:res.shape[1]]
    dx = ox + sx0 - x0
    dy = oy + sy0 - y0
    # the moved hole must not overlap the hole itself (mask overlap, not box overlap: a donor beside a diagonal
    # polygon is fine)
    big = _dilate(hole, 1).astype(np.float32)[sy0:sy1, sx0:sx1]
    overlap = cv2.matchTemplate(big, hm.astype(np.float32), cv2.TM_CCORR)
    clash = overlap > 0.5
    # strong edges inside the donor that the hole's surroundings do not have
    E = _edge_energy(img)
    ring_e = float(E[y0:y1, x0:x1][rm].mean())
    inner = cv2.matchTemplate(E[sy0:sy1, sx0:sx1], hm.astype(np.float32), cv2.TM_CCORR) / float(hm.sum())
    excess = np.maximum(0.0, inner - (1.5 * ring_e + 4.0))
    # thin salient strokes (a strand, a wire) hardly move the mean: count strong-edge pixels as well
    S = (E > 12.0).astype(np.float32)
    ring_s = float(S[y0:y1, x0:x1][rm].mean())
    inner_s = cv2.matchTemplate(S[sy0:sy1, sx0:sx1], hm.astype(np.float32), cv2.TM_CCORR) / float(hm.sum())
    excess = excess + 100.0 * np.maximum(0.0, inner_s - (1.5 * ring_s + 0.02))
    # the copy must agree, in its broad colours, with what the surroundings predict for the hole (a smooth fill
    # through its border): a dark boot is no fill for a light floor even when the ring around it matches
    pred = smooth_fill(img, hole, line_pixels(img))[y0:y1, x0:x1]
    sig = float(np.clip(max(hw, hh) / 12.0, 2.0, 8.0))
    low = cv2.GaussianBlur(_f(img)[sy0:sy1, sx0:sx1], (0, 0), sig)
    predb = np.ascontiguousarray(cv2.GaussianBlur(pred, (0, 0), sig))
    hmask = np.repeat(hm[..., None].astype(np.float32), 3, axis=2)
    fit = cv2.matchTemplate(low, predb, cv2.TM_SQDIFF, mask=hmask)
    fit = np.nan_to_num(fit, nan=1e12, posinf=1e12) / (3.0 * float(hm.sum()))
    cost = res + 0.15 * fit + (2.0 * excess) ** 2
    if search is not None:
        bx0, by0, bx1, by1 = search
        hx0, hy0 = x0 + int(hx.min()) + dx, y0 + int(hy.min()) + dy
        inside = (hx0 >= bx0 - tol) & (hy0 >= by0 - tol) & (hx0 + hw <= bx1 + tol) & (hy0 + hh <= by1 + tol)
        if not inside.any():
            return {"why": f"the --from box ({bx1 - bx0}x{by1 - by0} px) cannot hold the hole ({hw}x{hh} px)"}
        if not (inside & ~clash).any():
            if bx1 - bx0 + 2 * tol < 2 * hw and by1 - by0 + 2 * tol < 2 * hh:
                return {"why": f"the --from box ({bx1 - bx0}x{by1 - by0} px) touches the hole ({hw}x{hh} px) and is "
                               "too small to hold it beside it: name a box at least the hole's size next to it"}
            return {"why": "the --from box overlaps the hole: name a box beside it"}
        cost = np.where(inside, cost, np.inf)
    cost = np.where(clash, np.inf, cost)
    # prefer near donors a little: same light, same perspective
    dist = np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2)
    cost = cost * (1.0 + 0.15 * dist / max(1.0, float(reach)))
    if not np.isfinite(cost).any():
        return {"why": "no window around the hole that does not overlap it"}
    k = int(np.argmin(cost))
    iy, ix = divmod(k, cost.shape[1])
    return {"off": (int(ix + sx0 - x0), int(iy + sy0 - y0)), "err": float(np.sqrt(max(res[iy, ix], 0.0))),
            "edges": float(excess[iy, ix]), "fit": float(np.sqrt(max(fit[iy, ix], 0.0)))}


METHODS = ("patch", "smooth", "texture", "telea", "ns")
PATCH_MAX_ERR = 45.0       # rms colour error on the ring above which a copied window would show its seam
PATCH_MAX_FIT = 48.0       # rms error of the copy's broad colours against the smooth fill the surroundings predict
PATCH_MAX_EDGES = 12.0     # edge excess above which the window holds an object the surroundings lack


def paintout(img: np.ndarray, mask: np.ndarray, method: str = "patch", feather: float = 3.0,
             donor: Optional[Box] = None, grow: int = 2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Paint the masked area out of ``img`` from its surroundings. Returns (rgb, alpha, info).

    patch: the best matching nearby window (or the best one in ``donor``) copied in, colour-matched at the seam;
    windows with strong edges the surroundings lack are skipped; if no window matches (a large or busy hole) it
    falls back to texture and says why in info["why"].
    smooth: a membrane through the border colours (line art next to the hole is not a source).
    texture: smooth + the grain of the surroundings or of the ``donor`` box (large areas: floors, walls, sky).
    telea / ns: OpenCV inpainting (fast marching / Navier-Stokes).
    Line art just outside the hole is never painted over. info["seam"]: ``seam_step`` of the result (how much the
    fill stands out from the surface around it, Lab units; above ``SEAM_SHOWS`` it shows)."""
    rgb, a, info = _paintout(img, mask, method, feather, donor, grow, seed)
    if a.any():
        img8 = np.asarray(img, np.uint8)
        res = _f(img8) * (1 - a[..., None]) + rgb * a[..., None]
        res8 = np.clip(res + 0.5, 0, 255).astype(np.uint8)
        hole = _dilate(mask, grow)
        info["seam"] = seam_step(img8, res8, hole)
    return rgb, a, info


SEAM_SHOWS = 12.0          # a colour step (Lab) at the seam above this reads as a patch
# paintout with no --method: an area at most this many px across and (with --grow) at most THIN_MARK_AREA px is a
# thin mark (a highlight in a closed-eye bar, a stray line): the smooth fill. On the chibi sheet's six eye highlights
# (9-11 px across) the seam step was 2.3-6.0 smooth vs 2.5-11.5 patch / texture (ragged, stepped bar edges); a 20 px
# tall logo on a shoe kept patch (smooth bled its outline)
THIN_MARK_PX = 12
THIN_MARK_AREA = 400


def pick_method(mask: np.ndarray, grow: int = 2, donor: bool = False) -> str:
    """The paintout method for an area when none is named: smooth for a thin mark, else patch."""
    if donor:
        return "patch"
    hole = _dilate(np.asarray(mask, bool), grow)
    if not hole.any():
        return "patch"
    m = np.asarray(mask, bool)
    H, W = m.shape
    x0, y0, x1, y1 = _bbox(m, 0, W, H)
    # the mark's width across (without --grow): twice the largest distance to its edge (a rotated bar is thin too)
    d = cv2.distanceTransform(np.pad(m[y0:y1, x0:x1], 1).astype(np.uint8), cv2.DIST_L2, 5)
    across = 2.0 * float(d.max())
    return "smooth" if across <= THIN_MARK_PX and int(hole.sum()) <= THIN_MARK_AREA else "patch"


def edge_seam(before: np.ndarray, after: np.ndarray, mask: np.ndarray, feather: float = 0.0,
              win: int = 48) -> dict:
    """The seam an area edit leaves at the area's edge: for each pixel just inside the faded-in band (``feather`` +
    1..3 px from the edge, where the edit has its full strength) and the nearest pixel outside the area, how much
    the colour step across the band grew (Lab: |after inside - before outside| - |before inside - before outside|,
    clipped at 0). An edge the original already has across the band hides the edit; on a smooth surface (sky, a
    wall) the whole change is the step.

    ``before`` / ``after``: RGB (uint8 0..255 or float 0..1), H x W x 3. Returns {"step": the median over the edge,
    "worst": the median of the worst window (``win`` px), "box": that window (px x0,y0,x1,y1) or None, "n": edge
    pixels measured}."""
    from scipy import ndimage
    mask = np.asarray(mask, bool)
    out = {"step": 0.0, "worst": 0.0, "box": None, "n": 0}
    if not mask.any() or mask.all():
        return out
    H, W = mask.shape
    f = max(0.0, float(feather))
    bb = _bbox(mask, int(f + 8), W, H)
    x0, y0, x1, y1 = bb
    m = mask[y0:y1, x0:x1]
    if m.all():
        return out
    d, (iy, ix) = ndimage.distance_transform_edt(m, return_indices=True)
    dmax = float(d.max())
    lo, hi = min(f + 1.0, max(1.0, dmax - 2.0)), min(f + 3.0, dmax)
    ring = m & (d >= lo) & (d <= hi + 1e-3)
    if ring.sum() < 4:
        return out

    def lab(x):
        x = np.asarray(x)[y0:y1, x0:x1].astype(np.float32)
        if x.max() > 1.5:
            x = x / 255.0
        return cv2.cvtColor(np.ascontiguousarray(np.clip(x, 0, 1)), cv2.COLOR_RGB2LAB)
    lb, la = lab(before), lab(after)
    ys, xs = np.nonzero(ring)
    oy, ox = iy[ys, xs], ix[ys, xs]
    # the outside pixel a little further out (2 px past the edge): the surface the area sits in, not its rim
    vy, vx = oy - ys, ox - xs
    nv = np.maximum(np.hypot(vy, vx), 1e-6)
    oy = np.clip(np.round(oy + 2 * vy / nv), 0, m.shape[0] - 1).astype(int)
    ox = np.clip(np.round(ox + 2 * vx / nv), 0, m.shape[1] - 1).astype(int)
    keep = ~m[oy, ox]
    if keep.sum() < 4:
        return out
    ys, xs, oy, ox = ys[keep], xs[keep], oy[keep], ox[keep]
    grown = np.linalg.norm(la[ys, xs] - lb[oy, ox], axis=-1) - np.linalg.norm(lb[ys, xs] - lb[oy, ox], axis=-1)
    step = np.clip(grown, 0, None)
    out["step"], out["n"] = float(np.median(step)), int(step.size)
    win = max(8, int(win))
    ty, tx = ys // win, xs // win
    key = ty * (m.shape[1] // win + 1) + tx
    best, best_key = -1.0, None
    for k in np.unique(key):
        sel = key == k
        if sel.sum() < max(6, win // 4):
            continue
        v = float(np.median(step[sel]))
        if v > best:
            best, best_key = v, k
    if best_key is not None:
        sel = key == best_key
        sx, sy = xs[sel] + x0, ys[sel] + y0
        pad = int(f + 4)
        out["worst"] = best
        out["box"] = (max(0, int(sx.min()) - pad), max(0, int(sy.min()) - pad), min(W, int(sx.max()) + 1 + pad),
                      min(H, int(sy.max()) + 1 + pad))
    else:
        out["worst"] = out["step"]
    return out


def _paintout(img: np.ndarray, mask: np.ndarray, method: str = "patch", feather: float = 3.0,
              donor: Optional[Box] = None, grow: int = 2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, dict]:
    img = np.asarray(img, np.uint8)
    H, W = mask.shape
    hole = _dilate(mask, grow)
    info: dict = {"method": method}
    if not hole.any():
        return _f(img), np.zeros((H, W), np.float32), info
    bb = _bbox(hole, 1, W, H)
    side = max(bb[2] - bb[0], bb[3] - bb[1])
    lines = line_pixels(img)
    protect = lines & ~hole            # outlines next to the hole stay as they are
    if method != "patch":
        if method == "smooth":
            patch = smooth_fill(img, hole, lines, info)
        elif method == "texture":
            src = None
            if donor is not None:
                src = np.zeros((H, W), bool)
                src[donor[1]:donor[3], donor[0]:donor[2]] = True
            patch, ti = texture_fill(img, hole, src, lines, seed)
            info.update(ti)
        else:
            r = int(np.clip(side / 6, 3, 15))
            patch = _f(cv2.inpaint(img, hole.astype(np.uint8), r,
                                   cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS))
        region = _dilate(hole, int(round(feather)))
        rgb, a = blend_in(img, patch, region, feather, match=False)
        a = np.where(protect, 0.0, a).astype(np.float32)
        return rgb, a, info
    ring = int(np.clip(side * 0.35, 4, 24))
    reach = int(np.clip(side * 4, 48, 400))
    d = _donor(img, hole, ring, donor, reach)
    if donor is not None and d.get("off") is None:
        # the named box cannot serve (too small, overlapping): search around the hole instead and say why
        info["from_why"] = d["why"]
        d = _donor(img, hole, ring, None, reach)
        donor = None
    # a donor box named by the user is trusted (its best window is copied); around the hole a poor match falls back
    poor = donor is None and d.get("off") is not None and (d["err"] > PATCH_MAX_ERR or d["edges"] > PATCH_MAX_EDGES
                                                           or d["fit"] > PATCH_MAX_FIT)
    if d.get("off") is None or poor:
        if d.get("off") is None:
            why = d["why"]
        elif d["fit"] > PATCH_MAX_FIT:
            why = f"the best matching window does not fit the colours around the hole (error {d['fit']:.0f})"
        elif d["edges"] > PATCH_MAX_EDGES:
            why = "the best matching window holds edges the surroundings do not have"
        else:
            why = f"no window matches the surroundings well (colour error {d['err']:.0f})"
        rgb, a, inf2 = _paintout(img, mask, "texture", feather, donor, grow, seed)
        info.update(inf2)
        info["method"] = "texture"
        info["why"] = why
        return rgb, a, info
    dx, dy = d["off"]
    info["donor"] = (dx, dy)
    info["err"] = d["err"]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    patch = cv2.warpAffine(_f(img), M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REFLECT)
    region = _dilate(hole, int(round(feather)) + 1)
    rgb, a = blend_in(img, patch, region, feather, match=True)
    a = np.where(protect & ~hole, np.minimum(a, 0.0), a).astype(np.float32)
    if donor is None:
        res = np.clip(_f(img) * (1 - a[..., None]) + rgb * a[..., None] + 0.5, 0, 255).astype(np.uint8)
        sv = seam_step(img, res, hole)
        if sv > SEAM_SHOWS:
            # the copy stands out at its seam (another object, a lining, a trim came with it): the surface's own
            # fill instead when it sits better
            rgb2, a2, inf2 = _paintout(img, mask, "texture", feather, None, grow, seed)
            res2 = np.clip(_f(img) * (1 - a2[..., None]) + rgb2 * a2[..., None] + 0.5, 0, 255).astype(np.uint8)
            sv2 = seam_step(img, res2, hole)
            if sv2 < sv:
                rgb, a = rgb2, a2
                info = {**inf2, "method": "texture",
                        "why": f"the best matching window stood out at its seam (colour step {sv:.0f} vs {sv2:.0f})"}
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
