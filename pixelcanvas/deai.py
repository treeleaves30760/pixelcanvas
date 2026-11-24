"""Rendering-style retouching of a finished picture (an image model's or anyone's): the operations a retoucher uses
to make a generated anime picture read as drawn and painted by hand, keeping its content.

Every operation is a pure function on an RGB picture (float32 H x W x 3, sRGB 0..1) and an optional region mask
(bool H x W, default the whole picture); it returns the new picture and a short list of what it did.

- cel:      airbrushed gradients (plastic skin, glossy cloth, product-render shoes) become 2-3 flat cel tiers per
            colour area: one lit base, one hue-shifted shadow, and (3 tiers) a soft-edged occlusion band.  Areas are
            found by colour and line art first, so tiers never run across objects; textured areas are left alone.
- simplify: uniform hyper-detail (grime, speckle, fussy cloudlets, melting windows) is removed by edge-preserving
            abstraction (small-feature removal, then mean-shift flattening), stronger away from a focal point; the
            picture's line art is kept.
- reink:    clean, tapered, hue-matched (dark-coloured, never black) lines over the picture's main contours; weight
            grows with the contrast across the contour (silhouettes and overlaps heavy, interior lines light).
- grade:    a restrained grade: large over-saturated areas are pulled toward a calmer palette (small accents keep
            their punch), the darks share one coloured dark, the key light's brightest tones are kept.
- matte:    glossy highlights (bright streaks on smooth areas) are flattened toward their surroundings.

`python -m pixelcanvas.deai in.png out.png --ops "grade; simplify --amount 0.6; cel; reink"` runs a recipe on a
PNG.
"""
from __future__ import annotations

import shlex
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ============================================================================================ helpers


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def _smooth(x, lo: float, hi: float):
    t = np.clip((np.asarray(x, np.float32) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _size(img: np.ndarray) -> float:
    return float(max(img.shape[:2]))


def _mask(img: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is None:
        return np.ones(img.shape[:2], bool)
    return np.asarray(mask, bool)


def _feather(mask: np.ndarray, r: float) -> np.ndarray:
    """A soft version of a mask (a box region does not leave a seam)."""
    m = mask.astype(np.float32)
    if r <= 0.5 or m.all():
        return m
    return np.minimum(m, cv2.GaussianBlur(m, (0, 0), r)) if False else cv2.GaussianBlur(m, (0, 0), r) * m + \
        (1 - m) * 0.0


def _blend(img: np.ndarray, out: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = np.clip(w, 0, 1)[..., None].astype(np.float32)
    return (img * (1 - w) + out * w).astype(np.float32)


def line_mask(img: np.ndarray, strength: float = 9.0, min_len: float = 0.0) -> np.ndarray:
    """The picture's own line art: thin structures darker than both sides (a black-hat on L*); with min_len
    (share of the picture's size) only strokes at least that long (not specks of grime)."""
    L = _lab(img)[..., 0]
    k = max(3, int(round(0.004 * _size(img))) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, se)
    m = bh > strength
    if min_len > 0:
        n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        keep = np.maximum(st[:, 2], st[:, 3]) >= min_len * _size(img)
        keep[0] = False
        m = keep[cc]
    return m


def _masked_blur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of x inside mask m only (normalised convolution)."""
    mf = m.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigma), 1e-4)
    if x.ndim == 3:
        mf = mf[..., None]
        den = den[..., None]
    num = cv2.GaussianBlur(np.ascontiguousarray(x * mf), (0, 0), sigma)
    if num.ndim == 2 and x.ndim == 3:
        num = num[..., None]
    return num / den


def segments(img: np.ndarray, lines: Optional[np.ndarray] = None, detail: float = 1.0) -> np.ndarray:
    """Colour areas: pixels of one object colour, split by hue/chroma changes and by line art, not by shading.
    Labels int32 H x W, 0 = line art / unassigned."""
    from skimage.segmentation import felzenszwalb
    H, W = img.shape[:2]
    lab = _lab(cv2.bilateralFilter(np.ascontiguousarray(img, np.float32), 0, 0.08, 2.0))
    # shading changes L* a lot and hue little: L* counts less than hue/chroma
    feat = np.dstack([lab[..., 0] * 0.35, lab[..., 1], lab[..., 2]]) / 30.0
    seg = felzenszwalb(feat.astype(np.float64), scale=260.0 / detail, sigma=0.8,
                       min_size=int(60 * H * W / 1.5e6) + 20).astype(np.int32) + 1
    if lines is not None:
        seg[lines] = 0
        # an area cut in two by a line is two areas
        out = np.zeros_like(seg)
        nxt = 1
        for lab_id in np.unique(seg):
            if lab_id == 0:
                continue
            m = (seg == lab_id).astype(np.uint8)
            n, cc = cv2.connectedComponents(m, connectivity=4)
            for c in range(1, n):
                out[cc == c] = nxt
                nxt += 1
        seg = out
    return seg


def merge_similar(seg: np.ndarray, lab: np.ndarray, max_ab: float = 5.0, max_dl: float = 30.0,
                  max_step: float = 1.2) -> np.ndarray:
    """Join neighbouring areas of one object colour (same hue and chroma, lit and shaded sides of one form):
    the segmenter splits a shaded form where its L* changes fast."""
    n = int(seg.max()) + 1
    cnt = np.bincount(seg.ravel(), minlength=n).astype(np.float64)
    med = np.zeros((n, 3))
    for c in range(3):
        med[:, c] = np.bincount(seg.ravel(), weights=lab[..., c].ravel().astype(np.float64), minlength=n) /             np.maximum(cnt, 1)
    # the colour step across each shared border: a form's own shading changes gradually, an object edge steps
    lb = cv2.GaussianBlur(lab, (0, 0), 1.0)
    keys = []
    steps = []
    for a_, b_, la, lb_ in ((seg[:, :-1], seg[:, 1:], lb[:, :-1], lb[:, 1:]), (seg[:-1, :], seg[1:, :], lb[:-1, :],
                                                                            lb[1:, :])):
        d = (a_ != b_) & (a_ > 0) & (b_ > 0)
        lo = np.minimum(a_[d], b_[d]).astype(np.int64)
        hi = np.maximum(a_[d], b_[d]).astype(np.int64)
        keys.append(lo * n + hi)
        steps.append(np.sqrt(((la[d] - lb_[d]) ** 2).sum(-1)))
    keys = np.concatenate(keys) if keys else np.zeros(0, np.int64)
    steps = np.concatenate(steps) if steps else np.zeros(0)
    uk, inv = np.unique(keys, return_inverse=True)
    step_mean = np.bincount(inv, weights=steps) / np.maximum(np.bincount(inv), 1)
    pairs = [(int(k // n), int(k % n)) for k, st in zip(uk, step_mean) if st < max_step]
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in sorted(pairs, key=lambda q: np.hypot(*(med[q[0], 1:] - med[q[1], 1:]))):
        dab = float(np.hypot(*(med[i, 1:] - med[j, 1:])))
        if dab < max_ab and abs(med[i, 0] - med[j, 0]) < max_dl:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    roots[0] = 0
    return roots[seg]


def _bboxes(seg: np.ndarray) -> Dict[int, Tuple[slice, slice]]:
    from scipy import ndimage
    objs = ndimage.find_objects(seg)
    return {i + 1: o for i, o in enumerate(objs) if o is not None}


def _shift_hue(a: float, b: float, toward_deg: float, by_deg: float) -> Tuple[float, float]:
    C = float(np.hypot(a, b))
    h = float(np.degrees(np.arctan2(b, a))) % 360
    d = ((toward_deg - h + 180) % 360) - 180
    h2 = h + float(np.clip(d, -by_deg, by_deg))
    return C * np.cos(np.radians(h2)), C * np.sin(np.radians(h2))


# ============================================================================================ cel

def cel(img: np.ndarray, mask: Optional[np.ndarray] = None, tiers: int = 2, amount: float = 1.0,
        shadow_hue: float = 300.0, hue_shift: float = 8.0, smooth_max: float = 0.5, min_frac: float = 0.0006, max_frac: float = 0.06,
        force: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Airbrushed colour areas become flat cel tiers (base + hue-shifted shadow [+ occlusion]).

    An area is "airbrushed" when it is smooth at the finest scale (no texture) yet shaded across: those are
    the plastic-skin, glossy-cloth areas.  Textured areas (concrete, foliage) and tiny areas (eyes, lettering)
    keep their pixels, as does the line art, and so do backdrops running out of the frame and areas over max_frac of the picture (a sky, a wall: a
    painted background keeps its gradients; in a small region: larger than the region).  force=True treats every large area in the mask as airbrushed."""
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    H, W = img.shape[:2]
    S = _size(img)
    lines = line_mask(img)
    lab = _lab(img)
    seg = merge_similar(segments(img, lines), lab)
    L = lab[..., 0]
    fine = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.2))
    medium = np.abs(cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 3.5))
    out = lab.copy()
    wmap = np.zeros((H, W), np.float32)
    min_px = max(60, int(min_frac * H * W))
    # a sky-sized area keeps its gradient; inside a region the agent chose, an area may fill it
    big = max_frac * H * W if (mask is None or m.mean() > 0.25) else max(max_frac * H * W, float(m.sum()))
    sig = max(1.5, 0.004 * S)
    done = 0
    px = 0
    for k, (sy, sx) in _bboxes(seg).items():
        sm = seg[sy, sx] == k
        n = int(sm.sum())
        if n < min_px or (not force and n > big):
            continue
        mm = m[sy, sx]
        if (sm & mm).sum() < 0.9 * n:          # an area cut by the region edge would show a straight seam
            continue
        Lk = L[sy, sx]
        vals = Lk[sm]
        tex = float(np.median(fine[sy, sx][sm]))
        tex_m = float(np.mean(medium[sy, sx][sm]))
        spread = float(np.percentile(vals, 90) - np.percentile(vals, 10))
        # a backdrop running out of the frame (sky, ground, a wall) keeps its painted gradient
        if not force:
            on_frame = int(sm[0, :].sum() * (sy.start == 0) + sm[-1, :].sum() * (sy.stop == H)
                           + sm[:, 0].sum() * (sx.start == 0) + sm[:, -1].sum() * (sx.stop == W))
            if on_frame > 0.6 * np.sqrt(n):
                continue
        # dark cloth keeps its folds: its value steps are drawn structure, not airbrush
        if not force and (tex > smooth_max or tex_m > 4.0 * smooth_max or spread < 6.0
                          or float(np.median(vals)) < 28.0):
            continue
        # the form shading, smoothed inside the area so tier edges are clean shapes (broad shapes on big areas,
        # not every stain)
        sg = float(np.clip(0.06 * np.sqrt(n), sig, 0.02 * S))
        Ls = _masked_blur(Lk, sm, sg)
        v = Ls[sm]
        t = _otsu(v)
        lit = sm & (Ls >= t)
        sh = sm & (Ls < t)
        if lit.sum() < 0.08 * n or sh.sum() < 0.05 * n:
            # one tone dominates: a flat base with no shadow shape
            t = float(np.min(v)) - 1.0
            lit = sm
            sh = np.zeros_like(sm)
        if sh.any() and not _clean_shape(sh, n):
            # the shadow would be a scatter of blotches, not a drawn shape: leave the area as it is
            continue
        abk = lab[sy, sx]
        base = np.median(abk[lit], axis=0)
        base[0] = float(np.percentile(abk[lit][:, 0], 55))
        tone = np.empty(Lk.shape + (3,), np.float32)
        tone[:] = base
        # anti-aliased hard tier edge
        a_sh = cv2.GaussianBlur((Ls < t).astype(np.float32), (0, 0), 0.7) * sm
        if sh.any():
            shade = np.median(abk[sh], axis=0)
            dL = float(np.clip(base[0] - np.percentile(abk[sh][:, 0], 45), 7.0, 30.0))
            sa, sb = _shift_hue(float(shade[1]), float(shade[2]), shadow_hue, hue_shift)
            c_gain = 1.0
            shade_c = np.array([base[0] - dL, sa * c_gain, sb * c_gain], np.float32)
            tone = tone * (1 - a_sh[..., None]) + shade_c * a_sh[..., None]
            if tiers >= 3:
                # occlusion: the darkest part of the shadow that lies along the area's edge, soft-edged
                edge = cv2.distanceTransform(sm.astype(np.uint8), cv2.DIST_L2, 3) < max(3.0, 0.008 * S)
                td = float(np.percentile(abk[sh][:, 0], 30))
                occ = (sh & edge & (Ls < td)).astype(np.float32)
                occ = cv2.GaussianBlur(occ, (0, 0), max(1.0, 0.0025 * S)) * sm
                if occ.max() > 0:
                    oa, ob = _shift_hue(float(shade_c[1]), float(shade_c[2]), shadow_hue, hue_shift * 0.6)
                    occ_c = np.array([shade_c[0] - min(14.0, 0.6 * dL), oa * 1.05, ob * 1.05], np.float32)
                    oc = np.clip(occ * 1.6, 0, 1)[..., None]
                    tone = tone * (1 - oc) + occ_c * oc
        # the area's own colour changes (blush, a print, a tint) stay: only the value is flattened
        ab_det = abk[..., 1:] - _masked_blur(abk[..., 1:].copy(), sm, max(sg, 0.01 * S))
        tone[..., 1:] += 0.8 * ab_det
        ok = sm & mm
        out[sy, sx][ok] = tone[ok]
        wmap[sy, sx][ok] = 1.0
        done += 1
        px += int(ok.sum())
    # soften the outer edge of what changed by one pixel so areas meet without a jagged seam
    w = cv2.GaussianBlur(wmap, (0, 0), 0.7) * wmap * amount
    res = _blend(img, _rgb(out), w)
    res[lines] = img[lines]
    notes = [f"cel: {done} airbrushed colour areas ({100.0 * px / (H * W):.0f}% of the picture) -> "
             f"{tiers} flat tiers with a hue-shifted shadow"]
    return res, notes


def _clean_shape(sh: np.ndarray, n: int) -> bool:
    """A shadow is a drawable shape: few pieces, a compact outline (not many blotches)."""
    k, cc, st, _ = cv2.connectedComponentsWithStats(sh.astype(np.uint8), connectivity=8)
    if k <= 1:
        return True
    big = st[1:, 4] >= 0.02 * n
    if int(big.sum()) > 4:
        return False
    per = float(np.count_nonzero(sh ^ cv2.erode(sh.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)))
    area = float(sh.sum())
    # perimeter against a disc of the same area: a blotchy edge is many times longer
    return per <= 3.5 * 2 * np.sqrt(np.pi * area) * max(1, int(big.sum()))


def _otsu(v: np.ndarray) -> float:
    v = np.asarray(v, np.float32)
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-3:
        return lo
    hist, edges = np.histogram(v, bins=64, range=(lo, hi))
    hist = hist.astype(np.float64)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * c) / np.maximum(w0, 1)
    m1 = (np.sum(hist * c) - np.cumsum(hist * c)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(c[int(np.argmax(between))])


# ============================================================================================ simplify

def focus_weight(shape, focus: Optional[Tuple[float, float]], inner: float = 0.12, outer: float = 0.45,
                 near: float = 0.25) -> np.ndarray:
    """1 far from the focal point, `near` at it (focus in 0..1 x,y); all 1 without a focus."""
    H, W = shape[:2]
    if focus is None:
        return np.ones((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    S = float(max(H, W))
    d = np.hypot(xx - focus[0] * W, yy - focus[1] * H) / S
    return (near + (1 - near) * _smooth(d, inner, outer)).astype(np.float32)


def simplify(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = 0.6,
             focus: Optional[Tuple[float, float]] = None, keep_lines: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Edge-preserving abstraction: small bright/dark features (specks, grime, cloudlets, window clutter) are
    removed by area opening/closing, then texture is flattened by mean-shift; big shapes and line art stay."""
    from skimage.morphology import area_closing, area_opening
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    H, W = img.shape[:2]
    S = _size(img)
    amount = float(np.clip(amount, 0, 1))
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    area = int((0.00004 + 0.0004 * amount ** 2) * H * W)       # 1536x1024: ~60 px .. ~700 px
    lab8 = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    L0 = lab8[..., 0]
    L1 = area_closing(area_opening(L0, area_threshold=area), area_threshold=area)
    changed = np.abs(L1.astype(np.int16) - L0.astype(np.int16)) > 2
    ab = cv2.medianBlur(lab8, 5)
    lab8 = lab8.copy()
    lab8[..., 0] = L1
    lab8[..., 1:][changed] = ab[..., 1:][changed]
    f = cv2.cvtColor(lab8, cv2.COLOR_LAB2RGB)
    sp = max(3, int(round((0.003 + 0.006 * amount) * S)))
    sr = 8 + 22 * amount
    ms = cv2.pyrMeanShiftFiltering(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), sp, sr, maxLevel=1)
    ms = cv2.cvtColor(ms, cv2.COLOR_BGR2RGB)
    # mean-shift leaves stair-stepped region edges: one light edge-preserving pass rounds them
    ms = cv2.bilateralFilter(ms, 0, 12, max(1.0, 0.0012 * S)).astype(np.float32) / 255.0
    w = focus_weight((H, W), focus) * _feather(m, max(1.0, 0.004 * S))
    if keep_lines:
        lines = line_mask(img, 12.0, min_len=0.03)
        lw = cv2.GaussianBlur(lines.astype(np.float32), (0, 0), 0.8)
        w = w * (1 - np.clip(lw * 1.5, 0, 1))
    res = _blend(img, ms, w)
    hf_b = _hf(img, m)
    hf_a = _hf(res, m)
    return res, [f"simplify: small features under {area} px removed and texture flattened (amount {amount:g}"
                 f"{'' if focus is None else ', focus %.0f,%.0f' % (focus[0] * 1000, focus[1] * 1000)}); "
                 f"fine detail {hf_b:.1f} -> {hf_a:.1f}"]


def _hf(img: np.ndarray, m: np.ndarray) -> float:
    L = _lab(img)[..., 0]
    return float(np.mean(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5))[m]))


# ============================================================================================ reink

def contours(img: np.ndarray, min_contrast: float = 20.0, min_len: float = 0.035, max_texture: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    """The picture's main contours: edges of an edge-preserving smoothed copy, long enough to be drawn lines.
    Returns (edge mask, contrast across each edge pixel in L*a*b* units)."""
    S = _size(img)
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    sp = max(3, int(round(0.004 * S)))
    ms = cv2.pyrMeanShiftFiltering(cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), sp, 18, maxLevel=1)
    lab = _lab(cv2.cvtColor(ms, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
    def grad(ch):
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        return gx * gx + gy * gy
    # ~ the step across a sharp edge, in L* and in colour (a*b*)
    gL = np.sqrt(grad(lab[..., 0])) * 2.0
    gab = np.sqrt(grad(lab[..., 1]) + grad(lab[..., 2])) * 2.0
    g = np.sqrt(gL ** 2 + 0.36 * gab ** 2)
    gray = cv2.cvtColor(ms, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(gray, 40, 90) > 0
    e &= g >= min_contrast * 0.5
    # an object edge changes colour or steps far in value; a shading terminator on one colour is not inked
    e &= (gab >= 0.45 * min_contrast) | (gL >= 1.8 * min_contrast)
    # cracks and grime inside a textured surface are not contours to draw
    L0 = _lab(img)[..., 0]
    # (the share of busy pixels around: a lone contour is a thin band, a texture is dense)
    busy = (np.abs(L0 - cv2.GaussianBlur(L0, (0, 0), 1.2)) > 2.5).astype(np.float32)
    tex = cv2.GaussianBlur(busy, (0, 0), max(6.0, 0.008 * S))
    e &= tex < max_texture
    n, cc, stats, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    lmin = min_len * S
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if max(w, h) >= lmin or a >= lmin:
            keep[i] = True
    e = keep[cc] & e
    con = cv2.dilate(g, np.ones((3, 3), np.uint8))
    return e, con


def _endpoint_distance(skel: np.ndarray, cap: float) -> np.ndarray:
    """Per skeleton pixel: the distance along the line to the nearest free end (capped)."""
    from collections import deque
    H, W = skel.shape
    k = np.ones((3, 3), np.float32)
    nb = cv2.filter2D(skel.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT) - skel
    ends = skel & (nb <= 1)
    dist = np.full((H, W), np.inf, np.float32)
    q = deque()
    for y, x in zip(*np.nonzero(ends)):
        dist[y, x] = 0.0
        q.append((y, x))
    capi = float(cap)
    offs = [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414), (0, -1, 1.0), (0, 1, 1.0), (1, -1, 1.414),
            (1, 0, 1.0), (1, 1, 1.414)]
    while q:
        y, x = q.popleft()
        d0 = dist[y, x]
        if d0 >= capi:
            continue
        for dy, dx, c in offs:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and skel[yy, xx] and dist[yy, xx] > d0 + c:
                dist[yy, xx] = d0 + c
                q.append((yy, xx))
    return dist


def reink(img: np.ndarray, mask: Optional[np.ndarray] = None, weight: float = 1.0, amount: float = 0.85,
          min_contrast: float = 20.0, darkness: float = 0.5) -> Tuple[np.ndarray, List[str]]:
    """Clean tapered coloured lines over the main contours (darken blend: an existing darker line stays)."""
    from skimage.morphology import skeletonize
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    H, W = img.shape[:2]
    S = _size(img)
    e, con = contours(img, min_contrast)
    e &= m
    skel = skeletonize(e)
    if not skel.any():
        return img.copy(), ["reink: no contour strong enough to ink"]
    # width: contrast across the edge (silhouettes, overlaps heavy), tapering at free ends
    w0 = max(0.8, 0.0011 * S) * weight
    c = con[skel]
    cw = np.clip((c - min_contrast) / 40.0, 0, 1)
    taper = max(4.0, 0.012 * S)
    de = _endpoint_distance(skel, taper)[skel]
    tw = 0.35 + 0.65 * _smooth(np.minimum(de, taper), 0, taper)
    wid = w0 * (0.7 + 1.1 * cw) * tw
    wmap = np.zeros((H, W), np.float32)
    wmap[skel] = wid
    inv = (~skel).astype(np.uint8)
    dt, lbl = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(skel)
    lut = np.zeros(int(lbl.max()) + 1, np.float32)
    # labels of skeleton pixels: the label image at the skeleton pixel itself
    lut[lbl[ys, xs]] = wmap[ys, xs]
    wnear = lut[lbl]
    alpha = cv2.GaussianBlur(np.clip(wnear / 2.0 - dt + 0.5, 0, 1), (0, 0), 0.6) * amount
    # colour: the darker side's colour, deepened and slightly more saturated (hue kept)
    lab = _lab(img)
    r = max(2, int(round(0.003 * S)))
    Lmin = cv2.erode(lab[..., 0], np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    abl = cv2.GaussianBlur(lab[..., 1:], (0, 0), r)
    ink = np.empty_like(lab)
    ink[..., 0] = np.minimum(Lmin * darkness, 38.0)
    ink[..., 1:] = abl * 1.25
    ink_rgb = _rgb(ink)
    darker = ink[..., 0] < lab[..., 0]
    alpha = alpha * darker * m
    res = _blend(img, ink_rgb, alpha)
    return res, [f"reink: {int(skel.sum())} px of contour inked, width {w0 * 0.7:.1f}-{w0 * 1.8:.1f} px, "
                 f"tapered at {int((_endpoint_distance(skel, 1.0) == 0).sum())} free ends, coloured by the darker side"]


# ============================================================================================ grade

def grade(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = 0.6, knee: float = 22.0,
          dark_tint: bool = True) -> Tuple[np.ndarray, List[str]]:
    """A restrained grade: chroma above a knee is compressed, most in large saturated areas (a sky, a wall), least
    in small accents and in the key light's brightest tones; darks share one coloured dark."""
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    S = _size(img)
    lab = _lab(img)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    # how much an area is a big field of strong colour
    Cbig = cv2.GaussianBlur(C, (0, 0), 0.03 * S)
    field = _smooth(Cbig, knee * 0.8, knee * 1.8)
    excess = np.maximum(C - knee, 0)
    target = knee + excess / (1 + excess / 30.0)               # soft knee
    k = amount * (0.35 + 0.65 * field)
    # a small accent (a colour unlike its surroundings) keeps its punch
    dab = np.hypot(*(lab[..., 1:] - cv2.GaussianBlur(lab[..., 1:], (0, 0), 0.03 * S)).transpose(2, 0, 1))
    k = k * (1 - 0.75 * _smooth(dab, 10.0, 40.0))
    # the key light (the brightest tones) keeps its colour
    k = k * (1 - 0.7 * _smooth(L, 82.0, 96.0))
    C2 = C - (C - target) * k
    s = np.where(C > 1e-3, C2 / np.maximum(C, 1e-3), 1.0).astype(np.float32)
    # desaturate toward the pixel's own grey in RGB: a hue-true move (in Lab a sky blue would drift to violet)
    Y = (img @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    out = _lab(np.clip(Y + (img - Y) * s[..., None], 0, 1))
    if dark_tint:
        mid = (L > 25) & (L < 80)
        env = lab[mid].mean(0) if mid.any() else np.array([50.0, 0.0, 0.0], np.float32)
        eab = env[1:]
        ec = float(np.hypot(*eab))
        dab = (eab / max(ec, 1e-3)) * float(np.clip(0.5 * ec, 3.0, 10.0))
        wd = amount * 0.35 * (1.0 - _smooth(L, 6.0, 32.0))
        out[..., 1] = out[..., 1] * (1 - wd) + dab[0] * wd
        out[..., 2] = out[..., 2] * (1 - wd) + dab[1] * wd
        # a soft toe: the darkest ink is not pure black
        out[..., 0] = out[..., 0] + amount * 3.0 * (1 - _smooth(L, 0.0, 10.0))
    res = _blend(img, _rgb(out), _feather(m, max(1.0, 0.004 * S)))
    cb = float(np.mean(C[m]))
    ca = float(np.mean(np.hypot(*_lab(res)[..., 1:].transpose(2, 0, 1))[m]))
    return res, [f"grade: mean chroma {cb:.1f} -> {ca:.1f} (big saturated fields pulled most, key light kept)"]


# ============================================================================================ matte

def matte(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = 0.7) -> Tuple[np.ndarray, List[str]]:
    """Glossy highlights flattened: tones far brighter than their smooth surroundings (specular streaks on skin,
    lacquered shoes, plastic hair) are pulled back toward the surrounding base, leaving a faint matte sheen."""
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    S = _size(img)
    lab = _lab(img)
    L = lab[..., 0]
    base = cv2.medianBlur(np.clip(L * 2.55, 0, 255).astype(np.uint8), max(15, int(0.02 * S) | 1)).astype(
        np.float32) / 2.55
    over = np.maximum(L - base - 4.0, 0)
    lines = line_mask(img)
    k = amount * _smooth(over, 0.0, 12.0) * m * ~lines
    out = lab.copy()
    out[..., 0] = L - over * 0.65 * k
    # the sheen keeps the surface colour: chroma that the gloss bleached comes back a little
    bab = cv2.GaussianBlur(lab[..., 1:], (0, 0), 0.006 * S)
    out[..., 1:] = lab[..., 1:] * (1 - 0.5 * k[..., None]) + bab * 0.5 * k[..., None]
    res = _rgb(out)
    n = float((k > 0.2).mean())
    return res.astype(np.float32), [f"matte: glossy highlights flattened over {100 * n:.1f}% of the picture"]


# ============================================================================================ recipe / CLI

OPS = {"cel": cel, "simplify": simplify, "reink": reink, "grade": grade, "matte": matte}

def recipe_for(figure: Optional[Tuple[float, ...]] = None, focus: Optional[Tuple[float, float]] = None,
               amount: float = 1.0) -> str:
    """The default recipe: a calmer grade over everything, the background's detail simplified (outside the figures,
    away from the focal point), and the
    figure's glossy highlights, airbrushed gradients and mushy edges turned into a matte, cel-tiered, inked
    drawing.  figure = box (0-1000) of the figures, focus = 0..1 point (the face)."""
    fb = "" if figure is None else " " + ",".join(f"{v:g}" for v in figure)
    fo = "" if focus is None else f" --focus {focus[0] * 1000:g},{focus[1] * 1000:g}"
    k = float(amount)
    return (f"grade --amount {0.6 * k:.2f}; simplify{fb}{' --outside' if fb else ''} --amount "
            f"{min(1.0, 0.45 * k):.2f}{fo}; "
            f"matte{fb} --amount {min(1.0, 0.6 * k):.2f}; cel{fb} --tiers 2 --amount {min(1.0, 0.9 * k):.2f}; "
            f"reink{fb} --amount {min(1.0, 0.7 * k):.2f}")


DEFAULT_RECIPE = recipe_for()


def box_mask(shape, box: Tuple[float, float, float, float]) -> np.ndarray:
    H, W = shape[:2]
    x0, y0, x1, y1 = box
    m = np.zeros((H, W), bool)
    m[int(round(y0 / 1000 * H)):int(round(y1 / 1000 * H)), int(round(x0 / 1000 * W)):int(round(x1 / 1000 * W))] = True
    return m


def parse_op(text: str) -> Tuple[str, Optional[Tuple[float, ...]], dict]:
    """'simplify 0,0,1000,500 --amount 0.6 --focus 300,400' -> (name, box, kwargs)."""
    toks = shlex.split(text)
    if not toks or toks[0] not in OPS:
        raise ValueError(f"unknown op {text!r}; one of {', '.join(OPS)}")
    name, box, kw = toks[0], None, {}
    i = 1
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            key = t[2:].replace("-", "_")
            val = toks[i + 1] if i + 1 < len(toks) and not toks[i + 1].startswith("--") else "true"
            i += 2 if val != "true" or (i + 1 < len(toks) and toks[i + 1] == "true") else 1
            if key == "focus":
                x, y = (float(v) for v in val.split(","))
                kw[key] = (x / 1000.0, y / 1000.0)
            elif val in ("true", "false"):
                kw[key] = val == "true"
            else:
                kw[key] = float(val) if "." in val or key not in ("tiers",) else int(val)
                if key == "tiers":
                    kw[key] = int(float(val))
        else:
            box = tuple(float(v) for v in t.split(","))
            i += 1
    return name, box, kw


def run_recipe(img: np.ndarray, recipe: str, region: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
    """Ops separated by ';', each '<op> [x0,y0,x1,y1] [--outside] --opt v' (--outside: everything but the box);
    every op stays inside `region` when given."""
    notes: List[str] = []
    for part in [p.strip() for p in recipe.split(";") if p.strip()]:
        name, box, kw = parse_op(part)
        outside = bool(kw.pop("outside", False))
        mask = None if box is None else box_mask(img.shape, box)
        if mask is not None and outside:
            mask = ~mask
        if region is not None:
            mask = np.asarray(region, bool) if mask is None else (mask & np.asarray(region, bool))
        img, n = OPS[name](img, mask, **kw)
        notes.extend(n)
    return img, notes


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m pixelcanvas.deai",
                                 description="Retouch a PNG so it reads less like an image model's output.")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--ops", help=f'ops separated by ";", each "<op> [x0,y0,x1,y1] --opt v" '
                                  f'(default the recipe: "{DEFAULT_RECIPE}")')
    ap.add_argument("--figure", help="x0,y0,x1,y1 (0-1000): the figures, for the default recipe")
    ap.add_argument("--focus", help="x,y (0-1000): the focal point, for the default recipe")
    a = ap.parse_args(argv)
    from PIL import Image
    img = np.asarray(Image.open(a.src).convert("RGB"), np.float32) / 255.0
    recipe = a.ops or recipe_for(None if not a.figure else tuple(float(v) for v in a.figure.split(",")),
                                 None if not a.focus else tuple(float(v) / 1000 for v in a.focus.split(",")))
    out, notes = run_recipe(img, recipe)
    Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)).save(a.dst)
    for n in notes:
        print(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
