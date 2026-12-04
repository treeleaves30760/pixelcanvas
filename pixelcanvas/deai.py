"""Rendering-style retouching of a finished picture (an image model's or anyone's): the operations a retoucher uses
to make a generated anime picture read as drawn and painted by hand, keeping its content.

Every operation is a pure function on an RGB picture (float32 H x W x 3, sRGB 0..1) and an optional region mask
(bool H x W, default the whole picture); it returns the new picture and a short list of what it did.

- cel:      the figure rebuilt as flat colour shapes under its own lines (rebuild.py: a plain ground made exactly
            one colour, one palette per material with base / shadow / highlight tiers, a minimum shape size,
            finer near the face).
- simplify: uniform hyper-detail (grime, speckle, fussy cloudlets, melting windows) is repainted as fewer, bigger
            flat shapes with crisp borders (lowdetail.shapes; no blur), stronger away from a focal point; the
            picture's line art and lettering are kept.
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


def simplify(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = 0.4,
             focus: Optional[Tuple[float, float]] = None, keep_lines: bool = True,
             keep_text: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Hand-style simplification: the area is repainted as fewer, bigger flat shapes with crisp borders along its
    own edges (``lowdetail.shapes``): specks and grime join their neighbours, texture of nearly one colour becomes
    one flat shape, the original's smooth gradients (sky, glow) stay; never a blur. Shapes grow with ``amount``
    and shrink toward ``focus``; line art and thin marks (``keep_lines``: strands, lashes, earrings, rain) and
    lettering (``keep_text``) keep the original."""
    from . import lowdetail
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    H, W = img.shape[:2]
    S = _size(img)
    amount = float(np.clip(amount, 0, 1))
    fw = focus_weight((H, W), focus)
    # shape size: 2 px (nothing) .. 2 + 12 px at amount 1 on a 1536 px picture; near the focal point a quarter
    cell = 2.0 + (12.0 * S / 1536.0) * amount * fw
    info: dict = {}
    sh = lowdetail.shapes(img, cell.astype(np.float32), info=info)
    w = _feather(m, max(1.0, 0.004 * S))
    if keep_lines:
        lines = line_mask(img, 12.0, min_len=0.03)
        lw = cv2.GaussianBlur(lines.astype(np.float32), (0, 0), 0.8)
        w = w * (1 - np.clip(lw * 1.5, 0, 1))
        # thin marks (hair strands, lashes, earrings, rain) stay too: shapes would swallow them
        tw = cv2.GaussianBlur(lowdetail.thin_marks(img).astype(np.float32), (0, 0), 0.7)
        w = w * (1 - np.clip(tw * 1.5, 0, 1))
    rows = 0
    if keep_text:
        ti: dict = {}
        tm = lowdetail.text_mask(img, info=ti)
        if tm.any() and (tm & m).any():
            rows = sum(1 for (x0, y0, x1, y1) in ti["boxes"] if m[y0:y1, x0:x1].any())
            w = w * (1 - np.clip(cv2.GaussianBlur(tm.astype(np.float32), (0, 0), 2.0) * 2, 0, 1))
    res = _blend(img, sh, w)
    hf_b = _hf(img, m)
    hf_a = _hf(res, m)
    return res, [f"simplify: texture and specks repainted as flat shapes with crisp borders (amount {amount:g}"
                 f"{'' if focus is None else ', focus %.0f,%.0f' % (focus[0] * 1000, focus[1] * 1000)}"
                 f"{', %d row(s) of lettering kept' % rows if rows else ''}); fine detail {hf_b:.1f} -> {hf_a:.1f}"]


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
    # shading inside one material (a highlight or shadow shape on a blouse) is no object edge: drop edges whose two
    # sides share a hue family, unless the picture already draws a dark line there
    e &= ~_shading_edges(img, lab, e, min_contrast)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = (np.maximum(stats[1:, 2], stats[1:, 3]) >= lmin) | (stats[1:, 4] >= lmin)
    e = keep[cc] & e
    con = cv2.dilate(g, np.ones((3, 3), np.uint8))
    return e, con


def _sample(x: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinear samples of an image at float pixel positions."""
    n = len(xs)
    cols = 1024
    rows = max(1, -(-n // cols))
    mx = np.zeros(rows * cols, np.float32)
    my = np.zeros(rows * cols, np.float32)
    mx[:n] = xs
    my[:n] = ys
    out = cv2.remap(np.ascontiguousarray(x, np.float32), mx.reshape(rows, cols), my.reshape(rows, cols),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape((rows * cols,) + x.shape[2:])[:n]


def _form_hats(L: np.ndarray, size: float) -> Tuple[np.ndarray, np.ndarray]:
    """White and black top-hats of L* with a disc of `size` px (on a reduced copy: form scale, not detail)."""
    H, W = L.shape
    f = max(1.0, size / 24.0)
    small = cv2.resize(np.ascontiguousarray(L, np.float32), (max(1, int(round(W / f))), max(1, int(round(H / f)))),
                       interpolation=cv2.INTER_AREA)
    k = max(3, int(round(size / f)) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    th = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, se)
    bh = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, se)
    return (cv2.resize(th, (W, H), interpolation=cv2.INTER_LINEAR),
            cv2.resize(bh, (W, H), interpolation=cv2.INTER_LINEAR))


def _shading_edges(img: np.ndarray, lab: np.ndarray, e: np.ndarray, min_contrast: float) -> np.ndarray:
    """Edge pixels that are a shading change inside one material: the two sides keep one hue family (a lighter
    or darker tone of the same colour, or a washed-out highlight on it) and no dark line art runs along them.

    A side pair is one material when the hue barely turns (the chroma perpendicular to the darker side's hue is
    small) and either both sides are coloured with similar chroma (a shadow shape) or the lighter side is a
    limited lighter shape inside the darker one (a highlight: a white top-hat at the picture's form scale)."""
    S = _size(img)
    ys, xs = np.nonzero(e)
    drop = np.zeros(e.shape, bool)
    if len(ys) == 0:
        return drop
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.5)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    nx, ny = gx[ys, xs], gy[ys, xs]
    nn = np.maximum(np.hypot(nx, ny), 1e-6)
    nx, ny = nx / nn, ny / nn
    r = max(2.5, 0.002 * S)
    pa = _sample(lab, xs + nx * r, ys + ny * r)                # the lighter side (up the L* gradient)
    pb = _sample(lab, xs - nx * r, ys - ny * r)                # the darker side
    Ca, Cb = np.hypot(pa[:, 1], pa[:, 2]), np.hypot(pb[:, 1], pb[:, 2])
    turn = np.abs(pa[:, 1] * pb[:, 2] - pa[:, 2] * pb[:, 1]) / np.maximum(np.maximum(Ca, Cb), 1.0)
    one_hue = turn < max(5.0, 0.3 * min_contrast)
    toned = (np.minimum(Ca, Cb) >= 6.0) & (np.abs(Ca - Cb) <= 0.5 * np.maximum(Ca, Cb) + 2.0)
    # a highlight: the lighter side is a lighter shape narrower than the form scale, and less saturated
    th, bhat = _form_hats(lab[..., 0], 0.12 * S)
    th_a = _sample(th, xs + nx * r, ys + ny * r)
    bh_b = _sample(bhat, xs - nx * r, ys - ny * r)
    # (a washed-out highlight needs a coloured material under it: a light object on a grey ground is no highlight)
    blob = (th_a > 0.4 * min_contrast) & (Ca <= Cb + 3.0) & (Cb >= 8.0) | (bh_b > 0.4 * min_contrast) & toned
    inked = cv2.dilate(line_mask(img).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)[ys, xs]
    shading = one_hue & (toned | blob) & ~inked
    drop[ys[shading], xs[shading]] = True
    return drop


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


def _absorb_fringe(res: np.ndarray, img: np.ndarray, skel: np.ndarray, lbl: np.ndarray, dt: np.ndarray,
                   wnear: np.ndarray, alpha: np.ndarray, m: np.ndarray) -> np.ndarray:
    """The old anti-aliased fringe (a light rim) left just beside a new line takes the colour beyond it: no pixel
    next to the line stays lighter than both the line and the colour on its side."""
    ys, xs = np.nonzero(skel)
    ly = np.zeros(int(lbl.max()) + 1, np.float32)
    lx = np.zeros_like(ly)
    ly[lbl[ys, xs]] = ys
    lx[lbl[ys, xs]] = xs
    half = wnear / 2.0
    band = m & (dt >= np.maximum(half - 0.5, 0.5)) & (dt <= half + 3.5)
    by, bx = np.nonzero(band)
    if len(by) == 0:
        return res
    sy, sx = ly[lbl[by, bx]], lx[lbl[by, bx]]
    on = alpha[sy.astype(int), sx.astype(int)] > 0.3            # only beside a line actually drawn
    by, bx, sy, sx = by[on], bx[on], sy[on], sx[on]
    if len(by) == 0:
        return res
    d = np.maximum(dt[by, bx], 1e-3)
    reach = (half[by, bx] + 5.0) / d
    fy, fx = sy + (by - sy) * reach, sx + (bx - sx) * reach
    far = _sample(img, fx.astype(np.float32), fy.astype(np.float32))
    lab_far = _lab(far[None])[0]
    lab_px = _lab(res[by, bx][None])[0]
    lab_line = _lab(res[sy.astype(int), sx.astype(int)][None])[0]
    ref = np.maximum(lab_far[:, 0], lab_line[:, 0])
    mix = np.zeros(res.shape[:2], np.float32)
    mix[by, bx] = np.clip((lab_px[:, 0] - ref - 0.5) / 2.0, 0, 1)
    farimg = np.zeros_like(res)
    farimg[by, bx] = far
    # one even fringe colour along the line (no mottled rim): smooth the far colour along the band
    got = mix > 0
    if not got.any():
        return res
    farimg = _masked_blur(farimg, got, 1.5)
    mix = np.maximum(mix, cv2.GaussianBlur(mix, (0, 0), 0.8) * got)
    return _blend(res, farimg, mix * got)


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
    # on a light plain ground the silhouette line sits on the figure: no ink on the ground or on the light fringe beside
    # it (a grey halo outside the outline)
    from .rebuild import ground as _ground
    gr = _ground(img)
    gcl = _lab(np.asarray(gr["colour"], np.float32)[None, None])[0, 0] if gr["found"] else None
    if gcl is not None and gcl[0] >= 70.0:                  # a light ground, where a grey halo shows
        dg = np.sqrt(((lab - gcl) ** 2).sum(-1))
        # the ground seen through gaps inside the figure (between locks, under an arm) is ground too: large
        # pieces of the ground's own colour
        gm = gr["mask"].copy()
        n, cc, st, _ = cv2.connectedComponentsWithStats((dg < 6.0).astype(np.uint8), connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = st[1:, cv2.CC_STAT_AREA] >= (0.01 * S) ** 2
        gm |= big[cc]
        near = cv2.dilate(gm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        outside = gm | (near & (dg < 20.0))
        alpha = alpha * ~outside
    res = _blend(img, ink_rgb, alpha)
    res = _absorb_fringe(res, img, skel, lbl, dt, wnear, alpha, m)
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

from .rebuild import cel  # noqa: E402  (the cel op lives in rebuild.py)

OPS = {"cel": cel, "simplify": simplify, "reink": reink, "grade": grade, "matte": matte}

def recipe_for(figure: Optional[Tuple[float, ...]] = None, focus: Optional[Tuple[float, float]] = None,
               amount: float = 1.0) -> str:
    """The default recipe: a calmer grade over everything, the background's detail simplified (outside the figures,
    away from the focal point), and the
    figure's glossy highlights, airbrushed gradients and mushy edges turned into a matte, flat-colour (cel), inked
    drawing.  figure = box (0-1000) of the figures, focus = 0..1 point (the face)."""
    fb = "" if figure is None else " " + ",".join(f"{v:g}" for v in figure)
    fo = "" if focus is None else f" --focus {focus[0] * 1000:g},{focus[1] * 1000:g}"
    k = float(amount)
    return (f"grade --amount {0.6 * k:.2f}; simplify{fb}{' --outside' if fb else ''} --amount "
            f"{min(1.0, 0.35 * k):.2f}{fo}; "
            f"matte{fb} --amount {min(1.0, 0.6 * k):.2f}; cel{fb}{fo} --amount {min(1.0, 0.9 * k):.2f}; "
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
                kw[key] = float(val)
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
