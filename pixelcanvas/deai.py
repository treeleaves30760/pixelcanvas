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
            grows with the contrast across the contour (silhouettes and overlaps heavy, interior lines light); none
            inside an open mouth, none beside an existing line running the same way (no doubled outline).
- grade:    a restrained grade: large over-saturated areas are pulled toward a calmer palette (small accents keep
            their punch), the darks share one coloured dark, the key light's brightest tones are kept.
- matte:    glossy highlights are lowered toward their own material's level and colour, inside that material only
            (never on the plain ground, never on a light part with its own outline).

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


def open_mouths(img: np.ndarray, lab: Optional[np.ndarray] = None) -> np.ndarray:
    """Open mouths: a pink, red or dark hollow inside a face's skin (a hole in the skin, below the face's top
    third) holding light, nearly colourless teeth. Returns the mouths' mask, its rim (3 px) included."""
    from scipy import ndimage as ndi
    img = np.asarray(img, np.float32)
    lab = _lab(img) if lab is None else lab
    H, W = lab.shape[:2]
    S = _size(img)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a))
    # face skin: light (the mouth's pink inside, darker and redder, is not skin here)
    skin = (L > 72) & (L < 97) & (C > 4) & (C < 24) & (h > -5) & (h < 85)
    k = max(3, int(round(0.004 * S)) | 1)
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = np.zeros((H, W), bool)
    n, cc, st, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    for i in range(1, n):
        x, y, w, hh, area = st[i]
        if area < (0.03 * S) ** 2:
            continue
        sk = cc[y:y + hh, x:x + w] == i
        # a mouth at the jaw line is not wholly enclosed: close the skin first
        cl = cv2.morphologyEx(sk.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k))).astype(bool)
        holes = ndi.binary_fill_holes(cl) & ~sk
        nh, hc, hs, hcen = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
        Lc, ac, Cc = L[y:y + hh, x:x + w], a[y:y + hh, x:x + w], C[y:y + hh, x:x + w]
        for j in range(1, nh):
            ha = hs[j, 4]
            if ha < (0.006 * S) ** 2 or ha > 0.25 * area:
                continue
            if hcen[j][1] < 0.3 * hh:                       # the eyes and brows sit in the face's top third
                continue
            bw, bh = hs[j, 2], hs[j, 3]
            if max(bw, bh) > 3 * min(bw, bh) or ha < 0.2 * bw * bh:    # a gap between fingers is long and thin
                continue
            hm = hc == j
            pink = hm & (ac > 12) & (Lc > 40) & (Lc < 80)
            hollow = pink | hm & (Lc < 35)
            teeth = hm & (Lc > 78) & (Cc < 14)
            if hollow.sum() < 0.3 * ha or pink.sum() < 0.2 * ha or \
                    teeth.sum() < max((0.004 * S) ** 2, 0.03 * ha):
                continue
            o = out[y:y + hh, x:x + w]
            o |= hm
    if out.any():
        out = cv2.dilate(out.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    return out


def _doubling(skel: np.ndarray, lines: np.ndarray, near: float = 4.5, angle: float = 30.0,
              snap: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Skeleton pixels that would double an existing dark line: off it but within ``near`` px of it, running the
    same direction (within ``angle`` degrees). Returns (those pixels, the line pixels the ones within ``snap`` px
    move onto: the existing line is re-inked on its own centre, not beside it)."""
    none = np.zeros_like(skel)
    if not lines.any() or not skel.any():
        return none, none
    dt, lbl = cv2.distanceTransformWithLabels((~lines).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    cand = skel & (dt > 0.5) & (dt <= near)
    if not cand.any():
        return none, none

    def orient(mk):
        f = mk.astype(np.float32)
        gx = cv2.Sobel(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.CV_32F, 0, 1, ksize=3)
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.0)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.0)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.0)
        return 0.5 * np.arctan2(2 * jxy, jxx - jyy)          # the normal's angle (a line's direction + 90)
    os_, ol = orient(skel), orient(lines)
    ys, xs = np.nonzero(lines)
    ly = np.zeros(int(lbl.max()) + 1, np.int64)
    lx = np.zeros_like(ly)
    ly[lbl[ys, xs]] = ys
    lx[lbl[ys, xs]] = xs
    cy, cx = np.nonzero(cand)
    ny, nx = ly[lbl[cy, cx]], lx[lbl[cy, cx]]
    d = np.abs(os_[cy, cx] - ol[ny, nx]) % np.pi
    d = np.minimum(d, np.pi - d)
    out = np.zeros_like(skel)
    par = d < np.radians(angle)
    out[cy[par], cx[par]] = True
    onto = np.zeros_like(skel)
    sn = par & (dt[cy, cx] <= snap)
    onto[ny[sn], nx[sn]] = True
    return out, onto


def reink(img: np.ndarray, mask: Optional[np.ndarray] = None, weight: float = 1.0, amount: float = 0.85,
          min_contrast: float = 20.0, darkness: float = 0.5, keep: Optional[np.ndarray] = None,
          mouths: bool = True) -> Tuple[np.ndarray, List[str]]:
    """Clean tapered coloured lines over the main contours (darken blend: an existing darker line stays). No line
    inside ``keep`` (the original exactly there), inside an open mouth (``open_mouths``: teeth and the hollow keep
    their drawing) with ``mouths``, or beside an existing dark line running the same way (``_doubling``: a second
    parallel line 2-4 px from the face's outline doubles it)."""
    from skimage.morphology import skeletonize
    from .rebuild import dark_lines
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    if keep is not None:
        m = m & ~np.asarray(keep, bool)
    H, W = img.shape[:2]
    S = _size(img)
    lab = _lab(img)
    e, con = contours(img, min_contrast)
    e &= m
    mouth = open_mouths(img, lab) if mouths else np.zeros((H, W), bool)
    e &= ~mouth
    skel = skeletonize(e)
    _, old_lines = dark_lines(lab[..., 0], S)
    dbl, onto = _doubling(skel, old_lines)
    skel = (skel & ~dbl) | (onto & m & ~mouth)
    dbl &= ~cv2.dilate(onto.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # (moved, not skipped)
    # (a piece left too short to be a line by the cuts is no line)
    n_, cc_, st_, _ = cv2.connectedComponentsWithStats(skel.astype(np.uint8), connectivity=8)
    okc = np.zeros(n_, bool)
    okc[1:] = np.maximum(st_[1:, 2], st_[1:, 3]) >= max(4.0, 0.006 * S)
    skel &= okc[cc_]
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
    # (the ground seen through gaps inside the figure, between locks or under an arm, is ground too)
    outside = _plain_ground(img, lab, light_only=True)
    if outside is not None:
        alpha = alpha * ~outside
    alpha = alpha * ~mouth
    res = _blend(img, ink_rgb, alpha)
    res = _absorb_fringe(res, img, skel, lbl, dt, wnear, alpha, m & ~mouth)
    # exactly the original where nothing is drawn (keep, mouths, outside the region)
    still = ~m | mouth
    res[still] = img[still]
    notes = [f"reink: {int(skel.sum())} px of contour inked, width {w0 * 0.7:.1f}-{w0 * 1.8:.1f} px, "
             f"tapered at {int((_endpoint_distance(skel, 1.0) == 0).sum())} free ends, coloured by the darker side"]
    nm = cv2.connectedComponents(mouth.astype(np.uint8))[0] - 1 if mouth.any() else 0
    notes.append(f"reink: {nm} open mouth{'s' if nm != 1 else ''} left uninked ({int(mouth.sum())} px); "
                 f"{int(dbl.sum())} px of contour skipped beside an existing parallel line (no doubled outline)"
                 + (f"; --keep: {int((np.asarray(keep, bool)).sum())} px exactly the original" if keep is not None
                    else ""))
    return res, notes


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

def _plain_ground(img: np.ndarray, lab: np.ndarray, light_only: bool = False) -> Optional[np.ndarray]:
    """The plain ground (rebuild.ground: one colour touching the frame), the large pieces of its colour seen through
    gaps inside the figure, and the light fringe just beside it; None without a plain ground (or, with light_only,
    without a light one, where a grey halo shows)."""
    from .rebuild import ground as _ground
    S = _size(img)
    gr = _ground(img)
    if not gr["found"]:
        return None
    gcl = _lab(np.asarray(gr["colour"], np.float32)[None, None])[0, 0]
    if light_only and gcl[0] < 70.0:
        return None
    dg = np.sqrt(((lab - gcl) ** 2).sum(-1))
    gm = gr["mask"].copy()
    n, cc, st, _ = cv2.connectedComponentsWithStats((dg < 6.0).astype(np.uint8), connectivity=8)
    big = np.zeros(n, bool)
    big[1:] = st[1:, cv2.CC_STAT_AREA] >= (0.01 * S) ** 2
    gm |= big[cc]
    near = cv2.dilate(gm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return gm | (near & (dg < 20.0))


def _blur_fast(x: np.ndarray, sig: float) -> np.ndarray:
    """A Gaussian blur; a wide one on a reduced copy (the same result to within a few per cent, far faster)."""
    f = sig / 3.0
    H, W = x.shape[:2]
    if f < 1.5 or min(H, W) < 4 * f:
        return cv2.GaussianBlur(x, (0, 0), sig)
    sm = cv2.resize(x, (max(1, int(round(W / f))), max(1, int(round(H / f)))), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(sm, (0, 0), sig / f)
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)


def _level(Lc: np.ndarray, abc: np.ndarray, allowed: np.ndarray, want: np.ndarray, sig: float,
           drop: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per pixel of ``want``: the smooth mean L* and a*b* of the ``allowed`` pixels round it that are not more than
    ``drop`` darker than it (a darker material across the part, a line or a black stripe is not its level).
    Returns (L level, a*b* level, weight: how much allowed material there is round it)."""
    lev = np.zeros(Lc.shape, np.float32)
    abl = np.zeros(abc.shape, np.float32)
    wt = np.zeros(Lc.shape, np.float32)
    step = 8.0
    X = np.ascontiguousarray(np.dstack([Lc, abc]), np.float32)
    bins = np.floor(Lc / step).astype(np.int32)
    for j in np.unique(bins[want]):
        iy, ix = np.nonzero(want & (bins == j))
        mf = (allowed & (Lc >= j * step - drop)).astype(np.float32)
        den = _blur_fast(mf, sig)[iy, ix]
        num = _blur_fast(X * mf[..., None], sig)[iy, ix]
        d = np.maximum(den, 1e-4)
        lev[iy, ix] = num[:, 0] / d
        abl[iy, ix] = num[:, 1:] / d[:, None]
        wt[iy, ix] = den
    return lev, abl, wt


def matte_parts(img: np.ndarray, lab: Optional[np.ndarray] = None, size: Optional[float] = None,
                drop: float = 45.0) -> Dict[str, object]:
    """The highlights matte lowers, part by part.

    Parts: the figure (no plain ground) cut by its own dark lines and by colour edges (a red cape, a gold trim and
    grey metal are three parts even where no line runs between them). Inside a part a pixel's level is the smooth
    mean (over ``size`` px, default 2.5% of the picture) of the part's other pixels, leaving out the ones more than
    ``drop`` L* darker (a black stripe, a dark legging); a highlight is a pixel above that level. Left alone (``own``):
    a light shape ringed by a dark outline or by a much darker material (a white clip, a glowing logo, a print), a
    part that is mostly light shapes (a blade), and a light shape with no material of its own round it.

    Returns dict(base: the level per pixel, colour: the level's a*b*, gloss: 0-1 how much a pixel is a highlight,
    parts: the parts looked at, own: the light shapes left alone, ground: the plain ground or None, lines)."""
    from .rebuild import dark_lines
    img = np.asarray(img, np.float32)
    lab = _lab(img) if lab is None else lab
    L = lab[..., 0]
    H, W = L.shape
    S = _size(img)
    # (with the ground seen through gaps: a large piece of the ground's own colour inside the figure, a white clip
    # or a pure-white streak among them, is never written)
    outside = _plain_ground(img, lab)
    fig = np.ones((H, W), bool) if outside is None else ~outside
    _, lines = dark_lines(L, S)
    lines = lines & fig
    # colour edges: a step in a*b* (a bleached highlight on skin steps far less than skin to cape or metal to gold)
    abs_ = cv2.GaussianBlur(lab[..., 1:], (0, 0), 1.0)
    gab = np.zeros((H, W), np.float32)
    for c in range(2):
        gx = cv2.Sobel(abs_[..., c], cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(abs_[..., c], cv2.CV_32F, 0, 1, ksize=3) / 4.0
        gab += gx * gx + gy * gy
    cedge = np.sqrt(gab) > 9.0
    sig = max(2.0, (0.025 * S if size is None else float(size)) / 2.0)
    n, lbl, st, _ = cv2.connectedComponentsWithStats((fig & ~lines & ~cedge).astype(np.uint8), connectivity=4)
    base = L.copy()
    colour = lab[..., 1:].copy()
    gloss = np.zeros((H, W), np.float32)
    parts = np.zeros((H, W), bool)
    own = np.zeros((H, W), bool)
    amin = max(12, int((0.006 * S) ** 2))
    pad = int(3 * sig) + 3
    k3 = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < amin:
            continue
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        pm = lbl[y0:y1, x0:x1] == i
        Lc = L[y0:y1, x0:x1]
        abc = lab[y0:y1, x0:x1, 1:]
        # pass 1: the level from every pixel of the part; pass 2: without the first pass's highlights
        # (a highlight is lighter than most of its part: only those pixels are looked at)
        up = pm & (Lc > np.percentile(Lc[pm], 40))
        if not up.any():
            continue
        Cc = np.hypot(abc[..., 0], abc[..., 1])
        lev, abl, _ = _level(Lc, abc, pm, up, sig, drop)
        # lighter than the part, or bleached (a white sheen on pink skin is only a little lighter)
        lift = (Lc - lev) + 0.6 * np.maximum(np.hypot(abl[..., 0], abl[..., 1]) - Cc, 0)
        cand = up & (lift > 8.0)
        if not cand.any():
            continue
        mat = pm & ~cv2.dilate(cand.astype(np.uint8), k3).astype(bool)
        near = pm & cv2.dilate(cand.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        lev, abl, wt = _level(Lc, abc, mat, near, sig, drop)
        lev = np.where(near, lev, Lc)
        abl = np.where(near[..., None], abl, abc)
        lift = (Lc - lev) + 0.6 * np.maximum(np.hypot(abl[..., 0], abl[..., 1]) - Cc, 0)
        g = _smooth(lift, 2.0, 10.0) * pm * (wt > 0.05)
        # (no bright pinholes left inside a lowered highlight: they would read as specks)
        g = np.maximum(g, cv2.morphologyEx(g.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) * pm
                       * (Lc > lev))
        hl = g > 0.5
        if not hl.any():
            continue
        if hl.sum() > 0.5 * a:                      # mostly light shapes: a light part of its own (a blade)
            own[y0:y1, x0:x1] |= pm
            continue
        # a light shape ringed by an outline or a much darker material is a part of its own (clip, logo, print)
        nb, bl, bst, _ = cv2.connectedComponentsWithStats(hl.astype(np.uint8), connectivity=8)
        ring = cv2.dilate(bl.astype(np.uint16).astype(np.float32), np.ones((5, 5), np.uint8)).astype(np.int32)
        ring[bl > 0] = 0
        dark_ring = np.zeros(nb, np.float64)
        tot = np.bincount(ring.ravel(), minlength=nb).astype(np.float64)
        mL = np.bincount(bl.ravel(), weights=Lc.ravel(), minlength=nb) / np.maximum(bst[:, 4], 1)
        dk = lines[y0:y1, x0:x1] | (Lc < mL[ring] - drop)
        dark_ring = np.bincount(ring.ravel(), weights=dk.ravel().astype(np.float64), minlength=nb)
        sh = dark_ring / np.maximum(tot, 1)
        # (a near-white, colourless shape needs less of its ring outlined: a white trim along a dark shape)
        mC = np.bincount(bl.ravel(), weights=Cc.ravel(), minlength=nb) / np.maximum(bst[:, 4], 1)
        need = np.where((mL > 85.0) & (mC < 20.0), 0.4, 0.85)
        bad = np.zeros(nb, bool)
        bad[1:] = sh[1:] > need[1:]
        ob = bad[bl] & hl
        if ob.any():
            # the shape and its soft rim (its anti-aliased edge, 2 px)
            obd = cv2.dilate(ob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & pm
            own[y0:y1, x0:x1] |= obd
            g = g * ~obd
        base[y0:y1, x0:x1][pm] = np.minimum(lev, Lc)[pm]
        colour[y0:y1, x0:x1][pm] = abl[pm]
        gloss[y0:y1, x0:x1][pm] = g[pm]
        parts[y0:y1, x0:x1] |= pm
    # crumbs: parts too small to have a level of their own (a speck of chrome between two lines) and the pixels on a
    # colour edge take the level of
    # the looked-at material right round them, else they stay bright specks beside a lowered highlight
    small = np.zeros(n, bool)
    small[1:] = st[1:, 4] < amin
    crumb = (small[lbl] | (lbl == 0)) & fig & ~lines & ~own        # (label 0 off the lines: colour-edge pixels)
    # (a near-white crumb against a line is a drawn white trim, the pixel outline of a clip: kept)
    trim = (L > 85.0) & (np.hypot(lab[..., 1], lab[..., 2]) < 20.0) & \
        cv2.dilate(lines.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    own |= crumb & trim
    crumb &= ~trim
    if crumb.any() and parts.any():
        src = parts & (gloss < 0.5)
        mf = src.astype(np.float32)
        den = cv2.GaussianBlur(mf, (0, 0), 3.0)
        lv = cv2.GaussianBlur(np.dstack([base, colour]) * mf[..., None], (0, 0), 3.0) / np.maximum(den, 1e-4)[..., None]
        near = crumb & (den > 0.15)
        lift = (L - lv[..., 0]) + 0.6 * np.maximum(np.hypot(lv[..., 1], lv[..., 2]) -
                                                    np.hypot(lab[..., 1], lab[..., 2]), 0)
        gc = _smooth(lift, 2.0, 10.0) * near
        base = np.where(near, np.minimum(lv[..., 0], L), base)
        colour = np.where(near[..., None], lv[..., 1:], colour)
        gloss = np.maximum(gloss, gc.astype(np.float32))
        parts |= near
    return dict(base=base, colour=colour, gloss=gloss, parts=parts, own=own, ground=outside, lines=lines)


def matte(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = 0.7,
          keep: Optional[np.ndarray] = None, size: Optional[float] = None,
          objects: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Glossy highlights lowered toward their own material: inside each part of the figure (cut by its own dark
    lines and colour edges, ``matte_parts``) a pixel above the part's own level round it (mean over ``size`` px: a
    specular streak on skin, lacquered shoes, a chrome streak on armour) is pulled down toward that level and toward
    the part's own colour, keeping a faint sheen; a per-pixel tone change (no blur: the highlight's edges stay
    crisp). Never written: the plain ground and its fringe, the lines, light parts with their own outline
    (``own``), ``keep``. Kept unless ``objects``: the shine of a glossy object, a highlight on a saturated material
    (glass, a gem, gold, sauce glaze, a tomato: the part's colour C* above ~30) or on a white material (rice, white
    porcelain, cream: the part's level above L* 80 with little colour)."""
    img = np.asarray(img, np.float32)
    m = _mask(img, mask)
    lab = _lab(img)
    L = lab[..., 0]
    mp = matte_parts(img, lab, size)
    over = np.maximum(L - mp["base"] - 4.0, 0)
    k = amount * mp["gloss"] * (m & mp["parts"] & ~mp["lines"])
    if keep is not None:
        k = k * ~np.asarray(keep, bool)
    shine = np.zeros(k.shape, bool)
    if not objects:
        Cm = np.hypot(mp["colour"][..., 0], mp["colour"][..., 1])
        wo = np.maximum(_smooth(Cm, 24.0, 32.0), _smooth(mp["base"], 78.0, 84.0) * (1 - _smooth(Cm, 14.0, 20.0)))
        shine = (k > 0.2) & (wo > 0.5)
        k = k * (1 - wo)
    hl = k > 0.2
    out = lab.copy()
    out[..., 0] = L - over * 0.65 * k
    # toward the part's own colour (the gloss bleached it)
    out[..., 1:] = lab[..., 1:] + (mp["colour"] - lab[..., 1:]) * (0.65 * k)[..., None]
    w = k > 0
    res = img.copy()
    res[w] = _rgb(out)[w]
    notes = [f"matte: highlights lowered over {100 * float(hl.mean()):.1f}% of the picture"]
    if hl.any():
        before = L[hl]
        after = out[..., 0][hl]
        notes.append(f"matte: inside the highlights L* mean {before.mean():.0f} -> {after.mean():.0f}, "
                     f"peak (99th pct) {np.percentile(before, 99):.0f} -> {np.percentile(after, 99):.0f}; "
                     f"their parts' own level {float(np.mean(mp['base'][hl])):.0f}")
    gm = mp["ground"]
    own = mp["own"] & m
    notes.append(f"matte: plain ground {'not found' if gm is None else 'kept exactly'}; "
                 f"{int(own.sum())} px of light parts with their own outline (clips, logos, blades) kept"
                 + ("" if objects else f"; {int(shine.sum())} px of object shine kept (glass, gems, gold, glaze, "
                                       f"rice: --objects lowers it too)"))
    from . import lowdetail
    area = m if gm is None else (m & ~gm)
    notes.extend("matte: " + t for t in lowdetail.dark_end_lines(lowdetail.dark_end(img, res, area),
                                                                 "undo, or matte with a lower --amount"))
    return res, notes


# ============================================================================================ recipe / CLI

from .rebuild import cel  # noqa: E402  (the cel op lives in rebuild.py)

def cel1(img, mask=None, **kw):
    """The voted recipe's cel step: ``rebuild_v1.cel``, the flat-shape rebuild as it was when ``deai --amount 0.5``
    was preferred in blind votes (the ``cel`` command keeps the designed shading since)."""
    from . import rebuild_v1
    kw.pop("flat", None)
    return rebuild_v1.cel(img, mask, **kw)


OPS = {"cel": cel, "cel1": cel1, "simplify": simplify, "reink": reink, "grade": grade, "matte": matte}

def recipe_for(figure: Optional[Tuple[float, ...]] = None, focus: Optional[Tuple[float, float]] = None,
               amount: float = 1.0) -> str:
    """The default recipe: a calmer grade over everything, the background's detail simplified (outside the figures,
    away from the focal point), and the
    figure's glossy highlights, airbrushed gradients and mushy edges turned into a matte, flat-colour (cel), inked
    drawing.  figure = box (0-1000) of the figures, focus = 0..1 point (the face)."""
    fb = "" if figure is None else " " + ",".join(f"{v:g}" for v in figure)
    fo = "" if focus is None else f" --focus {focus[0] * 1000:g},{focus[1] * 1000:g}"
    k = float(amount)
    # simplify at 0.5 x amount: its shapes keep smooth borders and the original's strong edges since the
    # no-stair-step round, which changes less; 0.5 gives deai --amount 0.5 as much change as the voted version
    # (anime-band-19 61% vs 59% of the pixels, kids-book-48 88% vs 89%)
    return (f"grade --amount {0.6 * k:.2f}; simplify{fb}{' --outside' if fb else ''} --amount "
            f"{min(1.0, 0.5 * k):.2f}{fo}; "
            f"matte{fb} --amount {min(1.0, 0.6 * k):.2f}; cel1{fb}{fo} --amount {min(1.0, 0.9 * k):.2f}; "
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
