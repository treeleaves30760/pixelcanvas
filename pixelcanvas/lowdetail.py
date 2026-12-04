"""Lowering detail without blur (pure functions; no disk, no ML).

A person who simplifies a picture by hand paints fewer, bigger shapes, each one flat, with a crisp border where the
picture had an edge: flat cel shapes in a line-art picture, broad brush marks in a painted one. A soft gradient
where the picture had texture or structure reads as out of focus. ``shapes`` does the former:

- the picture is cut into small shapes along its own colour edges (Felzenszwalb on an edge-preserving smoothed
  copy);
- specks smaller than the shape size join their nearest neighbour (grime and fussy bits go);
- neighbouring shapes of nearly one colour are joined, the more the larger ``cell`` (a map: bigger shapes where
  detail falls further); a few rounds of nearest-neighbour joins, a shape that drifts from its group's colour stays
  apart, so a slope never becomes one shape;
- each shape is filled with the picture's mean colour over it: flat, the colour and light of the original;
- a shape the original paints as a smooth gradient or a flat area (sky, glow, bloom) keeps the original pixels:
  there is no detail to remove and flat fills would band it;
- the borders are smoothed (each pixel snaps to the neighbouring shape colour nearest a blur of the fill: smooth
  outlines, no stair steps, no slivers, every shape still flat) and anti-aliased over 1-2 px.

``text_mask`` finds lettering (high-contrast thin strokes of even width, several of one size in a row or a column)
so the callers keep it at full detail. ``mush`` measures what a change did to an area with ``detail_measure``'s
classes (flat / smoothly graded / textured / edge) and says when it turned structure into soft gradient.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

# ------------------------------------------------------------------------------------------------ shapes


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def _region_means(lab_id: np.ndarray, x: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    flat = lab_id.ravel()
    cnt = np.bincount(flat, minlength=n).astype(np.float64)
    mean = np.stack([np.bincount(flat, weights=x[..., c].ravel().astype(np.float64), minlength=n)
                     for c in range(x.shape[-1])], -1) / np.maximum(cnt, 1)[:, None]
    return mean, cnt


def _pairs(lab_id: np.ndarray, n: int) -> np.ndarray:
    """Unique adjacent label pairs (lo, hi) as int64 keys lo * n + hi."""
    keys = []
    for a, b in ((lab_id[:, :-1], lab_id[:, 1:]), (lab_id[:-1, :], lab_id[1:, :])):
        d = a != b
        lo = np.minimum(a[d], b[d]).astype(np.int64)
        hi = np.maximum(a[d], b[d]).astype(np.int64)
        keys.append(lo * n + hi)
    return np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)


def merge(lab_id: np.ndarray, lab: np.ndarray, limit: np.ndarray, rounds: int = 4) -> np.ndarray:
    """Join neighbouring shapes whose mean Lab colours differ by less than ``limit`` ([H,W] Lab units; per pair the
    smaller of the two shapes' values). Each round every shape joins its nearest neighbour within the limit; a
    shape whose colour then lies more than the limit from its group's new mean stays on its own, so a slope never
    collapses into one shape through a chain of small steps."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for _ in range(rounds):
        n = int(lab_id.max()) + 1
        mean, cnt = _region_means(lab_id, lab, n)
        lim = _region_means(lab_id, limit[..., None], n)[0][:, 0]
        keys = _pairs(lab_id, n)
        if not len(keys):
            break
        a, b = keys // n, keys % n
        d = np.sqrt(((mean[a] - mean[b]) ** 2).sum(-1))
        ok = d < np.minimum(lim[a], lim[b])
        if not ok.any():
            break
        a, b, d = a[ok], b[ok], d[ok]
        # each shape's nearest neighbour within the limit
        aa, bb, dd = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([d, d])
        o = np.lexsort((dd, aa))
        first = np.ones(len(o), bool)
        first[1:] = aa[o][1:] != aa[o][:-1]
        src, dst = aa[o][first], bb[o][first]
        g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
        _, comp = connected_components(g, directed=True, connection="weak")
        cmean, ccnt = _region_means(comp[lab_id], lab, int(comp.max()) + 1)
        far = np.sqrt(((mean - cmean[comp]) ** 2).sum(-1)) > lim
        solo = (ccnt[comp] <= 0) | far
        new = np.where(solo, comp.max() + 1 + np.arange(n), comp)
        if len(np.unique(new)) == n:
            break
        lab_id = new[lab_id]
        _, inv = np.unique(lab_id, return_inverse=True)
        lab_id = inv.reshape(lab_id.shape).astype(np.int32)
    _, inv = np.unique(lab_id, return_inverse=True)
    return inv.reshape(lab_id.shape).astype(np.int32)


def absorb_small(lab_id: np.ndarray, lab: np.ndarray, min_px: np.ndarray, rounds: int = 3,
                 max_step: float = 20.0) -> np.ndarray:
    """Shapes smaller than ``min_px`` ([H,W] px, read as each shape's mean) join the neighbour nearest in colour
    when it is within ``max_step`` Lab units: specks, grime and fussy bits go; a small mark that stands out
    strongly (an eye highlight, a glint, an earring) stays, and bigger shapes are untouched."""
    for _ in range(rounds):
        n = int(lab_id.max()) + 1
        mean, cnt = _region_means(lab_id, lab, n)
        lim = _region_means(lab_id, min_px[..., None], n)[0][:, 0]
        small = cnt < lim
        if not small.any():
            break
        keys = _pairs(lab_id, n)
        if not len(keys):
            break
        a, b = keys // n, keys % n
        d = np.sqrt(((mean[a] - mean[b]) ** 2).sum(-1))
        aa, bb, dd = np.concatenate([a, b]), np.concatenate([b, a]), np.concatenate([d, d])
        sel = small[aa] & (dd < max_step)
        aa, bb, dd = aa[sel], bb[sel], dd[sel]
        if not len(aa):
            break
        o = np.lexsort((dd, aa))
        first = np.ones(len(o), bool)
        first[1:] = aa[o][1:] != aa[o][:-1]
        src, dst = aa[o][first], bb[o][first]
        parent = np.arange(n)
        # a small shape joins its nearest neighbour; two small shapes pointing at each other join once
        keep = ~(small[dst] & (dst < src) & np.isin(dst, src))
        parent[src[keep]] = dst[keep]
        for _ in range(4):
            parent = parent[parent]
        lab_id = parent[lab_id]
        _, inv = np.unique(lab_id, return_inverse=True)
        lab_id = inv.reshape(lab_id.shape).astype(np.int32)
    return lab_id


def smooth_borders(flat: np.ndarray, sigma: float = 1.0, aa: float = 0.45, passes: int = 2) -> np.ndarray:
    """Smooth, crisp borders for a picture of flat shapes (float RGB): each pixel takes the colour of the 3x3
    neighbour closest to a Gaussian blur (``sigma``) of the picture, so a border follows the blurred outline (no
    stair steps, no one-pixel slivers) while every shape stays one flat colour and thin shapes stay; then a
    1-2 px anti-alias (``aa``)."""
    out = np.ascontiguousarray(flat, np.float32)
    H, W = out.shape[:2]
    for _ in range(passes):
        b = cv2.GaussianBlur(out, (0, 0), sigma)
        pad = cv2.copyMakeBorder(out, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        best = out.copy()
        bd = ((out - b) ** 2).sum(-1)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == 1 and dx == 1:
                    continue
                c = pad[dy:dy + H, dx:dx + W]
                d = ((c - b) ** 2).sum(-1)
                m = d < bd
                best[m] = c[m]
                bd = np.minimum(bd, d)
        out = best
    return cv2.GaussianBlur(out, (0, 0), aa) if aa > 0 else out


def _disk_shifts(r: int) -> List[Tuple[int, int]]:
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r + r]


def smooth_outlines(flat: np.ndarray, sigma: np.ndarray, passes: int = 2) -> np.ndarray:
    """Smooth outlines for a picture of flat shapes (float RGB): near a border each pixel takes the colour, among the
    shapes within ~1.5 ``sigma`` px, closest to a Gaussian blur (``sigma``, a number or a [H,W] map) of the picture:
    between two shapes that is the shape covering most of a ``sigma`` disc around the pixel, so a stair-stepped or
    ragged border becomes a smooth curve at that scale while every shape stays one flat colour."""
    out = np.ascontiguousarray(flat, np.float32)
    H, W = out.shape[:2]
    sig = np.broadcast_to(np.asarray(sigma, np.float32), (H, W))
    levels = sorted(set(float(v) for v in np.unique(np.round(sig * 2) / 2) if v >= 0.5))
    for _ in range(passes):
        edge = np.zeros((H, W), bool)
        edge[:, 1:] |= np.any(out[:, 1:] != out[:, :-1], -1)
        edge[:, :-1] |= np.any(out[:, 1:] != out[:, :-1], -1)
        edge[1:] |= np.any(out[1:] != out[:-1], -1)
        edge[:-1] |= np.any(out[1:] != out[:-1], -1)
        if not edge.any():
            break
        new = out.copy()
        for s in levels:
            r = max(1, int(np.ceil(1.5 * s)))
            sel = (np.abs(np.round(sig * 2) / 2 - s) < 1e-3)
            band = cv2.dilate(edge.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
            ys, xs = np.nonzero(band & sel)
            if not len(ys):
                continue
            b = cv2.GaussianBlur(out, (0, 0), s)[ys, xs]
            pad = cv2.copyMakeBorder(out, r, r, r, r, cv2.BORDER_REPLICATE)
            best = out[ys, xs].copy()
            bd = ((best - b) ** 2).sum(-1)
            for dy, dx in _disk_shifts(r):
                c = pad[ys + r + dy, xs + r + dx]
                d = ((c - b) ** 2).sum(-1)
                m = d < bd - 1e-9
                best[m] = c[m]
                bd = np.minimum(bd, d)
            new[ys, xs] = best
        out = new
    return out


def border_aa(flat: np.ndarray, aa: float = 0.6) -> np.ndarray:
    """A 1-2 px anti-alias on the borders of a picture of flat shapes (the inside of every shape stays flat)."""
    out = np.ascontiguousarray(flat, np.float32)
    edge = np.zeros(out.shape[:2], bool)
    edge[:, 1:] |= np.any(np.abs(out[:, 1:] - out[:, :-1]) > 1e-4, -1)
    edge[:, :-1] |= np.any(np.abs(out[:, 1:] - out[:, :-1]) > 1e-4, -1)
    edge[1:] |= np.any(np.abs(out[1:] - out[:-1]) > 1e-4, -1)
    edge[:-1] |= np.any(np.abs(out[1:] - out[:-1]) > 1e-4, -1)
    b = cv2.GaussianBlur(out, (0, 0), aa)
    return np.where(edge[..., None], b, out)


def _keep_strong_edges(flat: np.ndarray, img: np.ndarray, lab: np.ndarray, step: float = 18.0) -> np.ndarray:
    """Where a border of the flat picture lies on a strong edge of the original (an L*a*b* step over ``step`` across
    2 px), the original's own anti-aliased edge (a 3 px band) replaces the filled border: object outlines stay as
    smooth as the original drew them."""
    g = np.zeros(flat.shape[:2], np.float32)
    for c, wgt in ((0, 1.0), (1, 0.6), (2, 0.6)):
        ch = np.ascontiguousarray(lab[..., c])
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        g += wgt * (gx * gx + gy * gy)
    strong = np.sqrt(g) > step
    fl = _lab(flat)
    fg = np.zeros(flat.shape[:2], np.float32)
    for c in range(3):
        ch = np.ascontiguousarray(fl[..., c])
        fg += cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3) ** 2
    border = fg > 1.0
    m = cv2.dilate((strong & border).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), 0.7)
    return flat * (1 - m[..., None]) + img * m[..., None]


def smooth_map(rgb: np.ndarray, resid: float = 2.0) -> np.ndarray:
    """bool [H,W]: where the picture is a smooth gradient or flat (sky, glow, skin shading): the residual of a
    7x7 plane fit (``detail_measure``'s graded test) below ``resid`` Lab units, away from Canny edges. Flat fills
    would band these; they keep the original."""
    from skimage import feature as skfeature
    lab = _lab(rgb)
    xs = np.arange(-3, 4, dtype=np.float32)
    kx = np.tile(xs[None, :], (7, 1)) / (7 * 28.0)
    ky = kx.T.copy()
    res = np.zeros(lab.shape[:2], np.float32)
    for c in range(3):
        ch = np.ascontiguousarray(lab[..., c])
        m1 = cv2.boxFilter(ch, -1, (7, 7))
        m2 = cv2.boxFilter(ch * ch, -1, (7, 7))
        sx = cv2.filter2D(ch, -1, kx, borderType=cv2.BORDER_REFLECT)
        sy = cv2.filter2D(ch, -1, ky, borderType=cv2.BORDER_REFLECT)
        res += np.maximum(np.maximum(m2 - m1 * m1, 0) - 4.0 * (sx * sx + sy * sy), 0)
    edges = skfeature.canny(lab[..., 0] / 100.0, sigma=1.0, low_threshold=0.025, high_threshold=0.06)
    near = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return (np.sqrt(res) < resid) & ~near


def thin_marks(rgb: np.ndarray, step: float = 12.0, min_len: int = 6) -> np.ndarray:
    """bool [H,W]: thin marks (at most ~4 px across) that stand ``step`` L* units off their surroundings, darker or
    lighter, at least ``min_len`` px long: hair strands, lashes, earrings, rain streaks, glints. Flat shapes would
    swallow them; they keep the original."""
    L = _lab(rgb)[..., 0]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = np.maximum(cv2.morphologyEx(L, cv2.MORPH_TOPHAT, k), cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k))
    n, cc, st, _ = cv2.connectedComponentsWithStats((th > step).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, 2], st[1:, 3]) >= min_len
    return keep[cc]


def shapes(img: np.ndarray, cell: np.ndarray, join: float = 6.0, keep_smooth: bool = True,
           feather: float = 1.5, seed_scale: float = 30.0, rounds: int = 4, speck: float = 1.0,
           smooth_resid: float = 2.0, info: Optional[dict] = None) -> np.ndarray:
    """``img`` (float RGB 0..1 [H,W,3]) repainted as flat shapes; ``cell`` (px, a [H,W] map or a number; < 2 px
    leaves the picture as it is) sets how far: neighbouring shapes closer in Lab colour than ``join`` * (cell - 2) / 6
    join, and shapes under ``speck`` * (cell - 2)^2 px are absorbed by their nearest neighbour.
    ``keep_smooth``: shapes the picture paints as a smooth gradient keep its pixels, faded over ``feather`` px.
    ``info`` gets ``shapes`` (count) and ``kept_smooth`` (share of the picture)."""
    img = np.ascontiguousarray(np.asarray(img, np.float32)[..., :3])
    H, W = img.shape[:2]
    cell = np.broadcast_to(np.asarray(cell, np.float32), (H, W)).astype(np.float32)
    act = cell >= 2.0
    if not act.any():
        if info is not None:
            info.update(shapes=0, kept_smooth=0.0)
        return img.copy()
    cell = np.maximum(cell, 2.0)
    lab = _lab(img)
    pre_rgb = cv2.bilateralFilter(img, 0, 0.06, 1.5)            # noise is not an edge
    # small shapes along the picture's own edges (Felzenszwalb on an edge-preserving smoothed copy), then
    # neighbours of nearly one colour join: shapes grow where colour is even and stop at every edge, so a strong
    # edge (a tower against the sky, a lit plane against a shadow, a pole) stays a border
    from skimage.segmentation import felzenszwalb
    lab_id = felzenszwalb(pre_rgb.astype(np.float64), scale=seed_scale, sigma=0.5,
                          min_size=int(max(4, seed_scale / 5))).astype(np.int32)
    limit = (join * np.clip((cell - 2.0) / 6.0, 0.0, 2.5)).astype(np.float32)
    lab_id = merge(lab_id, lab, limit, rounds=rounds)
    lab_id = absorb_small(lab_id, lab, (speck * np.maximum(cell - 2.0, 0.0) ** 2).astype(np.float32))
    n = int(lab_id.max()) + 1
    mean, cnt = _region_means(lab_id, img, n)
    flat = mean.astype(np.float32)[lab_id]
    # smooth outlines at the scale of the shapes (no stair steps at any picture size), anti-aliased; where the
    # original has a clean strong edge on a shape border, its own anti-aliased edge is used
    flat = smooth_outlines(flat, np.clip(0.3 * cell, 1.0, 3.0))
    flat = border_aa(flat, 0.6)
    flat = _keep_strong_edges(flat, img, lab)
    kept = 0.0
    if keep_smooth:
        sm = smooth_map(img, smooth_resid)
        share = _region_means(lab_id, sm[..., None].astype(np.float32), n)[0][:, 0]
        # a smooth shape keeps the original where the original itself is smooth (an absorbed speck does not)
        keep = ((share > 0.5)[lab_id] & sm).astype(np.float32)
        if feather > 0:
            keep = cv2.GaussianBlur(keep, (0, 0), feather)
        flat = flat * (1 - keep[..., None]) + img * keep[..., None]
        kept = float((keep > 0.5)[act].mean())
    out = np.where(act[..., None], flat, img)
    if info is not None:
        info.update(shapes=n, kept_smooth=kept)
    return np.clip(out, 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ lettering

def _glyphs(L8: np.ndarray, short: int, min_con: float = 45.0, delta: int = 5) -> List[Tuple[int, int, int, int, float, float]]:
    """Glyph-like MSER regions of the L* channel (uint8): (x, y, w, h, stroke width, contrast) of thin high-contrast shapes of
    even stroke width (letters, digits, kana and kanji strokes), both dark on light and light on dark."""
    H, W = L8.shape
    hmin, hmax = 7, max(12, int(0.25 * short))
    ms = cv2.MSER_create(delta, 20, int(hmax * hmax * 1.5))
    regions, boxes = ms.detectRegions(L8)
    out: List[Tuple[int, int, int, int, float, float]] = []
    seen = set()
    for pts, (x, y, w, h) in zip(regions, boxes):
        if not (hmin <= h <= hmax and 3 <= w <= 3 * h):
            continue
        key = (x // 3, y // 3, w // 3, h // 3)
        if key in seen:
            continue
        seen.add(key)
        m = np.zeros((h + 6, w + 6), np.uint8)
        m[pts[:, 1] - y + 3, pts[:, 0] - x + 3] = 1
        area = len(pts)
        fill = area / float(w * h)
        if not 0.12 <= fill <= 0.8:
            continue
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & (m > 0)
        v = dt[ridge]
        if len(v) < 3:
            continue
        sw = 2.0 * float(np.median(v))
        if not (1.0 <= sw <= max(2.0, 0.3 * h)) or float(np.std(v)) > 0.6 * float(np.mean(v)):
            continue
        ring = cv2.dilate(m, np.ones((5, 5), np.uint8)) - m
        y0, x0 = y - 3, x - 3
        ys, xs = np.nonzero(ring)
        ys, xs = ys + y0, xs + x0
        ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
        if ok.sum() < 4:
            continue
        inside = float(L8[pts[:, 1], pts[:, 0]].mean())
        around = float(L8[ys[ok], xs[ok]].mean())
        if abs(inside - around) < min_con:     # 45: ~18 L* (L8 is L* scaled to 0..255)
            continue
        out.append((int(x), int(y), int(w), int(h), sw, inside - around))
    return out


def _two_tone(L8: np.ndarray, box: Tuple[int, int, int, int]) -> float:
    """Share of the box's pixels within 14 (of 255) of its two main tones (Otsu split): lettering on a sign is ink
    and ground, a texture spreads over many tones."""
    x0, y0, x1, y1 = box
    v = L8[y0:y1, x0:x1].ravel().astype(np.float32)
    if v.size < 16:
        return 0.0
    t, _ = cv2.threshold(L8[y0:y1, x0:x1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lo, hi = v[v <= t], v[v > t]
    if not len(lo) or not len(hi):
        return 0.0
    near = (np.abs(lo - np.median(lo)) < 14).sum() + (np.abs(hi - np.median(hi)) < 14).sum()
    return float(near) / v.size



def _absorb_row(a, cx, cy, h, k, sl, ic, mh):
    """The glyphs of a row plus its neighbours on the same line: shapes of a similar height (letters the detector
    merged, RN as one shape, or a wide swash letter) next to the row's ends, one polarity with it, added until none
    is left within 0.8 of the row's height."""
    k = list(k)
    pol = np.sign(np.median(a[k, 5]))
    cand = np.where((h >= 0.6 * mh) & (h <= 1.8 * mh) & (np.sign(a[:, 5]) == pol)
                    & (np.abs(cy - (sl * cx + ic)) <= 0.4 * mh))[0]
    cand = [c for c in cand if c not in set(k)]
    grew = True
    while grew and cand:
        grew = False
        lo, hi = float(a[k, 0].min()), float((a[k, 0] + a[k, 2]).max())
        for c in list(cand):
            gx0, gx1 = a[c, 0], a[c, 0] + a[c, 2]
            gap = max(lo - gx1, gx0 - hi, 0.0)
            if gap <= 0.8 * mh and not (gx0 >= lo and gx1 <= hi):
                k.append(c)
                cand.remove(c)
                grew = True
            elif gx0 >= lo and gx1 <= hi:
                cand.remove(c)
    return np.array(sorted(set(k)))


def _ink_ends(lab, a, k, sl, ic, mh, pad) -> list:
    """Corner points of the ink beside a row's ends that the glyph detector missed (a display letter with a swash,
    a letter touching an ornament): pixels of the row's own ink colour on the row's line, connected, letter-sized
    and within 0.8 of the row's height of its first or last glyph."""
    H, W = lab.shape[:2]
    x0, x1 = float(a[k, 0].min()), float((a[k, 0] + a[k, 2]).max())
    yb0, yb1 = float(a[k, 1].min()), float((a[k, 1] + a[k, 3]).max())
    X0, X1 = int(max(0, x0 - 2.0 * mh)), int(min(W, x1 + 2.0 * mh))
    Y0, Y1 = int(max(0, yb0 - 0.6 * mh - abs(sl) * 2 * mh)), int(min(H, yb1 + 0.6 * mh + abs(sl) * 2 * mh))
    if X1 - X0 < 4 or Y1 - Y0 < 4:
        return []
    inner = np.zeros((H, W), bool)
    for t in k:
        inner[int(a[t, 1]):int(a[t, 1] + a[t, 3]), int(a[t, 0]):int(a[t, 0] + a[t, 2])] = True
    Lr = lab[..., 0][inner]
    if Lr.size < 16:
        return []
    t_, _ = cv2.threshold(np.clip(Lr * 2.55, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_ = float(t_) / 2.55                                         # ink and ground split (Otsu)
    ink = lab[inner][(Lr > t_) if np.median(a[k, 5]) > 0 else (Lr <= t_)]
    if len(ink) < 8:
        return []
    ic_ = np.median(ink, 0)
    sub = lab[Y0:Y1, X0:X1]
    near = (np.linalg.norm(sub - ic_, axis=-1) < 20).astype(np.uint8)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    yy, xx = np.mgrid[Y0:Y1, X0:X1]
    band = np.abs(yy - (sl * xx + ic)) <= 0.75 * mh               # on the row's line
    out = []
    for c in range(1, n):
        bx, by, bw, bh, area = st[c]
        if area < 0.04 * mh * mh:
            continue
        gx0, gx1 = X0 + bx, X0 + bx + bw
        if gx0 >= x0 and gx1 <= x1:
            continue
        if gx1 < x0 - 0.8 * mh or gx0 > x1 + 0.8 * mh:
            continue
        # the part of the shape beside the row's ends and on its line (a swash running on under the row is cut off)
        part = (lbl == c) & band & ((xx < x0) | (xx > x1))
        if part.sum() < 0.04 * mh * mh:
            continue
        ys, xs = np.nonzero(part)
        py0, py1, px0, px1 = Y0 + ys.min(), Y0 + ys.max() + 1, X0 + xs.min(), X0 + xs.max() + 1
        # letter-sized and stroke-like (a wall or a sky of the ink's colour fills its box)
        if not (py1 - py0 >= 0.4 * mh and px1 - px0 <= 2.0 * mh
                and part.sum() <= 0.55 * (py1 - py0) * (px1 - px0)):
            continue
        out += [(px0 - pad, py0 - pad), (px1 + pad, py0 - pad), (px1 + pad, py1 + pad), (px0 - pad, py1 + pad)]
    return out


def text_mask(img: np.ndarray, min_glyphs: int = 3, info: Optional[dict] = None) -> np.ndarray:
    """bool [H,W]: lettering in ``img`` (float RGB 0..1): at least ``min_glyphs`` glyph-like shapes (thin
    high-contrast strokes of even width) of one size side by side in one row (or one column: vertical signs) on a
    ground of few tones, each grown by a quarter of its height. A texture of glyph-like specks (gravel, foliage,
    petals) spreads in two directions and over many tones and is not lettering. ``info`` gets ``rows`` (the rows /
    columns found) and ``boxes`` (their px boxes)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    lab = _lab(img)
    L8 = np.ascontiguousarray(lab[..., 0] * 2.55).clip(0, 255).astype(np.uint8)
    g = _glyphs(L8, min(H, W))
    mask = np.zeros((H, W), bool)
    rows: List[Tuple[int, int, int, int]] = []
    if len(g) >= min_glyphs:
        a = np.array(g, np.float64)
        cx, cy, w, h = a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2, a[:, 2], a[:, 3]
        n = len(g)
        pairs = cKDTree(np.c_[cx, cy]).query_pairs(r=2.0 * float(np.maximum(w, h).max()), output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            sim = (np.maximum(h[i], h[j]) / np.minimum(h[i], h[j]) < 1.6) & \
                (np.maximum(w[i], w[j]) / np.minimum(w[i], w[j]) < 2.5)
            dx, dy = np.abs(cx[i] - cx[j]), np.abs(cy[i] - cy[j])
            hm, wm = np.maximum(h[i], h[j]), np.maximum(w[i], w[j])
            for kind, link in (("row", sim & (dy < 0.25 * hm) & (dx < 1.8 * hm) & (dx > 0.3 * wm)),
                               ("col", sim & (dx < 0.25 * wm) & (dy < 1.6 * hm) & (dy > 0.5 * hm))):
                gr = coo_matrix((np.ones(int(link.sum())), (i[link], j[link])), shape=(n, n))
                _, comp = connected_components(gr, directed=False)
                for c in np.where(np.bincount(comp) >= min_glyphs)[0]:
                    k = np.where(comp == c)[0]
                    mh, mw = float(np.median(h[k])), float(np.median(w[k]))
                    x0, y0 = int(a[k, 0].min()), int(a[k, 1].min())
                    x1, y1 = int((a[k, 0] + w[k]).max()), int((a[k, 1] + h[k]).max())
                    # letters are taller than wide, but not hair-strand thin; huge glyphs need a sign's ground
                    if kind == "row" and not 0.3 <= float(np.median(w[k] / h[k])) <= 1.1:
                        continue
                    if kind == "row":
                        # a straight row, level or tilted (a banner hung at an angle): the glyph centres on one line
                        sl, ic = np.polyfit(cx[k], cy[k], 1) if np.ptp(cx[k]) > 0 else (9.0, 0.0)
                        if not (abs(sl) < 0.5 and np.abs(cy[k] - (sl * cx[k] + ic)).max() <= 0.35 * mh
                                and x1 - x0 >= max(2.2 * mw, 1.2 * mh)):
                            continue
                    if kind == "col" and not (x1 - x0 <= 1.7 * mw and y1 - y0 >= 2.2 * mh):
                        continue
                    # lettering: one polarity (ink darker, or lighter, than its ground throughout), strong contrast
                    # on a ground of few tones (a sign), or a softer contrast (a glowing neon sign) on a ground of
                    # very few tones; hair strands, petals and gravel fail one of these
                    con = a[k, 5]
                    if max((con > 0).mean(), (con < 0).mean()) < 0.9:
                        continue
                    c50, tt = float(np.median(np.abs(con))), _two_tone(L8, (x0, y0, x1, y1))
                    if mh > 0.15 * min(H, W) and tt < 0.7:
                        continue
                    if not ((c50 >= 90 and tt >= (0.5 if kind == "row" else 0.65)) or (c50 >= 55 and tt >= 0.65)):
                        continue
                    # three glyphs alone (a short word, a station name in kanji) need print contrast; leaves and
                    # petals in a row of three pass the weaker tests
                    if len(k) == 3 and not (c50 >= 95 and tt >= 0.55):
                        continue
                    if len(k) <= 4 and c50 < 90:
                        continue
                    if kind == "row":
                        k = _absorb_row(a, cx, cy, h, k, sl, ic, mh)
                    pad = int(round(0.25 * mh))
                    pts = []
                    for t in k:
                        gx0, gy0 = a[t, 0] - pad, a[t, 1] - pad
                        gx1, gy1 = a[t, 0] + w[t] + pad, a[t, 1] + h[t] + pad
                        pts += [(gx0, gy0), (gx1, gy0), (gx1, gy1), (gx0, gy1)]
                    if kind == "row":
                        pts += _ink_ends(lab, a, k, sl, ic, mh, pad)
                    hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
                    m8 = np.zeros((H, W), np.uint8)
                    cv2.fillConvexPoly(m8, hull, 1)
                    mask |= m8 > 0
                    x0, y0 = int(a[k, 0].min()), int(a[k, 1].min())
                    x1, y1 = int((a[k, 0] + w[k]).max()), int((a[k, 1] + h[k]).max())
                    rows.append((x0, y0, x1, y1))
    if info is not None:
        info.update(rows=len(rows), boxes=rows)
    return mask


# ------------------------------------------------------------------------------------------------ the measure

# the WARNING fires when, inside the changed area, the smoothly graded share rose by more than this (share points)
# and to more than ``MUSH_FLOOR`` (see the CHANGELOG for the pictures it was set on)
MUSH_RISE = 0.08
MUSH_FLOOR = 0.12
# the stair-step WARNING fires when the border roughness inside the area grew by more than this factor and ends
# above JAG_FLOOR (set on the sword, classroom and dragon pictures: stair-stepped borders 0.126 / 0.061 against
# their originals' 0.070 / 0.032; smooth shape borders 0.069 / 0.036)
JAG_RATIO = 1.4
JAG_FLOOR = 0.05


def roughness(rgb: np.ndarray, area: Optional[np.ndarray] = None) -> float:
    """Border roughness of a picture (float RGB 0..1) inside ``area``: along clear edges (L* step over 6 per px,
    one direction over a 2 px neighbourhood), the strength-weighted mean |sin| of the angle between the edge's
    direction per pixel and its direction over that neighbourhood. A stair-stepped (aliased, posterised) border
    turns every few pixels and scores about twice an anti-aliased one."""
    L = _lab(np.asarray(rgb, np.float32)[..., :3])[..., 0]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jxy = gx * gx - gy * gy, 2 * gx * gy
    sx, sy = cv2.GaussianBlur(jxx, (0, 0), 2.0), cv2.GaussianBlur(jxy, (0, 0), 2.0)
    mag = np.sqrt(gx * gx + gy * gy) / 8.0
    dev = np.abs(np.sin((np.arctan2(jxy, jxx) - np.arctan2(sy, sx)) / 2))
    coh = np.sqrt(sx * sx + sy * sy) / (cv2.GaussianBlur(gx * gx + gy * gy, (0, 0), 2.0) + 1e-6)
    e = (mag > 6) & (coh > 0.6)
    if area is not None:
        e &= np.asarray(area, bool)
    w = mag[e]
    return float((dev[e] * w).sum() / w.sum()) if w.size and w.sum() > 0 else 0.0


def classes(rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """``detail_measure``'s pixel classes (flat / graded / textured / edge, bool [H,W]) of a picture (float RGB 0..1
    or uint8), on its pixels as they are: ``measure``'s JPEG 80 round trip is left out, its ringing beside every
    border would count small flat shapes as smoothly graded."""
    from . import detail_measure as dm
    from skimage import color as skcolor
    from skimage import feature as skfeature
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(np.asarray(a, np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    a = np.ascontiguousarray(a[..., :3])
    lab = skcolor.rgb2lab(a.astype(np.float64) / 255.0).astype(np.float32)
    edges = skfeature.canny(lab[..., 0] / 100.0, sigma=1.0, low_threshold=0.025, high_threshold=0.06)
    c = dm._classes(a, lab, edges)
    return {k: c[k] for k in ("flat", "graded", "textured", "edge")}


def mush(before: np.ndarray, after: np.ndarray, area: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Class shares inside ``area`` (bool [H,W]; default: the pixels the change moved by more than 2/255) before
    and after a change: {flat, graded, textured, edge}_{before, after}, ``share`` (the area's share of the picture),
    ``soft`` (True when the graded share rose by more than MUSH_RISE to more than MUSH_FLOOR), ``rough_before`` /
    ``rough_after`` (``roughness``) and ``blocky`` (roughness up by more than JAG_RATIO to over JAG_FLOOR)."""
    b = np.asarray(before, np.float32)
    f = np.asarray(after, np.float32)
    if area is None:
        area = np.abs(f - b).max(-1) > 2.0 / 255
    area = np.asarray(area, bool)
    out: Dict[str, float] = {"share": float(area.mean())}
    if area.sum() < 64:
        out["soft"] = False
        return out
    cb, ca = classes(b), classes(f)
    for k in ("flat", "graded", "textured", "edge"):
        out[k + "_before"] = float(cb[k][area].mean())
        out[k + "_after"] = float(ca[k][area].mean())
    out["soft"] = bool(out["graded_after"] - out["graded_before"] > MUSH_RISE and out["graded_after"] > MUSH_FLOOR)
    out["rough_before"], out["rough_after"] = roughness(b, area), roughness(f, area)
    out["blocky"] = bool(out["rough_after"] > JAG_RATIO * out["rough_before"] and out["rough_after"] > JAG_FLOOR)
    return out


def mush_lines(m: Dict[str, float], fix: str, where: str = "inside the changed area") -> List[str]:
    """Report lines for ``mush``: the class shares, and a WARNING naming ``fix`` when the area turned soft."""
    if "graded_before" not in m:
        return []
    p = lambda v: f"{100 * v:.0f}%" if v >= 0.01 or v == 0 else f"{100 * v:.1f}%"  # noqa: E731
    out = [f"{where} ({p(m['share'])} of the picture): smoothly graded area {p(m['graded_before'])} -> "
           f"{p(m['graded_after'])}, flat {p(m['flat_before'])} -> {p(m['flat_after'])}, edge area "
           f"{p(m['edge_before'])} -> {p(m['edge_after'])}"]
    if m.get("blocky"):
        out.append(f"WARNING: shape borders became stair-stepped (border roughness {m['rough_before']:.3f} -> "
                   f"{m['rough_after']:.3f}): it reads as posterised, not painted; {fix}")
    if m.get("soft"):
        out.append(f"WARNING: texture and structure became soft gradient here (smoothly graded "
                   f"{p(m['graded_before'])} -> {p(m['graded_after'])}): it reads as out of focus, not simplified; "
                   f"{fix}")
    return out


# the dark end of a figure (black clothes, hair, lines): a retouch that lifts it turns black grey
DARK_RISE = 2.0


def dark_end(before: np.ndarray, after: np.ndarray, area: Optional[np.ndarray] = None) -> dict:
    """The darkest 5% of L* inside ``area`` (default: everywhere), before and after, over the same pixels (the
    darkest 5% of ``before``); ``lifted`` when it rose by more than ``DARK_RISE``."""
    lb, la = _lab(np.asarray(before, np.float32)[..., :3])[..., 0], _lab(np.asarray(after, np.float32)[..., :3])[..., 0]
    m = np.ones(lb.shape, bool) if area is None else np.asarray(area, bool)
    if m.sum() < 100:
        return {}
    t = np.percentile(lb[m], 5)
    sel = m & (lb <= t)
    b, a = float(lb[sel].mean()), float(la[sel].mean())
    return {"before": b, "after": a, "lifted": a - b > DARK_RISE}


def dark_end_lines(d: dict, fix: str) -> List[str]:
    """Report lines for ``dark_end``: the measure, and a WARNING when the dark end was lifted."""
    if not d:
        return []
    out = [f"dark end (darkest 5% L*): {d['before']:.1f} -> {d['after']:.1f}"]
    if d["lifted"]:
        out.append(f"WARNING: the darks were lifted by {d['after'] - d['before']:.1f} L* (black turns grey); {fix}")
    return out
