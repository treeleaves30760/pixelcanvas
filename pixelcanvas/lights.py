"""Small bright marks in a finished picture (stars, glitter, sparkles, specular dots, lit windows, gloss on leaves,
drips): find them, take out a share of them spread evenly over the area, fill each one from what surrounds it, and
scale the glow round the lights. Pure functions on float RGB 0..1 pictures (H x W x 3); the command is cli_lights.

A mark is a connected bright blob that a grey opening of lightness (L*) with a disk of half the size limit takes
away (a white top-hat), at least ``CONTRAST`` L* above that opening, its long side at most ``SIZE`` of the picture's
short side and not a thin line. Bright structures the opening keeps (a designed star, a lamp, the moon) are big
lights: they and every mark touching them (a big star's spikes) stay exactly as they are, as do lettering
(``lowdetail.text_mask``), the face (the hull of the face skin ``rebuild.face_guess`` finds, when it holds dark
eye-like blobs: the eye highlights stay) and a keep area."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import over_ops

SIZE = 0.04          # the largest mark: its long side as a share of the picture's short side (a lit window, a drip,
#                      a four-point twinkle with its rays fit: 3.5% on cover-novel-33; designed stars, larger or
#                      not, stay through the joined test)
CONTRAST = 12.0      # a mark is at least this many L* units brighter than its surroundings (the opening)
MAX_ASPECT = 4.5     # a longer, thinner bright mark is a line (a rim light, a neon edge, a wire): structure, kept
SHARE = 0.5          # default share of the marks taken out
GLOW = 0.6           # default factor on the glow round the lights (1 = unchanged)
SPREAD_SLACK = 0.15  # no neighbourhood keeps less than (1 - share) - this of its own marks
WEAK_WEIGHT = 0.35   # selection: how much weakness counts against keeping the local density even
DOT_D, SMALL_D = 0.004, 0.010    # size classes: equivalent diameter as a share of the short side
RIM_STEP = 8.0       # a dark rim round a light: this many L* below the surface just beyond it
EDGE_STEP = 20.0     # a ring whose one half is this many L* lighter than the other half crosses an edge
BIG_HOLE, BIG_SEAM = 40, 0.6   # a fill over more than BIG_HOLE px reads as a patch sooner: its seam limit is
#                      BIG_SEAM of over_ops.SEAM_SHOWS
EDGE_HOLE = 30       # a light on an edge is taken out only when its hole is at most this many px (a fill smears more)
GRAIN_SIGMA = 1.2    # the fine grain a fill borrows: the picture less its Gaussian blur of this sigma (px)
FEW = 3              # fewer marks than this: the report warns that almost nothing was found


SEAM_WARN = over_ops.SEAM_SHOWS


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(img, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def _eyes_hull(lab: np.ndarray, skin: np.ndarray) -> Optional[np.ndarray]:
    """The convex hull of a skin area (bool [H,W]) when it holds at least one dark eye-like blob, else None."""
    H, W = skin.shape
    pts = np.argwhere(skin)[:, ::-1].astype(np.int32)
    if len(pts) < 20:
        return None
    hull = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    hull = hull > 0
    Ls = float(np.median(lab[..., 0][skin]))
    dark = hull & ~skin & (lab[..., 0] < Ls - 30)
    n, _, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    if not any(st[i, 4] >= 0.002 * hull.sum() for i in range(1, n)):
        return None
    return hull


def face_zone(img: np.ndarray, lab: Optional[np.ndarray] = None) -> np.ndarray:
    """bool [H,W]: the face, grown by a tenth of its radius: the convex hull of the face skin ``rebuild.face_guess``
    finds, or else of one of the five largest areas of light low-chroma skin of any warm or cool tint (a face lit by
    coloured light), when the hull holds at least one dark eye-like blob; all False when none does."""
    from . import rebuild
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    lab = _lab(img) if lab is None else lab
    out = np.zeros((H, W), bool)
    cands = []
    try:
        g = rebuild.ground(img)
        fig = ~g["mask"] if g["found"] else np.ones((H, W), bool)
        fg = rebuild.face_guess(lab, fig)
        if fg is not None:
            cands.append(fg[3])
    except Exception:  # noqa: BLE001 - a guess that fails protects nothing extra
        fig = np.ones((H, W), bool)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(A, B)
    hue = np.degrees(np.arctan2(B, A))
    raw = fig & (L > 70) & (L < 97) & (C > 4) & (C < 30) & (hue > -45) & (hue < 85)
    raw = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, _disk(2))
    n, cc, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    for i in (np.argsort(-st[1:, 4])[:5] + 1 if n > 1 else []):
        if st[i, 4] >= 0.002 * H * W:
            cands.append(cc == i)
    for skin in cands:
        hull = _eyes_hull(lab, skin)
        if hull is not None:
            r = float(np.sqrt(skin.sum() / np.pi))
            return cv2.dilate(hull.astype(np.uint8), _disk(max(2, int(0.1 * r)))) > 0
    return out


def _label_max(x: np.ndarray, cc: np.ndarray, n: int, where: np.ndarray) -> np.ndarray:
    """The maximum of ``x`` over each label of ``cc`` (0..n-1) among the pixels ``where``; label 0 and empty labels
    get -inf."""
    out = np.full(n, -np.inf, np.float32)
    np.maximum.at(out, cc[where], x[where].astype(np.float32))
    out[0] = -np.inf
    return out


_KERN = np.float32([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]])


def _membrane(crop: np.ndarray, known: np.ndarray, iters: int = 12) -> np.ndarray:
    """The unknown pixels of a small crop (H x W x 3) filled with a membrane through the known ones, solved coarse
    to fine (each level started from the one below, relaxed by Jacobi steps): a smooth fill, no smear."""
    crop = np.asarray(crop, np.float32)
    if known.all() or not known.any():
        return crop.copy()
    h, w = known.shape
    if min(h, w) > 8 and (~known).sum() > 16:
        kf = known.astype(np.float32)
        size = ((w + 1) // 2, (h + 1) // 2)
        num = cv2.resize(crop * kf[..., None], size, interpolation=cv2.INTER_AREA).reshape(size[1], size[0], -1)
        den = cv2.resize(kf, size, interpolation=cv2.INTER_AREA)
        ks = den > 0.2
        small = np.where(ks[..., None], num / np.maximum(den, 1e-6)[..., None], 0).astype(np.float32)
        init = cv2.resize(_membrane(small, ks, iters), (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, -1)
    else:
        _, (iy, ix) = ndi.distance_transform_edt(~known, return_indices=True)
        init = crop[iy, ix]
    unk = (~known)[..., None]
    out = np.where(unk, init, crop).astype(np.float32)
    for _ in range(iters):
        out = np.where(unk, cv2.filter2D(out, -1, _KERN, borderType=cv2.BORDER_REPLICATE), out)
    return out


def _edge_step(Lc: np.ndarray, ring: np.ndarray, hm: np.ndarray) -> float:
    """How much lighter one half of the ring round a hole is than the other (L*, the best of 8 split directions):
    large across an edge between two shapes, small on a texture."""
    ys, xs = np.nonzero(ring)
    hy, hx = np.nonzero(hm)
    if len(ys) < 8 or not len(hy):
        return 0.0
    ang = np.arctan2(ys - hy.mean(), xs - hx.mean())
    v = Lc[ys, xs]
    best = 0.0
    for a0 in np.linspace(0, np.pi, 8, endpoint=False):
        side = np.cos(ang - a0) >= 0
        if side.all() or not side.any():
            continue
        best = max(best, abs(float(v[side].mean() - v[~side].mean())))
    return best


def _scales(R: int) -> List[int]:
    out, r = [], 1
    while r < R:
        out.append(r)
        r = max(r + 1, int(round(r * 1.6)))
    return out + [R]


SHARP = 0.3          # a light's steepest edge step (L* per px) is at least this share of its contrast (a soft out-of-focus
#                      blob, a sheen fading over many px, is no light: it stays)
WHITE_L, COLOUR_STEP = 85.0, 15.0   # a mark not near white (top L* below WHITE_L) and more colourful than its
#                      ring by COLOUR_STEP (chroma) is a coloured shape (a lit leaf, a petal), not a light
PIECE_PX = 8         # bright pieces up to this many px join their neighbours 2 px away into one light
SPLIT_R = 3          # the scales (disk radius px) at which a row of lights is split at its gaps
ATTACH_LEVEL = 0.5   # (a ring pixel counts as bright above its median plus this share of the way to the mark's top)
ATTACHED = 0.25      # a bright blob whose surroundings are this bright on more than this share of its ring is the tip of
#                      a larger bright shape (a designed star's ray, a highlight running along a lock or a rim): kept


def find(img: np.ndarray, area: Optional[np.ndarray] = None, size: float = SIZE,
         contrast: float = CONTRAST) -> Dict[str, object]:
    """The small bright marks of ``img`` whose centre lies in ``area`` (default everywhere).

    Multi-scale: at each disk radius r up to half the size limit, the blobs a grey opening of L* with that disk takes
    away (white top-hat above half ``contrast``) that fit inside the disk; their union is cut into marks. A mark is
    kept when its long side is at most the limit, it is not a thin line (``MAX_ASPECT``), it is at least ``contrast``
    L* above the darker quarter of the ring 2-3 px round it, and that ring is not bright on more than ``ATTACHED`` of
    its length (then it is part of a larger bright shape). A ring-shaped mark (a drip's bright rim) takes its inside.

    Returns dict(labels: int32 [H,W] (0 none, k = mark k-1), marks: list of dict(area, box px, cx, cy, peak (L* over
    the ring), d (equivalent diameter px), long (long side px)), limit (px), rejected: dict(reason -> count))."""
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    S = min(H, W)
    lab_full = _lab(img)
    L = lab_full[..., 0]
    lim = max(3, int(round(size * S)))
    R = max(1, lim // 2)
    acc = np.zeros((H, W), bool)
    for r in _scales(R):
        th = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, _disk(r))
        # above half the contrast; at the small scales also above half of the brightest top-hat nearby: lights in a
        # row (lit windows a px or two apart on a glowing facade) split at the darker gaps between them
        cand = th > 0.5 * contrast
        if r <= SPLIT_R:
            cand &= th > 0.5 * cv2.dilate(th, _disk(r + 1))
        n, cc, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        pk = _label_max(th, cc, n, cand)
        fit = (np.maximum(st[:, 2], st[:, 3]) <= 2 * r + 2) & (pk >= contrast)
        fit[0] = False
        acc |= fit[cc]
    if area is not None:
        acc &= cv2.dilate(np.asarray(area, np.uint8), _disk(lim)) > 0
    # pieces of one drawn light (a drip's rim broken into short bright strokes) join across gaps of up to 2 px: a
    # closing of the small pieces only (an isolated dot stays as it is, larger lights a px apart stay apart)
    n0, cc0, st0, _ = cv2.connectedComponentsWithStats(acc.astype(np.uint8), connectivity=8)
    piece = np.zeros(n0, bool)
    piece[1:] = st0[1:, 4] <= PIECE_PX
    small = piece[cc0]
    acc = acc | (cv2.morphologyEx(small.astype(np.uint8), cv2.MORPH_CLOSE, _disk(1)) > 0)
    # a ring-shaped mark (a drip's bright rim) takes its inside with it
    filled = ndi.binary_fill_holes(acc)
    inner = filled & ~acc
    if inner.any():
        ni, cci = cv2.connectedComponents(inner.astype(np.uint8), connectivity=4)
        sizes = np.bincount(cci.ravel())
        small_in = sizes <= max(4, (lim * lim) // 4)
        small_in[0] = False
        acc = acc | small_in[cci]
    n, cc, st, cen = cv2.connectedComponentsWithStats(acc.astype(np.uint8), connectivity=8)
    rejected = {"larger than the limit": 0, "thin lines": 0, "joined to a larger bright shape": 0, "faint": 0,
                "cut by the frame": 0, "soft (out of focus)": 0, "coloured shapes": 0}
    if n <= 1:
        return dict(labels=np.zeros((H, W), np.int32), marks=[], limit=lim, rejected=rejected, bright=acc)
    idx = np.arange(1, n)
    # the ring 2-3 px round each mark (the nearest mark's)
    dist, (iy, ix) = ndi.distance_transform_edt(~acc, return_indices=True)
    near = cc[iy, ix]
    ring = np.where((dist >= 1.5) & (dist <= 3.2), near, 0)
    top = _label_max(L, cc, n, acc)
    # colour: the mean chroma of each mark and of its ring (a lit leaf, a petal is a coloured shape, not a light)
    chroma = np.hypot(lab_full[..., 1], lab_full[..., 2])
    cnt_in = np.maximum(np.bincount(cc[acc], minlength=n), 1)
    c_in = np.bincount(cc[acc], weights=chroma[acc], minlength=n) / cnt_in
    rm = ring > 0
    c_ring = np.bincount(ring[rm], weights=chroma[rm], minlength=n) / np.maximum(np.bincount(ring[rm], minlength=n), 1)
    base = np.zeros(n, np.float32)
    rs = ring.ravel()
    on = rs > 0
    order = np.lexsort((L.ravel()[on], rs[on]))
    lab_s, val_s = rs[on][order], L.ravel()[on][order]
    starts = np.searchsorted(lab_s, idx)
    ends = np.searchsorted(lab_s, idx, side="right")
    cnt = ends - starts
    has = cnt > 0
    q = starts + (cnt * 0.25).astype(int)
    base[idx[has]] = val_s[np.minimum(q[has], len(val_s) - 1)]
    base[idx[~has]] = top[idx[~has]]
    med = np.zeros(n, np.float32)
    q = starts + (cnt * 0.5).astype(int)
    med[idx[has]] = val_s[np.minimum(q[has], len(val_s) - 1)]
    med[idx[~has]] = top[idx[~has]]
    lvl = base + ATTACH_LEVEL * (top - base)
    bright = ring > 0
    att = np.zeros(n, np.float32)
    hit = np.bincount(ring[bright & (L > lvl[ring])], minlength=n)[idx]
    att[idx[has]] = (np.asarray(hit, np.float64)[has] / np.maximum(cnt[has], 1))
    # sharpness: the steepest lightness step inside or at the edge of the mark (L* per px)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt(gx * gx + gy * gy)
    edge = cv2.dilate(acc.astype(np.uint8), _disk(1)) > 0
    near1 = np.where(edge, cc[iy, ix], 0)
    steep = _label_max(grad, near1, n, edge)
    ok = np.zeros(n, bool)
    why = np.zeros(n, np.int8)
    for i in idx:
        x, y, w, h, a = (int(v) for v in st[i])
        if max(w, h) > lim:
            rejected["larger than the limit"] += 1
            why[i] = 1
            continue
        if x <= 0 or y <= 0 or x + w >= W or y + h >= H:
            rejected["cut by the frame"] += 1
            why[i] = 5
            continue
        if top[i] - base[i] < contrast:
            rejected["faint"] += 1
            why[i] = 2
            continue
        if top[i] < WHITE_L and c_in[i] > c_ring[i] + COLOUR_STEP:
            rejected["coloured shapes"] += 1
            why[i] = 7
            continue
        if steep[i] < SHARP * (top[i] - base[i]):
            rejected["soft (out of focus)"] += 1
            why[i] = 6
            continue
        if att[i] <= ATTACHED:
            # the pixels right next to it (another mark's included): a piece of a thick bright line cut off by the
            # split is joined to the rest of the line; a lit window beside the next one has a dark gap between them
            X0, Y0, X1, Y1 = max(0, x - 2), max(0, y - 2), min(W, x + w + 2), min(H, y + h + 2)
            mine = cc[Y0:Y1, X0:X1] == i
            adj = (cv2.dilate(mine.astype(np.uint8), _disk(1)) > 0) & ~mine
            hi = adj & (L[Y0:Y1, X0:X1] > lvl[i])
            # (or touching, on 2 px or more, a bright shape that is no candidate light at all: a glyph's stem, a lock)
            if adj.any() and (float(hi.sum()) / float(adj.sum()) > ATTACHED
                              or int((hi & ~acc[Y0:Y1, X0:X1]).sum()) >= 2):
                att[i] = 1.0
        if att[i] > ATTACHED:
            rejected["joined to a larger bright shape"] += 1
            why[i] = 3
            continue
        if area is not None:
            cx, cy = cen[i]
            if not area[min(H - 1, int(round(cy))), min(W - 1, int(round(cx)))]:
                continue
        if max(w, h) >= 6 and a >= 4:
            ys, xs = np.nonzero(cc[y:y + h, x:x + w] == i)
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]).astype(np.float64))))
            if ev[0] <= 1e-6 or np.sqrt(ev[1] / max(ev[0], 1e-6)) > MAX_ASPECT:
                rejected["thin lines"] += 1
                why[i] = 4
                continue
        ok[i] = True
    newid = np.zeros(n, np.int32)
    newid[ok] = np.arange(1, int(ok.sum()) + 1)
    labels = newid[cc]
    marks: List[dict] = []
    for i in np.nonzero(ok)[0]:
        x, y, w, h, a = (int(v) for v in st[i])
        marks.append(dict(area=a, box=(x, y, x + w, y + h), cx=float(cen[i][0]), cy=float(cen[i][1]),
                          peak=float(top[i] - base[i]), top=float(top[i]), d=float(2 * np.sqrt(a / np.pi)),
                          long=max(w, h)))
    return dict(labels=labels, marks=marks, limit=lim, rejected=rejected, why=why[cc], bright=acc)


def size_class(d: float, S: int) -> str:
    if d <= DOT_D * S:
        return "dots"
    if d <= SMALL_D * S:
        return "small"
    return "medium"


def thin(cx: np.ndarray, cy: np.ndarray, strength: np.ndarray, share: float, area_px: float,
         take=None) -> np.ndarray:
    """bool per mark: taken out. ``share`` of them, weakest first, and spread so that every neighbourhood keeps
    about the same share of its own marks (no bald patch, no cluster left): each pick is the mark whose neighbourhood
    still holds the largest share of its marks, less ``WEAK_WEIGHT`` times its strength rank. ``take(i) -> bool``
    (optional) tries to take mark i out; a mark it refuses stays and the next pick replaces it."""
    from scipy.spatial import cKDTree
    N = len(cx)
    out = np.zeros(N, bool)
    R = int(round(float(share) * N))
    if N == 0 or R <= 0:
        return out
    pts = np.c_[cx, cy]
    rho = float(np.sqrt(8.0 * max(area_px, 1.0) / (np.pi * N)))
    nb = cKDTree(pts).query_ball_point(pts, rho)
    orig = np.array([len(v) for v in nb], np.float64)
    rem = orig.copy()
    rank = np.empty(N, np.float64)
    rank[np.argsort(strength, kind="stable")] = np.arange(N) / max(1, N - 1)
    alive = np.ones(N, bool)
    done = 0
    floor = (1.0 - float(share)) - SPREAD_SLACK
    while done < R and alive.any():
        # never below the asked share in a neighbourhood (marks that refused to go elsewhere are not made up for
        # by baring this one)
        score = np.where(alive & ((rem - 1) / orig >= floor), rem / orig - WEAK_WEIGHT * rank, -np.inf)
        if not np.isfinite(score).any():
            break
        i = int(np.argmax(score))
        alive[i] = False
        if take is not None and not take(i):
            continue
        out[i] = True
        done += 1
        for j in nb[i]:
            rem[j] -= 1
    return out


def _spread(cx, cy, removed, area_px: float, share: float) -> dict:
    """The kept share per tile (tiles holding at least 3 marks): its 10th and 90th percentile, and the tiles left
    with none (bald) although they should keep at least one."""
    N = len(cx)
    if N < 3:
        return {}
    side = float(np.sqrt(12.0 * max(area_px, 1.0) / N))
    tx = (np.asarray(cx) // side).astype(int)
    ty = (np.asarray(cy) // side).astype(int)
    key = tx * 100003 + ty
    shares, bald = [], 0
    for k in np.unique(key):
        m = key == k
        if m.sum() < 3:
            continue
        kept = float((~removed[m]).mean())
        shares.append(kept)
        if kept == 0 and (1 - share) * m.sum() >= 1:
            bald += 1
    if not shares:
        return {}
    return dict(tiles=len(shares), p10=float(np.percentile(shares, 10)), p90=float(np.percentile(shares, 90)),
                bald=bald)


def _donor(img: np.ndarray, hm: np.ndarray, box, busy: np.ndarray):
    """The offset (dx, dy) of the window beside mark ``k`` (16 candidates: 8 directions, one and two hole sizes
    away) that holds no mark, lettering, face or keep area and whose ring best matches the hole's ring; None when
    none is free."""
    H, W = busy.shape
    x0, y0, x1, y1 = box
    ring = (cv2.dilate(hm.astype(np.uint8), _disk(2)) > 0) & ~hm
    src = img[y0:y1, x0:x1]
    ys, xs = np.nonzero(hm)
    step = max(int(np.ptp(xs)), int(np.ptp(ys))) + 4 if len(xs) else 4
    best, cost = None, np.inf
    for mul in (1, 2):
        for ux, uy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
            dx, dy = ux * step * mul, uy * step * mul
            if x0 + dx < 0 or y0 + dy < 0 or x1 + dx > W or y1 + dy > H:
                continue
            if busy[y0 + dy:y1 + dy, x0 + dx:x1 + dx][hm].any():
                continue
            dst = img[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            c = float(((dst[ring] - src[ring]) ** 2).sum()) * (1.0 + 0.1 * mul)
            if c < cost:
                best, cost = (dx, dy), c
    return best


def lights(img: np.ndarray, area: Optional[np.ndarray] = None, keep: Optional[np.ndarray] = None,
           share: float = SHARE, glow: float = GLOW, size: float = SIZE, contrast: float = CONTRAST,
           text: Optional[np.ndarray] = None, face: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    """``img`` (float RGB 0..1) with ``share`` of its small bright marks (inside ``area``) filled from their
    surroundings and the glow round all of them scaled by ``glow``. Lettering (``text``, default
    ``lowdetail.text_mask``), the face (``face``, default ``face_zone``), ``keep`` and the big lights stay exactly.
    Returns (picture, info)."""
    from . import lowdetail
    img = np.clip(np.asarray(img, np.float32), 0, 1)
    H, W = img.shape[:2]
    S = min(H, W)
    if text is None:
        text = lowdetail.text_mask(img)
    if face is None:
        face = face_zone(img)
    from . import rebuild
    g = rebuild.ground(img)
    ground = g["mask"] if g["found"] else None
    # objects on a plain ground (an item sheet, a product shot, a bento on a tint): their small lights are the shine of
    # glass, gems, glaze and rice, not a starfield; with no area named they all stay
    objects = ground is not None and area is None
    if ground is not None:        # a plain ground is never written on
        area = ~ground if area is None else (np.asarray(area, bool) & ~ground)
    f = find(img, area, size=size, contrast=contrast)
    labels, marks = f["labels"], f["marks"]
    N = len(marks)
    info: dict = dict(found=N, limit=f["limit"], rejected=f["rejected"])
    if N == 0:
        info.update(removed=0, kept=0, classes={}, protected={}, seams=[], spread={}, halo=(0.0, 0.0), hot=None,
                    ground=ground is not None, labels=labels, marks=marks, status=[])
        return img.copy(), info
    # the hole of each mark: its pixels and the anti-aliased rim (1 px); the halo: out to about its diameter
    dist, (iy, ix) = ndi.distance_transform_edt(labels == 0, return_indices=True)
    near = labels[iy, ix]
    d_arr = np.array([m["d"] for m in marks], np.float32)
    rh = np.clip(1.0 * d_arr + 1.0, 2.0, max(3.0, f["limit"] / 2.0))
    hole_lbl = np.where(dist <= 1.0, near, 0)
    halo_lbl = np.where((dist > 1.0) & (dist <= rh[np.maximum(near, 1) - 1]), near, 0)
    zone_lbl = np.maximum(hole_lbl, halo_lbl)
    # protection: a mark touching lettering, the face or the keep area stays as it is (with its halo)
    prot: Dict[str, int] = {}
    pmask = np.zeros(N + 1, bool)
    # (a light whose glow reaches a plain ground stays too: the ground is never written on, and a fill without the
    # glow round it would read as a dark disc)
    for why, m, lbl in (("lettering", text, hole_lbl), ("face", face, hole_lbl), ("keep area", keep, hole_lbl),
                        ("the plain ground", ground, zone_lbl)):
        if m is None or not np.asarray(m).any():
            continue
        hit = np.unique(lbl[np.asarray(m, bool)])
        hit = hit[(hit > 0) & ~pmask[hit]]
        prot[why] = int(len(hit))
        pmask[hit] = True
    if objects and not pmask[1:].all():
        prot["objects on a plain ground (their shine; name an area to thin them)"] = int((~pmask[1:]).sum())
        pmask[1:] = True
    free = ~pmask[1:]
    cx = np.array([m["cx"] for m in marks])
    cy = np.array([m["cy"] for m in marks])
    strength = np.array([m["peak"] * np.sqrt(m["area"]) for m in marks])
    area_px = float(area.sum()) if area is not None else float(H * W)
    out = img.copy()
    L_img = _lab(img)[..., 0]
    grain = img - cv2.GaussianBlur(img, (0, 0), GRAIN_SIGMA)
    hard = np.zeros((H, W), bool)
    for m in (text, face, keep, ground):
        if m is not None:
            hard |= np.asarray(m, bool)
    busy = (cv2.dilate((zone_lbl > 0).astype(np.uint8), _disk(1)) > 0) | hard | f["bright"]
    others_all = cv2.dilate((labels > 0).astype(np.uint8), _disk(1)) > 0
    plates: Dict[int, tuple] = {}

    def plate(k: int) -> tuple:
        """Mark k's crop box, zone, hole, source pixels, ring and membrane: a smooth fill over its hole and halo
        through the pixels round it, other marks left out (a neighbour's glow does not lift it) and brighter
        neighbours too (a bright mark sits on the darker part of what surrounds it: a trim or a lit edge beside it
        is no source)."""
        if k in plates:
            return plates[k]
        lid = k + 1
        x0, y0, x1, y1 = marks[k]["box"]
        pad = int(np.ceil(rh[k])) + 4
        box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
        x0, y0, x1, y1 = box
        zm = zone_lbl[y0:y1, x0:x1] == lid
        hm = hole_lbl[y0:y1, x0:x1] == lid
        own = cv2.dilate((labels[y0:y1, x0:x1] == lid).astype(np.uint8), _disk(1)) > 0
        Lc = L_img[y0:y1, x0:x1]
        # a drawn dark rim round the light (a drop's outline, a rivet's edge) goes with it: pixels within 3 px clearly
        # darker than the surface 4-6 px out, when that surface is mostly not as dark (the rim is enclosed, not a bar
        # the light sits on)
        dd = ndi.distance_transform_edt(labels[y0:y1, x0:x1] != lid)
        far = (dd > 4) & (dd <= 6) & ~others_all[y0:y1, x0:x1]
        outlined = False
        if far.sum() >= 8:
            lo = float(np.median(Lc[far])) - RIM_STEP
            band = (dd > 1) & (dd <= 3) & ~(others_all[y0:y1, x0:x1] & ~own)
            rim = band & (Lc < lo)
            if rim.any() and float((Lc[far] < lo).mean()) < 0.3 and _edge_step(Lc, far, own) <= EDGE_STEP:
                hm = hm | rim
                zm = zm | (cv2.dilate(hm.astype(np.uint8), _disk(1)) > 0)
            elif band.any() and rim.sum() > 0.3 * band.sum():
                outlined = "rim"         # a drawn dot in a dark ring on a busy surface (a rivet): it stays
        known = ~zm & ~(others_all[y0:y1, x0:x1] & ~own)
        if known.sum() < 8:
            known = ~zm
        ring = known & (cv2.dilate(zm.astype(np.uint8), _disk(3)) > 0)
        crop = img[y0:y1, x0:x1]
        pl = _membrane(crop, known)
        if hm.sum() > EDGE_HOLE and _edge_step(Lc, ring, hm) > EDGE_STEP:
            outlined = "edge"    # a light on an edge between two shapes: a fill would smear the edge; it stays
        plates[k] = (box, zm, hm, ring, pl, outlined)
        return plates[k]

    seams: List[Tuple[float, Tuple[int, int, int, int]]] = []
    refused = [0, 0, 0]

    def halo_of(k: int, pl: np.ndarray, box) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mark k's halo (dimmer than the light, part of no other bright shape: a lock or a trim beside a small glint
        keeps its own brightness), its weight (where it is brighter than the membrane, full next to the light and
        fading to nothing at the halo's outer edge: no ring where it stops) and the smooth brightness it adds over
        the membrane (texture in it and dark lines next to a light are not part of it)."""
        x0, y0, x1, y1 = box
        crop = img[y0:y1, x0:x1]
        Lc = L_img[y0:y1, x0:x1]
        own = labels[y0:y1, x0:x1] == k + 1
        _, zm, hm, _, _, _ = plate(k)
        other = f["bright"][y0:y1, x0:x1] & ~own
        halo = zm & ~hm & ~other & (Lc < marks[k]["top"] - 0.25 * marks[k]["peak"])
        ex = cv2.GaussianBlur(Lc - _lab(pl)[..., 0], (0, 0), GRAIN_SIGMA)
        dd = ndi.distance_transform_edt(~own)
        t = np.clip((rh[k] - dd) / max(1.0, rh[k] - 1.0), 0, 1)
        wgt = np.clip(ex / 3.0, 0, 1) * halo * (t * t * (3 - 2 * t))
        own_ex = np.maximum(crop - pl, 0)
        # smooth, and never more than the pixel's own excess (the bright core's excess must not spill into the halo
        # next to it: that would cut a dark ring round the light)
        soft = np.minimum(cv2.GaussianBlur(own_ex, (0, 0), GRAIN_SIGMA), own_ex)
        return halo, wgt, soft

    def take(j: int) -> bool:
        """Take free mark j (index into the free marks) out with its glow: the hole gets the membrane plus the fine
        grain of a nearby window free of marks (no stronger than the grain round the hole), the halo loses its
        smooth brightness; refused when the fill would show at its seam."""
        k = int(fi[j])
        box, zm, hm, ring, pl, outlined = plate(k)
        if outlined:
            refused[1 if outlined == "rim" else 2] += 1
            status[k] = outlined
            return False
        x0, y0, x1, y1 = box
        crop = img[y0:y1, x0:x1]
        sub = out[y0:y1, x0:x1]
        fill = pl.copy()
        off = _donor(img, hm, box, busy)
        if off is not None:
            dx, dy = off
            g = grain[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            s_r = float(grain[y0:y1, x0:x1][ring].std()) if ring.sum() > 4 else 0.0
            s_d = float(g[hm].std()) if hm.sum() > 1 else 0.0
            if s_d > 0.8 * s_r > 0:
                g = g * (0.8 * s_r / s_d)
            fill = fill + np.clip(g, -1.5 * s_r, 1.5 * s_r)
        _, wgt, soft = halo_of(k, pl, box)
        new = sub - soft * wgt[..., None]
        new[hm] = fill[hm]
        new = np.clip(new, 0, 1)
        sv = 0.0
        if zm.sum() >= 4:
            sv = over_ops.seam_step(np.clip(crop * 255 + 0.5, 0, 255).astype(np.uint8),
                                    np.clip(new * 255 + 0.5, 0, 255).astype(np.uint8), zm)
            if sv > (over_ops.SEAM_SHOWS if hm.sum() <= BIG_HOLE else BIG_SEAM * over_ops.SEAM_SHOWS):
                refused[0] += 1
                status[k] = "seam"
                return False
        sub[...] = new
        seams.append((float(sv), marks[k]["box"]))
        return True

    status = ["protected" if pmask[k + 1] else "kept" for k in range(N)]
    removed = np.zeros(N, bool)
    fi = np.nonzero(free)[0]
    removed[fi] = thin(cx[fi], cy[fi], strength[fi], share, area_px, take)
    # the glow of every light kept: its halo loses (1 - glow) of the smooth brightness it adds over the membrane
    hb_sum = ha_sum = 0.0
    h_n = 0
    for k in fi:
        if removed[k] or glow == 1.0:
            continue
        box, zm, hm, ring, pl, outlined = plate(int(k))
        x0, y0, x1, y1 = box
        halo, wgt, soft = halo_of(int(k), pl, box)
        if not halo.any():
            continue
        sub = out[y0:y1, x0:x1]
        sub -= (1.0 - float(glow)) * soft * wgt[..., None]
        Lpl = _lab(pl)[..., 0]
        after = _lab(np.clip(sub, 0, 1))[..., 0]
        hb_sum += float(np.maximum(L_img[y0:y1, x0:x1] - Lpl, 0)[halo].sum())
        ha_sum += float(np.maximum(after - Lpl, 0)[halo].sum())
        h_n += int(halo.sum())
    seam_kept, rim_kept, edge_kept = refused
    out = np.clip(out, 0, 1)
    out[hard] = img[hard]
    rem_ids = np.r_[False, removed]
    hole_rm = rem_ids[hole_lbl]
    hb, ha = (hb_sum / h_n, ha_sum / h_n) if h_n else (0.0, 0.0)
    # the seams as they ended (neighbouring fills and dimmed halos included): the 300 largest fills
    img8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    out8 = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    seams = []
    for k in sorted(np.nonzero(removed)[0], key=lambda q: -marks[q]["area"])[:300]:
        (x0, y0, x1, y1), zm, hm, _, _, _ = plate(int(k))
        if zm.sum() >= 4:
            seams.append((float(over_ops.seam_step(img8[y0:y1, x0:x1], out8[y0:y1, x0:x1], zm)), marks[k]["box"]))
    seams.sort(key=lambda t: -t[0])
    classes: Dict[str, List[int]] = {}
    for k, m in enumerate(marks):
        c = classes.setdefault(size_class(m["d"], S), [0, 0])
        c[0] += 1
        c[1] += int(removed[k])
    # where most were taken out: the densest tile of removed marks
    hot = None
    if removed.any():
        side = max(32, int(0.15 * S))
        keys = (cx[removed] // side).astype(int) * 100003 + (cy[removed] // side).astype(int)
        u, c = np.unique(keys, return_counts=True)
        kx, ky = divmod(int(u[np.argmax(c)]), 100003)
        hot = (kx * side, ky * side, min(W, (kx + 1) * side), min(H, (ky + 1) * side))
    info.update(removed=int(removed.sum()), kept=int(N - removed.sum()), protected=prot,
                protected_n=int(pmask.sum()), classes=classes, seams=seams,
                spread=_spread(cx[fi], cy[fi], removed[fi], area_px, share), halo=(hb, ha), hot=hot,
                removed_mask=hole_rm, seam_kept=seam_kept, rim_kept=rim_kept, edge_kept=edge_kept,
                ground=ground is not None, labels=labels, marks=marks,
                status=["removed" if removed[k] else status[k] for k in range(N)])
    return out, info
