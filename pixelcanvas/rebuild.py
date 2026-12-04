"""Rebuild a line-art figure as flat colour shapes under its own lines (over mode's ``cel``).

A person builds a cel illustration in layers: a line drawing, one flat base colour per area between the lines, one
or two designed shadow shapes and a few highlight shapes per area, a plain ground.  A generated picture has none of
that signature (every pixel its own colour, soft uneven lines, an off-white ground with a fringe).  ``rebuild``
redraws the figure in those layers from the picture itself:

1. ground: the near-uniform colour connected to the frame (``ground``); it becomes exactly one colour (pure white
   when it is near white), and the light fringe between the figure's outline and the ground goes with it;
2. lines: thin structures darker than their surroundings (a closing of L*), kept when strong or long; their colour
   is the line core's, evened along the line, and their coverage is how much darker than the new fill each pixel
   was (so a line over a gradient does not bring the gradient back);
3. materials: the figure's colours, smoothed under the lines and edge-preserving, grouped by hue and chroma
   (k-means on a*, b* and a damped L*); each material gets 1-3 lightness tiers (base, shadow, highlight) from its
   own lightness spread, so big materials keep their shadow shapes and specks get no colour of their own;
4. shapes: every pixel takes the material and tier of its smoothed colour; the tiers follow a lightness field
   smoothed inside the material (broad shapes away from the focus, fine ones on the face), shapes under a minimum
   size join their neighbour, thin true details (a trim, a lace line) keep their own colour, borders are
   anti-aliased;
5. soft marks: a darker shape that is mostly a colour change (a blush) stays a soft tint; eyes and mouth (small,
   high-contrast shapes near the focus) keep their structure.

Everything is a pure function of the picture and the options (no disk, no randomness beyond a fixed seed)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

# ============================================================================================ helpers


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def _smoothstep(x, lo: float, hi: float):
    t = np.clip((np.asarray(x, np.float32) - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _masked_blur(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of x over mask m only (normalised convolution); values outside m are meaningless."""
    mf = m.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(mf, (0, 0), sigma), 1e-5)
    if x.ndim == 3:
        num = cv2.GaussianBlur(np.ascontiguousarray(x * mf[..., None]), (0, 0), sigma)
        return num / den[..., None]
    return cv2.GaussianBlur(np.ascontiguousarray(x * mf), (0, 0), sigma) / den


def _kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 25, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Deterministic k-means (k-means++ seeding with a fixed seed): the centres."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, np.float32)
    n = len(x)
    k = max(1, min(k, n))
    c = [x[rng.integers(n)]]
    d2 = ((x - c[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / max(float(d2.sum()), 1e-9)
        c.append(x[rng.choice(n, p=p)])
        d2 = np.minimum(d2, ((x - c[-1]) ** 2).sum(1))
    c = np.array(c, np.float32)
    wt = np.ones(n, np.float32) if w is None else w.astype(np.float32)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        a = d.argmin(1)
        new = c.copy()
        for j in range(k):
            s = a == j
            if s.any():
                new[j] = (x[s] * wt[s, None]).sum(0) / max(float(wt[s].sum()), 1e-9)
        if np.abs(new - c).max() < 1e-3:
            c = new
            break
        c = new
    return c


def _nearest_fill(labels: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Every unknown pixel takes the label of its nearest known pixel."""
    if known.all() or not known.any():
        return labels
    _, (iy, ix) = ndi.distance_transform_edt(~known, return_indices=True)
    return labels[iy, ix]


# ============================================================================================ ground


FLAT_GROUND_SHARE = 0.9


def ground(img: np.ndarray, tol: float = 6.0) -> Dict[str, object]:
    """The plain ground: the near-uniform colour connected to the frame, open space only (a thin ground-coloured
    band reaching into the figure, such as the white outline of lettering, is not ground).

    Returns dict(found, mask, colour (RGB 0..1), share, border_share, flat (one colour on at least 90% of it, 2 px
    in from the outline), spread (95th pct
    of the colour distance inside it, Lab units)).  ``found`` needs the colour to hold at least 40% of the frame's
    pixels and 8% of the picture; gaps under ~5 px in an outline do not let it leak into the figure."""
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    lab = _lab(img)
    ring = np.zeros((H, W), bool)
    ring[:2], ring[-2:], ring[:, :2], ring[:, -2:] = True, True, True, True
    q = np.round(img[ring] * 255.0 / 8.0).astype(np.int32)
    key = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, cnt = np.unique(key, return_counts=True)
    top = vals[cnt.argmax()]
    sel = key == top
    col_lab = np.median(lab[ring][sel], axis=0)
    d = np.sqrt(((lab - col_lab) ** 2).sum(-1))
    border_share = float((d[ring] < tol).mean())
    cand = d < tol
    out: Dict[str, object] = dict(found=False, mask=np.zeros((H, W), bool), colour=_rgb(col_lab[None, None])[0, 0],
                                  share=0.0, border_share=border_share, flat=False, spread=0.0)
    if border_share < 0.4:
        return out
    # flood from the frame through the candidate, closed off at gaps narrower than ~5 px
    er = cv2.erode(cand.astype(np.uint8), _disk(2), borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    n, cc = cv2.connectedComponents(er.astype(np.uint8), connectivity=4)
    on_frame = np.unique(cc[ring & er])
    on_frame = on_frame[on_frame > 0]
    g = np.isin(cc, on_frame)
    g = cv2.dilate(g.astype(np.uint8), _disk(3)).astype(bool) & cand
    # the candidate pixels the dilation reached by a different route stay figure unless connected to g
    n2, cc2 = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
    keep = np.unique(cc2[g])
    keep = keep[keep > 0]
    g2 = np.isin(cc2, keep) & cv2.dilate(g.astype(np.uint8), _disk(4)).astype(bool)
    g = g | (g2 & cand)
    # the ground is open space: a thin ground-coloured band that reaches into the figure (the white outline of
    # lettering, a white collar, a die-cut sticker border) belongs to the drawing, not the ground
    S = max(H, W)
    r_o = max(3, int(round(0.006 * S)))
    opened = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_OPEN, _disk(r_o), borderType=cv2.BORDER_CONSTANT,
                              borderValue=1)
    g = g & cv2.dilate(opened, _disk(max(2, r_o // 2))).astype(bool)
    share = float(g.mean())
    if share < 0.08:
        return out
    # exactly flat: one colour over the ground's inside (2 px in from the outline, where anti-aliasing belongs);
    # soft effects drawn on the ground (a glow, a drop shadow) may keep their own pixels, so 90% of it is enough
    # (a generated off-white ground holds its most common colour on 39-63% of its pixels)
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    inner = cv2.erode(g.astype(np.uint8), _disk(2), borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    gp = u8[inner if inner.any() else g].astype(np.int64)
    key = gp[:, 0] * 65536 + gp[:, 1] * 256 + gp[:, 2]
    _, kc = np.unique(key, return_counts=True)
    flat = bool(kc.max() >= FLAT_GROUND_SHARE * len(key))
    out.update(found=True, mask=g, colour=np.median(img[g], axis=0), share=share, flat=flat,
               spread=float(np.percentile(d[g], 95)))
    return out


def ground_colour(colour: np.ndarray) -> np.ndarray:
    """The clean ground colour: pure white for a near-white ground, else the ground's own median colour."""
    c = np.asarray(colour, np.float32)
    lab = _lab(c[None, None])[0, 0]
    if lab[0] > 92 and np.hypot(lab[1], lab[2]) < 4:
        return np.ones(3, np.float32)
    return np.round(c * 255) / 255


def clean_ground(img: np.ndarray, mask: Optional[np.ndarray] = None,
                 gr: Optional[Dict[str, object]] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """The plain ground made exactly one colour (pure white when near white) where it is plain: near its colour
    and flat.  Anything graded on the ground (a glow ring, a drop shadow, haze) keeps its own pixels, moved only by
    the ground's own colour shift, and fades into the cleaned ground; the light fringe hugging a dark outline (at
    most 2 px between the outline and the plain ground) goes.  Lettering and marks on the ground keep their
    anti-aliased edge; white that belongs to the drawing (a letter's outline, a sticker border) is not ground.

    ``mask`` limits the clean to an area; ``gr`` is ``ground(img)`` when the caller has it.  Returns (picture,
    changed (bool: the pixels the clean owns: the ground and the fringe), info: found, before / after colour,
    share (of the picture), plain (share of the ground made exactly one colour), soft (share of the ground that
    kept its own graded pixels), fringe_px, weight (float: how much of each pixel is the clean's))."""
    img = np.asarray(img, np.float32)[..., :3]
    H, W = img.shape[:2]
    S = float(max(H, W))
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    gr = ground(img) if gr is None else gr
    none = np.zeros((H, W), bool)
    if not gr["found"]:
        return img.copy(), none, dict(found=False, share=0.0, plain=0.0, soft=0.0, fringe_px=0,
                                      weight=np.zeros((H, W), np.float32))
    g = np.asarray(gr["mask"], bool) & m
    before = np.asarray(gr["colour"], np.float32)
    gcol = ground_colour(before)
    lab = _lab(img)
    d = np.sqrt(((lab - _lab(before[None, None])[0, 0]) ** 2).sum(-1))
    cand = d < 6.0
    # enclosed pockets that are clearly background (the ground seen inside a glow ring): open space of the ground
    # colour, as wide as the ground itself must be, cut off from the frame by a soft effect, not by drawn outlines
    # (a white apron or a gap the figure's lines close keeps its own pixels)
    dark0 = lab[..., 0] < _lab(before[None, None])[0, 0][0] - 40.0
    r_o = max(3, int(round(0.006 * S)))
    wide = cv2.morphologyEx((cand & ~g).astype(np.uint8), cv2.MORPH_OPEN, _disk(r_o))
    n_p, cc_p, st_p, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    if n_p > 1:
        ccd = cv2.dilate(cc_p.astype(np.float32), _disk(r_o + 3)).astype(np.int32)
        rim = (ccd > 0) & (cc_p == 0)
        rim_n = np.maximum(np.bincount(ccd[rim], minlength=n_p), 1)
        rim_dark = np.bincount(ccd[rim], weights=dark0[rim].astype(np.float64), minlength=n_p) / rim_n
        ok_p = (st_p[:, 4] >= (0.015 * S) ** 2) & (rim_dark < 0.05)
        ok_p[0] = False
        g = g | (cand & cv2.dilate(ok_p[cc_p].astype(np.uint8), _disk(max(2, r_o // 2))).astype(bool) & m)
    # the light fringe: a near-ground pixel within 2 px of a dark outline and of the ground
    dark = lab[..., 0] < _lab(before[None, None])[0, 0][0] - 40.0
    near_dark = cv2.dilate(dark.astype(np.uint8), _disk(2)).astype(bool)
    fr_c = (d < 14.0) & near_dark & cv2.dilate(g.astype(np.uint8), _disk(2)).astype(bool) & ~dark & m
    # lettering and marks apart from the figure keep their anti-aliased edge
    fig = ~np.asarray(gr["mask"], bool)
    n_, cc_, st_, _ = cv2.connectedComponentsWithStats(fig.astype(np.uint8), connectivity=8)
    if n_ > 2:
        apart = np.r_[False, st_[1:, 4] < 0.2 * st_[1:, 4].max()][cc_]
        fr_c &= ~cv2.dilate(apart.astype(np.uint8), _disk(2)).astype(bool)
    # plain: the colour distance, averaged over the near-ground pixels round it, stays small (noise averages out;
    # a graded effect does not)
    db = _masked_blur(d, cand & ~fr_c, 1.5)
    w = (1.0 - _smoothstep(db, 2.0, 4.0)).astype(np.float32) * g
    plain = w >= 0.999
    fringe = fr_c & cv2.dilate(plain.astype(np.uint8), _disk(2)).astype(bool)
    shift = (gcol - before).astype(np.float32)
    out = img.copy()
    gi = g & ~plain
    out[gi] = np.clip(img[gi] + shift, 0, 1) * (1 - w[gi][:, None]) + gcol * w[gi][:, None]
    out[plain] = gcol
    out[fringe] = gcol
    weight = np.maximum(g.astype(np.float32), fringe.astype(np.float32))
    n_g = max(1, int(g.sum()))
    # the soft effects kept: graded light pixels on and beside the ground (not plain, not the fringe, away from the
    # dark outlines), which a threshold at the ground colour would have cut
    reach = cv2.dilate(g.astype(np.uint8), _disk(max(3, int(round(0.02 * S))))).astype(bool)
    soft = reach & m & ~plain & ~fringe & ~near_dark & (d > 2.0) & (d < 25.0)
    info = dict(found=True, before=before, after=gcol, share=float(g.mean()), plain=float(plain.sum()) / n_g,
                soft=float(soft.sum()) / n_g, soft_mask=soft, fringe_px=int((fringe & ~g).sum()), weight=weight,
                flat=bool(gr["flat"]))
    return out.astype(np.float32), g | fringe, info


# ============================================================================================ lines


def dark_lines(L: np.ndarray, S: float, weak=6.0, strong=14.0) -> Tuple[np.ndarray, np.ndarray]:
    """(ridge strength L* units, line mask): thin structures darker than a closing of L*, hysteresis-grown from
    strong cores.  On a dark ground the thresholds scale down with its lightness (a line in black hair is a
    smaller L* step than one on skin)."""
    k = max(7, int(round(0.006 * S)) | 1)
    closed = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ridge = np.maximum(closed - L, 0).astype(np.float32)
    rel = np.clip(closed / 60.0, 0.4, 1.0)
    weak = weak * rel
    strong = strong * rel
    lo = ridge > weak
    hi = ridge > strong
    n, cc = cv2.connectedComponents(lo.astype(np.uint8), connectivity=8)
    ok = np.zeros(n, bool)
    ok[np.unique(cc[hi])] = True
    ok[0] = False
    return ridge, ok[cc]


# ============================================================================================ focus


def face_guess(lab: np.ndarray, fig: np.ndarray) -> Optional[Tuple[float, float, float, np.ndarray, bool]]:
    """(x, y, radius px, skin mask, sure) of the likely face: a skin-coloured area in the upper part of the
    figure, preferring one with a pair of dark eye marks inside its outline and hair right above it (a raised arm
    or a hand has neither); the mask is that area's own skin pixels (the lines round the mouth and the hair cut it off).
    ``sure``: the area has a pair of eye marks and scores at least 1.5 times the next one."""
    H, W = fig.shape
    ys, xs = np.nonzero(fig)
    if len(ys) < 100:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a))
    raw = fig & (L > 55) & (L < 97) & (C > 5) & (C < 45) & (h > 15) & (h < 85)
    skin = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_OPEN, _disk(2)).astype(bool)
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_CLOSE, _disk(4)).astype(bool)
    n, cc, st, cen = cv2.connectedComponentsWithStats(skin.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    dark = fig & (L < 45)
    scored = []
    for i in range(1, n):
        area = st[i, 4]
        cy = cen[i][1]
        if area < 0.002 * H * W:
            continue
        t = (cy - y0) / max(1, y1 - y0)
        x, y, w, h = st[i, :4]
        p = max(3, int(0.15 * max(w, h)))
        sy, sx = slice(max(0, y - p), min(H, y + h + p)), slice(max(0, x - p), min(W, x + w + p))
        ci = (cc[sy, sx] == i).astype(np.uint8)
        # eyes: dark blobs inside the skin's outline (its convex hull), not touching its edge
        cnts, _ = cv2.findContours(ci, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(ci)
        cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
        inner = cv2.erode(hull, _disk(2)).astype(bool)
        dk = dark[sy, sx] & inner
        kd, cd, sd, cdn = cv2.connectedComponentsWithStats(dk.astype(np.uint8), connectivity=8)
        r_i = np.sqrt(area / np.pi)
        blobs = []
        edge_zone = ~cv2.erode(inner.astype(np.uint8), _disk(2)).astype(bool)
        for j in range(1, kd):
            a_j = sd[j, 4]
            if (0.01 * r_i * r_i <= a_j <= 0.2 * r_i * r_i and not ((cd == j) & edge_zone).any()
                    and max(sd[j, 2], sd[j, 3]) < 4 * min(sd[j, 2], sd[j, 3]) + 2):
                blobs.append(cdn[j])
        # a pair of eyes: two such blobs side by side (about level, half to one and a half radii apart)
        eyes = 0
        for ja in range(len(blobs)):
            for jb in range(ja + 1, len(blobs)):
                dx, dy = abs(blobs[ja][0] - blobs[jb][0]), abs(blobs[ja][1] - blobs[jb][1])
                if 0.4 * r_i <= dx <= 1.6 * r_i and dy <= 0.35 * dx:
                    eyes = 2
        if not eyes and blobs:
            eyes = 1
        # hair: figure (not skin, not ground) right above the skin
        ring = cv2.dilate(ci, _disk(4)).astype(bool) & ~ci.astype(bool)
        top = np.zeros_like(ring)
        top[: max(1, (y - sy.start) + h // 3 + p // 2)] = True
        rt = ring & top
        hair = float((rt & fig[sy, sx] & ~skin[sy, sx]).sum()) / max(1, int(rt.sum()))
        pos = 1.0 if t < 0.3 else (0.6 if t < 0.5 else 0.2)
        s = np.sqrt(area) * pos * hair ** 3 * (1.0 + (3.0 if eyes == 2 else 0.5 * eyes))
        scored.append((s, i, eyes))
    if not scored:
        return None
    scored.sort(key=lambda q: -q[0])
    s0, best, eyes0 = scored[0]
    sure = eyes0 == 2 and (len(scored) == 1 or s0 >= 1.5 * scored[1][0])
    r = float(np.sqrt(st[best, 4] / np.pi))
    own = raw & (cc == best)
    k, c2, s2, _ = cv2.connectedComponentsWithStats(own.astype(np.uint8), connectivity=4)
    if k > 1:
        own = c2 == 1 + int(np.argmax(s2[1:, 4]))
    return float(cen[best][0]), float(cen[best][1]), r, own, sure


# ============================================================================================ rebuild


def _drop_small(label: np.ndarray, n: int, keep_id: int, wf: np.ndarray, near_px: float,
                far_px: float) -> np.ndarray:
    """Shapes (4-connected) under the minimum size (near_px at the focus, far_px away) take their neighbours'
    labels; label keep_id (the ground) is never dropped, nor is a shape that only the ground surrounds (a mark or a
    letter drawn on the ground)."""
    H, W = label.shape
    for _ in range(2):
        drop = np.zeros((H, W), bool)
        # a pixel with a 4-neighbour of another label that is not the ground
        pad = np.pad(label, 1, mode="edge")
        other = np.zeros((H, W), bool)
        for nb in (pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]):
            other |= (nb != label) & (nb != keep_id) & (nb >= 0)
        for j in range(n):
            if j == keep_id:
                continue
            bj = (label == j).astype(np.uint8)
            if not bj.any():
                continue
            k, cc, stt, cen = cv2.connectedComponentsWithStats(bj, connectivity=4)
            if k <= 1:
                continue
            cx = np.clip(cen[1:, 0].astype(int), 0, W - 1)
            cy = np.clip(cen[1:, 1].astype(int), 0, H - 1)
            thr = near_px * wf[cy, cx] + far_px * (1 - wf[cy, cx])
            touches = np.bincount(cc.ravel(), weights=other.ravel(), minlength=k)[1:] > 0
            if keep_id < 0:
                touches[:] = True
            drop |= np.r_[False, (stt[1:, 4] < thr) & touches][cc]
        if not drop.any():
            break
        ok = (label >= 0) & ~drop
        label = _nearest_fill(np.where(ok, label, -1), ok)
    return _nearest_fill(label, label >= 0)


def _merge_blots(label: np.ndarray, pal_mat: np.ndarray, wf: np.ndarray, far_px: float,
                 m: np.ndarray) -> np.ndarray:
    """Compact shapes (bounding box filled at least 40%, aspect under 3) smaller than far_px * (1 - focus weight)
    whose whole 4-neighbour ring is one other label of the same material take that label."""
    H, W = label.shape
    out = label.copy()
    k3 = np.ones((3, 3), np.uint8)
    for j in np.unique(label[m]):
        if j < 0 or pal_mat[j] < 0:
            continue
        bj = ((label == j) & m).astype(np.uint8)
        k, cc, stt, cen = cv2.connectedComponentsWithStats(bj, connectivity=4)
        for i in range(1, k):
            x, y, w, h, a = stt[i]
            cx, cy = min(W - 1, int(cen[i][0])), min(H - 1, int(cen[i][1]))
            if a >= far_px * (1.0 - wf[cy, cx]) or a < 1:
                continue
            if a < 0.4 * w * h or max(w, h) > 3 * min(w, h):
                continue
            y0, y1, x0, x1 = max(0, y - 1), min(H, y + h + 1), max(0, x - 1), min(W, x + w + 1)
            ci = (cc[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = (cv2.dilate(ci, k3) > 0) & (ci == 0)
            nb = np.unique(label[y0:y1, x0:x1][ring])
            if len(nb) == 1 and nb[0] >= 0 and pal_mat[nb[0]] == pal_mat[j]:
                out[y0:y1, x0:x1][ci > 0] = nb[0]
    return out


def keep_areas(img: np.ndarray, lab: np.ndarray, fig: np.ndarray, lines: np.ndarray, base: np.ndarray,
               gmask: np.ndarray, face_skin: np.ndarray, S: float, st: float) -> Dict[str, np.ndarray]:
    """The parts of the figure that are not an airbrushed gradient between lines, by kind (bool masks):
    lettering and marks (figure parts apart from the main figure on a plain ground), pattern (dense fine structure
    between the lines: plaid, lace, piped cream, embroidery), glow (a small bright core much lighter than its
    surroundings and its halo), face marks (nose, mouth corners, hatching on the face skin) and thin details
    (thin light or dark structures that are not lines: laces, chains, trims)."""
    H, W = fig.shape
    L = lab[..., 0]
    out: Dict[str, np.ndarray] = {}
    if gmask.any():
        n, cc, stt, _ = cv2.connectedComponentsWithStats(fig.astype(np.uint8), connectivity=8)
        if n > 2:
            big = stt[1:, 4].max()
            out["lettering and marks"] = np.r_[False, stt[1:, 4] < 0.2 * big][cc] & fig
    # pattern: the share of edge pixels in a small window of the line-free picture
    lb = cv2.GaussianBlur(_lab(base), (0, 0), 0.8)
    gy, gx = np.gradient(lb, axis=(0, 1))
    gm = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    nol = ~cv2.dilate(lines.astype(np.uint8), _disk(2)).astype(bool)
    sil = ~cv2.dilate(gmask.astype(np.uint8), _disk(3)).astype(bool)      # the silhouette is no pattern
    nol &= sil
    # edges between the lines, plus the lines themselves (an emblem or lace is drawn with them)
    edge = ((gm > 2.2) & nol | lines) & fig & sil
    win = int(max(9, 0.012 * S)) | 1
    box = lambda x: cv2.boxFilter(x.astype(np.float32), -1, (win, win))  # noqa: E731
    dens = box(edge) / np.maximum(box(fig & sil), 1e-3)
    # orientation coherence of the edges: strands of hair run one way, a plaid, lace or piped cream runs many ways
    Lg = lb[..., 0]
    gxx, gyy = np.gradient(Lg, axis=1), np.gradient(Lg, axis=0)
    jxx, jyy, jxy = box(gxx * gxx * edge), box(gyy * gyy * edge), box(gxx * gyy * edge)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    thr = 0.16 + 0.2 * st
    tex = fig & (((dens > thr) & (coh < 0.55)) | (dens > 2.5 * thr))
    tex = cv2.morphologyEx(tex.astype(np.uint8), cv2.MORPH_OPEN, _disk(2))
    tex = cv2.morphologyEx(tex, cv2.MORPH_CLOSE, _disk(3))
    n, cc, stt, _ = cv2.connectedComponentsWithStats(tex, connectivity=8)
    tex = np.r_[False, stt[1:, 4] >= (0.015 * S) ** 2][cc]
    out["pattern"] = cv2.dilate(tex.astype(np.uint8), _disk(2)).astype(bool) & fig
    # glow: a small core much lighter than its surroundings, and the soft halo round it
    # (on the line-free picture: thin dark lines must not make every light fill a "core")
    kb = int(max(15, 0.05 * S)) | 1
    Lb0 = lb[..., 0]
    th_big = Lb0 - cv2.morphologyEx(Lb0, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb)))
    C = np.hypot(lab[..., 1], lab[..., 2])
    core = fig & (L > 90) & (th_big > 50) & (C > 20)
    n, cc, stt, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    core = np.r_[False, (stt[1:, 4] >= 9) & (stt[1:, 4] < (0.04 * S) ** 2)
                 & (stt[1:, 4] > 0.3 * stt[1:, 2] * stt[1:, 3])][cc]
    if core.any():
        halo = cv2.dilate(core.astype(np.uint8), _disk(max(3, int(0.035 * S)))).astype(bool)
        out["glow"] = halo & (th_big > 5) & (gm < 3.0) & fig | cv2.dilate(core.astype(np.uint8), _disk(2)).astype(bool)
    # soft light: a white core with a soft edge inside a bright saturated colour (a penlight, a lamp): the core and
    # the colour round it keep their own pixels
    white = fig & (L > 90) & (C < 18)
    n, cc, stt, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    if n > 1:
        ccd = cv2.dilate(cc.astype(np.float32), _disk(2)).astype(np.int32)
        ring = (ccd > 0) & (cc == 0) & fig
        cnt = np.maximum(np.bincount(ccd[ring], minlength=n), 1)
        g_r = np.bincount(ccd[ring], weights=gm[ring], minlength=n) / cnt
        c_r = np.bincount(ccd[ring], weights=C[ring], minlength=n) / cnt
        l_r = np.bincount(ccd[ring], weights=L[ring], minlength=n) / cnt
        ok = (stt[:, 4] >= 12) & (g_r < 4.0) & (c_r > 30.0) & (l_r > 60.0)
        ok[0] = False
        cores = ok[cc]
        if cores.any():
            halo = cv2.dilate(cores.astype(np.uint8), _disk(max(3, int(0.015 * S)))).astype(bool) & fig & \
                (gm < 4.0) & (L > 55)
            out["glow"] = out.get("glow", np.zeros((H, W), bool)) | halo | \
                cv2.dilate(cores.astype(np.uint8), _disk(2)).astype(bool)
    # dark material (black cloth, near-black hair): its drawing is light lines and highlight edges the shapes
    # cannot follow; below strength 0.7 it keeps its own pixels, thin light details inside it included
    if st < 0.7:
        Ld = cv2.GaussianBlur(Lb0, (0, 0), max(1.0, 0.003 * S))
        dk = ((Ld < 28.0) & fig).astype(np.uint8)
        dk = cv2.morphologyEx(dk, cv2.MORPH_CLOSE, _disk(max(2, int(round(0.006 * S)))))
        dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, _disk(max(2, int(round(0.004 * S)))))
        n, cc, stt, _ = cv2.connectedComponentsWithStats(dk, connectivity=8)
        dk = np.r_[False, stt[1:, 4] >= (0.02 * S) ** 2][cc] & fig
        if dk.any():
            out["dark material"] = dk
    # face marks: small structure on the face skin (DoG of lightness or redness)
    if face_skin.sum() > 200:
        zone = ndi.binary_fill_holes(cv2.dilate(face_skin.astype(np.uint8), _disk(3)).astype(bool)) & fig
        Lb = cv2.GaussianBlur(L, (0, 0), 1.5)
        ab = cv2.GaussianBlur(lab[..., 1], (0, 0), 1.5)
        mk = zone & ((np.abs(L - Lb) > 5.0) | (np.abs(lab[..., 1] - ab) > 4.0)) & ~lines
        n, cc, stt, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        small = (stt[1:, 4] >= 4) & (np.maximum(stt[1:, 2], stt[1:, 3]) <= 0.03 * S)
        mk = np.r_[False, small][cc]
        out["face marks"] = cv2.dilate(mk.astype(np.uint8), _disk(1)).astype(bool) & zone
    # thin details: thin light or dark structures that are not lines
    k5 = int(max(5, 0.005 * S)) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5, k5))
    Lr = cv2.GaussianBlur(L, (0, 0), 0.7)
    wt = Lr - cv2.morphologyEx(Lr, cv2.MORPH_OPEN, el)
    bt = cv2.morphologyEx(Lr, cv2.MORPH_CLOSE, el) - Lr
    thin = fig & ((wt > 12 + 8 * st) | (bt > 12 + 8 * st)) & ~cv2.dilate(lines.astype(np.uint8), _disk(1)).astype(bool)
    n, cc, stt, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    thin = np.r_[False, np.maximum(stt[1:, 2], stt[1:, 3]) >= 0.008 * S][cc]
    out["thin details"] = cv2.dilate(thin.astype(np.uint8), _disk(1)).astype(bool) & fig
    # fine marks: short or faint drawn strokes and dots (blush hatching, lace, a seam, stitches)
    fm = _fine_marks(img, fig) & ~cv2.dilate(lines.astype(np.uint8), _disk(1)).astype(bool)
    out["fine marks"] = cv2.dilate(fm.astype(np.uint8), _disk(1)).astype(bool) & fig
    return out


def _meanshift(rgb: np.ndarray, sp: float, sr: float) -> np.ndarray:
    u8 = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
    return cv2.pyrMeanShiftFiltering(u8, float(sp), float(sr), maxLevel=1).astype(np.float32) / 255.0


def rebuild(img: np.ndarray, mask: Optional[np.ndarray] = None, strength: Optional[float] = None,
            focus: Optional[Tuple[float, float]] = None, keep: Optional[np.ndarray] = None,
            ground_clean: bool = True, fine: Optional[np.ndarray] = None,
            ground_only: bool = False, flat: bool = False) -> Tuple[np.ndarray, Dict[str, object]]:
    """The figure redrawn as flat colour shapes under its own lines.  img float32 RGB 0..1; mask bool (default the
    whole picture); strength 0..1 (fewer colours, bigger smallest shape); focus (x, y) 0..1 or None (a face
    guess); keep bool mask of an area that keeps the original pixels exactly (a soft seam outside it); fine bool
    mask of an area drawn at the finest level; ground_only: only the plain ground made one colour and the light
    fringe at the silhouette removed, nothing inside the figure touched.  Returns (picture, info)."""
    flat_mode = bool(flat)
    img = np.asarray(img, np.float32)[..., :3]
    H, W = img.shape[:2]
    S = float(max(H, W))
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    info: Dict[str, object] = {}
    lab = _lab(img)
    L = lab[..., 0]
    # ---- ground
    gr = ground(img) if ground_clean else dict(found=False)
    # the default strength: 0.35 on a plain ground, 0.1 for a figure in a scene (no plain ground)
    if strength is None:
        strength = 0.35 if gr["found"] else 0.1
    st = float(np.clip(strength, 0, 1))
    info["strength"] = st
    gmask = np.zeros((H, W), bool)
    gcol = gcol_lab = None
    if gr["found"]:
        gmask = gr["mask"] & m
        gcol = ground_colour(gr["colour"])
        gcol_lab = _lab(gcol[None, None])[0, 0]
        info["ground"] = dict(before=np.asarray(gr["colour"]), after=gcol, share=float(gmask.mean()),
                              flat=bool(gr["flat"]))
    fig = m & ~gmask
    if fig.sum() < 64 or ground_only:
        out = img.copy()
        if gcol is not None:
            out, _, gi = clean_ground(img, m, gr=gr)
            info["fringe_px"] = gi["fringe_px"]
            info["ground"].update(soft=gi["soft"], plain=gi["plain"])
        out = _keep_exact(out, img, keep, m)
        info.update(figure_px=int(fig.sum()) if ground_only else 0, figure=fig, colours=0, materials=0, line_px=0,
                    ground_only=bool(ground_only))
        return out, info

    # ---- focus weight: 1 on the face (finest), 0 far away
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    fg = face_guess(lab, fig)
    in_fine = False
    if fine is not None and focus is None:
        # --fine names the face: when the guess is elsewhere, the face is guessed inside the fine area
        fz = np.asarray(fine, bool)
        if fz.any() and (fg is None or not fz[min(H - 1, int(fg[1])), min(W - 1, int(fg[0]))]):
            fg2 = face_guess(lab, fig & fz)
            if fg2 is not None:
                fg, in_fine = fg2, True
    if focus is not None:
        fx, fy = focus[0] * W, focus[1] * H
        fr = 0.06 * S
        if fg is not None and np.hypot(fg[0] - fx, fg[1] - fy) < 2.0 * fg[2]:
            fr = fg[2]
        info["focus"] = (fx / W, fy / H, "given")
    elif fg is not None:
        fx, fy, fr = fg[:3]
        info["focus"] = (fx / W, fy / H, "the face inside --fine" if in_fine else
                         "face guess: skin with hair right above it in the figure's upper part"
                         + (", a pair of eyes in it" if fg[4] else
                            "; unsure (no pair of eyes found there): if the face is elsewhere, --fine <face box>"))
        info["focus_sure"] = bool(fg[4])
    else:
        ys_, xs_ = np.nonzero(fig)
        fx, fy, fr = float(xs_.mean()), float(np.percentile(ys_, 12)), 0.06 * S
        info["focus"] = (fx / W, fy / H, "the top of the figure")
    d = np.hypot(xx - fx, yy - fy)
    wf = 1.0 - _smoothstep(d, 1.2 * fr, 2.5 * fr + 0.08 * S)
    if fine is not None:
        wf = np.maximum(wf, cv2.GaussianBlur(np.asarray(fine, np.float32), (0, 0), 0.01 * S))
    face_skin = np.zeros((H, W), bool)
    if fg is not None and np.hypot(fg[0] - fx, fg[1] - fy) < 2.0 * fg[2]:
        face_skin = fg[3] & m

    # ---- lines: thin dark ridges, not dark masses (black hair, a black coat are fill); away from the focus only
    # the strong strokes stay lines (strand clutter and faint creases join the fill, as a person leaves them out)
    far = 1.0 - wf
    if gcol_lab is not None:
        # the silhouette is always drawn: lines along the ground (and the ground seen between locks) keep the
        # near-focus threshold
        gl = gmask | (np.sqrt(((lab - gcol_lab) ** 2).sum(-1)) < 4.0)
        sil = cv2.dilate(gl.astype(np.uint8), _disk(max(3, int(round(0.005 * S))))).astype(np.float32)
        far = far * (1.0 - cv2.GaussianBlur(sil, (0, 0), 2.0))
    # (a line grows from a strong core only through pixels at least a third as strong: a faint strand line
    # attached to an outline is judged on its own, not kept because it touches the outline)
    strong = 14.0 + (10.0 + 16.0 * st) * far
    ridge, lines = dark_lines(L, S, weak=np.maximum(8.0, 0.35 * strong), strong=strong)
    dark = (L < 40).astype(np.uint8)
    dark_mass = cv2.morphologyEx(dark, cv2.MORPH_OPEN, _disk(max(2, int(round(0.0025 * S))))).astype(bool)
    lines &= ~(dark_mass & (ridge < 8.0))
    lines &= cv2.dilate(fig.astype(np.uint8), _disk(1)).astype(bool)
    n, cc, stt, _ = cv2.connectedComponentsWithStats(lines.astype(np.uint8), connectivity=8)
    if n > 1:
        peak = np.asarray(ndi.maximum(ridge, cc, index=np.arange(n)))
        span = np.maximum(stt[:, 2], stt[:, 3])
        okl = (span >= (0.008 + 0.02 * st) * S) | (peak > 35 + 10 * st)
        okl[0] = False
        lines = okl[cc]
    info["line_px"] = int(lines.sum())

    # ---- the colour under the lines: line pixels take the nearest fill, then mean-shift flattening (fine near
    # the focus, coarse away from it): plateaus with the picture's own shape edges
    # only the line cores leave the fill estimate: a light pixel the line mask grew over keeps its own colour
    known = fig & ~(lines & (ridge > 12.0))
    # a faint line left out is painted over by the colour beside it (it must not steer the shapes)
    rel = np.clip((L + ridge) / 60.0, 0.4, 1.0)
    dropped = fig & (ridge > 5.0 * rel) & ~lines & ~dark_mass
    dropped = cv2.dilate(dropped.astype(np.uint8), _disk(1)).astype(bool) & fig & ~lines & (ridge > 2.0)
    ys0, xs0 = np.nonzero(cv2.dilate(m.astype(np.uint8), _disk(4)))
    by0, by1, bx0, bx1 = ys0.min(), ys0.max() + 1, xs0.min(), xs0.max() + 1
    _, (iy, ix) = ndi.distance_transform_edt(~((known & ~dropped) | gmask), return_indices=True)
    base = img[iy, ix]
    if gcol is not None:
        base[gmask] = gcol
    crop = (slice(by0, by1), slice(bx0, bx1))
    fine = _meanshift(base[crop], max(3.0, 0.003 * S), 9.0 + 3.0 * st)
    coarse = _meanshift(base[crop], max(6.0, (0.004 + 0.012 * st) * S), 12.0 + 18.0 * st)
    flab = np.zeros_like(lab)
    wfc = wf[crop][..., None]
    flab[crop] = _lab(fine) * wfc + _lab(coarse) * (1 - wfc)
    rlab = lab.copy()                       # the fine field: what a detail should look like
    rlab[crop] = _lab(fine)

    # ---- soft colour marks on the face (a blush): redness over the lit skin colour without the value drop of a
    # shadow; drawn as a soft tint after the shapes, so the shapes under it are the plain skin
    blush_a = np.zeros((H, W), np.float32)
    if face_skin.sum() > 200:
        lit = face_skin & (L > np.percentile(L[face_skin], 50))
        skin_base = np.median(lab[lit], axis=0)
        lb = cv2.GaussianBlur(lab, (0, 0), 2.0)
        ea = lb[..., 1] - skin_base[1]
        dl = skin_base[0] - lb[..., 0]
        zone = cv2.dilate(face_skin.astype(np.uint8), _disk(2)).astype(bool) & ~lines
        bl = zone & (ea > 4.0) & (ea < 20.0) & (dl < ea + 2.0)
        bl = cv2.morphologyEx(bl.astype(np.uint8), cv2.MORPH_OPEN, _disk(1)).astype(bool)
        n, cc, stt, _ = cv2.connectedComponentsWithStats(bl.astype(np.uint8), connectivity=8)
        big = np.r_[False, stt[1:, 4] >= max(40.0, (0.012 * S) ** 2)]
        bl = big[cc]
        if bl.any():
            blush_a = np.clip(_smoothstep(ea, 2.0, 9.0) * cv2.GaussianBlur(
                cv2.dilate(bl.astype(np.uint8), _disk(max(2, int(0.004 * S)))).astype(np.float32), (0, 0),
                max(1.5, 0.004 * S)), 0, 1).astype(np.float32)
            blush_a *= cv2.dilate(face_skin.astype(np.uint8), _disk(1)).astype(np.float32)
            flab[bl] = skin_base
        info["blush_px"] = int(bl.sum())

    # ---- ground-coloured pockets inside the figure (gaps between locks, the light fringe at the outline)
    palette: List[np.ndarray] = []
    pal_mat: List[int] = []
    label = np.full((H, W), -1, np.int32)
    G = -1
    if gcol_lab is not None:
        palette.append(gcol_lab.astype(np.float32))
        pal_mat.append(-1)
        G = 0
        dg = np.sqrt(((lab - gcol_lab) ** 2).sum(-1))
        # a pocket: a ground-coloured patch at least ~5 px wide (not a highlight streak); the fringe at the outline
        # is clean_ground's
        cand = fig & ~lines & (dg < 4.0)
        er = cv2.erode(cand.astype(np.uint8), _disk(2))
        n, cc = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
        hit = np.zeros(n, bool)
        hit[np.unique(cc[er > 0])] = True
        hit[0] = False
        pocket = hit[cc]
        label[gmask | pocket] = G
        known = known & ~pocket
        info["pocket_px"] = int(pocket.sum())

    # ---- materials: hue / chroma groups (lightness damped)
    # a dark colour's chroma counts more (a dark red lining is not a black coat)
    boost = np.clip(55.0 / (flab[..., 0] + 15.0), 1.0, 2.2)
    feat = np.dstack([flab[..., 1] * boost, flab[..., 2] * boost, flab[..., 0] * 0.4])
    rng = np.random.default_rng(0)
    if known.sum() < 20:
        known = fig.copy()
    pts_idx = np.flatnonzero(known.ravel())
    samp = pts_idx[rng.choice(len(pts_idx), min(len(pts_idx), 40000), replace=False)]
    fs = feat.reshape(-1, 3)[samp]
    cen = _kmeans(fs, int(round(20 - 12 * st)))
    merge_d = 5.0 + 6.0 * st
    par = list(range(len(cen)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    dd = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
    for i, j in sorted(((i, j) for i in range(len(cen)) for j in range(i + 1, len(cen))), key=lambda q: dd[q]):
        if dd[i, j] < merge_d:
            par[find(j)] = find(i)
    roots = sorted({find(i) for i in range(len(cen))})
    da = ((fs[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
    cnt = np.bincount(da, minlength=len(cen)).astype(np.float32)
    mcen = []
    for r in roots:
        ids = [i for i in range(len(cen)) if find(i) == r]
        w = cnt[ids]
        mcen.append((cen[ids] * w[:, None]).sum(0) / max(float(w.sum()), 1.0))
    mcen = np.array(mcen, np.float32)
    K = len(mcen)
    score = np.empty((K, H, W), np.float32)
    for k in range(K):
        dk = ((feat - mcen[k]) ** 2).sum(-1)
        score[k] = cv2.GaussianBlur(np.exp(-dk / (2 * 6.0 ** 2)).astype(np.float32), (0, 0), 0.8)
    mat = score.argmax(0)
    del score
    info["materials"] = K

    # ---- lightness tiers inside each material (base, shadow, highlight), from the material's own spread
    n_known = max(1, int(known.sum()))
    sg_far = max(2.0, 0.006 * S)
    for k in range(K):
        Mk = (mat == k) & known
        n_k = int(Mk.sum())
        if n_k == 0:
            continue
        # the tier field: the flattened lightness half-mixed with a lightness blurred inside the material, so a
        # tier border on a gentle gradient is a smooth curve and one at a drawn shadow edge stays there
        ys_k, xs_k = np.nonzero(Mk)
        pad = int(3 * sg_far) + 2
        sy = slice(max(0, ys_k.min() - pad), min(H, ys_k.max() + 1 + pad))
        sx = slice(max(0, xs_k.min() - pad), min(W, xs_k.max() + 1 + pad))
        Lc = flab[sy, sx, 0]
        Mc = Mk[sy, sx]
        wfc_k = wf[sy, sx]
        Lg = _masked_blur(Lc, Mc, sg_far) * (1 - wfc_k) + _masked_blur(Lc, Mc, 1.0) * wfc_k
        Lt = (0.5 * Lc + 0.5 * Lg)[Mc]
        v = Lt
        spread = float(np.percentile(v, 97) - np.percentile(v, 3))
        frac = n_k / n_known
        nt = 1
        if spread > 7:
            nt = 2
        if spread > 16 and frac > 0.004:
            nt = 3
        if nt > 1:
            sub = v[rng.choice(len(v), min(len(v), 20000), replace=False)]
            tc = np.sort(_kmeans(sub[:, None], nt)[:, 0])
            tc = tc[np.r_[True, np.diff(tc) > 5.0]]
        else:
            tc = np.array([np.median(v)], np.float32)
        bnd = (tc[:-1] + tc[1:]) / 2
        t = np.searchsorted(bnd, Lt)
        for j in range(len(tc)):
            sel_t = t == j
            if not sel_t.any():
                continue
            c = np.median(flab[Mk][sel_t], axis=0)
            palette.append(c.astype(np.float32))
            pal_mat.append(k)
            idx = np.flatnonzero(Mk.ravel())[sel_t]
            label.ravel()[idx] = len(palette) - 1
    pal = np.array(palette, np.float32)
    nL = len(pal)
    info["colours"] = nL

    # ---- minimum shape size (smaller near the focus): small shapes join their neighbours
    min_far_px = max(30.0, ((0.003 + 0.022 * st) * S) ** 2)
    min_near_px = max(6.0, (0.0015 * S) ** 2)
    label = _drop_small(label, nL, G, wf, min_near_px, min_far_px)

    # ---- smooth shape borders (a small majority vote), then anti-aliased flat colour
    sv = max(3.0, (0.002 + 0.004 * st) * S)
    best = np.zeros((H, W), np.float32)
    newl = label.copy()
    present = [j for j in range(nL) if (label == j).any()]
    for j in present:
        oj = (label == j).astype(np.float32)
        s = cv2.GaussianBlur(oj, (0, 0), 1.0) * wf + cv2.GaussianBlur(oj, (0, 0), sv) * (1 - wf)
        better = s > best
        newl[better] = j
        best = np.maximum(best, s)
    label = np.where(m, newl, label)
    label = _drop_small(label, nL, G, wf, min_near_px, min_far_px)      # the vote can leave a remnant
    # a blot: a compact shape inside one other tier of its own material (mottling read as a tier) joins it, up to
    # a larger size away from the focus; a streak (a drawn highlight or shadow) stays
    label = _merge_blots(label, np.array(pal_mat), wf, max(80.0, ((0.03 + 0.02 * st) * S) ** 2), m)
    # ---- detail rescue (after the smoothing, so thin details stay thin): a structure the shapes swallowed (a trim,
    # a gem, an iris) that stands out from its shape in the fine field keeps a colour of its own (an existing
    # palette colour when one is close)
    T = 10.0 * wf + (12.0 + 22.0 * st) * (1 - wf) + 6.0 * st
    err = np.sqrt(((rlab - pal[np.maximum(label, 0)]) ** 2).sum(-1))
    lost = known & (err > T)
    # in a dark material the drawing is its light strands: long, clearly lighter streaks stay (as a person keeps
    # a few highlight strands in black hair)
    k_o = max(5, int(round(0.006 * S)) | 1)
    Lr = cv2.GaussianBlur(L, (0, 0), 0.7)
    tophat = Lr - cv2.morphologyEx(Lr, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_o, k_o)))
    base_L = pal[np.maximum(label, 0)][..., 0]
    streak = known & (base_L < 40.0) & (tophat > 8.0 + 4.0 * st) & (Lr - base_L > 6.0)
    if streak.any():
        n, cc, stt, _ = cv2.connectedComponentsWithStats(streak.astype(np.uint8), connectivity=8)
        longs = np.r_[False, np.maximum(stt[1:, 2], stt[1:, 3]) >= (0.015 + 0.01 * st) * S]
        lost |= longs[cc]
    if lost.any():
        n, cc, stt, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8), connectivity=8)
        ys_c = np.clip((stt[1:, 1] + stt[1:, 3] // 2), 0, H - 1)
        xs_c = np.clip((stt[1:, 0] + stt[1:, 2] // 2), 0, W - 1)
        need = 6.0 * wf[ys_c, xs_c] + 24.0 * (1 - wf[ys_c, xs_c])
        lost = np.r_[False, stt[1:, 4] >= need][cc]
    if lost.any():
        q = rlab[lost]
        dp = np.sqrt(((q[:, None, :] - pal[None]) ** 2).sum(-1))
        j = dp.argmin(1)
        far = dp[np.arange(len(q)), j] > 0.6 * T[lost]
        if far.any():
            kq = int(np.clip(far.sum() / 400, 1, 16))
            sub = q[far][rng.choice(int(far.sum()), min(int(far.sum()), 20000), replace=False)]
            newc = _kmeans(sub, kq)
            pal = np.concatenate([pal, newc.astype(np.float32)], 0)
            dn = np.sqrt(((q[far][:, None, :] - newc[None]) ** 2).sum(-1))
            j[far] = len(pal) - len(newc) + dn.argmin(1)
        label[lost] = j
        nL = len(pal)
        info["rescued_px"] = int(lost.sum())
        info["colours"] = nL

    # ---- one flat colour per shape (the mean of its own pixels); then anti-aliased over about a pixel
    from skimage.measure import label as _cc_label
    reg = _cc_label(label + 1, connectivity=1, background=0)
    nreg = int(reg.max()) + 1
    rep_l = np.zeros(nreg, np.int64)
    rep_l.ravel()[reg.ravel()] = label.ravel()
    # a border the original does not draw (a soft gradient cut into bands) goes: neighbouring shapes whose shared
    # border is soft in the original become one shape
    mat_of = np.full(len(pal), -3, np.int64)
    mat_of[:len(pal_mat)] = pal_mat
    reg_mat = np.where(rep_l == G, -1, mat_of[rep_l])
    reg_mat[0] = -4
    lg = cv2.GaussianBlur(lab, (0, 0), 1.0)
    gy_, gx_ = np.gradient(lg, axis=(0, 1))
    gmag = np.sqrt((gx_ ** 2 + gy_ ** 2).sum(-1))
    keys, vals = [], []
    for a_, b_, g_ in ((reg[:, :-1], reg[:, 1:], gmag[:, :-1] + gmag[:, 1:]),
                       (reg[:-1], reg[1:], gmag[:-1] + gmag[1:])):
        d_ = (a_ != b_) & (a_ > 0) & (b_ > 0)
        lo_, hi_ = np.minimum(a_[d_], b_[d_]).astype(np.int64), np.maximum(a_[d_], b_[d_]).astype(np.int64)
        keys.append(lo_ * nreg + hi_)
        vals.append(0.5 * g_[d_])
    if keys and sum(len(k_) for k_ in keys):
        keys_, vals_ = np.concatenate(keys), np.concatenate(vals)
        uk, inv = np.unique(keys_, return_inverse=True)
        mean_g = np.bincount(inv, weights=vals_) / np.maximum(np.bincount(inv), 1)
        ua, ub = uk // nreg, uk % nreg
        soft = (mean_g < 1.2 + 2.0 * st) & (reg_mat[ua] >= 0) & (reg_mat[ub] >= 0)
        # the default fill: regions bounded only by borders the original draws (every soft border joined)
        par_s = np.arange(nreg)

        def root_s(i):
            while par_s[i] != i:
                par_s[i] = par_s[par_s[i]]
                i = par_s[i]
            return i
        # (a region mostly outside the figure, the ground, joins nothing)
        in_fig = np.bincount(reg[fig].ravel(), minlength=nreg) >= 0.5 * np.maximum(
            np.bincount(reg.ravel(), minlength=nreg), 1)
        for q in np.flatnonzero(soft & in_fig[ua] & in_fig[ub]):
            ri, rj = root_s(int(ua[q])), root_s(int(ub[q]))
            if ri != rj:
                par_s[max(ri, rj)] = min(ri, rj)
        for i_ in range(nreg):
            par_s[i_] = root_s(i_)
        sup_reg = par_s[reg]
        # each group's colour range stays small: a soft border between two colours far apart (a gradient from
        # hair to skin) keeps its shapes apart
        rr0 = reg.ravel()
        cnt0 = np.maximum(np.bincount(rr0, minlength=nreg), 1).astype(np.float64)
        mu0 = np.stack([np.bincount(rr0, weights=rlab[..., c].ravel(), minlength=nreg) for c in range(3)], -1) / cnt0[:, None]
        lo_c, hi_c = mu0.copy(), mu0.copy()
        span_max = 10.0 + 10.0 * st
        par_r = np.arange(nreg)

        def root(i):
            while par_r[i] != i:
                par_r[i] = par_r[par_r[i]]
                i = par_r[i]
            return i
        cand = np.flatnonzero(soft)
        cand = cand[np.argsort(np.sqrt(((mu0[ua[cand]] - mu0[ub[cand]]) ** 2).sum(-1)), kind="stable")]
        n_merged = 0
        for q in cand:
            ri, rj = root(int(ua[q])), root(int(ub[q]))
            if ri == rj:
                continue
            lo_n, hi_n = np.minimum(lo_c[ri], lo_c[rj]), np.maximum(hi_c[ri], hi_c[rj])
            if np.sqrt(((hi_n - lo_n) ** 2).sum()) > span_max:
                continue
            r0, r1 = min(ri, rj), max(ri, rj)
            par_r[r1] = r0
            lo_c[r0], hi_c[r0] = lo_n, hi_n
            n_merged += 1
        for i_ in range(nreg):
            par_r[i_] = root(i_)
        reg = par_r[reg]
        info["soft_borders_merged"] = n_merged
    rr = reg.ravel()
    # every shape takes the colour of its own pixels (the fine field), never another shape's palette colour
    wk = known.ravel().astype(np.float64)
    cntk = np.bincount(rr, weights=wk, minlength=nreg)
    means = np.stack([np.bincount(rr, weights=rlab[..., c].ravel() * wk, minlength=nreg) for c in range(3)], -1) \
        / np.maximum(cntk, 1)[:, None]
    base_c = pal[rep_l]
    own = (cntk >= 1) & (rep_l != G)
    reg_col = np.where(own[:, None], means, base_c).astype(np.float32)
    reg_rgb = _rgb(reg_col[None])[0]
    flat_rgb = cv2.GaussianBlur(reg_rgb[reg], (0, 0), 0.6)
    if flat_mode or "sup_reg" not in locals():
        fill = flat_rgb
    else:
        # the designed shading stays: each region the original's lines and drawn steps bound is the original
        # smoothed inside it (noise and micro texture go, a gradient stays a gradient, a step stays where it was)
        sm_lab = _confined_blur(lab, np.where(fig, sup_reg, 0), fig & ~lines, max(2.0, 0.005 * S))
        fill = cv2.GaussianBlur(_rgb(sm_lab), (0, 0), 0.6)
        # where the fill strays far from the original (a strand gap, a trim, a crest the regions swallowed) the
        # original's own pixels stay
        ref = cv2.GaussianBlur(lab, (0, 0), 0.7)
        fl = _lab(fill)
        dE = np.sqrt(((fl - ref) ** 2).sum(-1))
        back = np.clip((dE - 7.0) / 5.0, 0, 1).astype(np.float32)
        # never a new extreme: a fill lighter or darker than every original pixel round it keeps the original
        k5 = np.ones((5, 5), np.uint8)
        hi_, lo_ = cv2.dilate(ref[..., 0], k5), cv2.erode(ref[..., 0], k5)
        ext = np.maximum(fl[..., 0] - hi_, lo_ - fl[..., 0])
        back = np.maximum(back, np.clip((ext - 2.0) / 3.0, 0, 1))
        # long thin structures (strand lines, trims, creases) keep their own pixels; short scratches go
        thin = cv2.dilate(_thin_detail(img, fig, body=True).astype(np.uint8), _disk(2)).astype(bool)
        back = np.maximum(back, thin.astype(np.float32))
        # the drawn lines with their anti-aliased rim keep their own pixels (a lash tip, a mouth outline)
        back = np.maximum(back, cv2.dilate(lines.astype(np.uint8), _disk(2)).astype(np.float32))
        # a border between two regions is a border the original draws: there the original's own anti-aliased edge
        # stays (the region labels are pixel steps)
        lf = np.where(fig, sup_reg, 0).astype(np.float32)
        k3 = np.ones((3, 3), np.uint8)
        bd = (cv2.dilate(lf, k3) != cv2.erode(lf, k3)) & fig
        back = np.maximum(back, cv2.dilate(bd.astype(np.uint8), k3).astype(np.float32))
        # the border between the fill and the kept pixels follows the original's own edge: the kept area grows a
        # little and fades over about two pixels, where the fill and the original agree
        back = np.maximum(back, cv2.dilate(back, np.ones((3, 3), np.uint8)))
        back = np.maximum(back, cv2.GaussianBlur(back, (0, 0), 1.2))
        fill = fill * (1 - back[..., None]) + img * back[..., None]
        info["smooth"] = True
    flat = fill
    # a soft border that stays (a gradient too wide for one colour) is drawn as a short soft blend, not a band edge
    gthr = 1.2 + 2.0 * st
    soft_px = np.zeros((H, W), bool)
    hard_px = np.zeros((H, W), bool)
    for a_, b_, g_, sl in ((reg[:, :-1], reg[:, 1:], gmag[:, :-1] + gmag[:, 1:], (slice(None), slice(0, -1))),
                           (reg[:-1], reg[1:], gmag[:-1] + gmag[1:], (slice(0, -1), slice(None)))):
        d_ = (a_ != b_) & (a_ > 0) & (b_ > 0)
        # a fade between two colours (hair into skin); shading inside one colour is rebuilt as shapes
        hue_ = np.sqrt(((reg_col[a_][..., 1:] - reg_col[b_][..., 1:]) ** 2).sum(-1)) >= 4.0
        soft_px[sl] |= d_ & (0.5 * g_ < gthr) & hue_
        hard_px[sl] |= d_ & (0.5 * g_ >= gthr)
    hard_px |= lines | (label == G)
    soft_zone = np.zeros((H, W), bool)
    if soft_px.any():
        # the gradient there keeps its own pixels (a soft fade from hair to skin stays a fade, not a band)
        rz = max(2, int(round(0.01 * S)))
        soft_zone = cv2.dilate(soft_px.astype(np.uint8), _disk(rz)).astype(bool) & \
            ~cv2.dilate(hard_px.astype(np.uint8), _disk(2)).astype(bool) & fig
    info["colours"] = int(len(np.unique(np.round(reg_col[np.unique(reg[m])] / 2), axis=0)))
    _sz = np.bincount(reg[fig].ravel(), minlength=nreg)
    info["shapes"] = int((_sz >= 30).sum())                 # shapes of at least 30 px (slivers under lines left out)

    # ---- the blush back as a soft tint (its own colour, lightly smoothed)
    if blush_a.any() and flat_mode:                         # (the default fill keeps a blush a gradient already)
        soft = cv2.GaussianBlur(img, (0, 0), 1.2)
        flat = flat * (1 - blush_a[..., None]) + soft * blush_a[..., None]
    flat_lab = _lab(flat)

    # ---- the lines over the new fill: coverage = how much darker than the fill the pixel was
    core = lines & (ridge > 10)
    ink = _masked_blur(lab, core, max(1.5, 0.0015 * S))
    Lu = flat_lab[..., 0]
    depth = Lu - ink[..., 0]
    alpha = np.clip((Lu - L) / np.maximum(depth, 1e-3), 0, 1)
    alpha = np.where(depth > 6.0, alpha, 0.0)
    alpha = _smoothstep(alpha, 0.12, 0.85)
    lm = cv2.dilate(lines.astype(np.uint8), _disk(1)).astype(bool)
    alpha = (alpha * lm).astype(np.float32)
    ink_rgb = _rgb(ink)
    # the line is the original's own line (its colour, its anti-aliasing) over the new fill
    res = flat * (1 - alpha[..., None]) + img * alpha[..., None]

    # ---- what is not an airbrushed gradient between lines keeps its own pixels
    kinds = keep_areas(img, lab, fig, lines, base, gmask, face_skin, S, st)
    if soft_zone.any():
        kinds["soft transitions"] = soft_zone
    marks = kinds.pop("lettering and marks", np.zeros((H, W), bool))
    soft_k = np.zeros((H, W), bool)
    for v_ in kinds.values():
        soft_k |= v_
    pocket_g = (label == G) if G >= 0 else np.zeros((H, W), bool)
    kw = np.maximum(soft_k.astype(np.float32), cv2.GaussianBlur(soft_k.astype(np.float32), (0, 0),
                                                                 1.5 if flat_mode else 2.5))
    kw = kw * (~pocket_g) * fig
    res = res * (1 - kw[..., None]) + img * kw[..., None]
    res[marks] = img[marks]
    taken = np.zeros((H, W), bool)
    shares = {}
    for name_, v_ in [("lettering and marks", marks)] + list(kinds.items()):
        v_ = v_ & fig & ~taken & ~(pocket_g & ~marks)
        shares[name_] = float(v_.sum()) / max(1, int(fig.sum()))
        taken |= v_
    info["kept"] = shares
    info["kept_masks"] = dict(kinds, **{"lettering and marks": marks})
    info["kept_share"] = float(sum(shares.values()))

    # ---- the result inside the area; the ground exactly one colour
    out = img.copy()
    out[m] = res[m]
    if gcol is not None:
        # the ground: the one clean every ground step shares (clean_ground: plain ground exactly one colour, soft
        # effects on it kept, the fringe at a dark outline gone)
        cg, _, gi = clean_ground(img, m, gr=gr)
        wgt = gi["weight"][..., None]
        out = out * (1 - wgt) + cg * wgt
        info["fringe_px"] = gi["fringe_px"]
        info["ground"].update(soft=gi["soft"], plain=gi["plain"])
        # a ground-coloured pocket inside the figure (a gap between strands, a white stripe) takes only the
        # ground's own shift, so it never steps against the pixels round it
        shift = np.asarray(gcol, np.float32) - np.asarray(gr["colour"], np.float32)
        inner = (label == G) & fig & m & ~marks & (gi["weight"] <= 0)
        out[inner] = np.clip(img[inner] + shift, 0, 1)
    out = _keep_exact(out, img, keep, m)
    if keep is not None:
        info["keep_px"] = int((np.asarray(keep, bool) & m).sum())
    info["figure_px"] = int(fig.sum())
    info["figure"] = fig
    return out.astype(np.float32), info



def _confined_blur(lab: np.ndarray, lbl: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """``lab`` smoothed with a Gaussian of ``sigma`` inside each label of ``lbl`` (never across a label border),
    weighted by ``w`` (pixels outside ``w`` take their label's smoothed value)."""
    out = lab.copy()
    H, W = lbl.shape
    pad = int(3 * sigma) + 2
    objs = ndi.find_objects(lbl)
    wf = w.astype(np.float32)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sy = slice(max(0, sl[0].start - pad), min(H, sl[0].stop + pad))
        sx = slice(max(0, sl[1].start - pad), min(W, sl[1].stop + pad))
        mk = lbl[sy, sx] == i
        wk = (wf[sy, sx] * mk).astype(np.float32)
        if wk.sum() < 1:
            continue
        den = cv2.GaussianBlur(wk, (0, 0), sigma)
        num = cv2.GaussianBlur(lab[sy, sx] * wk[..., None], (0, 0), sigma)
        ok = mk & (den > 1e-4)
        blk = out[sy, sx]
        blk[ok] = num[ok] / den[ok][:, None]
        # a pixel too far from any weighted pixel: the label's weighted mean
        far = mk & ~(den > 1e-4)
        if far.any():
            blk[far] = (lab[sy, sx][wk > 0] * wk[wk > 0][:, None]).sum(0) / wk.sum()
    return out

def _keep_exact(out: np.ndarray, img: np.ndarray, keep: Optional[np.ndarray], m: np.ndarray) -> np.ndarray:
    """Inside ``keep`` the original pixels exactly; a soft seam (about 3 px) just outside it."""
    if keep is None:
        return out
    k = np.asarray(keep, bool) & m
    if not k.any():
        return out
    d = ndi.distance_transform_edt(~k)
    w = np.clip(1.0 - d / 4.0, 0, 1).astype(np.float32) * m
    return out * (1 - w[..., None]) + img * w[..., None]


# ============================================================================================ the op


def _hex(c) -> str:
    v = np.clip(np.round(np.asarray(c, np.float32) * 255), 0, 255).astype(int)
    return f"{v[0]},{v[1]},{v[2]}"


def cel(img: np.ndarray, mask: Optional[np.ndarray] = None, strength: Optional[float] = None, amount: float = 1.0,
        focus: Optional[Tuple[float, float]] = None, keep: Optional[np.ndarray] = None,
        measure: bool = True, fine: Optional[np.ndarray] = None,
        ground_only: bool = False, flat: bool = False) -> Tuple[np.ndarray, List[str]]:
    """Over mode's ``cel``: ``rebuild`` blended in by ``amount``, with report lines that state what changed inside
    the area (the figure inside the region): flat area, distinct colours, edge pixels and edge width before ->
    after, and the ground colour when a ground was cleaned."""
    img = np.asarray(img, np.float32)[..., :3]
    out, info = rebuild(img, mask, strength=strength, focus=focus, keep=keep, fine=fine, ground_only=ground_only,
                        flat=flat)
    a = float(np.clip(amount, 0, 1))
    if a < 1:
        out = img + (out - img) * a
    fig = info["figure"]
    H, W = img.shape[:2]
    notes = []
    region = mask is not None and not np.asarray(mask, bool).all()
    g = info.get("ground")
    gline = ""
    if g:
        gline = (f"ground {'inside the region ' if region else ''}({100.0 * g['share']:.0f}% of the picture"
                 f"{', all of it' if not region else ''}): {_hex(g['before'])}"
                 f"{' (exactly flat)' if g['flat'] else ' (not exactly flat)'} -> {_hex(g['after'])} (exactly flat"
                 f"{' inside the region; the ground outside it is unchanged' if region else ''})")
    soft_line = ""
    if g and "soft" in g:
        soft_line = (f"soft effects on the ground (glow, drop shadow, haze, a white border) kept: graded pixels on "
                     f"and beside the ground, {100.0 * g['soft']:.1f}% of its area, keep their own colour and fade "
                     f"into the cleaned ground")
    if ground_only:
        if not g:
            notes.append("cel --ground: no plain ground found (one colour touching the frame); nothing changed")
        else:
            notes.append(f"cel --ground: {gline[0].lower() + gline[1:]}; the light fringe at a dark outline went "
                         f"({info.get('fringe_px', 0)} px); nothing inside the figure changed")
            notes.append(soft_line)
        if info.get("keep_px"):
            notes.append(f"--keep: {info['keep_px']} px kept the original exactly")
        return out.astype(np.float32), notes
    st = info.get("strength", 0.35 if strength is None else strength)
    where = ("the figure" if g else "the area") + (" inside the region" if region and g else "")
    kept = info.get("kept", {})
    ks = info.get("kept_share", 0.0)
    head = (f"cel: rebuilt {100.0 * (1 - ks):.0f}% of {where} ({100.0 * fig.mean() * (1 - ks):.0f}% of the picture) "
            + ("as flat shapes under its own lines (--flat): " if flat else
               "under its own lines, each shape its own pixels smoothed (noise and micro texture gone, gradients and "
               "drawn steps kept): ")
            + f"{info.get('shapes', 0)} shapes from {info.get('materials', 0)} "
            f"materials (strength {st:g}"
            + (", the default for a figure in a scene: no plain ground" if strength is None and not g
               and fig.sum() else "") + ")")
    notes.append(head)
    if kept:
        notes.append(f"kept its own pixels: {100.0 * ks:.0f}% of {where} ("
                     + ", ".join(f"{k} {100.0 * v:.1f}%" if v < 0.01 else f"{k} {100.0 * v:.0f}%"
                                 for k, v in kept.items() if v >= 0.0005) + ")")
    if info.get("keep_px"):
        notes.append(f"--keep: {100.0 * info['keep_px'] / (H * W):.1f}% of the picture kept the original exactly "
                     "(a 3 px soft seam round it)")
    if info.get("focus"):
        fx, fy, how = info["focus"]
        notes.append(f"finest at {fx * 1000:.0f},{fy * 1000:.0f} ({how})")
    if g:
        notes.append(gline + ("" if g["flat"] else ", the fringe at a dark outline gone"))
        if soft_line:
            notes.append(soft_line)
    if measure and fig.sum() >= 64:
        b, f = area_measures(img, fig), area_measures(out, fig)
        if b and f:
            notes.append(
                f"inside {where}: flat area {100 * b['flat']:.1f}% -> {100 * f['flat']:.1f}%, edge pixels "
                f"{100 * b['edges']:.1f}% -> {100 * f['edges']:.1f}%, edge width {b['edge_w']:.1f} -> "
                f"{f['edge_w']:.1f} px, distinct colours {b['colours_px']:.2f} -> {f['colours_px']:.2f} per px")
    return out.astype(np.float32), notes


# ============================================================================================ measures


def edge_width(rgb: np.ndarray, mask: Optional[np.ndarray] = None, edges: Optional[np.ndarray] = None) -> float:
    """Median transition width (px) across the picture's edges inside ``mask``: at each Canny edge pixel (as in
    detail_measure) with an L* step of at least 10 over +-3 px along the gradient, the step divided by the largest
    one-pixel L* change along that line.  A clean anti-aliased edge reads 1-2 px; a blurred one more."""
    from skimage import color as skcolor
    from skimage import feature as skfeature
    u8 = np.asarray(rgb)
    if u8.dtype != np.uint8:
        u8 = np.clip(u8 * 255 + 0.5, 0, 255).astype(np.uint8)
    L = (skcolor.rgb2lab(u8[..., :3].astype(np.float64) / 255.0)[..., 0]).astype(np.float32)
    if edges is None:
        edges = skfeature.canny(L / 100.0, sigma=1.0, low_threshold=0.025, high_threshold=0.06)
    e = edges if mask is None else edges & np.asarray(mask, bool)
    ys, xs = np.nonzero(e)
    if len(ys) < 20:
        return float("nan")
    if len(ys) > 60000:
        sel = np.random.default_rng(0).choice(len(ys), 60000, replace=False)
        ys, xs = ys[sel], xs[sel]
    Lg = cv2.GaussianBlur(L, (0, 0), 1.0)
    gy, gx = np.gradient(Lg)
    nx, ny = gx[ys, xs], gy[ys, xs]
    nn = np.maximum(np.hypot(nx, ny), 1e-6)
    nx, ny = nx / nn, ny / nn
    ts = np.arange(-3, 4, dtype=np.float32)
    px = xs[None, :] + ts[:, None] * nx[None, :]
    py = ys[None, :] + ts[:, None] * ny[None, :]
    prof = ndi.map_coordinates(L, [py.ravel(), px.ravel()], order=1, mode="nearest").reshape(len(ts), -1)
    step = np.abs(prof[-1] - prof[0])
    dmax = np.abs(np.diff(prof, axis=0)).max(0)
    ok = step >= 10.0
    if ok.sum() < 20:
        return float("nan")
    return float(np.median(step[ok] / np.maximum(dmax[ok], 1e-3)))


def area_measures(rgb: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """The cel signature inside ``mask`` (detail_measure definitions, at JPEG 80 as the professional profiles):
    flat area share, edge pixel share, 32 px tiles with no fine detail, distinct colours per pixel, edge width."""
    from . import detail_measure as dm
    u8 = np.asarray(rgb)
    if u8.dtype != np.uint8:
        u8 = np.clip(u8 * 255 + 0.5, 0, 255).astype(np.uint8)
    mk = np.asarray(mask, bool)
    m = dm.measure(u8, lines=False, keep=True)
    r = dm.area_measures(m, {"a": mk}).get("a")
    if r is None:
        return {}
    px = u8[mk].reshape(-1, 3)
    distinct = len(np.unique(px[:, 0].astype(np.int64) * 65536 + px[:, 1].astype(np.int64) * 256 + px[:, 2]))
    return dict(flat=r["flat_share"], edges=r["edge_density"], empty=r["det_empty"], colours=distinct,
                colours_px=distinct / max(1, int(mk.sum())), edge_w=edge_width(u8, mk, m["_edges"]), px=int(mk.sum()))


# ============================================================================================ damage spots

DETAIL_LOSS_WARN = 0.3     # a tile (8% of the long side) that lost more than this share of its thin detail warns:
                           # on five generated figures the default cel lost at most 7%, the flat style at strength
                           # 0.7 (trims and creases the person rejected losing) 49-65%
# new hard edges in the worst tile (share of its pixels): the default cel drew at most 3% on five generated figures,
# the flat style 3-5%, the flat style at strength 0.7 (the patches and bands the person rejected) 7-11%
HARD_EDGES_WARN = 0.06
# dark steps flattened in the worst dark tile: the default cel 0-41%, the flat style 12-62%, the flat style at
# strength 0.7 (a black uniform merged into one mass) 95-100%
DARK_LOST_WARN = 0.7


def _block_level(x: np.ndarray, b: int, q: float = 50.0) -> np.ndarray:
    """The q-th percentile of x over b x b blocks, smoothly interpolated back to full size (a local level)."""
    H, W = x.shape
    h, w = max(1, H // b), max(1, W // b)
    xs = cv2.resize(x.astype(np.float32), (w * b, h * b), interpolation=cv2.INTER_AREA)
    med = np.percentile(xs.reshape(h, b, w, b).transpose(0, 2, 1, 3).reshape(h, w, -1), q, axis=-1).astype(np.float32)
    med = cv2.GaussianBlur(med, (0, 0), 0.7)
    return cv2.resize(med, (W, H), interpolation=cv2.INTER_LINEAR)


def _fine_marks(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Short or faint drawn marks (blush hatching, lace, a seam, stitches): thin dark, light or coloured strokes
    and dots (a small top-hat in Lab) at least 3.5 times the local calm level of the same measure (its 25th
    percentile round the pixel) and at least 1.5 Lab units, 4 px or longer.  Inside a dense field of strokes that
    all run one way (strands of hair) only the marks apart from it count: there short strokes are texture, not
    drawing."""
    lab = cv2.GaussianBlur(_lab(np.asarray(rgb, np.float32)[..., :3]), (0, 0), 0.6)
    H, W = lab.shape[:2]
    S = max(H, W)
    k = int(max(5, 0.004 * S)) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    th2 = np.zeros((H, W), np.float32)
    for c in range(3):
        x = np.ascontiguousarray(lab[..., c])
        th2 += np.maximum(x - cv2.morphologyEx(x, cv2.MORPH_OPEN, el),
                          cv2.morphologyEx(x, cv2.MORPH_CLOSE, el) - x) ** 2
    th = np.sqrt(th2)
    lvl = _block_level(th, max(16, int(0.025 * S)), 25.0)
    c_ = np.asarray(m, bool) & (th > np.maximum(1.5, 3.5 * lvl))
    n, cc, st, _ = cv2.connectedComponentsWithStats(c_.astype(np.uint8), connectivity=8)
    c_ = np.r_[False, (st[1:, 4] >= 4) & (np.maximum(st[1:, 2], st[1:, 3]) >= 4)][cc]
    # a field of strands: dense and one way
    win = int(0.025 * S) | 1
    bx = lambda x: cv2.boxFilter(x.astype(np.float32), -1, (win, win))  # noqa: E731
    dens = bx(c_) / np.maximum(bx(np.asarray(m, bool)), 1e-3)
    Lb = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)
    gx, gy = np.gradient(Lb, axis=1), np.gradient(Lb, axis=0)
    jxx, jyy, jxy = bx(gx * gx * c_), bx(gy * gy * c_), bx(gx * gy * c_)
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(jxx + jyy, 1e-6)
    return c_ & ~((dens >= 0.2) & (coh >= 0.5))


def _thin_detail(rgb: np.ndarray, m: np.ndarray, body: bool = False) -> np.ndarray:
    """The skeleton of thin light and dark structures (lines, trims, creases, strand edges): white / black top-hat
    over a 0.5% disc above 10 L*, pieces at least 1.2% of the long side."""
    from skimage.morphology import skeletonize
    L = _lab(np.asarray(rgb, np.float32)[..., :3])[..., 0]
    S = max(L.shape)
    Lr = cv2.GaussianBlur(L, (0, 0), 0.7)
    k = int(max(5, 0.005 * S)) | 1
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    wt = Lr - cv2.morphologyEx(Lr, cv2.MORPH_OPEN, el)
    bt = cv2.morphologyEx(Lr, cv2.MORPH_CLOSE, el) - Lr
    th = ((wt > 10) | (bt > 10)) & m
    sk = skeletonize(th).astype(np.uint8)
    # long structures only (a line, a trim, a crease); short specks are texture and noise
    n, cc, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    long_ = np.r_[False, st[1:, cv2.CC_STAT_AREA] >= max(6.0, 0.012 * S)]
    keep = long_[cc]
    if not body:
        return keep.astype(np.float32)
    # the structures themselves (their full width): the top-hat pieces that hold a long skeleton
    n2, cc2 = cv2.connectedComponents(th.astype(np.uint8), connectivity=8)
    hit = np.zeros(n2, bool)
    hit[np.unique(cc2[keep])] = True
    hit[0] = False
    return hit[cc2]


def detail_loss(before: np.ndarray, after: np.ndarray, mask: Optional[np.ndarray] = None,
                n_spots: int = 2) -> Dict[str, object]:
    """Where a change removed thin detail: per tile (8% of the long side) the share of the thin-detail length lost.
    Returns {worst (share lost in the worst tile), share (of tiles losing more than 30%), spots [(x0, y0, x1, y1)
    px, loss]}; a tile counts when it held at least 0.6 tile sides of detail."""
    b = np.asarray(before, np.float32)[..., :3]
    a = np.asarray(after, np.float32)[..., :3]
    H, W = b.shape[:2]
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    S = max(H, W)
    t = max(8, int(0.08 * S))
    sb = _thin_detail(b, m) > 0
    sa = cv2.dilate(_thin_detail(a, m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # a detail pixel is lost when the after picture has no detail there and the pixel itself changed (a line whose
    # own pixels stayed is kept, even when the shading round it got calmer)
    dE = np.sqrt(((_lab(a) - _lab(b)) ** 2).sum(-1))
    lost = sb & ~sa & (dE > 6.0)
    db = cv2.boxFilter(sb.astype(np.float32), -1, (t, t), normalize=False)
    dl = cv2.boxFilter(lost.astype(np.float32), -1, (t, t), normalize=False)
    ok = db > 0.6 * t
    loss = np.where(ok, dl / np.maximum(db, 1.0), 0.0).astype(np.float32)
    # fine marks (short or faint strokes: blush hatching, lace, a seam): a mark is lost when the after picture has
    # no mark there and the mark's own pixels changed (they are faint, so a smaller change counts)
    fb = _fine_marks(b, m)
    fa = cv2.dilate(_fine_marks(a, m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    lost_f = fb & ~fa & (dE > 2.0)
    fbc = cv2.boxFilter(fb.astype(np.float32), -1, (t, t), normalize=False)
    flc = cv2.boxFilter(lost_f.astype(np.float32), -1, (t, t), normalize=False)
    okf = fbc > 0.6 * t
    loss = np.maximum(loss, np.where(okf, flc / np.maximum(fbc, 1.0), 0.0).astype(np.float32))
    ok = ok | okf
    out: Dict[str, object] = {"worst": float(loss.max()) if ok.any() else 0.0,
                              "share": float((loss > 0.3)[m].mean()) if m.any() else 0.0, "spots": []}
    lv = loss.copy()
    for _ in range(n_spots):
        if lv.max() <= 0.3:
            break
        y, x = np.unravel_index(int(np.argmax(lv)), lv.shape)
        half = int(0.75 * t)
        box = (max(0, x - half), max(0, y - half), min(W, x + half), min(H, y + half))
        out["spots"].append((box, float(lv[y, x])))
        lv[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
    return out


def _hard_edges(rgb: np.ndarray) -> np.ndarray:
    """Pixels on a hard edge: the colour steps more than 6 dE across a 3 px neighbourhood after a light blur (the
    same step spread over a soft gradient stays under it)."""
    lab = cv2.GaussianBlur(_lab(np.asarray(rgb, np.float32)), (0, 0), 0.7)
    k = np.ones((3, 3), np.uint8)
    r = np.stack([cv2.dilate(lab[..., c], k) - cv2.erode(lab[..., c], k) for c in range(3)], -1)
    return np.sqrt((r ** 2).sum(-1)) > 6.0


def new_hard_edges(before: np.ndarray, after: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Hard edges the change drew where the original had none (a gradient cut into a patch or a band): the share of
    the area, the worst tile's share and its box (pixels)."""
    b = np.asarray(before, np.float32)[..., :3]
    a = np.asarray(after, np.float32)[..., :3]
    H, W = b.shape[:2]
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    eb = cv2.dilate(_hard_edges(b).astype(np.uint8), _disk(2)).astype(bool)
    new = _hard_edges(a) & ~eb & m
    S = float(max(H, W))
    t = max(8, int(round(0.04 * S)))
    best, box = 0.0, None
    cnt = cv2.boxFilter(new.astype(np.float32), -1, (t, t), normalize=False)
    area = cv2.boxFilter(m.astype(np.float32), -1, (t, t), normalize=False)
    sh = np.where(area > 0.5 * t * t, cnt / np.maximum(area, 1), 0)
    if sh.max() > 0:
        y, x = np.unravel_index(int(sh.argmax()), sh.shape)
        best = float(sh[y, x])
        h = t // 2 + t // 4
        box = (max(0, x - h), max(0, y - h), min(W, x + h), min(H, y + h))
    return dict(share=float(new.sum()) / max(1, int(m.sum())), worst=best, box=box)


def dark_steps_lost(before: np.ndarray, after: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, object]:
    """In the dark areas (L* < 35) of the original: how much of the visible light-dark variation (folds, locks) the
    change flattened, per tile; the worst tile's loss (0..1) and its box (pixels)."""
    b = np.asarray(before, np.float32)[..., :3]
    a = np.asarray(after, np.float32)[..., :3]
    H, W = b.shape[:2]
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    Lb = cv2.GaussianBlur(_lab(b)[..., 0], (0, 0), 1.0)
    La = cv2.GaussianBlur(_lab(a)[..., 0], (0, 0), 1.0)
    dark = (cv2.GaussianBlur(Lb, (0, 0), 3.0) < 35.0) & m
    S = float(max(H, W))
    t = max(8, int(round(0.04 * S)))
    best, box = 0.0, None
    for y in range(0, H - t + 1, t // 2):
        for x in range(0, W - t + 1, t // 2):
            d = dark[y:y + t, x:x + t]
            if d.mean() < 0.6:
                continue
            sb, sa = float(Lb[y:y + t, x:x + t][d].std()), float(La[y:y + t, x:x + t][d].std())
            if sb < 3.0:
                continue
            loss = 1.0 - sa / sb
            if loss > best:
                best, box = loss, (x, y, x + t, y + t)
    return dict(worst=best, box=box)
