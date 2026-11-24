"""Hands and fingers redrawn in 2D over a finished picture (over mode): pure functions on uint8 RGB arrays.

``hand2d`` builds the hand of ``hand2d.hand_pieces`` (palm, thumb, four fingers of three phalanges, curled by the
shape) in a frame set by the picture: the fingers' direction (``angle``), which side faces the viewer (palm, back or
the thumb side) and which hand it is (the thumb on the correct side, so a mirrored hand is fixed by redrawing it with
the other ``side``). It is rasterised orthographically into a depth buffer fitted to the box, and drawn the way the
picture draws skin: a flat base and one cel shadow tier (form shadow from the depth buffer's normals, lit from the
side the old hand was lit from, plus the occlusion a finger casts on what lies behind it), a coloured outline at the
picture's own line weight, tapered inner lines (the thumb, the knuckles, the finger separations). Skin, shadow and
line colours are sampled from the old hand in the box.

``finger`` draws one digit along a path (knuckle -> tip): a tapered capsule with a rounded tip in the same colours,
lines along its sides and round its tip, shaded on the side away from the light; ``finger --remove`` paints one out.

Each function returns ``(rgb_float32 0..255, alpha 0..1, info)``.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import hand2d as H2
from .over_ops import _disk, feather_alpha, paintout

Box = Tuple[int, int, int, int]
SS = 4                      # supersampling of the hand raster


def _lab(rgb) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb, np.float32) / 255.0), cv2.COLOR_RGB2Lab)


def _rgb1(lab) -> np.ndarray:
    a = np.asarray(lab, np.float32).reshape(1, 1, 3)
    return np.clip(cv2.cvtColor(a, cv2.COLOR_Lab2RGB)[0, 0] * 255.0, 0, 255)


# ------------------------------------------------------------------------------------------------ sampling

def skin_mask(crop: np.ndarray) -> np.ndarray:
    """Warm, light pixels (skin in any anime / painted style) of a crop."""
    lab = _lab(crop)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    m = (L > 38) & (L < 98) & (a > 2) & (b > 4) & (a < 45) & (b < 50) & (b > 0.4 * a)
    if m.mean() < 0.02:
        return m
    # the hand is what the box is about: the warm colour at its centre, not a warm background around it
    h, w = m.shape
    cen = np.zeros_like(m)
    cen[h // 4:h - h // 4, w // 4:w - w // 4] = True
    seed = m & cen if (m & cen).sum() > 20 else m
    med = np.median(lab[seed], 0)
    d = np.linalg.norm((lab - med) * np.array([0.5, 1.0, 1.0]), axis=-1)
    m = m & (d < 19)
    # the connected skin touching the centre
    n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    if n > 2:
        keep = np.unique(cc[cen & m])
        keep = keep[keep > 0]
        if len(keep):
            m = np.isin(cc, keep)
    return m


def fill_background(img: np.ndarray, hole: np.ndarray, avoid: np.ndarray, box: Box) -> Tuple[np.ndarray, np.ndarray]:
    """Fill ``hole`` from the pixels around it that are not ``avoid`` (the old hand's skin): the background behind
    a hand, spread in smoothly, with its grain copied from nearby background."""
    from .over_ops import _fill_field
    Hh, Ww = hole.shape
    x0, y0, x1, y1 = box
    pad = max(8, (x1 - x0) // 3)
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(Ww, x1 + pad), min(Hh, y1 + pad)
    f = np.asarray(img[Y0:Y1, X0:X1], np.float32)
    hl = hole[Y0:Y1, X0:X1]
    av = cv2.dilate(avoid[Y0:Y1, X0:X1].astype(np.uint8), _disk(3)) > 0
    known = ~hl & ~av
    if known.sum() < 10:
        known = ~hl
    smooth = cv2.GaussianBlur(f, (0, 0), 2.0)
    fill = _fill_field(smooth, known, np.ones(hl.shape, bool))
    fill = cv2.GaussianBlur(fill, (0, 0), 1.5)
    out = np.asarray(img, np.float32).copy()
    a = np.zeros((Hh, Ww), np.float32)
    out[Y0:Y1, X0:X1] = fill
    a[Y0:Y1, X0:X1] = feather_alpha(hl, 1.5)
    return out, a


def sample_colours(img: np.ndarray, box: Box) -> Dict[str, object]:
    """Skin base, skin shadow, line colour, line width (px) and the light direction (unit 2D, toward the light)
    measured on the old hand in ``box``."""
    x0, y0, x1, y1 = box
    crop = np.asarray(img[y0:y1, x0:x1])
    lab = _lab(crop)
    m = skin_mask(crop)
    out: Dict[str, object] = {"found": bool(m.sum() > 20)}
    if m.sum() < 20:
        m = np.ones(m.shape, bool)
    Ls = lab[..., 0][m]
    hi = m & (lab[..., 0] >= np.quantile(Ls, 0.55))
    lo = m & (lab[..., 0] <= np.quantile(Ls, 0.18))
    base = np.median(lab[hi], 0)
    sh = np.median(lab[lo], 0) if lo.any() else base - np.array([12, -3, 0])
    if base[0] - sh[0] > 24 or np.hypot(*(base[1:] - sh[1:])) > 14:   # a dark neighbour, not the skin's shadow
        sh = base.copy()
        sh[0] -= 13
        sh[1] += 4
    if base[0] - sh[0] < 8:                       # a flat-lit hand: a shadow the picture's cel tier would use
        sh = base.copy()
        sh[0] -= 12
        sh[1] += 4
    out["skin"] = _rgb1(base)
    out["shadow"] = _rgb1(sh)
    # the line art round the skin: the darkest pixels within a few px of it
    near = (cv2.dilate(m.astype(np.uint8), _disk(4)) > 0) & ~m
    L = lab[..., 0]
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, _disk(4))
    ln = near & (bh > 10)
    if ln.sum() > 10:
        # the skin's own outline is drawn in a warm dark: prefer it over a neighbour's line (hair, cloth)
        warm = ln & (lab[..., 1] > 3) & (lab[..., 2] > -2)
        if warm.sum() > 0.25 * ln.sum() and warm.sum() > 8:
            ln = warm
        sel = ln & (L <= np.quantile(L[ln], 0.35))
        out["line"] = np.median(crop[sel].astype(np.float32), 0)
        dt = cv2.distanceTransform(ln.astype(np.uint8), cv2.DIST_L2, 3)
        from skimage.morphology import skeletonize
        sk = skeletonize(ln)
        w = 2.0 * float(np.median(dt[sk])) if sk.any() else 2.0
        out["width"] = float(np.clip(w, 1.0, 6.0))
    else:
        dark = _lab(np.array([[out["skin"]]], np.uint8))[0, 0].copy()
        dark[0] = max(10.0, sh[0] - 45)
        out["line"] = _rgb1(dark)
        out["width"] = max(1.2, 0.0025 * max(img.shape[:2]))
    # the light: the skin's brightness grows toward it
    g = cv2.GaussianBlur(L, (0, 0), 3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)[m].mean()
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)[m].mean()
    nrm = math.hypot(gx, gy)
    out["light"] = (gx / nrm, gy / nrm) if nrm > 1e-3 else (-0.6, -0.8)
    out["skin_area"] = m
    return out


# ------------------------------------------------------------------------------------------------ geometry

class _Ortho:
    """The picture plane, orthographic: x right, y down, depth into the picture."""

    def xy(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return X[:, :2].copy(), np.ones(len(X))

    def depth(self, X):
        return np.atleast_2d(np.asarray(X, float))[:, 2]


def frame(angle: float, facing: str, side: str):
    """u (wrist -> fingers), t (thumb side), n (palm normal) in picture space for the fingers' compass angle
    (0 up, 90 right, 180 down), the side facing the viewer and the hand (l / r)."""
    a = math.radians(angle)
    u = np.array([math.sin(a), -math.cos(a), 0.0])
    view = np.array([0.0, 0.0, -1.0])                        # toward the viewer
    right = side.lower().startswith("r")
    f = facing.lower()
    if f.startswith("s"):                                    # the thumb side to the viewer
        t = view.copy()
        n = np.cross(t, u) if right else np.cross(u, t)
    else:
        n = view if f.startswith("p") else -view
        t = np.cross(u, n) if right else np.cross(n, u)
    return u, t / np.linalg.norm(t), n / np.linalg.norm(n)


def _pieces_extent(pieces) -> Tuple[np.ndarray, np.ndarray]:
    pts, rs = [], []
    for pc in pieces:
        if pc["kind"] == "cap":
            pts += [pc["a"], pc["b"]]
            rs += [pc["ra"], pc["rb"]]
        else:
            pts += list(pc["pts"])
            rs += [0.0] * len(pc["pts"])
    P = np.array(pts)[:, :2]
    r = np.array(rs)[:, None]
    return (P - r).min(0), (P + r).max(0)


def _taper_line(canvas: np.ndarray, pts: np.ndarray, w: float, taper: float = 0.35, closed: bool = False):
    """Draw a polyline (canvas px) with round dabs whose width tapers at both ends (not on a closed outline)."""
    P = np.asarray(pts, float)
    if len(P) < 2:
        return
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    tot = float(seg.sum())
    if tot < 1e-6:
        return
    n = max(2, int(tot / max(0.5, 0.25 * w)) + 1)
    s = np.concatenate([[0], np.cumsum(seg)])
    q = np.linspace(0, tot, n)
    X = np.interp(q, s, P[:, 0])
    Y = np.interp(q, s, P[:, 1])
    for k in range(n):
        tt = q[k] / tot
        if closed:
            f = 1.0
        else:
            e = min(tt, 1 - tt) / max(taper / 2, 1e-3)
            f = 0.35 + 0.65 * min(1.0, e)
        r = 0.5 * w * f
        cv2.circle(canvas, (int(round(X[k] * 16)), int(round(Y[k] * 16))), max(1, int(round(r * 16))), 1.0, -1,
                   cv2.LINE_AA, 4)


def _outline(mask: np.ndarray, smooth: float) -> Optional[np.ndarray]:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    from scipy import ndimage as ndi
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if smooth > 0 and len(c) > 8:
        c = np.stack([ndi.gaussian_filter1d(c[:, j], smooth, mode="wrap") for j in range(2)], 1)
    return np.vstack([c, c[:1]])


def _open_run(canvas: np.ndarray, ol: np.ndarray, keep: np.ndarray, lw: float) -> None:
    """Draw the longest run of a closed outline's points where ``keep`` holds (an outline left open where the
    shape joins something else)."""
    if keep.all():
        _taper_line(canvas, ol, lw, closed=True)
        return
    k = int(np.argmin(keep))
    ring = np.roll(ol[:-1], -k, axis=0)
    kk = np.roll(keep[:-1], -k)
    run, best = [], []
    for q, ok in zip(ring, kk):
        if ok:
            run.append(q)
        else:
            if len(run) > len(best):
                best = run
            run = []
    if len(run) > len(best):
        best = run
    if len(best) > 2:
        _taper_line(canvas, np.array(best), lw, taper=0.15)


def render_hand(shape: Tuple[int, int], shape_name: str, angle: float, facing: str, side: str,
                light: Tuple[float, float], line_w: float, inner: int = 4, roll: float = 0.0
                ) -> Dict[str, np.ndarray]:
    """The hand fitted into an ``shape`` (h, w) box: coverage, shadow and line coverage maps (0..1, box px)."""
    h, w = shape
    u, t, n = frame(angle, facing, side)
    if roll:
        R = H2._rot(u, roll)
        t, n = R @ t, R @ n
    L = 100.0
    W0 = np.zeros(3)
    pieces = H2.hand_pieces(W0, u, t, n, L, shape_name)
    lo, hi = _pieces_extent(pieces)
    ext = hi - lo
    s = SS * min((w - 2 * line_w) / max(ext[0], 1e-6), (h - 2 * line_w) / max(ext[1], 1e-6))
    gh, gw = h * SS, w * SS
    # centre the hand in the box (grid px = s per hand unit)
    org = (lo + hi) / 2 - np.array([gw, gh]) / (2 * s)
    pl = _Ortho()
    zb, lb = H2._raster(pieces, pl, s, org, (gh, gw))
    cover = lb >= 0
    lw = line_w * SS
    covm = cv2.morphologyEx(cover.astype(np.uint8), cv2.MORPH_CLOSE, _disk(max(1, int(round(0.6 * lw))))) > 0
    soft = cv2.GaussianBlur(covm.astype(np.float32), (0, 0), max(1.0, 0.5 * lw))
    sil = soft > 0.5
    # form shadow: normals of the depth buffer (depth in hand units -> grid px)
    z = np.where(np.isfinite(zb), zb, np.nan)
    zf = np.where(cover, z, np.nanmax(z[cover]) if cover.any() else 0.0) * s
    zf = cv2.GaussianBlur(zf.astype(np.float32), (0, 0), max(1.0, 0.8 * lw))
    gx = cv2.Sobel(zf, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(zf, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    nz = -np.ones_like(gx)
    nn = np.sqrt(gx * gx + gy * gy + nz * nz)
    lx, ly = light
    lv = np.array([lx * 0.75, ly * 0.75, -0.66])
    lv = lv / np.linalg.norm(lv)
    ndl = (gx * lv[0] + gy * lv[1] + nz * lv[2]) / nn
    shadow = (ndl < 0.22) & sil
    # occlusion: a pixel well behind a nearer piece close to it (a finger over the palm, the thumb over the fingers)
    r_occ = max(2, int(round(2.0 * lw)))
    zmin = cv2.erode(np.where(cover, zb * s, 1e9).astype(np.float32), _disk(r_occ))
    occ = cover & ((zb * s - zmin) > 0.5 * H2.FINGER_R[1] * L * s)
    # offset toward the side away from the light: the cast falls there
    shift = (-int(round(lx * r_occ * 0.6)), -int(round(ly * r_occ * 0.6)))
    occ = np.roll(occ, shift, axis=(1, 0))
    shadow = (shadow | occ) & sil
    shadow = cv2.morphologyEx(shadow.astype(np.uint8), cv2.MORPH_OPEN, _disk(max(1, int(lw * 0.6)))) > 0
    # lines: the outline at full weight, the inner lines (thumb, knuckles, separations) thinner, tapered
    lines = np.zeros((gh, gw), np.float32)
    # the wrist end joins the forearm: no outline across it, the coverage fades into the arm
    wr = (W0[:2] - org) * s
    u2 = u[:2] / (np.linalg.norm(u[:2]) + 1e-9)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    along = (xx - wr[0]) * u2[0] + (yy - wr[1]) * u2[1]
    a0, a1 = -0.12 * L * s, 0.04 * L * s
    tq = np.clip((along - a0) / (a1 - a0), 0, 1)
    fade = tq * tq * (3 - 2 * tq)
    ol = _outline(sil, max(2.0, 0.6 * lw))
    if ol is not None:
        al = (ol[:, 0] - wr[0]) * u2[0] + (ol[:, 1] - wr[1]) * u2[1]
        keep = al > 0.02 * L * s
        if keep.all():
            _taper_line(lines, ol, lw, closed=True)
        else:
            # the open outline: from the wrist on one side round the fingers to the wrist on the other
            k = int(np.argmin(keep))
            ring = np.roll(ol[:-1], -k, axis=0)
            kk = np.roll(keep[:-1], -k)
            run, best = [], []
            for q, ok in zip(ring, kk):
                if ok:
                    run.append(q)
                else:
                    if len(run) > len(best):
                        best = run
                    run = []
            if len(run) > len(best):
                best = run
            if len(best) > 2:
                _taper_line(lines, np.array(best), lw, taper=0.15)
    soft = soft * fade
    # shadow shapes that belong to the wrist (where the hand joins the arm) are dropped whole: no straight cut
    n_, cc_ = cv2.connectedComponents(shadow.astype(np.uint8), connectivity=8)
    if n_ > 1:
        mean_al = np.bincount(cc_.ravel(), weights=along.ravel(), minlength=n_) / np.maximum(
            np.bincount(cc_.ravel(), minlength=n_), 1)
        minal = np.full(n_, np.inf)
        np.minimum.at(minal, cc_.ravel(), along.ravel())
        ok = mean_al > 0.3 * L * s
        ok[0] = False
        shadow = ok[cc_] & (along > -0.04 * L * s)
    thr = 0.6 * H2.FINGER_R[1] * L
    edges = H2._edges(zb, lb, covm, thr, max_sep=True, margin=max(2, int(round(lw))))
    inner_lines = H2._trace(edges, 0.09 * L * s)
    def along_of(P):
        return (P[:, 0] - wr[0]) * u2[0] + (P[:, 1] - wr[1]) * u2[1]
    inner_lines = [ln for ln in inner_lines if float(np.median(along_of(ln))) > 0.2 * L * s]
    if shape_name in ("fist", "grip", "point", "peace"):
        # the curled fingers' fold: one arc through the middle knuckles (the line every drawn fist has)
        curled = [i for i in range(4) if H2.SHAPES[shape_name]["curl"][i][0] > 45]
        kn = [pc["b"] for pc in pieces if pc["kind"] == "cap" and pc["label"] >= 20
              and (pc["label"] - 20) % 4 == 0 and (pc["label"] - 20) // 4 in curled]
        if len(kn) >= 2:
            g = (np.array(kn)[:, :2] - org) * s
            a0_, a1_, cm = g[0], g[-1], g.mean(0)
            ctl = 2 * cm - 0.5 * (a0_ + a1_)
            tt = np.linspace(0, 1, 12)[:, None]
            arc = (1 - tt) ** 2 * a0_ + 2 * (1 - tt) * tt * ctl + tt ** 2 * a1_
            inside_ = sil[np.clip(arc[:, 1].astype(int), 0, gh - 1), np.clip(arc[:, 0].astype(int), 0, gw - 1)]
            if inside_.mean() > 0.7:
                inner_lines = [arc] + inner_lines
    for ln in inner_lines[:max(0, int(inner))]:
        _taper_line(lines, ln, 0.7 * lw)
    down = lambda x: cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)  # noqa: E731
    form = cv2.GaussianBlur(np.where(sil, ndl, 0.3).astype(np.float32), (0, 0), max(2.0, 2.0 * lw))
    return {"form": down(form), "cover": np.clip(down(soft), 0, 1), "shadow": np.clip(down(cv2.GaussianBlur(
        shadow.astype(np.float32), (0, 0), 0.8)), 0, 1), "lines": np.clip(down(lines), 0, 1),
        "inner": len(inner_lines[:inner]), "wrist": wr / SS, "u": u2}


def hand(img: np.ndarray, box: Box, shape: str = "relaxed", angle: float = 0.0, facing: str = "back",
         side: str = "r", clear: Optional[np.ndarray] = None, colours: Optional[dict] = None,
         inner: int = 4, line_scale: float = 1.0, roll: float = 0.0, soft: float = 0.5) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Redraw the hand in ``box`` (px): the old hand painted out (``clear``, default its skin in the box), the new
    hand drawn in the picture's sampled colours."""
    Hh, Ww = img.shape[:2]
    x0, y0, x1, y1 = box
    smp = sample_colours(img, box)
    if colours:
        smp.update({k: v for k, v in colours.items() if v is not None})
    lw = float(smp["width"]) * float(line_scale)
    name, _ = H2.shape_of(shape)
    r = render_hand((y1 - y0, x1 - x0), name, angle, facing, side, smp["light"], lw, inner, roll)
    base = np.asarray(img, np.float32)
    alpha = np.zeros((Hh, Ww), np.float32)
    # 1. the old hand out
    if clear is None:
        cm = np.zeros((Hh, Ww), bool)
        sk = smp["skin_area"] if smp.get("found") else np.zeros((y1 - y0, x1 - x0), bool)
        sk = cv2.dilate(sk.astype(np.uint8), _disk(max(3, int(round(2.5 * lw + 1))))) > 0
        # only past the wrist: the forearm stays
        yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
        wx, wy = r["wrist"]
        ux, uy = r["u"]
        alg = ((xx - wx) * ux + (yy - wy) * uy) / max(1.0, 0.25 * float(np.hypot(x1 - x0, y1 - y0)))
        clear_w = np.zeros((Hh, Ww), np.float32)
        clear_w[y0:y1, x0:x1] = np.clip(alg, 0, 1)
        sk &= alg > 0
        cm[y0:y1, x0:x1] = sk
    else:
        cm = np.asarray(clear, bool)
    newcov = np.zeros((Hh, Ww), np.float32)
    newcov[y0:y1, x0:x1] = r["cover"]
    hole = cm & (newcov < 0.98)
    if hole.any():
        av = np.zeros((Hh, Ww), bool)
        if smp.get("found"):
            av[y0:y1, x0:x1] = smp["skin_area"]
        # the forearm above the box is skin too: nothing taken from it
        av |= cm
        rgb0, a0 = fill_background(np.clip(base, 0, 255), hole, av, box)
        if clear is None:
            a0 = a0 * clear_w          # the old forearm fades out toward the wrist, no step
        base = base * (1 - a0[..., None]) + rgb0 * a0[..., None]
        alpha = np.maximum(alpha, a0)
    # 2. the new hand: base, shadow tier, lines
    skin = np.asarray(smp["skin"], np.float32)
    shc = np.asarray(smp["shadow"], np.float32)
    lc = np.asarray(smp["line"], np.float32)
    cov, shd, lns = r["cover"], r["shadow"], r["lines"]
    fill = skin[None, None, :] * (1 - shd[..., None]) + shc[None, None, :] * shd[..., None]
    # a soft turn of the form inside each tier, as the painted skin around it has
    fill = fill * (1.0 + float(soft) * 0.16 * (np.clip(r["form"], -0.2, 1.0) - 0.45))[..., None]
    reg = base[y0:y1, x0:x1]
    reg = reg * (1 - cov[..., None]) + fill * cov[..., None]
    reg = reg * (1 - lns[..., None]) + lc[None, None, :] * lns[..., None]
    base[y0:y1, x0:x1] = reg
    alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], np.maximum(cov, lns))
    info = {"skin": skin, "shadow": shc, "line": lc, "width": lw, "light": smp["light"], "inner": r["inner"],
            "cleared": int(hole.sum()), "found": smp.get("found")}
    return np.clip(base, 0, 255), alpha, info


# ------------------------------------------------------------------------------------------------ finger

def _capsule_chain(shape: Tuple[int, int], pts: np.ndarray, r0: float, r1: float) -> Tuple[np.ndarray, np.ndarray]:
    """Coverage (supersampled) of a tapered chain of capsules from radius r0 at pts[0] to r1 at the tip, and the
    signed side coordinate (-1 .. 1 across the finger)."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    tot = max(float(seg.sum()), 1e-6)
    cum = np.concatenate([[0], np.cumsum(seg)])
    best = np.full((h, w), np.inf, np.float32)
    side = np.zeros((h, w), np.float32)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        ll = float(ab @ ab) or 1e-6
        tt = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / ll, 0, 1)
        px, py = a[0] + tt * ab[0], a[1] + tt * ab[1]
        d = np.hypot(xx - px, yy - py)
        s_ = (cum[i] + tt * seg[i]) / tot
        r = r0 + (r1 - r0) * s_
        dn = d / np.maximum(r, 1e-3)
        cr = (ab[0] * (yy - a[1]) - ab[1] * (xx - a[0])) / math.sqrt(ll)
        sel = dn < best
        best[sel] = dn[sel]
        side[sel] = np.clip(cr / np.maximum(r, 1e-3), -1, 1)[sel]
    return best, side


def finger(img: np.ndarray, pts_px: Sequence[Tuple[float, float]], width: float, colours: Optional[dict] = None,
           box: Optional[Box] = None, tip: float = 0.8, nail: bool = False, line_scale: float = 1.0
           ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """One digit along ``pts_px`` (knuckle first, tip last), ``width`` px at the knuckle and ``tip`` x that at the
    tip; colours sampled around it (``box``) unless given."""
    Hh, Ww = img.shape[:2]
    P = np.asarray(pts_px, float)
    pad = int(width * 2 + 8)
    x0 = max(0, int(P[:, 0].min()) - pad)
    y0 = max(0, int(P[:, 1].min()) - pad)
    x1 = min(Ww, int(P[:, 0].max()) + pad)
    y1 = min(Hh, int(P[:, 1].max()) + pad)
    sb = box or (max(0, x0 - pad), max(0, y0 - pad), min(Ww, x1 + pad), min(Hh, y1 + pad))
    smp = sample_colours(img, sb)
    if colours:
        smp.update({k: v for k, v in colours.items() if v is not None})
    lw = float(smp["width"]) * float(line_scale) * SS
    gh, gw = (y1 - y0) * SS, (x1 - x0) * SS
    Q = (P - np.array([x0, y0])) * SS + SS / 2.0
    r0, r1 = 0.5 * width * SS, 0.5 * width * SS * float(tip)
    dn, side = _capsule_chain((gh, gw), Q, r0, r1)
    inside = dn < 1.0
    # the base end stays open (it joins the hand): coverage fades out behind the knuckle point
    d0 = Q[1] - Q[0]
    d0 = d0 / (np.linalg.norm(d0) + 1e-9)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    along0 = (xx - Q[0][0]) * d0[0] + (yy - Q[0][1]) * d0[1]
    inside &= along0 > -0.2 * r0
    lx, ly = smp["light"]
    # shaded on the side away from the light (the side coordinate's sign that faces away)
    nrm = np.array([-d0[1], d0[0]])
    away = -1.0 if (nrm[0] * lx + nrm[1] * ly) > 0 else 1.0
    shadow = inside & (side * away > 0.5)
    # the knuckle end blends into the hand it grows from
    fade0 = np.clip((along0 + 0.2 * r0) / (0.9 * r0), 0, 1)
    lines = np.zeros((gh, gw), np.float32)
    ol = _outline(inside, max(1.5, 0.3 * lw))
    if ol is not None:
        al = (ol[:, 0] - Q[0][0]) * d0[0] + (ol[:, 1] - Q[0][1]) * d0[1]
        _open_run(lines, ol, al > 0.5 * r0, lw)
    if nail:
        tipq = Q[-1]
        dt = Q[-1] - Q[-2]
        dt = dt / (np.linalg.norm(dt) + 1e-9)
        c = tipq - dt * r1 * 0.55
        ax = (int(round(r1 * 0.55 * 16)), int(round(r1 * 0.8 * 16)))
        ang = math.degrees(math.atan2(dt[1], dt[0])) + 90
        nm = np.zeros((gh, gw), np.float32)
        cv2.ellipse(nm, (int(round(c[0] * 16)), int(round(c[1] * 16))), (ax[1], ax[0]), ang - 90, 0, 360, 1.0,
                    1, cv2.LINE_AA, 4)
        lines = np.maximum(lines, nm * 0.55)
    down = lambda x: cv2.resize(x.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)  # noqa
    cov = np.clip(down(cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.0) * fade0), 0, 1)
    shd = np.clip(down(cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), 1.0)), 0, 1)
    lns = np.clip(down(lines), 0, 1)
    skin = np.asarray(smp["skin"], np.float32)
    shc = np.asarray(smp["shadow"], np.float32)
    lc = np.asarray(smp["line"], np.float32)
    base = np.asarray(img, np.float32).copy()
    reg = base[y0:y1, x0:x1]
    fill = skin * (1 - shd[..., None]) + shc * shd[..., None]
    reg = reg * (1 - cov[..., None]) + fill * cov[..., None]
    reg = reg * (1 - lns[..., None]) + lc * lns[..., None]
    base[y0:y1, x0:x1] = reg
    alpha = np.zeros((Hh, Ww), np.float32)
    alpha[y0:y1, x0:x1] = np.maximum(cov, lns)
    return np.clip(base, 0, 255), alpha, {"skin": skin, "shadow": shc, "line": lc, "width": lw / SS}


def remove_finger(img: np.ndarray, pts_px: Sequence[Tuple[float, float]], width: float
                  ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Paint one digit out: its capsule (grown by its line) filled from the surroundings."""
    Hh, Ww = img.shape[:2]
    m = np.zeros((Hh, Ww), np.uint8)
    P = np.round(np.asarray(pts_px, float)).astype(np.int32)
    cv2.polylines(m, [P], False, 1, max(2, int(round(width * 1.25))))
    for q in P:
        cv2.circle(m, (int(q[0]), int(q[1])), max(1, int(round(width * 0.62))), 1, -1)
    rgb, a, inf = paintout(np.asarray(img, np.uint8), m > 0, "smooth", 2.0, None, 2)
    return rgb, a, {"removed_px": int((m > 0).sum())}
