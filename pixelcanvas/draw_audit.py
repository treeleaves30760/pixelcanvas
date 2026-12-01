"""`pixelcanvas check`: the clean-up audit of a drawn picture.

It measures the marks a viewer reads as mistakes rather than drawing, and boxes each one on a VIEW picture:

- ``sliver``    background showing through a narrow notch inside a figure's silhouette (between locks, at a joint)
- ``hole``      background showing through a small enclosed gap inside a figure (an unfilled pocket)
- ``fragment``  a tiny island of a figure's colour cut off from the rest of its part (a crumb of hair or cloth)
- ``stray``     line art off every figure, a line tail running out into the background, or a lone straight
                streak of the finishing effects (a speed line with no companions, or one darker than its ground)
- ``open end``  two line ends that face each other a few pixels apart: an outline that does not close
- ``double``    two parallel contours drawn a hair apart where one line is meant
- ``accessory`` a small part (pin, bow, button, tie) that does not read: a speck, a sliver or a spiky cross

``audit(p)`` is a pure measurement of the project's layers and the drawn figures' part maps; it never changes them.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import draw_core as dc

USAGE = {"check": "pixelcanvas check   [--kind sliver,hole,fragment,stray,open,double,accessory]  [--all]"}

KINDS = ("sliver", "hole", "fragment", "stray", "open end", "double", "accessory")
COLOURS = {"sliver": (255, 40, 200), "hole": (255, 0, 0), "fragment": (255, 150, 0), "stray": (0, 200, 255),
           "open end": (0, 230, 0), "double": (150, 60, 255), "accessory": (255, 230, 0)}
ACCESSORY_WORDS = ("pin", "clip", "bow", "ribbon", "button", "badge", "tie", "buckle", "earring", "band", "brooch",
                   "charm", "bead", "star")
WORK_SIDE = 1200.0           # the measuring scale (longest side, px)


def _disk(r: float) -> np.ndarray:
    return dc.disk(max(1.0, r))


def _resize(a: np.ndarray, w: int, h: int, nearest: bool = False) -> np.ndarray:
    if a.shape[1] == w and a.shape[0] == h:
        return a
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def _alpha(p, name: str, w: int, h: int) -> np.ndarray:
    a = p.layer(name, create=False)
    if a is None:
        return np.zeros((h, w), np.float32)
    try:
        if not p.layer_entry(name).get("visible", True):
            return np.zeros((h, w), np.float32)
    except Exception:  # noqa: BLE001
        pass
    return _resize(np.ascontiguousarray(a[..., 3], np.float32), w, h)


def _components(m: np.ndarray, conn: int = 8):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=conn)
    return n, lab, st


def line_width(line_m: np.ndarray) -> float:
    """The typical width of the line art (px at the measuring scale): twice the median distance to the line's edge
    along its centre."""
    if not line_m.any():
        return 2.0
    dt = cv2.distanceTransform(line_m.astype(np.uint8), cv2.DIST_L2, 3)
    from skimage.morphology import skeletonize
    sk = skeletonize(line_m)
    v = dt[sk]
    return float(np.clip(2.0 * np.median(v) if len(v) else 2.0, 1.5, 12.0))


def _figures(p, w: int, h: int) -> Dict[str, dict]:
    """The figures drawn over the guide, at w x h: {subject: {"mask", "head", "hand", "parts": {name: mask}}}
    (head: the face and ears; hand: the hands; parts: each part of the figure's table by name)."""
    try:
        from .draw_figure2d import drawn, load_maps
    except Exception:  # noqa: BLE001
        return {}
    if not drawn(p):
        return {}
    mp = load_maps(p)
    if mp is None:
        return {}
    tb = mp["table"]
    lab = _resize(mp["lab"].astype(np.int32), w, h, nearest=True)
    out = {}
    for subj in sorted({t["subj"] for t in tb if not t.get("block") and not str(t["subj"]).startswith("@")}):
        ks = [k for k, t in enumerate(tb) if t["subj"] == subj and not t.get("block")]
        grp = lambda pred: np.isin(lab, [k for k in ks if pred(tb[k])])  # noqa: E731
        names: Dict[str, List[int]] = {}
        for k in ks:
            names.setdefault(str(tb[k].get("name", k)), []).append(k)
        out[subj] = {"mask": np.isin(lab, ks),
                     "head": grp(lambda t: t.get("group") == "head" and t.get("name") != "neck"),
                     "hand": grp(lambda t: str(t.get("group", "")).startswith("hand")),
                     "parts": {n: np.isin(lab, v) for n, v in names.items()
                               if any(wd in n for wd in ACCESSORY_WORDS)}}
    blocks = [k for k, t in enumerate(tb) if t.get("block") or str(t["subj"]).startswith("@")]
    if blocks:
        out["@blocks"] = np.isin(lab, blocks)
    return out


def _box(st_row, f: float) -> Tuple[int, int, int, int]:
    x, y, bw, bh = (int(v) for v in st_row[:4])
    return (int(x / f), int(y / f), int((x + bw) / f), int((y + bh) / f))


def _find(kind: str, box, what: str, size: float = 0.0) -> dict:
    return {"kind": kind, "box": box, "what": what, "size": float(size)}


def _skeleton(m: np.ndarray) -> np.ndarray:
    from skimage.morphology import skeletonize
    return skeletonize(m)


def _ends(sk: np.ndarray) -> np.ndarray:
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    return sk & (nb == 2)


# ============================================================================================ the detectors

def _slivers_holes(F: np.ndarray, figH: float, lw: float, f: float, subj: str,
                   hands: Optional[np.ndarray] = None) -> List[dict]:
    out: List[dict] = []
    if not F.any():
        return out
    filled = ndi.binary_fill_holes(F)
    holes = filled & ~F
    min_a = max(4.0, (0.6 * lw) ** 2)
    n, lab, st = _components(holes, 4)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_a:
            continue
        if a > (0.06 * figH) ** 2:
            continue                         # a real opening (an arm against the waist, a loop of hair)
        out.append(_find("hole", _box(st[i], f), f"background shows through a gap inside {subj}", a))
    r = max(1.5, 0.011 * figH)
    closed = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_CLOSE, _disk(r)) > 0
    notch = closed & ~filled
    n, lab, st = _components(notch, 4)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < max(6.0, (0.9 * lw) ** 2):
            continue
        x, y, bw, bh = st[i, :4]
        comp = lab[y:y + bh, x:x + bw] == i
        dt = cv2.distanceTransform(np.pad(comp, 1).astype(np.uint8), cv2.DIST_L2, 3)
        thick = 2.0 * float(dt.max())
        length = max(bw, bh)
        if length < 3.0 * thick or length < 2.5 * lw:
            continue                         # a shallow bay of the outline, not a slit
        # the mouth: the notch's edge pixels that touch the open background (not the figure)
        ring = cv2.dilate(np.pad(comp, 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ring &= ~np.pad(comp, 2)
        Fp = np.pad(F[max(0, y - 2):y + bh + 2, max(0, x - 2):x + bw + 2], (
            (max(0, 2 - y), max(0, y + bh + 2 - F.shape[0])), (max(0, 2 - x), max(0, x + bw + 2 - F.shape[1]))))
        fig_side = float((ring & Fp).sum()) / max(1.0, float(ring.sum()))
        if fig_side < 0.8:
            continue
        if hands is not None and (hands[y:y + bh, x:x + bw] & (lab[y:y + bh, x:x + bw] == i)).any():
            continue                         # the gaps between spread fingers are drawn on purpose
        out.append(_find("sliver", _box(st[i], f), f"background sliver cuts into {subj} ({length / f:.0f} px long)",
                         a))
    return out


def _fragments(F: np.ndarray, parts: Dict[str, np.ndarray], figH: float, lw: float, f: float, subj: str) -> List[dict]:
    """Islands of a figure's paint cut off from the figure, and islands of a part cut off from the rest of that part
    (not touching it within a line's width)."""
    out: List[dict] = []
    tiny = (0.035 * figH) ** 2
    n, lab, st = _components(F, 8)
    if n > 2:
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        for i in range(1, n):
            if i == big:
                continue
            a = st[i, cv2.CC_STAT_AREA]
            if (0.8 * lw) ** 2 <= a < tiny:
                out.append(_find("fragment", _box(st[i], f), f"a crumb of {subj}'s paint floats off the figure", a))
    for name, m in parts.items():
        if not m.any():
            continue
        n, lab, st = _components(m, 8)
        if n <= 2:
            continue
        areas = st[1:, cv2.CC_STAT_AREA]
        main = 1 + int(np.argmax(areas))
        if areas.max() < 4 * tiny:
            continue                         # a part made of small pieces (buttons, studs)
        grown = cv2.dilate((lab == main).astype(np.uint8), _disk(1.5 * lw)) > 0
        for i in range(1, n):
            a = st[i, cv2.CC_STAT_AREA]
            if i == main or a >= 0.25 * tiny or a < max(3.0, (0.7 * lw) ** 2):
                continue
            x, y, bw, bh = st[i, :4]
            if (grown[y:y + bh, x:x + bw] & (lab[y:y + bh, x:x + bw] == i)).any():
                continue
            out.append(_find("fragment", _box(st[i], f), f"a crumb of {name} cut off from the rest of it", a))
    return out


def _strays(line_m: np.ndarray, figs_paint: np.ndarray, lw: float, f: float, S: float,
            face_zone: Optional[np.ndarray] = None) -> List[dict]:
    """Line art away from every figure's paint: whole lines off the figures and tails that run out past them."""
    out: List[dict] = []
    if not line_m.any() or not figs_paint.any():
        return out
    near = cv2.dilate(figs_paint.astype(np.uint8), _disk(2.0 * lw)) > 0
    off = line_m & ~near
    n, lab, st = _components(off, 8)
    for i in range(1, n):
        x, y, bw, bh = st[i, :4]
        length = float(np.hypot(bw, bh))
        if length < max(4.0 * lw, 0.006 * S):
            continue
        comp = (lab[y:y + bh, x:x + bw] == i)
        if (ndi.binary_fill_holes(comp) & ~comp).sum() > lw * lw and length < 0.05 * S:
            continue                         # a small closed shape (a sweat drop, a tear, a sparkle): drawn on purpose
        if face_zone is not None and face_zone[y:y + bh, x:x + bw].all() and length < 0.04 * S:
            continue                         # a mark by the face (sweat, a sparkle, an anger mark): an expression
        out.append(_find("stray", _box(st[i], f), f"a line runs {length / f:.0f} px off the figure's paint", length))
    return out


def _fx_lines(p, w: int, h: int, figs: np.ndarray, f: float, S: float) -> List[dict]:
    """Straight streaks the finishing effects left on the background: a lone speed line (no companion within a
    tenth of the picture at a similar angle) or one darker than its ground reads as a scratch."""
    fx = p.layer("fx", create=False)
    if fx is None or not (fx[..., 3] > 0).any():
        return []
    try:
        below = p.composite("export", upto="fx")[..., :3]
    except Exception:  # noqa: BLE001
        return []
    fxa = fx[..., 3:4]
    top = fx[..., :3] * fxa + below * (1 - fxa)
    below_s = _resize(np.ascontiguousarray(below, np.float32), w, h)
    top_s = _resize(np.ascontiguousarray(top, np.float32), w, h)
    lum = lambda x: x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722  # noqa: E731
    d = lum(top_s) - lum(below_s)
    away = ~(cv2.dilate(figs.astype(np.uint8), _disk(0.01 * max(w, h))) > 0) if figs.any() else np.ones((h, w), bool)
    # a streak is a thin ridge of the change: the change minus its opening (bright) or its closing (dark)
    ker = _disk(max(2.0, 0.003 * max(w, h)))
    bright = d - cv2.morphologyEx(d, cv2.MORPH_OPEN, ker)
    dark = cv2.morphologyEx(d, cv2.MORPH_CLOSE, ker) - d
    # where the picture under the effects has a thin line of its own (a plank seam, a stem), the change there is
    # that line blurred or graded, not a new streak
    lb = lum(below_s)
    ker2 = _disk(max(2.0, 0.005 * max(w, h)))
    had = ((lb - cv2.morphologyEx(lb, cv2.MORPH_OPEN, ker2)) > 0.03) | (
        (cv2.morphologyEx(lb, cv2.MORPH_CLOSE, ker2) - lb) > 0.03)
    gx = cv2.Sobel(lb, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    had |= np.hypot(gx, gy) > 0.025                   # an edge of the picture blurred by the focus
    away &= ~(cv2.dilate(had.astype(np.uint8), _disk(1.0)) > 0)
    segs = []
    for sign in (1.0, -1.0):
        m = ((bright if sign > 0 else dark) > 0.06) & away
        if not m.any():
            continue
        ls = cv2.HoughLinesP(m.astype(np.uint8) * 255, 1, np.pi / 180, threshold=int(0.04 * max(w, h)),
                             minLineLength=int(0.08 * max(w, h)), maxLineGap=int(0.015 * max(w, h)) + 2)
        if ls is None:
            continue
        for x0, y0, x1, y1 in ls.reshape(-1, 4):
            segs.append((np.array([x0, y0], float), np.array([x1, y1], float), sign))
    # merge duplicates (one streak gives several Hough segments)
    uniq = []
    for a, b, s in sorted(segs, key=lambda t: -np.linalg.norm(t[1] - t[0])):
        mid = (a + b) / 2
        ang = np.arctan2(*(b - a)[::-1])
        if any(np.linalg.norm(mid - (u[0] + u[1]) / 2) < 0.03 * max(w, h) and
               abs(np.sin(ang - np.arctan2(*(u[1] - u[0])[::-1]))) < 0.15 for u in uniq):
            continue
        uniq.append((a, b, s))
    out = []
    for i, (a, b, s) in enumerate(uniq):
        ang = np.arctan2(*(b - a)[::-1])
        mid = (a + b) / 2
        mates = sum(1 for j, (a2, b2, s2) in enumerate(uniq) if j != i and
                    abs(np.sin(ang - np.arctan2(*(b2 - a2)[::-1]))) < 0.35 and
                    np.linalg.norm(mid - (a2 + b2) / 2) < 0.25 * max(w, h))
        box = (int(min(a[0], b[0]) / f), int(min(a[1], b[1]) / f), int(max(a[0], b[0]) / f) + 1,
               int(max(a[1], b[1]) / f) + 1)
        ln = float(np.linalg.norm(b - a)) / f
        if s < 0:
            out.append(_find("stray", box, f"a dark straight streak of the effects ({ln:.0f} px) reads as a scratch",
                             ln))
        elif mates < 2:
            out.append(_find("stray", box, f"a lone straight streak of the effects ({ln:.0f} px) reads as a stray "
                             "line", ln))
    return out


def _open_ends(line_m: np.ndarray, lw: float, f: float) -> List[dict]:
    """Pairs of line ends of different strokes that face each other across a small gap."""
    out: List[dict] = []
    if not line_m.any():
        return out
    sk = _skeleton(line_m)
    ends = _ends(sk)
    ys, xs = np.nonzero(ends)
    if len(ys) < 2:
        return out
    n, clab = cv2.connectedComponents(line_m.astype(np.uint8), connectivity=8)
    comp = clab[ys, xs]
    P = np.stack([xs, ys], 1).astype(float)
    # the direction each end points: from a point a few px back along the skeleton to the end
    dirs = np.zeros_like(P)
    sk_y, sk_x = np.nonzero(sk)
    from scipy.spatial import cKDTree
    tree_sk = cKDTree(np.stack([sk_x, sk_y], 1))
    back = max(3.0, 2.5 * lw)
    for i, q in enumerate(P):
        idx = tree_sk.query_ball_point(q, back)
        pts = np.stack([sk_x[idx], sk_y[idx]], 1).astype(float)
        if len(pts) > 1:
            v = q - pts.mean(0)
            nv = np.linalg.norm(v)
            dirs[i] = v / nv if nv > 1e-6 else 0
    # how thick the line is just behind each end: a tapered end thins to a hairline
    dtl = cv2.distanceTransform(line_m.astype(np.uint8), cv2.DIST_L2, 3)
    thin_end = np.zeros(len(P), bool)
    for i, q in enumerate(P):
        idx = tree_sk.query_ball_point(q, max(2.0, 1.2 * lw))
        thin_end[i] = 2.0 * float(dtl[sk_y[idx], sk_x[idx]].max()) < 0.6 * lw if idx else True
    gmax = max(4.0, 4.0 * lw)              # the skeleton stops half a width short of each end
    tree = cKDTree(P)
    used = set()
    for i, j in sorted(tree.query_pairs(gmax), key=lambda t: np.linalg.norm(P[t[0]] - P[t[1]])):
        if i in used or j in used or comp[i] == comp[j]:
            continue
        v = P[j] - P[i]
        dist = float(np.linalg.norm(v))
        if dist < 1.0 + 0.5 * lw:
            continue
        v /= dist
        # facing: each end points at the other (within ~50 degrees)
        if dirs[i] @ v < 0.6 or dirs[j] @ (-v) < 0.6:
            continue
        # a light break: both ends taper into the gap on purpose (the anime lit-edge break)
        if thin_end[i] and thin_end[j]:
            continue
        # the gap between them is open (no line there)
        mid = ((P[i] + P[j]) / 2).round().astype(int)
        if line_m[mid[1], mid[0]]:
            continue
        used |= {i, j}
        x0, y0 = np.minimum(P[i], P[j]) - lw
        x1, y1 = np.maximum(P[i], P[j]) + lw
        out.append(_find("open end", (int(x0 / f), int(y0 / f), int(x1 / f) + 1, int(y1 / f) + 1),
                         f"two line ends {dist / f:.0f} px apart do not meet", dist / f))
    return out


def _doubles(line_m: np.ndarray, lw: float, f: float) -> List[dict]:
    """Two contours running side by side a hair apart: the slit between them, long and thin."""
    out: List[dict] = []
    if not line_m.any():
        return out
    r = max(1.5, 1.1 * lw)
    closed = cv2.morphologyEx(line_m.astype(np.uint8), cv2.MORPH_CLOSE, _disk(r)) > 0
    slit = closed & ~line_m
    n, lab, st = _components(slit, 8)
    for i in range(1, n):
        x, y, bw, bh = st[i, :4]
        a = st[i, cv2.CC_STAT_AREA]
        length = float(np.hypot(bw, bh))
        if length < max(10.0, 9.0 * lw):
            continue
        if a / max(length, 1.0) > 1.6 * lw:
            continue                         # a wide pocket between two lines, not a slit
        out.append(_find("double", _box(st[i], f), f"two contours run side by side for {length / f:.0f} px", length))
    return out


def _accessories(parts: Dict[str, np.ndarray], headH: float, lw: float, f: float, subj: str) -> List[dict]:
    """Small parts that do not read at a glance: a speck, a sliver thinner than the line art, or a spiky cross
    (two thin bars crossing reads as an X mark, not as a thing)."""
    out: List[dict] = []
    for name, m in parts.items():
        if "shadow" in name:
            continue
        n, lab, st = _components(m, 8)
        for i in range(1, n):
            x, y, bw, bh = st[i, :4]
            a = st[i, cv2.CC_STAT_AREA]
            if a < 3:
                continue
            c = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.convexHull(np.vstack(cnts))
            solidity = a / max(1.0, cv2.contourArea(hull))
            thick = 2.0 * float(cv2.distanceTransform(np.pad(c, 1), cv2.DIST_L2, 3).max())
            why = None
            if a < (0.05 * headH) ** 2:
                why = "too small to read (a speck)"
            elif solidity < 0.6 and a < (0.5 * headH) ** 2:
                why = f"a spiky shape (solidity {solidity:.2f}) reads as a cross mark, not a thing"
            elif thick < 1.6 * lw and a < (0.5 * headH) ** 2:
                why = "thinner than the line art (reads as a stroke)"
            if why:
                out.append(_find("accessory", _box(st[i], f), f"{subj}'s {name}: {why}", a))
    return out


# ============================================================================================ the audit

def audit(p, kinds: Optional[List[str]] = None) -> dict:
    """Every artefact found in the project's current picture: {"found": [...], "counts": {kind: n}, "lw": px}."""
    S = float(max(p.W, p.H))
    f = min(1.0, WORK_SIDE / S)
    w, h = max(1, int(round(p.W * f))), max(1, int(round(p.H * f)))
    kinds = list(kinds or KINDS)
    la = _alpha(p, "line", w, h)
    line_m = la > 0.35
    lw = line_width(line_m)
    paint = np.zeros((h, w), bool)
    for n in ("flat", "shade", "paint"):
        paint |= _alpha(p, n, w, h) > 0.5
    figs = _figures(p, w, h)
    found: List[dict] = []
    figs_paint = np.zeros((h, w), bool)
    faces = np.zeros((h, w), bool)
    face_zone = np.zeros((h, w), bool)
    regions = [r for r in p.state.get("regions", {})]
    blocks = figs.pop("@blocks", None)
    if blocks is not None:
        # props drawn over the guide (a railing, a bench): their lines belong to them, not strays
        figs_paint |= cv2.dilate(blocks.astype(np.uint8), _disk(1.5 * lw)) > 0
    for subj, fg in figs.items():
        L = fg["mask"]
        if not L.any():
            continue
        ys, xs = np.nonzero(L)
        figH = float(max(ys.max() - ys.min(), xs.max() - xs.min(), 8))
        hy = np.nonzero(fg["head"].any(1))[0]
        headH = float(hy.max() - hy.min()) if len(hy) else figH / 6.0
        near = cv2.dilate(L.astype(np.uint8), _disk(max(2.0, 1.5 * lw))) > 0
        F = (paint | line_m) & near
        figs_paint |= F
        if fg["head"].any():
            faces |= cv2.dilate(fg["head"].astype(np.uint8), _disk(lw)) > 0
            face_zone |= cv2.dilate(fg["head"].astype(np.uint8), _disk(0.6 * headH)) > 0
        hands = cv2.dilate(fg["hand"].astype(np.uint8), _disk(2 * lw)) > 0 if fg["hand"].any() else None
        parts = {}
        for r in regions:
            if r.startswith(subj + "-"):
                try:
                    parts[r] = _resize(p.region_mask(r).astype(np.uint8), w, h, nearest=True) > 0
                except Exception:  # noqa: BLE001
                    continue
        if "sliver" in kinds or "hole" in kinds:
            found += [x for x in _slivers_holes(F, figH, lw, f, subj, hands) if x["kind"] in kinds]
        if "fragment" in kinds:
            found += _fragments(F, parts, figH, lw, f, subj)
        if "accessory" in kinds:
            found += _accessories(fg["parts"], headH, lw, f, subj)
    if not figs:
        figs_paint = paint
    if "stray" in kinds:
        found += _strays(line_m, figs_paint, lw, f, S * f, face_zone)
        found += _fx_lines(p, w, h, figs_paint, f, S * f)
    # the face's own small marks (lashes, tears, an open mouth's teeth) sit close together on purpose
    lines_body = line_m & ~faces
    if "open end" in kinds:
        found += _open_ends(lines_body, lw, f)
    if "double" in kinds:
        found += _doubles(lines_body, lw, f)
    counts = {k: sum(1 for x in found if x["kind"] == k) for k in KINDS}
    return {"found": found, "counts": counts, "lw": lw / f}


def applies(p) -> bool:
    """A picture with line art or drawn figures to audit."""
    try:
        from .draw_figure2d import drawn
        if drawn(p):
            return True
    except Exception:  # noqa: BLE001
        pass
    ln = p.layer("line", create=False)
    return ln is not None and bool((ln[..., 3] > 0.35).any())


def total(res: dict) -> int:
    return int(sum(res["counts"].values()))


def summary_line(res: dict) -> str:
    c = res["counts"]
    parts = [f"{k} {c[k]}" for k in KINDS if c.get(k)]
    return f"check: {total(res)} artefact(s)" + (": " + ", ".join(parts) if parts else " (clean)")


def marked_view(p, res: dict, max_side: int = 1200) -> np.ndarray:
    img = np.array(dc.composite_u8(p, "export")[..., :3])
    S = max(p.W, p.H)
    k = min(1.0, max_side / S)
    img = cv2.resize(img, (int(p.W * k), int(p.H * k)), interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
    pad = 4
    for i, x in enumerate(res["found"]):
        b = [int(v * k) for v in x["box"]]
        col = COLOURS[x["kind"]]
        cv2.rectangle(img, (b[0] - pad, b[1] - pad), (b[2] + pad, b[3] + pad), col, 2)
        cv2.putText(img, str(i + 1), (b[0] - pad, max(10, b[1] - pad - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1,
                    cv2.LINE_AA)
    # the legend
    y = 14
    for kd in KINDS:
        if res["counts"].get(kd):
            cv2.rectangle(img, (6, y - 9), (16, y + 1), COLOURS[kd], -1)
            cv2.putText(img, f"{kd} {res['counts'][kd]}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2,
                        cv2.LINE_AA)
            cv2.putText(img, f"{kd} {res['counts'][kd]}", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                        cv2.LINE_AA)
            y += 15
    return img


FIX = {"sliver": "pixelcanvas draw <figure>  (redraw: the fills close over the slit)",
       "hole": "pixelcanvas fill <x,y> --color <the part's colour>",
       "fragment": "pixelcanvas erase <box>",
       "stray": "pixelcanvas erase <box>  (an effects streak: pixelcanvas polish --no-motion)",
       "open end": "pixelcanvas stroke \"<end>,<end>\" --layer line  (join the two ends)",
       "double": "pixelcanvas erase <box> --layer line  (keep one of the two contours)",
       "accessory": "pixelcanvas hair3d <figure> --accessory <other>  (or leave it out)"}


def cmd_check(ctx, args: List[str]):
    from . import cli, coords
    from .cli import Report, Spec, parse
    p = ctx.project
    a = parse(args, Spec(USAGE["check"], [], {"kind": "value", "all": "flag"}))
    kinds = None
    if a.get("kind"):
        want = [k.strip().replace("open", "open end").replace("open end end", "open end")
                for k in str(a["kind"]).split(",") if k.strip()]
        bad = [k for k in want if k not in KINDS]
        if bad:
            raise coords.UsageError(f"unknown kind {bad[0]!r}; kinds: sliver, hole, fragment, stray, open, double, "
                                    "accessory", USAGE["check"])
        kinds = want
    res = audit(p, kinds)
    rep = Report()
    rep.add(summary_line(res) + f"   (line width {res['lw']:.1f} px)")
    shown = res["found"] if a.get("all") else res["found"][:12]
    for i, x in enumerate(shown):
        bu = coords.px_box_to_u(x["box"], p.W, p.H) if hasattr(coords, "px_box_to_u") else \
            tuple(int(round(v)) for v in (x["box"][0] * 1000 / p.W, x["box"][1] * 1000 / p.H,
                                          x["box"][2] * 1000 / p.W, x["box"][3] * 1000 / p.H))
        rep.add(f"  {i + 1:>2}. {x['kind']:<9} box {','.join(str(int(v)) for v in bu)}  {x['what']}")
    if len(res["found"]) > len(shown):
        rep.add(f"  ... {len(res['found']) - len(shown)} more (pixelcanvas check --all)")
    rep.view = cli._save_view(ctx, marked_view(p, res), f"check-{int(p.state.get('step', 0)):04d}")
    rep.view_note = "each artefact boxed and numbered in its kind's colour"
    if res["found"]:
        first = res["found"][0]["kind"]
        rep.next = FIX[first]
    else:
        rep.next = "pixelcanvas export final.png"
    return rep


COMMANDS = {"check": cmd_check}
