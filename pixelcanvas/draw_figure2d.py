"""``pixelcanvas draw``: the 2D drawing over the 3D guide, the way an anime illustrator draws over a pose model.

The 3D scene (``pose``, ``dress``, ``hair3d``, ``block``) says where every limb goes and what is in front; ``draw``
draws each part again in 2D with anime proportions (anime2d) as editable line records (few control points, smooth,
tapered, heavier on the silhouette), lays the face on the head's face frame, and makes every part an area the
colour tools know. ``flat auto`` fills the areas, ``shade <who>`` lays cel shadows as clean shapes.

  pixelcanvas draw [<who>|all|scene] [--part hair|face|head|torso|arm-r|arm-l|hand-r|hand-l|leg-r|leg-l|foot-r|foot-l|
                   clothes|props]
  pixelcanvas shade <who>|all            (on a drawn figure: two-tone cel shadows, hair in three tones, a highlight
                                          band on the hair, cast shadows from the hair, chin, arms and skirt)
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import anime2d as A2
from . import coords
from . import draw_core as dc
from . import draw_pose as DP
from . import face3d as FC
from . import figure3d as F3
from . import shape2d as S2
from .coords import UsageError

USAGE = {"draw": "pixelcanvas draw girl   (or: draw all | draw scene | draw girl --part hair)"}
GROUPS = ("hair", "face", "head", "torso", "arm-r", "arm-l", "hand-r", "hand-l", "leg-r", "leg-l", "foot-r", "foot-l",
          "clothes", "props")
LAB_MAX = 1600
NPZ = "draw/draw2d.npz"
# the outer silhouette about 1.7x the inner contours (overlaps, a near limb over a far one) and 2.5x the folds and
# seams: a professional anime line, not a sticker border
W_SIL, W_IN, W_HAIR, W_DET, W_BLOCK = 1.1, 0.66, 0.56, 0.5, 0.55


# ============================================================================================ the scene in 2D

def scene_key(p, subj: str = "@scene") -> str:
    """What a drawing of ``subj`` was made from: its posed figure (with what it holds) and the camera; for the
    blocks ("@scene") the blocks and the camera."""
    d = dc.dstate(p)
    recs = []
    for el in d["sketch"]:
        if el["kind"] == "horizon" and el.get("camera"):
            recs.append(el)
        elif subj == "@scene" and el["kind"] == "block":
            recs.append(el)
        elif el["kind"] == "prop" and el.get("subject") == subj:
            recs.append(el)
        elif DP.is_rigged(el) and el.get("subject") == subj:
            recs.append(el)
    recs = [{k: v for k, v in el.items() if k not in ("n", "face2d")} for el in recs]
    return hashlib.sha1(json.dumps([p.W, p.H, recs], sort_keys=True, default=str).encode()).hexdigest()[:16]


def _clip_rect(P: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """A 2D polygon clipped to a rectangle (Sutherland-Hodgman)."""
    def clip(poly, inside, cross):
        out = []
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            ia, ib = inside(a), inside(b)
            if ia:
                out.append(a)
            if ia != ib:
                out.append(cross(a, b))
        return out
    poly = [np.asarray(q, float) for q in P]
    for k, lim, lo in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if not poly:
            break

        def inside(q, k=k, lim=lim, lo=lo):
            return q[k] >= lim if lo else q[k] <= lim

        def cross(a, b, k=k, lim=lim):
            t = (lim - a[k]) / (b[k] - a[k]) if b[k] != a[k] else 0.0
            return a + t * (b - a)
        poly = clip(poly, inside, cross)
    return np.asarray(poly) if poly else np.zeros((0, 2))


_PART_TONES = {"trunk": "#7a5a40", "crown": "#4f8a4a", "pole": "#4a4e56", "foot": "#4a4e56", "cap": "#3e424a",
               "lamp": "#fff1c8", "glass": "#bcd6ea", "mullion": "#f0ece4", "panel": "#7c5034", "rail": "#5e3c26",
               "wall": "#e8dcc2"}


def _block_tone(el: dict, kind: str, part: str):
    """The colour of one piece of a furniture block (a tree's trunk and crown, a lamp post's pole and lamp, a
    window's glass, a wall's wainscot), or None for the block's own colour. A colour given with --color goes to the
    main piece (the crown, the pole, the frame, the wall)."""
    from .coords import parse_colour
    word = part.split()[-1] if part else ""
    given = el.get("color")
    main = {"tree": "crown", "lamppost": "pole", "window": "frame", "wainscot": "wall", "door": "panel"}.get(kind)
    if word in ("leg", "post") and kind in ("bench", "chair", "desk"):
        return None
    if word == main or (kind == "lamppost" and word in ("foot", "cap")):
        if given:
            return None
        return parse_colour(_PART_TONES[word]) if word in _PART_TONES else None
    if kind == "door" and word == "frame":
        return parse_colour("#5e3c26")
    if kind == "window" and word in ("frame", "mullion"):
        return None if given else parse_colour("#f0ece4")
    if kind in ("tree", "lamppost", "window", "wainscot") and word in _PART_TONES:
        return parse_colour(_PART_TONES[word])
    return None


def block_parts(p, cam) -> List[dict]:
    from .render3d import corners as _corners  # noqa: F401
    out = []
    for el in DP.blocks_rec(p):
        if el.get("pos") is None:
            continue
        n0 = len(out)
        for k, pr in enumerate(DP._block(el).prims(el["id"])):
            if pr["t"] == "box":
                A = np.asarray(pr["A"], float)
                c = np.asarray(pr["c"], float)
                for ax in range(3):
                    for sg in (1.0, -1.0):
                        n = sg * A[:, ax]
                        if np.linalg.norm(n) < 1e-6:
                            continue
                        fc = c + n
                        nu = n / np.linalg.norm(n)
                        if nu @ (cam.C - fc) <= 0:
                            continue
                        o1, o2 = [A[:, j] for j in range(3) if j != ax]
                        quad = np.array([fc + o1 + o2, fc - o1 + o2, fc - o1 - o2, fc + o1 - o2])
                        out.append({"name": f"{el['name']}-{k}-{ax}{'+' if sg > 0 else '-'}", "kind": "plane",
                                    "mat": el["name"], "subj": "@" + el["name"], "group": "scene", "joints": {},
                                    "rad": 1.0, "details": [], "bias": 0.0, "line": True, "pts": quad,
                                    "normal": nu, "block": el["name"]})
            else:
                from .anime2d import _prim_samples
                P_, N_ = _prim_samples(pr, 300)
                out.append({"name": f"{el['name']}-{k}", "kind": "blob", "mat": el["name"], "subj": "@" + el["name"],
                            "group": "scene", "joints": {}, "rad": 0.3, "details": [], "bias": 0.0, "line": True,
                            "pts": P_, "nrm": N_, "hull": True, "block": el["name"], "piece": pr.get("part", "")})
        prs = DP._block(el).prims(el["id"])
        for pt in out[n0:]:
            if "piece" not in pt:
                k_ = int(pt["name"][len(el["name"]) + 1:].split("-")[0])
                pt["piece"] = prs[k_].get("part", "")
            if el.get("front"):
                pt["bias"] = -100.0             # block --front: drawn over the figures (a foreground occluder)
            tone = _block_tone(el, el["type"], str(pt["piece"]))
            if tone is not None:
                pt["tone"] = tuple(int(v) for v in tone)
                pt["subregion"] = f"{el['name']}-{str(pt['piece']).split()[-1]}"     # its own area and swatch
    return out


def figure_parts(p, el) -> List[dict]:
    from .draw_render import look_of
    body, J, F = DP._fig_state(el)
    held = [pr for pr in DP.props_rec(p) if pr.get("subject") == el["subject"]]
    cam = DP.camera_of(p)
    return A2.figure_parts(el, body, J, F, look_of(el), el["subject"], held, eye=cam.C, cam=cam)


def build(p) -> dict:
    """Every figure and block as 2D parts: outlines (canvas px) and the z-buffer of them (label res)."""
    cam = DP.camera_of(p)
    S = float(max(p.W, p.H))
    s = min(1.0, LAB_MAX / S)
    Wl, Hl = max(1, int(round(p.W * s))), max(1, int(round(p.H * s)))
    s = Wl / float(p.W)
    R = S2.Raster(Wl, Hl, s)
    parts: List[dict] = []
    for el in DP.figures(p):
        parts += figure_parts(p, el)
    parts += block_parts(p, cam)
    outs: List[Optional[dict]] = []
    decals = []
    for k, pt in enumerate(parts):
        o = None
        try:
            o = _outline(p, cam, pt, R)
        except Exception:  # noqa: BLE001 - a part that cannot be drawn is left out, the rest draws
            o = None
        outs.append(o)
        if o is None:
            continue
        b = pt.get("bias", 0.0)
        if pt.get("decal"):
            decals.append(k)
        elif o.get("hit") is not None and pt.get("poly_fill"):
            R.add_tube(k, o, b, hit=o["hit"])         # filled by its outline, depth from its solid
        elif o.get("hit") is not None:
            R.add_hits(k, o["hit"], b)
        elif pt["kind"] == "tube":
            R.add_tube(k, o, b)
        elif pt["kind"] == "plane":
            R.add_plane(k, o["poly"], cam, pt["pts"][0], pt["normal"], b)
        else:
            R.add_blob(k, o["poly"], o["spx"], o["sz"], o["snrm"], b)
    for k in decals:
        pt = parts[k]
        over = [j for j, q in enumerate(parts) if q["subj"] == pt["subj"] and q["name"] in pt["decal"]]
        R.add_decal(k, outs[k]["poly"], over)
    _clean_hands(parts, outs, R)
    _fill_cloth_holes(parts, R, S)
    _fill_pinholes(parts, R, S)
    # joints on the canvas, the radius of each part in px
    for pt, o in zip(parts, outs):
        if o is None:
            continue
        js = {}
        for n, P in pt["joints"].items():
            if P is not None:
                q, z = cam.project(np.asarray(P, float)[None])
                js[n] = q[0]
        o["j2d"] = js
        c3 = _centre3(pt)
        q, z = cam.project(c3[None])
        o["rpx"] = float(pt["rad"]) * cam.f / max(float(z[0]), 0.05)
        o["zc"] = float(z[0])
    _close_hair_masses(parts, outs, R)
    return {"parts": parts, "outs": outs, "R": R, "cam": cam, "s": s}


def _close_hair_masses(parts: list, outs: list, R) -> None:
    """Each figure's hair as closed masses: the narrow slits of air or forehead between locks of one mass (the
    tops of the V's between bang locks, slivers of sky between waving locks, ragged bites in the contour) are
    filled with hair, so the fill is one closed shape whose outline notches only where locks end. The filling is
    its own part (``hair-mass``, set just behind the locks round it), so its edge against the air or the skin is
    drawn like any contour."""
    lab = R.lab
    ker3 = np.ones((3, 3), np.uint8)
    # a hair tie sits on the hair it gathers: over the locks and the cap round it wherever it is near them in depth
    # (seen from the side or behind); from the front the head is in the way and it stays hidden
    for k, pt in enumerate(parts):
        o = outs[k]
        if pt["mat"] != "hair-tie" or o is None or o.get("hit") is None:
            continue
        (X0, Y0, X1, Y1), m, z, nrm = o["hit"]
        sub, zs = lab[Y0:Y1, X0:X1], R.z[Y0:Y1, X0:X1]
        hair_k = [j for j, q in enumerate(parts) if q["subj"] == pt["subj"] and q["mat"] == "hair"]
        with np.errstate(invalid="ignore"):
            win = m & np.isin(sub, hair_k) & (z - zs < 6.0 * float(pt["rad"]))
        sub[win] = k
        zs[win] = np.minimum(zs[win], z[win])
        R.nrm[Y0:Y1, X0:X1][win] = nrm[win]
    for subj in sorted({pt["subj"] for pt in parts if pt["mat"] == "hair"}):
        hair_k = [k for k, pt in enumerate(parts) if pt["subj"] == subj and pt["mat"] == "hair" and outs[k] is not None]
        cap = next((k for k in hair_k if parts[k]["name"] == "hair-cap"), None)
        if cap is None:
            continue
        cp = np.asarray(outs[cap]["poly"], float) * R.s
        head_w = float(cp[:, 0].max() - cp[:, 0].min())
        if head_w < 12:
            continue                            # a far, small head: nothing to gain
        skin_k = [k for k, pt in enumerate(parts) if pt["subj"] == subj and pt["name"] == "head"]
        hm = np.isin(lab, hair_k)
        if hm.sum() < 50:
            continue
        r = max(2, int(round(0.075 * head_w)))
        ys, xs = np.nonzero(hm)
        y0, y1 = max(0, ys.min() - 2 * r), min(lab.shape[0], ys.max() + 2 * r + 1)
        x0, x1 = max(0, xs.min() - 2 * r), min(lab.shape[1], xs.max() + 2 * r + 1)
        win = hm[y0:y1, x0:x1].astype(np.uint8)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        closed = ndi.binary_fill_holes(cv2.morphologyEx(win, cv2.MORPH_CLOSE, ker) > 0)
        sub = lab[y0:y1, x0:x1]
        open_ = (sub < 0) | np.isin(sub, skin_k)
        add = closed & ~(win > 0) & open_
        if add.sum() < 4:
            continue
        # only whole fills: thin partial slivers along a wide notch would leave a bumpy, ragged edge
        ro = max(1, r // 5)
        add0 = add
        add = cv2.morphologyEx(add.astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ro + 1, 2 * ro + 1))) > 0
        # a thin slit of air walled in by the hair (or the hair and the face) all round is a leak of the
        # background, not a notch of the contour: it is filled too
        thin = add0 & ~add & (sub < 0)
        if thin.any():
            nt, ct, stt, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), 8)
            figure_k = set(k_ for k_, q_ in enumerate(parts) if q_["subj"] == subj)
            for i in range(1, nt):
                if stt[i, cv2.CC_STAT_AREA] < 3:
                    continue
                m_ = ct == i
                ring = (cv2.dilate(m_.astype(np.uint8), ker3) > 0) & ~m_ & ~add
                nb_ = sub[ring]
                if len(nb_) and np.mean([v in figure_k for v in nb_.tolist()]) >= 0.9:
                    add |= m_
        n, cl, st, _ = cv2.connectedComponentsWithStats(add.astype(np.uint8), 8)
        _, (iy, ix) = ndi.distance_transform_edt(win == 0, return_indices=True)
        zs, ns = R.z[y0:y1, x0:x1], R.nrm[y0:y1, x0:x1]
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] < 6:
                continue
            m = cl == i
            box = (x0, y0, x1, y1)
            poly = S2.mask_outline(box, m, R.s, sigma=2.0)
            if poly is None:
                continue
            k = len(parts)
            near = sub[iy[m], ix[m]]
            vals, cnt = np.unique(near, return_counts=True)
            src = parts[int(vals[np.argmax(cnt)])]
            pt = A2._part(f"hair-mass{i}", "blob", "hair", subj, "hair", rad=float(src["rad"]),
                          pts=np.zeros((1, 3)), line=True)
            parts.append(pt)
            o = {"poly": poly, "j2d": {}, "rpx": outs[int(vals[np.argmax(cnt)])]["rpx"],
                 "zc": outs[int(vals[np.argmax(cnt)])]["zc"]}
            outs.append(o)
            sub[m] = k
            zs[m] = zs[iy[m], ix[m]] + 0.002
            ns[m] = ns[iy[m], ix[m]]


def _fill_cloth_holes(parts: list, R, S: float) -> None:
    """A small window of air walled in by one piece of cloth (a coat's tail folding over itself, a hem ring seen
    edge-on) is a hole in the drawing, not air: it takes the cloth around it. Gaps between locks of hair, an arm
    and the trunk (several parts round them) stay open."""
    lab = R.lab
    n, cl, st, _ = cv2.connectedComponentsWithStats((lab < 0).astype(np.uint8), 4)
    if n <= 2:
        return
    border = set(np.unique(np.concatenate([cl[0], cl[-1], cl[:, 0], cl[:, -1]])).tolist())
    big = (0.03 * S * R.s) ** 2
    ker = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        if i in border or st[i, cv2.CC_STAT_AREA] > big:
            continue
        x, y, w, h = (int(st[i, j]) for j in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                              cv2.CC_STAT_HEIGHT))
        y0, y1, x0, x1 = max(0, y - 2), min(lab.shape[0], y + h + 2), max(0, x - 2), min(lab.shape[1], x + w + 2)
        m = cl[y0:y1, x0:x1] == i
        ring = (cv2.dilate(m.astype(np.uint8), ker) > 0) & ~m
        nb = lab[y0:y1, x0:x1][ring]
        nb = nb[nb >= 0]
        if not len(nb):
            continue
        vals, cnt = np.unique(nb, return_counts=True)
        k = int(vals[np.argmax(cnt)])
        pk = parts[k]
        if pk.get("block") or pk["mat"] in ("hair", "skin") or str(pk["mat"]).startswith("prop:"):
            continue
        if cnt.max() < 0.85 * len(nb):
            continue
        sub = lab[y0:y1, x0:x1]
        sub[m] = k
        # depth and normal from the cloth beside it
        if hasattr(R, "z") and R.z is not None:
            zs, ns = R.z[y0:y1, x0:x1], R.nrm[y0:y1, x0:x1]
            ok = ring & (sub == k)
            if ok.any():
                zs[m] = float(np.median(zs[ok]))
                ns[m] = np.median(ns[ok], axis=0)


def _fill_pinholes(parts: list, R, S: float) -> None:
    """A pinhole of air walled in by one figure (a speck of sky between the hair, the collar and the neck; a crumb
    of floor between a sleeve and the trunk), too small to read as a gap, shows as a spot of background inside the
    figure: it takes the part that walls in most of it."""
    lab = R.lab
    n, cl, st, _ = cv2.connectedComponentsWithStats((lab < 0).astype(np.uint8), 4)
    if n <= 2:
        return
    border = set(np.unique(np.concatenate([cl[0], cl[-1], cl[:, 0], cl[:, -1]])).tolist())
    tiny = (0.006 * S * R.s) ** 2
    ker = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        if i in border or st[i, cv2.CC_STAT_AREA] > tiny:
            continue
        x, y, w, h = (int(st[i, j]) for j in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                              cv2.CC_STAT_HEIGHT))
        y0, y1, x0, x1 = max(0, y - 2), min(lab.shape[0], y + h + 2), max(0, x - 2), min(lab.shape[1], x + w + 2)
        sub = lab[y0:y1, x0:x1]
        m = cl[y0:y1, x0:x1] == i
        ring = (cv2.dilate(m.astype(np.uint8), ker) > 0) & ~m
        nb = sub[ring]
        if not len(nb) or (nb < 0).any():
            continue
        if len({parts[int(v)]["subj"] for v in np.unique(nb)}) != 1 or any(parts[int(v)].get("block") for v in
                                                                         np.unique(nb)):
            continue
        vals, cnt = np.unique(nb, return_counts=True)
        k = int(vals[np.argmax(cnt)])
        sub[m] = k
        if getattr(R, "z", None) is not None:
            zs, ns = R.z[y0:y1, x0:x1], R.nrm[y0:y1, x0:x1]
            ok = ring & (sub == k)
            if ok.any():
                zs[m] = float(np.median(zs[ok]))
                ns[m] = np.median(ns[ok], axis=0)


def _clean_hands(parts: list, outs: list, R) -> None:
    """A hand partly covered by a garment or the body: its visible area smoothed (no stair steps where its flat
    sheet meets a curved surface, no skin specks), the cut edge drawn as one clean line; a hand that shows less
    than a third of itself is dropped (its pixels go to whatever covers it)."""
    for k, (pt, o) in enumerate(zip(parts, outs)):
        if o is None or pt.get("flat3") is None or not str(pt["name"]).startswith(("hand-", "fingers-")):
            continue
        mm = R.mask(o["poly"])
        if mm is None:
            continue
        (x0, y0, x1, y1), full = mm
        lab = R.lab[y0:y1, x0:x1]
        vis = lab == k
        # what covers the hand: its own fingers or the prop it holds count as the hand showing
        own = np.isin(lab, [j for j, q in enumerate(parts) if q.get("subj") == pt.get("subj") and
                            (q.get("group") == pt.get("group") or q.get("group") == "props")])
        nfull = int(full.sum())
        if nfull == 0:
            continue
        others = (lab >= 0) & ~vis
        if others.any():
            _, (iy, ix) = ndi.distance_transform_edt(~others, return_indices=True)
            nearest = lab[iy, ix]
        else:
            nearest = np.full(lab.shape, -1, np.int32)
        if float((full & own).sum()) < nfull / 3.0:
            lab[vis] = nearest[vis]
            outs[k] = None
            continue
        if (full & ~own & ~vis).sum() < 0.02 * nfull:
            continue                                            # not covered: nothing to clean
        # smoothing no wider than a finger (an opening as wide as the hand would erase the fingers): close the
        # stair steps, keep every finger that shows
        r = max(1, min(2, int(round(0.03 * math.sqrt(nfull)))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        sm = cv2.morphologyEx(vis.astype(np.uint8), cv2.MORPH_CLOSE, ker)
        sm = ((cv2.GaussianBlur(sm.astype(np.float32), (2 * r + 1, 2 * r + 1), r / 2.0) > 0.5) | (vis & (sm > 0))) \
            & full
        n, cc = cv2.connectedComponents(sm.astype(np.uint8))
        if n > 2:                                               # keep the largest piece: no specks
            sizes = np.bincount(cc.ravel())[1:]
            sm = cc == (1 + int(np.argmax(sizes)))
        lost = vis & ~sm
        lab[lost] = nearest[lost]
        gain = sm & ~vis & (lab >= 0)
        lab[gain] = k
        # the cut edge: the boundary of the visible part inside the hand's outline
        cs, _ = cv2.findContours(sm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
        inner = cv2.erode(full.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        on = inner[c[:, 1].astype(int), c[:, 0].astype(int)]
        c = np.stack([ndi.gaussian_filter1d(c[:, j], 2.0, mode="wrap") for j in range(2)], 1)
        for run in S2.runs(on, True):
            if len(run) > 6:
                o.setdefault("details_px", []).append((c[run] + [x0, y0]) / R.s)


def _centre3(pt: dict) -> np.ndarray:
    if pt["kind"] == "tube":
        return np.mean([c for c, _ in pt["rings"]], 0)
    if pt.get("flat3") is not None:
        return np.asarray(pt["flat3"], float).mean(0)
    if pt.get("canopy") is not None:
        return np.asarray(pt["canopy"]["c"], float)
    return np.asarray(pt["pts"], float).mean(0)


def _outline(p, cam, pt: dict, R) -> Optional[dict]:
    W, H = p.W, p.H
    m = 0.5 * max(W, H)
    if pt["kind"] == "tube":
        o = S2.tube_outline(cam, pt)
        if o is None:
            return None
        o["poly"] = _clip_rect(o["poly"], -m, -m, W + m, H + m)
        if len(o["poly"]) < 3:
            return None
        if pt.get("prims"):
            P = o["poly"]
            pad = 0.25 * (P.max(0) - P.min(0)).max() + 4
            o["hit"] = R.hits(cam, pt["prims"], (P[:, 0].min() - pad, P[:, 1].min() - pad, P[:, 0].max() + pad,
                                                  P[:, 1].max() + pad))
            if o["hit"] is None:
                return None
            if pt.get("mask_poly"):
                # a tube with an extra solid on it (a kneecap): the outline of the pixels it covers
                poly = S2.mask_outline(o["hit"][0], o["hit"][1], R.s)
                if poly is not None:
                    o["poly"] = poly
        return o
    if pt.get("prims"):
        q, zz = cam.project(pt["pts"])
        if (zz <= 0.05).any():
            return None
        pad = 0.15 * (q.max(0) - q.min(0)).max() + 4
        hit = R.hits(cam, pt["prims"], (q[:, 0].min() - pad, q[:, 1].min() - pad, q[:, 0].max() + pad,
                                        q[:, 1].max() + pad), smooth=pt.get("smooth_nrm"))
        if hit is None:
            return None
        poly = S2.mask_outline(hit[0], hit[1], R.s)
        if poly is None:
            return None
        return {"poly": poly, "hit": hit}
    if pt["kind"] == "plane":
        P3 = S2.clip_near(cam, pt["pts"])
        if len(P3) < 3:
            return None
        q, _ = cam.project(P3)
        q = _clip_rect(q, -m, -m, W + m, H + m)
        return {"poly": q} if len(q) >= 3 else None
    if pt.get("flat3") is not None:
        q, zz = cam.project(pt["flat3"])
        if (zz <= 0.05).any():
            return None
        n3 = np.asarray(pt["normal"], float)
        ns = S2.unit(np.array([n3 @ cam.right, -(n3 @ cam.up), -(n3 @ cam.fwd)]))
        c2 = q.mean(0)
        spx = np.vstack([q, c2[None], 0.5 * (q + c2)])
        sz = np.concatenate([zz, [zz.mean()], zz])
        return {"poly": q, "spx": spx, "sz": sz, "snrm": np.repeat(ns[None], len(spx), 0)}
    if pt.get("canopy") is not None:
        return _canopy_outline(cam, pt)
    px, z, nrm = S2.front_samples(cam, pt["pts"], pt["nrm"], slack=0.0 if pt.get("splat") else 0.15)
    if len(px) < 3:
        return None
    if pt.get("poly3") is not None:
        q, zz = cam.project(pt["poly3"])
        if (zz <= 0.05).any():
            return None
        poly = q
    elif pt.get("splat"):
        poly = _splat_outline(px, R.s, cam.f / max(float(np.median(z)), 0.05) * float(pt["rad"]))
        if poly is None:
            return None
    else:
        poly = S2._hull(px)
    return {"poly": poly, "spx": px, "sz": z, "snrm": nrm}


def _canopy_outline(cam, pt: dict) -> Optional[dict]:
    """The canopy seen from the camera: a shallow dome on eight ribs whose rim swings in a curved scallop between
    the rib tips. Its outline is the dome's silhouette (the rim curve and, seen from above, the top); the ribs are
    curved lines from the hub to the tips: every rib when the underside shows (seen from below the rim, the shaft
    runs up inside to the hub), the ones on the near side when the top shows."""
    cn = pt["canopy"]
    tips, apex, c, up = cn["tips"], cn["apex"], cn["c"], cn["up"]
    n = len(tips)
    R = float(np.mean(np.linalg.norm(tips - c, axis=1)))
    drop = float(np.mean((c - tips) @ up))
    hgt = float((apex - c) @ up)
    x = S2.unit(tips[0] - c - up * float((tips[0] - c) @ up))
    z = np.cross(up, x)

    def surf(phi, t):
        """The dome at angle phi, t from the hub (0) to the rim (1); the rim pulled in between the ribs."""
        sc = 1.0 - 0.07 * (1.0 - np.cos(n * phi)) / 2.0 * t ** 2
        dirs = np.cos(phi)[..., None] * x + np.sin(phi)[..., None] * z
        return (c + dirs * (R * t * sc)[..., None] + up * (hgt * (1.0 - t ** 2) - drop * t ** 2)[..., None])

    phi = np.linspace(0.0, 2 * math.pi, n * 12, endpoint=False)
    rim = surf(phi, np.ones_like(phi))
    qr, zr = cam.project(rim)
    qa, za = cam.project(apex[None])
    if (zr <= 0.05).any() or za[0] <= 0.05:
        return None
    rc = c - up * drop
    under = float((cam.C - rc) @ up) < 0.0
    # the silhouette: the rim curve filled, with the dome over it (fans from the top to the rim)
    tg, pg = np.meshgrid(np.linspace(0.0, 1.0, 7), phi)
    D3 = surf(pg, tg)
    qd, zd = cam.project(D3.reshape(-1, 3))
    allq = np.vstack([qr, qd])
    lo = allq.min(0) - 4
    sc_ = 2.0
    w, h = (np.ceil((allq.max(0) + 4 - lo) * sc_)).astype(int)
    if w < 3 or h < 3 or w * h > 2.5e7:
        return None
    m = np.zeros((h, w), np.uint8)
    qd2 = qd.reshape(len(phi), -1, 2)
    for i in range(len(phi)):
        j = (i + 1) % len(phi)
        for a in range(qd2.shape[1] - 1):
            quad = np.array([qd2[i, a], qd2[i, a + 1], qd2[j, a + 1], qd2[j, a]])
            cv2.fillConvexPoly(m, np.round((quad - lo) * sc_).astype(np.int32), 1)
    cv2.fillPoly(m, [np.round((qr - lo) * sc_).astype(np.int32)], 1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    P = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    P = S2.smooth_closed(P, 1.5) / sc_ + lo
    # ribs: curved lines on the dome from the hub to each tip
    ribs = []
    ts = np.linspace(0.06, 1.0, 12)
    for i in range(n):
        ph = 2 * math.pi * i / n
        P3 = surf(np.full_like(ts, ph), ts)
        if not under:
            nrm = S2.unit(P3[-1] - c + up * R * 0.4)
            if float(nrm @ S2.unit(cam.C - P3[-1])) < -0.05:
                continue
        q, _ = cam.project(P3)
        ribs.append(q)
    n3 = -up if under else up
    ns = S2.unit(np.array([n3 @ cam.right, -(n3 @ cam.up), -(n3 @ cam.fwd)]))
    spx = np.vstack([qr, qd, qa])
    sz = np.concatenate([zr, zd, za])
    if under:
        pt["bias"] = 0.0                    # the shaft inside the canopy is in front of its underside
    return {"poly": P, "spx": spx, "sz": sz, "snrm": np.repeat(ns[None], len(spx), 0), "details_px": ribs}


def _splat_outline(px: np.ndarray, s: float, size_px: float) -> Optional[np.ndarray]:
    """The smooth outline of the area a cloud of samples covers (a hair cap seen from the front: the forehead
    stays out)."""
    P = px * s
    x0, y0 = P.min(0) - 8
    x1, y1 = P.max(0) + 8
    w, h = int(x1 - x0) + 1, int(y1 - y0) + 1
    if w * h > 6e6 or w < 2 or h < 2:
        return None
    m = np.zeros((h, w), np.uint8)
    xi = np.round(P[:, 0] - x0).astype(int)
    yi = np.round(P[:, 1] - y0).astype(int)
    m[yi, xi] = 1
    # samples on a sphere of radius size_px: their spacing on the screen
    gap = max(2, int(round(size_px * s * 0.16)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    m = cv2.dilate(m, ker)
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap + 1, gap + 1)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
    c = S2.smooth_closed(c, max(1.5, gap * 0.8))
    return (c + [x0, y0]) / s


# ============================================================================================ strokes

def _bend(a: dict, b: dict, shared) -> float:
    """Degrees two limb segments bend at their shared joint (0 = straight on)."""
    for n in shared:
        J = a["joints"].get(n)
        if J is None:
            continue
        oa = [v for m, v in a["joints"].items() if m != n and v is not None]
        ob = [v for m, v in b["joints"].items() if m != n and v is not None]
        if not oa or not ob:
            continue
        u1, u2 = S2.unit(np.asarray(oa[0]) - J), S2.unit(np.asarray(ob[0]) - J)
        return 180.0 - math.degrees(math.acos(float(np.clip(u1 @ u2, -1, 1))))
    return 0.0


def _keep_fn(sc: dict, k: int, R):
    parts, outs = sc["parts"], sc["outs"]
    pk, ok = parts[k], outs[k]

    def keep(q: int, P, z_in: float, z_out: float) -> int:
        if q < 0:
            return 1
        pq, oq = parts[q], outs[q]
        if pq["subj"] != pk["subj"]:
            return 1
        if pk["kind"] == "plane" or pq["kind"] == "plane":
            return 2
        hair = pk["mat"] == "hair" and pq["mat"] == "hair"
        if pq["mat"] == pk["mat"]:
            shared = set(pk["joints"]) & set(pq["joints"])
            if shared:
                pos = [o["j2d"][n] for o in (ok, oq) for n in shared if n in o.get("j2d", {})]
                if not pos:
                    pos = list(ok.get("j2d", {}).values()) + list(oq.get("j2d", {}).values())
                r = max(ok["rpx"], oq["rpx"]) if hair else min(ok["rpx"], oq["rpx"])
                near = any(float(np.hypot(*(np.asarray(P) - q2))) < 1.9 * r for q2 in pos) if pos else True
                # a joint bent hard (a raised knee, a folded arm): the near segment overlaps the far one and its
                # end is drawn (the knee over the shin)
                if near and not hair and _bend(pk, pq, shared) > 70.0 and z_in < z_out:
                    return 2
                # where two parts of one material meet at their joint and lie at one depth: one continuous shape.
                # At the shoulder the arm grows out of the trunk: the deltoid's round top is no seam across the
                # chest, so the depth step allowed there is larger
                tol = 0.7
                if any(n.startswith("shoulder-") for n in shared):
                    tol = 1.4
                    r2 = min(ok["rpx"], oq["rpx"])
                    near = any(float(np.hypot(*(np.asarray(P) - q2))) < 2.0 * r2 for q2 in pos) if pos else near
                if near and abs(z_out - z_in) < tol * min(pk["rad"], pq["rad"]):
                    return 0
        if hair and abs(z_out - z_in) < 1.2 * max(pk["rad"], pq["rad"]):
            return 0            # locks side by side in one bundle: one mass (strand lines come from the details)
        return 3 if hair else 2
    return keep


def _inner_rgb(p, pt: dict, cache: dict) -> Optional[Tuple[int, int, int]]:
    """The colour of an inner line (a near limb over a far one, a fold, a seam) on a dark part (black stockings, a
    navy uniform): a lighter tone of the part's colour, so the overlap reads instead of one dark mass. None on a
    light part (the line colour stays)."""
    if pt.get("block") or str(pt.get("mat", "")).startswith("prop:"):
        return None
    try:
        rgb = np.asarray(colour_of(p, pt, cache), float)
    except Exception:  # noqa: BLE001
        return None
    if float(rgb @ [0.299, 0.587, 0.114]) >= 72:
        return None
    return tuple(int(round(v)) for v in rgb + (255 - rgb) * 0.16)


def _ink_rgb(rgb, kind: str) -> Tuple[int, int, int]:
    """The ink of a line beside a fill of colour ``rgb`` (coloured line art): the silhouette a deep, warm-leaning
    shade of the fill (dark brown on skin, deep wine on red, violet-grey on white; near black only on black hair or
    black cloth), inner lines (folds, overlaps, strands) a lighter, more saturated shade of it."""
    L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
    if C < 8.0:
        C, h = 8.0, 300.0                       # a white or grey: a cool violet-grey ink, the colour of its shadow
    if L < 30.0:
        # a black or very dark fill: a line a step darker than it (near black), keeping its hue
        return dc.lch_to_rgb(max(9.0, 0.55 * L), min(18.0, C + 4.0), h)
    # lean the hue a little toward red-violet (a warm dark, not a dead grey)
    h2 = h + 0.15 * (((330.0 - h + 180.0) % 360.0) - 180.0)
    if kind == "sil":
        return dc.lch_to_rgb(float(np.clip(0.3 * L, 13.0, 28.0)), min(38.0, 0.7 * C + 12.0), h2)
    return dc.lch_to_rgb(float(np.clip(0.42 * L, 18.0, 40.0)), min(55.0, 1.0 * C + 14.0), h2)


def line_profile(path: np.ndarray, w_px: float, nrm_out: Optional[np.ndarray], light_deg: float, seed: int,
                 n_knots: int = 28, ends=None, join_w=None, tip: float = 0.7, lit: float = 1.0,
                 floor_px: float = 0.0) -> List[List[float]]:
    """A hand-inked weight along one line, as ``wprof`` knots [[arc fraction, factor], ...] (mean about 1):
    heavier where the outline's outer side faces away from the light (the shadow side and the underside), thinning
    to a hairline toward the light (``lit`` scales that), thinner on tight curves (thinner than 6 widths of
    radius), and a slow pressure swell of a few percent so no two lines are alike."""
    P = np.asarray(path, float)
    n = len(P)
    if n < 3:
        return [[0.0, 1.0], [1.0, 1.0]]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    L = max(float(s[-1]), 1e-6)
    t = s / L
    f = np.ones(n)
    fl = np.ones(n)
    if nrm_out is not None and len(nrm_out) >= 2:
        q = np.linspace(0, 1, len(nrm_out))
        no = np.stack([np.interp(t, q, nrm_out[:, 0]), np.interp(t, q, nrm_out[:, 1])], 1)
        a = math.radians(light_deg)
        facing = no @ np.array([math.cos(a), -math.sin(a)])
        facing = ndi.gaussian_filter1d(facing, max(1.0, n / 10.0), mode="nearest")
        up = np.clip((facing - 0.05) / 0.75, 0, 1)
        fl = 1.0 - lit * 0.36 * up * up * (3 - 2 * up) + 0.3 * lit * np.clip(-facing, 0, 1)
    # curvature: radius against the line's width
    d1 = np.gradient(P, axis=0)
    d2 = np.gradient(d1, axis=0)
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    kap = cross / (np.linalg.norm(d1, axis=1) ** 3 + 1e-9)
    kap = ndi.gaussian_filter1d(kap, max(1.0, 1.5 * w_px / max(L / n, 1e-6)), mode="nearest")
    f *= np.clip(tip + (1 - tip) * (1.0 / (kap * 6.0 * max(w_px, 1.0) + 1e-9)), tip, 1.0)
    rng = np.random.default_rng(seed)
    per = rng.uniform(0.35, 0.8)
    f *= 1.0 + 0.05 * np.sin(2 * math.pi * t / per + rng.uniform(0, 6.3)) + 0.02 * np.sin(
        2 * math.pi * t / (per * 0.37) + rng.uniform(0, 6.3))
    f /= max(1e-6, float(f.mean()))
    f *= fl                             # the light's side is absolute: a line all on the lit side stays thin
    # where the line goes under another form it keeps most of its weight, eased a little so two ends meeting
    # there do not swell into a knot
    for j, e in enumerate(ends or ()):
        if e == "under":
            dist = s if j == 0 else L - s
            ln = min(0.25 * L, 3.0 * w_px + 2.0)
            f *= 0.72 + 0.28 * np.clip(dist / max(ln, 1e-6), 0, 1)
    for j, r_ in enumerate(join_w or ()):
        if r_ < 0.98:
            dist = s if j == 0 else L - s
            ln = min(0.3 * L, 6.0 * w_px + 4.0)
            x_ = np.clip(dist / max(ln, 1e-6), 0, 1)
            f *= r_ + (1.0 - r_) * x_ * x_ * (3 - 2 * x_)
    if floor_px > 0:
        # never thinner than a fine visible line, except where the stroke tapers to its end
        f = np.maximum(f, min(1.0, floor_px / max(w_px, 1e-6)))
    e_f = min(0.3, (6.0 * w_px + 4.0) / L)
    tk = np.unique(np.concatenate([np.linspace(0, 1, n_knots), np.linspace(0, e_f, 5), np.linspace(1 - e_f, 1, 5)]))
    return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(tk, np.interp(tk, t, f))]


def _ease_corners(P: np.ndarray, closed: bool, sigma: float) -> np.ndarray:
    """A contour drawn in one sweep: the facets and kinks of the shape it follows rounded off (a gaussian along the
    line, ``sigma`` in samples); an open line keeps its two ends where they are."""
    P = np.asarray(P, float)
    n = len(P)
    if n < 5 or sigma < 0.5:
        return P
    sg = min(sigma, n / 6.0)
    if closed:
        return S2.smooth_closed(P, sg)
    Q = np.stack([ndi.gaussian_filter1d(P[:, j], sg, mode="nearest") for j in range(2)], 1)
    # pin the ends: blend back to the original over about two sigmas from each end
    i = np.arange(n, dtype=float)
    a = np.clip(np.minimum(i, n - 1 - i) / max(2.0 * sg, 1.0), 0, 1)[:, None]
    return P * (1 - a) + Q * a


def lit_breaks(st: dict, light_deg: float, S: float, step: float) -> List[dict]:
    """A silhouette stroke broken where it faces the light squarely: one short gap (about 7% of the stroke, 0.8-2.5%
    of the picture) in the middle of each long lit stretch, the line tapering into it from both sides (the anime
    'light break' that lets the lit edge dissolve). Returns the pieces (the stroke itself when it has no such
    stretch)."""
    P, N = st["pts"], st.get("nrm")
    n = len(P)
    if N is None or n < 12:
        return [st]
    a = math.radians(light_deg)
    facing = np.asarray(N, float) @ np.array([math.cos(a), -math.sin(a)])
    facing = ndi.gaussian_filter1d(facing, 3.0, mode="wrap" if st["closed"] else "nearest")
    L = n * step
    lit = facing > 0.8
    cuts = []
    for r in S2.runs(lit, st["closed"]):
        if len(r) * step < 0.04 * S:
            continue
        g = min(float(np.clip(0.055 * L, 0.007 * S, 0.015 * S)), 0.5 * len(r) * step)
        gi = max(2, int(round(g / step)))
        mid = r[len(r) // 2]
        cuts.append((mid - gi // 2, mid + gi // 2))
    if not cuts:
        return [st]
    keep = np.ones(n, bool)
    for c0, c1 in cuts:
        idx = np.arange(c0, c1 + 1)
        if st["closed"]:
            idx %= n
        elif (idx <= 3).any() or (idx >= n - 4).any():
            continue
        keep[idx] = False
    if keep.all():
        return [st]
    out = []
    for r in S2.runs(keep, st["closed"]):
        if len(r) * step < 0.01 * S:
            continue
        e0 = st["ends"][0] if (st.get("ends") and not st["closed"] and r[0] == 0) else "free"
        e1 = st["ends"][1] if (st.get("ends") and not st["closed"] and r[-1] == n - 1) else "free"
        out.append(dict(st, pts=P[r], nrm=np.asarray(N)[r], closed=False, ends=(e0, e1),
                        i0=st.get("i0") if e0 != "free" else -999, i1=st.get("i1") if e1 != "free" else -999))
    return out


DOUBLE_GAP = 0.0045        # (of the picture) two lines running side by side closer than this read as one doubled line


def drop_doubles(sts: List[dict], W: int, H: int, S: float, step: float) -> List[dict]:
    """Cut the stretches of a stroke that run alongside a stronger line a hair away (a strand or fold line hugging
    the outline, a lock edge on the silhouette, two parts' edges on one boundary): one contour, not two parallel
    ones. Strokes are taken strongest first (silhouette, inner contours, lock edges, then detail lines); a stretch
    is cut where it lies within ``DOUBLE_GAP`` of a line already kept and runs along it (not across it), for at least
    a few line widths. A line meeting another at an angle, or ending on it, is kept."""
    fig = [st for st in sts if not st.get("block")]
    if len(fig) < 2:
        return sts
    sc_ = min(1.0, 1200.0 / max(W, H))
    w, h = max(1, int(W * sc_)), max(1, int(H * sc_))
    gap = DOUBLE_GAP * S * sc_
    min_cut = max(3, int(round(0.008 * S / step)))

    def level(st):
        if st.get("detail"):
            return 3
        return {1: 0, 2: 1, 3: 2}.get(int(st.get("cls", 2)), 1)
    order = sorted(range(len(sts)), key=lambda i: (level(sts[i]), int(sts[i].get("k", 0))))
    canvas = np.zeros((h, w), np.uint8)
    dt = gx = gy = None
    dirty = False
    out_of: Dict[int, List[dict]] = {}
    cur = None
    pending: List[int] = []
    for i in order:
        st = sts[i]
        if st.get("block"):
            out_of[i] = [st]
            continue
        key = (level(st), int(st.get("k", 0)))
        if key != cur:
            cur = key
            # strokes of one part are drawn after the part's own check (its own lines never cut each other)
            for j in pending:
                for pc in out_of[j]:
                    q = np.round(np.asarray(pc["pts"], float) * sc_).astype(np.int32)
                    cv2.polylines(canvas, [q.reshape(-1, 1, 2)], bool(pc["closed"]), 255, 1)
                dirty = True
            pending = []
            if dirty and canvas.any():
                dt = cv2.distanceTransform((canvas == 0).astype(np.uint8), cv2.DIST_L2, 3)
                gy, gx = np.gradient(cv2.GaussianBlur(dt, (0, 0), 1.0))
                dirty = False
        pending.append(i)
        P = np.asarray(st["pts"], float)
        n = len(P)
        if dt is None or n < 4 or str(st["part"].get("group", "")).startswith("hand-"):
            out_of[i] = [st]
            continue
        q = np.clip(np.round(P * sc_).astype(int), 0, [w - 1, h - 1])
        d_ = dt[q[:, 1], q[:, 0]]
        tg = np.gradient(P, axis=0)
        tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-6)
        g = np.stack([gx[q[:, 1], q[:, 0]], gy[q[:, 1], q[:, 0]]], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        along = np.abs((tg * g).sum(1)) < 0.5
        bad = ndi.binary_closing((d_ < gap) & (d_ > 0.5) & along, np.ones(5, bool))
        cut = np.zeros(n, bool)
        for r in S2.runs(bad, st["closed"]):
            if len(r) >= min_cut:
                cut[r] = True
        if not cut.any():
            out_of[i] = [st]
            continue
        keep = ~cut
        pieces = []
        N = st.get("nrm")
        for r in S2.runs(keep, st["closed"]):
            if len(r) * step < 0.006 * S:
                continue
            e0 = st["ends"][0] if (st.get("ends") and not st["closed"] and r[0] == 0) else "free"
            e1 = st["ends"][1] if (st.get("ends") and not st["closed"] and r[-1] == n - 1) else "free"
            pc = dict(st, pts=P[r], closed=False, ends=(e0, e1),
                      i0=st.get("i0") if e0 != "free" else -999, i1=st.get("i1") if e1 != "free" else -999)
            if N is not None and len(N) == n:
                pc["nrm"] = np.asarray(N)[r]
            pc.pop("join_w", None)
            pieces.append(pc)
        out_of[i] = pieces
    return [pc for i in range(len(sts)) for pc in out_of.get(i, [sts[i]])]


def end_taper(ends, closed: bool) -> str:
    """Taper only where a line ends free or melts into its own material; full width where it goes under another
    form or turns into a line of another weight."""
    if closed:
        return "none"
    if not ends:
        return "both"
    a, b = (e in ("merge", "free") for e in ends)
    return "both" if a and b else ("start" if a else ("end" if b else "none"))


def _strand_rgb(p, pt: dict, cache: dict) -> Optional[Tuple[int, int, int]]:
    """A strand line inside a lock of hair: a shade of the hair a step darker (a step lighter and a little cooler on
    black hair, where a dark line would not show), never a grey scratch."""
    try:
        rgb = colour_of(p, pt, cache)
    except Exception:  # noqa: BLE001
        return None
    L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
    if L < 30:
        return dc.lch_to_rgb(L + 13.0, C + 8.0, h if C > 6 else 270.0)
    return dc.lch_to_rgb(0.62 * L, min(60.0, 1.2 * C + 6.0), h)


def _air_pockets(lab: np.ndarray, size: float) -> np.ndarray:
    """Small areas of air enclosed by the figures (not touching the picture's edge, smaller than ``size`` across)."""
    n, cl, st, _ = cv2.connectedComponentsWithStats((lab < 0).astype(np.uint8), 4)
    border = set(np.unique(np.concatenate([cl[0], cl[-1], cl[:, 0], cl[:, -1]])).tolist())
    keep = [i for i in range(1, n) if i not in border and max(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) < size]
    return np.isin(cl, keep)


def strokes(p, sc: dict, subj_keep, groups: Optional[set]) -> List[dict]:
    """Stroke specs (canvas px) for the parts of the subjects in ``subj_keep`` (and groups)."""
    R = sc["R"]
    S = float(max(p.W, p.H))
    step = max(1.0, 0.75 / R.s)
    min_len = 0.004 * S
    out = []
    rgb_cache: dict = {}
    torso_rad = {pt["subj"]: float(pt.get("rad", 0.17)) for pt in sc["parts"] if pt["name"] == "torso"}
    pockets = None
    light_deg = _light_deg(p)
    for k, (pt, o) in enumerate(zip(sc["parts"], sc["outs"])):
        if o is None or not pt.get("line", True) or pt["subj"] not in subj_keep:
            continue
        if groups and pt["group"] not in groups:
            continue
        block = pt["kind"] == "plane" or pt.get("block")
        own_k = [q for q, pq in enumerate(sc["parts"]) if pq["subj"] == pt["subj"]] if not block else []
        hair_k = pt["mat"] == "hair"
        mine: List[dict] = []
        for st in S2.outline_strokes(o["poly"], k, R, _keep_fn(sc, k, R), step, min_len * 1.5,
                                     sigma=0.6 if block else (3.0 if pt["name"] == "head" else 2.5),
                                     bridge=int(round(0.006 * S / step))):
            c = st["cls"]
            if own_k and c == 1 and st.get("nrm") is not None and len(st["pts"]) >= 3:
                # a slit of air inside the figure (between two locks, between the hair and the arm): an inner
                # edge, not the silhouette
                far = np.concatenate([R.at(st["pts"] + st["nrm"] * d_) for d_ in (0.006 * S, 0.012 * S)])
                if np.isin(far, own_k).mean() > 0.5:
                    c = 3 if hair_k else 2
            if hair_k and c == 1 and st.get("nrm") is not None and len(st["pts"]) >= 3:
                # the edge of a small window of air walled in by the hair (between waving locks, the neck and a
                # shoulder): a lock edge, not the figure's contour (no heavy black ring round each gap)
                if pockets is None:
                    pockets = _air_pockets(R.lab, 0.09 * S * R.s)
                q_ = np.round((st["pts"] + st["nrm"] * 0.004 * S) * R.s).astype(int)
                ok_ = (q_[:, 0] >= 0) & (q_[:, 1] >= 0) & (q_[:, 0] < R.W) & (q_[:, 1] < R.H)
                if ok_.any() and pockets[q_[ok_, 1], q_[ok_, 0]].mean() > 0.5:
                    c = 3
            if hair_k and st.get("nrm") is not None:
                if c == 3:
                    # a lock edge inside the hair tapers into the mass at both ends; a short scrap of one is
                    # left out (scratchy hair)
                    if len(st["pts"]) * step < 0.014 * S and not st["closed"]:
                        continue
                    st = dict(st, ends=("merge", "merge"))
            if block:
                w = W_BLOCK
            elif c == 1:
                w = W_SIL
            elif c == 3 or pt["mat"] == "hair":
                w = W_HAIR
            else:
                w = W_IN
            if pt["name"] == "head" and pt["mat"] == "skin":
                # the cheek against the air at the body's contour weight; the jaw over the neck lighter
                w = 0.9 * W_SIL if c == 1 else max(w, 0.5 * W_SIL)
            rgb = None
            if c == 3 and pt["mat"] == "hair":
                rgb = _strand_rgb(p, pt, rgb_cache)
            elif c in (2, 3) and not block:
                rgb = _inner_rgb(p, pt, rgb_cache)
            if rgb is not None and pt["mat"] != "hair":
                w = max(w, 0.8)                 # a near dark limb over a far one: a clear separation line
            if not block and pt["mat"] != "hair" and c in (1, 2):
                # bigger forms take a heavier line (torso > leg > arm > neck > hand > foot)
                ref = torso_rad.get(pt["subj"], 0.17) * 0.4
                if str(pt["group"]).startswith("hand-"):
                    w *= 0.55               # a hand: a light line, so narrow fingers and the gaps between them read
                else:
                    w *= float(np.clip((float(pt.get("rad", ref)) / max(ref, 1e-6)) ** 0.3, 0.72, 1.1))
            pts_ = st["pts"] if block else _ease_corners(st["pts"], st["closed"], 0.0028 * S / step)
            rec_ = {"pts": pts_, "closed": st["closed"], "w": w, "part": pt, "k": k, "rgb": rgb,
                    "cls": c, "ends": st.get("ends"), "nrm": st.get("nrm"), "block": bool(block),
                    "i0": st.get("i0"), "i1": st.get("i1"), "n": st.get("n")}
            for piece in (lit_breaks(rec_, light_deg, S, step) if c == 1 and not block else [rec_]):
                out.append(piece)
                mine.append(piece)
        # where one outline turns into a line of another weight, the heavier line eases to the lighter one's
        # weight at the join (one continuous contour, no knot)
        for e_ in mine:
            if e_["closed"] or e_.get("n") is None:
                continue
            fr = [1.0, 1.0]
            for j, (want, key) in enumerate((((e_["i0"] - 1) % e_["n"], "i1"), ((e_["i1"] + 1) % e_["n"], "i0"))):
                if (e_.get("ends") or ("", ""))[j] != "turn":
                    continue
                nb = next((x for x in mine if x is not e_ and x.get(key) == want), None)
                if nb is not None:
                    fr[j] = min(1.0, nb["w"] / max(e_["w"], 1e-6))
            e_["join_w"] = fr
        cam = sc["cam"]
        for q in o.get("details_px", []):
            dense = S2.resample(q, step)
            for run in S2.detail_strokes(dense, k, R, step, min_len * 0.7):
                out.append({"pts": run, "closed": False, "w": W_DET, "part": pt, "k": k, "detail": True,
                            "rgb": _inner_rgb(p, pt, rgb_cache)})
        for det in pt.get("details", []):
            P3all = np.asarray(det["pts"], float)
            pieces = [P3all]
            if det.get("nrm") is not None:
                ok_ = (np.asarray(det["nrm"]) * S2.unit(cam.C - P3all)).sum(1) > 0.05
                # each stretch that faces the viewer is its own line (never joined across the hidden part)
                closed_loop = len(P3all) > 3 and float(np.linalg.norm(P3all[0] - P3all[-1])) < 1e-6
                pieces = [P3all[r] for r in S2.runs(ok_, closed_loop) if len(r) >= 2]
            for P3 in pieces:
                q, z = cam.project(P3)
                if (z <= 0.05).any():
                    continue
                dense = S2._catmull(q, max(8, len(q) * 6))
                for run in S2.detail_strokes(dense, k, R, step, min_len * 0.7):
                    rgb_d = _strand_rgb(p, pt, rgb_cache) if pt["mat"] == "hair" else _inner_rgb(p, pt, rgb_cache)
                    # folds, seams and strands a step under the inner contours (no scratchy marks on the cloth)
                    out.append({"pts": run, "closed": False, "w": 0.85 * det.get("w", W_DET), "part": pt, "k": k,
                                "detail": True, "rgb": rgb_d, "fold": det.get("fold")})
    return out


# ============================================================================================ the face

_EYE_PARTS = ("white", "lashshade", "iris", "irisdark", "irislight", "pupil", "shine", "lash", "lashfill", "lower",
              "lid", "eyelid", "eye", "flick", "tearpool")


def _profile_face(rig, cam, specs: List[dict], expression: str, side: float, hp: float, iris, lash,
                  shape: str, brow_rgb=None) -> List[dict]:
    """A head seen from the side: the near eye as the side-view wedge set back from the silhouette (the frontal eye
    would sit on the outline), the mouth cut in from the lips by the expression; the nose comes from the head's
    outline."""
    e = FC.expression_key(expression) or "neutral"
    keep = []
    for sp in specs:
        base = sp["name"].split("-")[0]
        if base in _EYE_PARTS or base in ("mouth", "nose", "teeth", "tongue") or sp["kind"] in FC._MOUTH_KINDS or                 (sp["kind"] == "brow" and base == "brow"):
            continue
        keep.append(sp)
    sg = 1.0 if side > 0 else -1.0
    hc = rig.J["head"]
    pts = F3.face_surface(rig, np.array([[sg * 0.27, FC.EYE_C[1]], [0.0, FC.MOUTH_Y]]))
    (A, M), _ = cam.project(pts)
    p0, _ = cam.project(np.array([hc, hc + rig.Hd[:, 2] * rig.h, hc + rig.Hd[:, 1] * rig.h]))
    f = p0[1] - p0[0]
    f = f / max(1e-9, float(np.linalg.norm(f)))
    u = p0[2] - p0[0]
    u = u / max(1e-9, float(np.linalg.norm(u)))
    w = 0.17 * hp
    eh = 0.17 * hp
    style, opn = FC._EYE.get(e, ("open", 1.0))
    opn = max(0.35, opn) * (0.8 if shape == "narrow" else 1.0)

    def Q(a, b):
        return A + f * a * w + u * b * eh

    def spec(name, P, kind, weight=0.0, fill=None, closed=True, rgb=None, clip=None, wprof=None):
        P = np.asarray(P, float)
        return {"name": name, "pts": P, "px": P, "vis": np.ones(len(P), bool), "closed": closed, "weight": weight,
                "taper": "none" if closed else "both", "kind": kind, "fill": fill, "rgb": rgb, "clip": clip,
                "wprof": wprof}
    s = "r" if sg > 0 else "l"
    out = []
    # the near brow above the eye, angled by the expression (its inner end is the front end)
    bi, bo = FC._BROW.get(e, (0.0, 0.04))
    strong = e in FC.STRONG_BROWS
    brow = FC._curve([Q(0.55, 1.02 + bi), Q(0.05, 1.18 + 0.5 * (bi + bo)), Q(-0.5, 0.98 + bo)], 10)
    out.append(spec(f"brow-{s}", brow, "brow", 2.2 if strong else 1.5, closed=False, rgb=brow_rgb or lash,
                    wprof=[[0, 1.0], [0.3, 1.2], [1, 0.45]]))
    out[-1]["over_bangs"] = strong
    if style != "open":
        bend = 0.25 if style == "happy" else -0.2
        arc = FC._curve([Q(-0.5, 0.0), Q(0.0, bend), Q(0.42, -0.05)], 12)
        out.append(spec(f"eye-{s}", arc, "lash", 2.1, closed=False, rgb=lash))
    else:
        K, T, B = Q(-0.5, 0.02), Q(0.42, 0.5 * opn), Q(0.32, -0.42 * opn)
        top = FC._curve([K, Q(0.0, 0.42 * opn), T], 12)
        front = FC._curve([T, Q(0.46, 0.0), B], 8)[1:]
        low = FC._curve([B, Q(-0.05, -0.3 * opn), K], 10)[1:]
        out.append(spec(f"white-{s}", np.vstack([top, front, low]), "white", fill=(252, 252, 255)))
        ic = Q(0.2, -0.04)
        t = np.linspace(0, 2 * np.pi, 24)
        ell = lambda rx, ry, c: c + np.outer(np.cos(t), f) * rx * w + np.outer(np.sin(t), u) * ry * eh  # noqa: E731
        out.append(spec(f"iris-{s}", ell(0.16, 0.44 * opn, ic), "iris", fill=tuple(int(v) for v in iris),
                        clip=f"white-{s}"))
        out.append(spec(f"irisdark-{s}", ell(0.17, 0.2 * opn, ic + u * 0.3 * opn * eh), "iris",
                        fill=FC._tint(iris, -0.45), clip=f"iris-{s}"))
        out.append(spec(f"pupil-{s}", ell(0.07, 0.2 * opn, ic), "pupil", fill=FC._tint(iris, -0.75),
                        clip=f"iris-{s}"))
        out.append(spec(f"shine-{s}0", ell(0.06, 0.1, ic + u * 0.18 * eh + f * 0.04 * w), "shine",
                        fill=(255, 255, 255), clip=f"white-{s}"))
        flick = K - f * 0.2 * w + u * 0.16 * eh          # the outer corner is at the back of a side-view eye
        lash_l = np.vstack([[flick], top])
        th = np.interp(np.linspace(0, 1, len(lash_l)), [0, 0.15, 0.5, 1], [0.0, 0.24, 0.16, 0.02])
        out.append(spec(f"lashfill-{s}", np.vstack([lash_l, (lash_l + np.outer(th * eh, u))[::-1]]), "lashfill",
                        fill=tuple(int(v) for v in lash)))
        out.append(spec(f"lash-{s}", lash_l, "lash", 2.0, closed=False, rgb=lash))
        out.append(spec(f"lower-{s}", np.vstack([B, Q(0.05, -0.34 * opn)]), "lid", 0.8, closed=False, rgb=lash))
    # an open mouth in profile: a wedge cut in from the lips, its depth (how far the jaw drops) and length by the
    # expression, the upper teeth and the tongue inside; a closed one is a short line whose back end turns up (a
    # smile) or down (sad)
    open_m = {"shout": (0.11, 0.12), "crying": (0.1, 0.11), "panicked": (0.07, 0.1), "laugh": (0.085, 0.11),
              "grin": (0.055, 0.1), "open": (0.05, 0.08), "surprised": (0.055, 0.06),
              "angry": (0.035, 0.09)}.get(e)
    M = M - f * 0.02 * hp                         # inside the silhouette: the lips' bump stays the outline
    if open_m:
        dp, ln = open_m
        top0, back = M + u * 0.012 * hp, M - f * ln * hp + u * 0.004 * hp
        low0 = M - f * 0.01 * hp - u * dp * hp
        wedge = np.vstack([FC._curve([top0, M - f * 0.5 * ln * hp + u * 0.014 * hp, back], 8),
                           FC._curve([back, M - f * 0.55 * ln * hp - u * 0.7 * dp * hp, low0], 8)[1:]])
        out.append(spec("mouth", wedge, "mouth", 1.0, fill=(150, 50, 62)))
        if e in ("shout", "laugh", "crying", "angry", "grin"):
            tq = np.array([top0 + u * 0.004 * hp, back + u * 0.004 * hp, back - u * 0.022 * hp,
                           top0 - u * 0.022 * hp - f * 0.005 * hp])
            out.append(spec("teeth", tq, "teeth", fill=(250, 250, 252), clip="mouth"))
        if e != "angry":
            tc = 0.65 * low0 + 0.35 * back
            t = np.linspace(0, 2 * np.pi, 20)
            tng = tc + np.outer(np.cos(t), f) * 0.035 * hp + np.outer(np.sin(t), u) * 0.022 * hp
            out.append(spec("tongue", tng, "tongue", fill=(226, 120, 132), clip="mouth"))
    else:
        lift = {"smile": 0.02, "wink": 0.02, "smug": 0.026, "grin": 0.02, "sad": -0.018, "teary": -0.012}.get(e, 0.0)
        line = FC._curve([M - f * 0.01 * hp + u * 0.004 * hp, M - f * 0.045 * hp, M - f * 0.075 * hp + u * lift * hp],
                         8)
        out.append(spec("mouth", line, "mouth", 1.0, closed=False))
    return keep + out


FACE_DETAIL_PX = (90.0, 170.0)       # head heights (canvas px) from which a face gets the default / the full detail
PROFILE_SIDE = 0.93                  # the sine of the head turn past which the face is drawn as a profile (about 68 deg)


def _light_deg(p) -> float:
    """The key light's direction (plan light degrees) as the cel shading will use it: a light set with `plan light`,
    else the scene kit's key light, else the default upper left."""
    sl = scene_light(p)
    d = dc.dstate(p)
    lt = d.get("light", {}) if d.get("light", {}).get("set") or sl is None else sl
    return float(lt.get("deg", 135.0))


def _key_side(p, rig, cam) -> float:
    """+1 when the key light falls on the side of the head's +x (the picture's left when the face looks at you),
    -1 for the other side: the catch-lights sit on the light's side, the nose's shadow on the other."""
    sl = scene_light(p)
    d = dc.dstate(p)
    lt = d.get("light", {}) if d.get("light", {}).get("set") or sl is None else {"deg": sl["deg"], "z": sl["z"]}
    lx = math.cos(math.radians(float(lt.get("deg", 135.0))))
    hc = rig.J["head"]
    q, _ = cam.project(np.array([hc, hc + rig.Hd[:, 0] * rig.h]))
    hx = float(q[1][0] - q[0][0])
    if abs(lx) < 0.08 or abs(hx) < 1e-6:
        return 1.0
    return 1.0 if (lx > 0) == (hx > 0) else -1.0


def _squeeze_far_side(specs: List[dict], side: float) -> List[dict]:
    """The far half of a turned face (far eye, brow, cheek marks) drawn a little narrower, toward the nose, so the
    far eye stays inside the contour. ``side``: the sine of the head's turn (+: the head's +x side faces the
    viewer, the far side is -x)."""
    s = abs(side)
    if s < 0.2:
        return specs
    k = 1.0 - 0.3 * min(1.0, s / 0.85)
    sg = -1.0 if side > 0 else 1.0
    out = []
    for sp in specs:
        if sp.get("float") or sp["kind"] in FC._MOUTH_KINDS:
            out.append(sp)
            continue
        P = np.array(sp["pts"], float)
        far = P[:, 0] * sg > 0
        P[far, 0] *= k
        out.append(dict(sp, pts=P))
    return out


def _brows_below_fringe(specs: List[dict], rig, cam, frame, R, hk: int) -> List[dict]:
    """A brow that carries the expression (angry, worried ...) and lies mostly under the bangs is lowered onto the
    skin above the eye, a little at a time, as anime moves a brow out from under a fringe: drawn over dark hair it
    would not show. The lash line stays clear of it."""
    out = []
    for sp in specs:
        if sp["kind"] != "brow" or not sp.get("over_bangs") or not sp["name"].startswith("brow-"):
            out.append(sp)
            continue
        best = sp
        on = float(np.mean(R.at(sp["px"]) == hk))
        low = float(np.asarray(sp["pts"])[:, 1].min()) - FC.EYE_C[1]
        room = max(0.0, low - 0.11)                      # head units between the brow's lowest point and the lash top
        for d in (0.015, 0.03, 0.045, 0.06):
            if on >= 0.6 or d > room:
                break
            q = dict(sp, pts=np.asarray(sp["pts"], float) - np.array([0.0, d]))
            q = FC.project(rig, cam, [q], frame=frame)[0]
            o2 = float(np.mean(R.at(q["px"]) == hk))
            if o2 > on + 0.05:
                best, on = q, o2
        out.append(best)
    return out


def _look_gaze(el: dict, rig, cam) -> Tuple[float, float]:
    """The eyes finish the look the head does not: the pose's ``--look`` target in the head's frame -> a gaze
    (head units, as ``face --gaze``). The head is cheated toward the viewer (pose3d.FACE_AWAY), so a look to the
    side or up is carried by the eyes."""
    look = ((el.get("rig") or {}).get("mods") or {}).get("look")
    if look in (None, "ahead"):
        return (0.0, 0.0)
    hc = rig.J["head"]
    fwd = rig.Hd[:, 2] * np.array([1.0, 0.0, 1.0])
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    if look in ("up", "down"):
        T = hc + fwd * 1.0 + np.array([0.0, 3.0 if look == "up" else -3.0, 0.0])
    elif look in ("left", "right"):
        T = hc + cam.right * 4.0 * (-1.0 if look == "left" else 1.0) - cam.fwd * 1.5
    elif isinstance(look, (list, tuple)):
        T = cam.point_at_depth(look[0], look[1], float(cam.to_cam(hc)[0, 2]))
    else:
        T = cam.C
    d = rig.Hd.T @ (np.asarray(T, float).reshape(3) - hc)
    a = math.degrees(math.atan2(d[0], d[2]))
    b = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
    gx = 0.0 if abs(a) < 6 else float(np.clip(a / 40.0, -1, 1)) * 0.28
    gy = 0.0 if abs(b) < 6 else (float(np.clip(b / 30.0, -1, 1)) * (0.2 if b > 0 else 0.18))
    return (gx, gy)


def face_specs(p, sc: dict, el: dict) -> Tuple[list, List[dict]]:
    """Face fills (Fill ops for the paint layer) and line specs on the 2D head of figure ``el``."""
    from .draw_render import HAIR, _col, look_of
    from .ops import Fill, mask_to_rle
    lk = look_of(el)
    fc = lk.get("face") or {"expression": "neutral"}
    body, J, F = DP._fig_state(el)
    rig = F3.Rig(body, J, F)
    cam = sc["cam"]
    R = sc["R"]
    heads = [k for k, pt in enumerate(sc["parts"]) if pt["subj"] == el["subject"] and pt["name"] == "head"]
    if not heads or sc["outs"][heads[0]] is None:
        return [], []
    hk = heads[0]
    iris = _col(p, fc.get("eyes"), "#4a78c0")
    lash = dc.shadow_of(_col(p, (lk.get("hair") or {}).get("color"), HAIR), 1.6)
    lash = tuple(int(v * 0.55) for v in lash)
    # the lash line is the darkest mark of the face: near black, with a trace of the hair's hue
    lL, lC, lh = dc.rgb_to_lch(lash)
    lash = dc.lch_to_rgb(min(lL, 16.0), min(lC + 4.0, 26.0), lh)
    brow = tuple(int(v * 0.62) for v in dc.shadow_of(_col(p, (lk.get("hair") or {}).get("color"), HAIR), 1.5))
    gz = FC.gaze_key(fc.get("gaze")) if fc.get("gaze") else _look_gaze(el, rig, cam)
    from .anime2d import is_male
    rig.male = is_male(el["subject"], el)
    shape = str(fc.get("eye-shape") or ("narrow" if is_male(el["subject"], el) else "round"))
    # the face's line weights and detail follow the head's size on the canvas: a small face keeps thin, readable
    # lines and a clean eye, a large one gets the full anime eye
    from .draw_line import base_width
    hc = rig.J["head"]
    hp = max(float(np.linalg.norm(np.subtract(*cam.project(np.array([hc, hc + rig.Hd[:, a] * rig.h]))[0])))
             for a in (0, 1))
    detail = 2 if hp >= FACE_DETAIL_PX[1] else (1 if hp >= FACE_DETAIL_PX[0] else 0)
    side = float(rig.Hd[:, 0] @ ((cam.C - hc) / max(1e-9, float(np.linalg.norm(cam.C - hc)))))
    feats = FC.features(fc.get("expression", "neutral"), iris, lash, gz or (0.0, 0.0), brow_rgb=brow, shape=shape,
                        marks=fc.get("marks") or (), detail=detail, key=_key_side(p, rig, cam))
    frame = FC.cheat_frame(rig, cam)
    specs = FC.project(rig, cam, _squeeze_far_side(feats, side), frame=frame)
    specs = _brows_below_fringe(specs, rig, cam, frame, sc["R"], heads[0])
    if abs(side) > PROFILE_SIDE and float(rig.Hd[:, 2] @ (cam.C - hc)) > -0.2 * float(np.linalg.norm(cam.C - hc)):
        specs = _profile_face(rig, cam, specs, fc.get("expression", "neutral"), side, hp, iris, lash, shape, brow)
    cut = None
    if 0.35 < abs(side) <= PROFILE_SIDE:
        # three-quarter view: the nose bridge hides the inner corner of the far eye
        fs = -1.0 if side > 0 else 1.0
        bq, _ = cam.project(F3.face_surface(rig, np.array([[fs * 0.035, 0.02], [fs * 0.035, -0.2],
                                                              [-fs * 0.12, -0.1]]), frame=frame))
        dvec = bq[1] - bq[0]
        nrm2 = np.array([-dvec[1], dvec[0]])
        ref = float((bq[2] - bq[0]) @ nrm2)
        far_s = "l" if fs < 0 else "r"

        def cut(P, far_s=far_s, b0=bq[0], nrm2=nrm2, ref=ref):
            return ((np.asarray(P, float) - b0) @ nrm2) * ref > 0      # True: on the nose's near side (hidden)
    unit = max(0.55, hp / 110.0)                          # px per weight unit; a 220 px head: 2 px
    wk = unit / base_width(p)
    from .draw_render import material_colours
    skin = tuple(int(v) for v in material_colours(p, el).get("skin", (253, 227, 208)))
    # where the head shows (not under the bangs): full-res mask of the head's label
    lab = R.lab == hk
    head_m = cv2.resize(lab.astype(np.uint8), (p.W, p.H), interpolation=cv2.INTER_NEAREST) > 0
    own = [k for k, pt in enumerate(sc["parts"]) if pt["subj"] == el["subject"]]
    fills, lines = [], []
    clips: Dict[str, np.ndarray] = {}
    for sp in specs:
        P = sp["px"]
        # brows show through the bangs (as anime draws them); everything else only where the face shows
        at = R.at(P)
        on_face = at == hk
        # brows and marks may cross the figure's own hair, never the background (no brow floating past the head)
        on_fig = np.isin(at, own)
        vis = sp["vis"] & (on_face | bool(sp.get("float")) | ((sp["kind"] in ("brow", "mark")) & on_fig))
        if sp["kind"] == "brow" and on_face.mean() >= 0.3 and not sp.get("over_bangs"):
            # a brow mostly on the face: the bangs over part of it hide that part (no line across the hair)
            vis = vis & ndi.binary_dilation(on_face, iterations=1)
        far_eye = cut is not None and sp["name"].split("-")[0] in _EYE_PARTS and             sp["name"].partition("-")[2][:1] == cut.__defaults__[0]
        if far_eye:
            vis = vis & ~cut(P)
        sp["vis2"] = vis
        if sp.get("fill") is None and sp["kind"] not in ("skin", "shade"):
            continue
        if vis.mean() < (0.25 if sp["kind"] == "tear" else 0.5):
            continue
        m = dc.poly_mask(p.H, p.W, P)
        if not sp.get("float"):
            m &= head_m
        if far_eye:
            yy, xx = np.mgrid[0:p.H, 0:p.W]
            m &= ~cut(np.stack([xx.ravel(), yy.ravel()], 1)).reshape(p.H, p.W)
        if sp.get("clip"):
            cm = clips.get(sp["clip"])
            if cm is None:
                continue
            m &= cm
        clips[sp["name"]] = m
        if m.sum() < 3:
            continue
        col = tuple(int(c) for c in (sp["fill"] if sp.get("fill") is not None else
                                     (_skin_shadow(skin, 0.8) if sp["kind"] == "shade" else skin)))
        if sp["kind"] in ("white", "shine") and sp["name"].split("-")[0] in ("white", "shine"):
            # the eye whites and catch-lights stay bright under a scene's night / sunset light
            sc["eye_glow"] = m if sc.get("eye_glow") is None else (sc["eye_glow"] | m)
        if sp["kind"] in ("iris", "pupil", "shine", "white", "skin", "teeth", "tongue", "lashfill"):
            fills.append(Fill(mask_rle=mask_to_rle(m), color=col, feather=0.5))
        elif sp["kind"] == "blush":
            fills.append(Fill(mask_rle=mask_to_rle(m), color=col, feather=0.003 * max(p.W, p.H),
                              opacity=float(sp.get("alpha", 0.4))))
        elif sp["kind"] == "shade":
            fills.append(Fill(mask_rle=mask_to_rle(m), color=col, feather=max(1.0, 0.04 * hp),
                              opacity=float(sp.get("alpha", 0.5))))
        else:
            fills.append(Fill(mask_rle=mask_to_rle(m), color=col, feather=0.6,
                              opacity=0.85 if sp["kind"] == "tear" else 1.0))
    # an eye turned almost out of sight (the far eye near the contour): none of its marks, no lash scraps on the
    # outline
    gone = {sp["name"].partition("-")[2] for sp in specs if sp["name"].startswith("white-") and
            float(np.mean(sp["vis2"])) < 0.5}
    for sp in specs:
        if sp["weight"] <= 0:
            continue
        nm_, _, side_ = sp["name"].partition("-")
        if side_[:1] in gone and nm_ in _EYE_PARTS:
            continue
        P, vis = sp["px"], sp["vis2"]
        for run in S2.runs(vis, False):
            if sp["kind"] in ("mouth", "lip") and len(run) < 0.4 * len(P):
                continue                    # a scrap of the mouth at the edge of the visible face
            if len(run) >= 2:
                lines.append({"name": sp["name"], "px": P[run], "closed": bool(sp["closed"] and vis.all()),
                              "weight": round(sp["weight"] * wk, 3), "taper": sp["taper"], "rgb": sp.get("rgb"),
                              "wprof": sp.get("wprof") if len(run) == len(P) else None})
    return fills, lines


# ============================================================================================ regions, colours

def region_of(p, pt: dict) -> str:
    from .draw_render import region_name
    if pt.get("subregion"):
        return pt["subregion"]
    if pt.get("block"):
        return pt["block"]
    if str(pt["mat"]).startswith("prop:"):
        return pt["mat"].split(":", 1)[1]
    return region_name(p, pt["subj"], pt["mat"])


def colour_of(p, pt: dict, cache: dict) -> Tuple[int, int, int]:
    from .draw_render import _col, block_colour, material_colours
    if pt.get("tone") is not None:
        return pt["tone"]                       # one piece of a furniture block in its own colour
    if pt.get("block"):
        el = next((b for b in DP.blocks_rec(p) if b["name"] == pt["block"]), None)
        return block_colour(p, el) if el else (200, 192, 180)
    if str(pt["mat"]).startswith("prop:"):
        nm = pt["mat"].split(":", 1)[1]
        pe = next((x for x in DP.props_rec(p) if x.get("name") == nm), {})
        return _col(p, pe.get("color"), {"sword": "#c8ccd4", "umbrella": "#5a7ab8", "bow": "#7a4a2a", "phone": "#2a2c34",
                                                "box": "#d0a46c", "book": "#a04848", "cup": "#f0ece4"}.get(pe.get("type"), "#8a6a50"))
    subj = pt["subj"]
    if subj not in cache:
        el = next(e for e in DP.figures(p) if e["subject"] == subj)
        cache[subj] = material_colours(p, el)
    rgb = cache[subj].get(pt["mat"], cache[subj].get("trim", (128, 128, 128)) if pt["mat"] == "button"
                          else (128, 128, 128))
    if pt.get("dl"):
        from .draw_render import shift_l
        rgb = shift_l(rgb, float(pt["dl"]))      # a piece a step lighter or darker than its cloth (a lapel)
    return rgb


def _table(p, sc: dict) -> List[dict]:
    cache: dict = {}
    out = []
    for pt, o in zip(sc["parts"], sc["outs"]):
        out.append({"name": pt["name"], "subj": pt["subj"], "mat": pt["mat"], "group": pt["group"],
                    "region": region_of(p, pt), "rgb": list(colour_of(p, pt, cache)), "drawn": o is not None,
                    "block": pt.get("block")})
    return out


def save_maps(p, sc: dict, table: List[dict], folds: Optional[List[dict]] = None) -> None:
    """The z-buffer of the drawn parts (label, depth, normal), the part table and the drawn cloth folds (part id,
    kind "pleat" / "fold", canvas px) that ``shade`` gives their shadow shapes."""
    R = sc["R"]
    n = np.clip(np.round(R.nrm * 127), -127, 127).astype(np.int8)
    np.savez_compressed(p.root / NPZ, lab=R.lab, z=np.where(np.isfinite(R.z), R.z, 1e4).astype(np.float32), nrm=n,
                        s=np.array([R.s]), table=json.dumps(table), folds=json.dumps(folds or []))


def far_limb_masks(mp: dict, keep: set, W: int, H: int) -> List[np.ndarray]:
    """Canvas masks of the far limb of each same-colour pair that touch on the canvas (the far arm, the far leg in
    black stockings): the flat takes it one step darker so the near limb reads in front."""
    lab, tb, z = mp["lab"], mp["table"], mp["z"]
    out = []
    pairs: Dict[tuple, Dict[str, List[int]]] = {}
    for k, t in enumerate(tb):
        g = str(t.get("group", ""))
        if t["subj"] not in keep or not t["drawn"] or g[:-2] not in ("arm", "leg", "foot") or g[-2] != "-":
            continue
        pairs.setdefault((t["subj"], t["region"], g[:-2]), {}).setdefault(g[-1], []).append(k)
    ker = np.ones((5, 5), np.uint8)
    for sides in pairs.values():
        if len(sides) != 2:
            continue
        mr, ml = np.isin(lab, sides["r"]), np.isin(lab, sides["l"])
        if mr.sum() < 20 or ml.sum() < 20 or not (cv2.dilate(mr.astype(np.uint8), ker).astype(bool) & ml).any():
            continue
        far = mr if float(z[mr].mean()) > float(z[ml].mean()) else ml
        out.append(cv2.resize(far.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool))
    return out


def load_maps(p) -> Optional[dict]:
    f = p.root / NPZ
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    return {"lab": z["lab"], "z": z["z"], "nrm": z["nrm"].astype(np.float32) / 127.0, "s": float(z["s"][0]),
            "table": json.loads(str(z["table"])), "folds": json.loads(str(z["folds"])) if "folds" in z.files else []}


# ============================================================================================ the command

def _subjects(p, who: str) -> Tuple[List[str], bool]:
    figs = [el["subject"] for el in DP.figures(p)]
    w = (who or "all").lower()
    if w in ("all", "everything", ""):
        return figs, True
    if w in ("scene", "blocks", "room", "background"):
        return [], True
    if w not in figs:
        from .draw_render import figure_of
        figure_of(p, w, USAGE["draw"])
    return [w], False


def drawn(p) -> dict:
    return dc.dstate(p).get("drawn2d") or {}


def is_drawn_region(p, name: str) -> bool:
    info = p.state.get("regions", {}).get(name, {})
    return str(info.get("how", "")).startswith("2D over the 3D guide")


def stale_subjects(p) -> List[str]:
    return [s for s, v in drawn(p).items() if v.get("key") != scene_key(p, s)]


def do_draw(ctx, who: str = "all", groups: Optional[set] = None, label: Optional[str] = None):
    import time
    from . import cli_draw, draw_line, workflow_draw, brush
    from .draw_render import _restore, _snapshot, keeps_clean  # noqa: F401
    from .ops import ops_to_jsonable
    p = ctx.project
    d = dc.dstate(p)
    if not DP.figures(p) and not DP.blocks_rec(p):
        raise UsageError("nothing posed in 3D to draw over: pose a figure or add a block first",
                         "pixelcanvas pose girl --preset stand")
    subjects, with_blocks = _subjects(p, who)
    t0 = time.time()
    sc = build(p)
    t1 = time.time()
    keep = set(subjects) | ({"@" + b["name"] for b in DP.blocks_rec(p)} if with_blocks else set())
    sts = strokes(p, sc, keep, groups)
    sts = drop_doubles(sts, p.W, p.H, float(max(p.W, p.H)), max(1.0, 0.75 / sc["R"].s))
    want_face = groups is None or "face" in groups
    face_fills: list = []
    face_lines: List[Tuple[str, dict]] = []
    for el in DP.figures(p):
        # every drawn figure keeps its face fills on the paint layer (the layer is made again each time)
        if el["subject"] in subjects or el["subject"] in drawn(p):
            ff, fl = face_specs(p, sc, el)
            face_fills += ff
            if el["subject"] in subjects and want_face:
                face_lines += [(el["subject"], x) for x in fl]
    table = _table(p, sc)
    t2 = time.time()
    rep = cli_draw.DReport(mutated=True)
    before = dc.composite_u8(p, "view")
    lab_up = cv2.resize(sc["R"].lab, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    regions: Dict[str, np.ndarray] = {}
    for k, t in enumerate(table):
        if t["subj"] not in keep:
            continue
        regions.setdefault(t["region"], np.zeros((p.H, p.W), bool))
    by_region: Dict[str, List[int]] = {}
    for k, t in enumerate(table):
        if t["region"] in regions:
            by_region.setdefault(t["region"], []).append(k)
    for rn, ks in by_region.items():
        regions[rn] = np.isin(lab_up, ks)
    files = dc.owned_files("line") + ["layers/paint.png", "draw/r3d/paint2d.npz", NPZ, "layers/light.png"]
    files += [f"regions/{n}.png" for n in set(regions) | set(p.state.get("regions", {}))]
    step = p.begin_step(list(dict.fromkeys(files)))
    ids: Dict[str, List[str]] = {}
    try:
        note = dc.owned_fold(p, "line", d["lines"], draw_line.render_ops)

        def gone(r):
            if r.get("d2d") not in keep:
                return False
            if groups is None:
                return True
            return r.get("d2d_group") in groups
        d["lines"] = [r for r in d["lines"] if not gone(r)]
        S = float(max(p.W, p.H))
        eps = 0.0016 * S
        over = 0.0022 * S
        wscale = _line_scales(p)
        fscale = _face_scales(p)
        light_deg = _light_deg(p)
        rgb_cache2: dict = {}
        for st in sts:
            pt = st["part"]
            pts = st["pts"]
            ends = st.get("ends") or (("free", "free") if st.get("detail") else None)
            if not st["closed"] and len(pts) >= 4:
                # a small overlap where the stroke meets another line: it runs on a little into it (not at a
                # free, tapered end)
                for end, nb in ((0, 3), (-1, -4)):
                    if ends and ends[0 if end == 0 else 1] in ("merge", "free", "turn"):
                        continue
                    d_ = S2.unit(pts[end] - pts[nb])
                    pts = np.vstack([pts[:1] + d_ * over, pts]) if end == 0 else np.vstack([pts, pts[-1:] + d_ * over])
            ctrl = S2.simplify(pts, eps, closed=st["closed"])
            if len(ctrl) < 2:
                continue
            if st["closed"] and len(ctrl) < 4:
                continue
            ctrl_u = dc.px2u(p, ctrl)
            path, _ = draw_line.fit(p, ctrl_u, closed=st["closed"], snap=False, join=False, bow=0.0)
            if len(path) < 2 or dc.path_length(path) < 3:
                continue
            w_rec = st["w"] * wscale.get(pt["subj"], 1.0)
            rec = draw_line.make_record(p, path, ctrl_u, weight=w_rec, taper=end_taper(ends, st["closed"]),
                                        color="line", closed=st["closed"], src=f"draw {pt['subj']} {pt['name']}")
            if not st.get("block"):
                seed = int(hashlib.md5(f"{pt['subj']}{pt['name']}{len(d['lines'])}".encode()).hexdigest()[:8], 16)
                rec["wprof"] = line_profile(path, draw_line.base_width(p) * w_rec, st.get("nrm"), light_deg, seed,
                                            ends=ends, join_w=st.get("join_w"),
                                            tip=0.35 if pt["mat"] == "hair" else 0.7,
                                            floor_px=1.4 * dc.work_scale(p) if st.get("cls") == 1 else 0.0)
            rec["d2d"] = pt["subj"]
            rec["d2d_group"] = pt["group"]
            rec["d2d_part"] = pt["name"]
            rec["part"] = region_of(p, pt)
            rec["even"] = True                  # one confident weight along the stroke, tapered at its ends
            if st.get("rgb"):                   # an inner line on a dark part: a lighter tone of it
                rec["auto_rgb"], rec["rgb_fixed"] = [int(v) for v in st["rgb"]], True
            elif not st.get("block"):
                # the ink takes the colour of the fill it bounds: near black on the silhouette, a dark tint of
                # the fill inside
                fill = colour_of(p, pt, rgb_cache2)
                kind = "sil" if st.get("cls") == 1 else "in"
                rec["auto_rgb"], rec["rgb_fixed"] = [int(v) for v in _ink_rgb(fill, kind)], True
            d["lines"].append(rec)
            ids.setdefault(f"{pt['subj'].lstrip('@')} {pt['group']}", []).append(rec["id"])
        for subj, fl in face_lines:
            P = fl["px"]
            if len(P) < 2 or dc.path_length(P) < 3:
                continue
            rec = draw_line.make_record(p, P, dc.px2u(p, P[[0, -1]]), weight=fl["weight"] * fscale.get(subj, 1.0),
                                        taper=fl["taper"],
                                        color="line", closed=fl["closed"], src=f"face {fl['name']}")
            rec["d2d"], rec["d2d_group"], rec["d2d_part"] = subj, "face", fl["name"]
            rec["even"] = True
            if fl.get("wprof"):
                rec["wprof"] = fl["wprof"]
            if fl.get("rgb"):
                rec["auto_rgb"] = [int(v) for v in fl["rgb"]]
                rec["rgb_fixed"] = True
            d["lines"].append(rec)
            ids.setdefault(f"{subj} face", []).append(rec["id"])
        dc.owned_write(p, "line", d["lines"], draw_line.render_ops)
        # the face fills: on the paint layer, made again every time
        arr = p.layer("paint").copy()
        arr = _restore(p, "paint2d", arr)
        a0 = arr.copy()
        if face_fills:
            brush.apply_ops(arr, face_fills)
        if sc.get("eye_glow") is not None:
            (p.root / "draw" / "r3d").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p.root / "draw" / "r3d" / "eyes.npz", m=np.packbits(sc["eye_glow"]),
                                shape=np.array(sc["eye_glow"].shape))
        _snapshot(p, "paint2d", a0, arr)
        p._write_layer_file("paint", arr)
        # areas: one region per material of each figure, one per block
        from .regions import clean_name
        for rn, m in regions.items():
            rn2 = clean_name(rn)
            if not m.any():
                continue
            p.save_region_mask(rn2, m)
            info = p.state["regions"].setdefault(rn2, {"focus": 1})
            info.update({"box": list(coords.px_box_to_units(coords.mask_bbox_px(m), p.W, p.H)),
                         "area": round(float(m.mean()), 4), "how": "2D over the 3D guide"})
        _register(p, table, regions)
        save_maps(p, sc, table, [{"k": int(st["k"]), "kind": st["fold"], "pts": np.round(st["pts"], 1).tolist()}
                                 for st in sts if st.get("fold")])
        from .scene3d import relight
        relight(p)                              # a scene's night / sunset light follows the figures
        dd = d.setdefault("drawn2d", {})
        for s_ in list(subjects) + (["@scene"] if with_blocks else []):
            ent = dd.setdefault(s_, {})
            ent["key"] = scene_key(p, s_)
            ent["groups"] = sorted(set(ent.get("groups", [])) | (set(groups) if groups else set(GROUPS)))
        ticked = workflow_draw.refresh(p)
        p.end_step(step, {"cmd": ctx.cmdline, "layer": "line,paint", "ops": None, "n_ops": len(sts), "bbox": None})
    except Exception:
        p.abort_step(step)
        raise
    t3 = time.time()
    rep.step = step
    n_lines = sum(len(v) for v in ids.values())
    rep.add(f"step {step}  {label or 'draw ' + (who or 'all')}: {n_lines} line records over the 3D guide "
            f"({t3 - t0:.1f} s: shapes {t1 - t0:.1f}, strokes {t2 - t1:.1f}, layers {t3 - t2:.1f})")
    for key_, v in sorted(ids.items()):
        rep.add(f"  {key_}: {len(v)} strokes {v[0]}..{v[-1]}")
    rep.add(_gap_line(p, sc, subjects))
    rep.add("areas: " + ", ".join(sorted(regions))[:400])
    rep.add("change one stroke:  pixelcanvas line redo <id> \"x,y x,y ...\" | line weight <id> 1.2 | line delete <id>;  "
            "redraw one part:  pixelcanvas draw <who> --part hair")
    if note:
        rep.add("note: " + note)
    if ticked:
        rep.add(f"todo ticked: {', '.join(map(str, ticked))}")
    if not ctx.batch:
        cli_draw.show_before_after(ctx, rep, before, dc.composite_u8(p, "view"), (0, 0, p.W, p.H), step,
                                   "the 2D drawing over the 3D guide")
    cli_draw._tail(ctx, rep)
    rep.summary = f"draw {n_lines} strokes"
    return rep


def _line_scales(p) -> Dict[str, float]:
    """subject -> line weight factor that gives each figure one consistent silhouette weight, tuned to its size on
    the picture: the geometric mean of its head length and the canvas size (about 3.5 px for a full figure on a
    1000x1250 picture, 5-6 px at a bust shot), never under 2 delivered pixels; inner lines follow at their ratio."""
    from .draw_line import base_width
    out: Dict[str, float] = {}
    bw = base_width(p)
    ws = float(dc.work_scale(p))
    S = float(max(p.W, p.H)) / ws
    for el in DP.figures(p):
        try:
            hj = dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]])
            head = float(np.linalg.norm(hj[0] - hj[1])) / ws
        except Exception:  # noqa: BLE001
            continue
        target = float(np.clip(SIL_K * math.sqrt(max(head, 1.0) * S), 2.0, 0.0075 * S)) * ws
        out[el["subject"]] = float(np.clip(target / (W_SIL * bw), 0.2, 2.5))
    return out


SIL_K = 0.0105


def _face_scales(p) -> Dict[str, float]:
    """subject -> weight factor of the face lines (lids, brows, nose, mouth): tied to the head's size as the face
    was tuned (about 0.6% of the figure's height for a weight of 1.35), independent of the body contour's weight."""
    from .draw_line import base_width
    out: Dict[str, float] = {}
    bw = base_width(p)
    min_px = 2.0 * dc.work_scale(p)
    for el in DP.figures(p):
        try:
            hj = dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]])
            head = float(np.linalg.norm(hj[0] - hj[1]))
        except Exception:  # noqa: BLE001
            continue
        heads = float(el.get("heads") or (el.get("body") or {}).get("heads") or 6.0)
        out[el["subject"]] = float(np.clip(max(0.0062 * head * heads, min_px) / (1.35 * bw), 0.35, 2.5))
    return out

def _gap_line(p, sc: dict, subjects: List[str]) -> str:
    """How far the 2D figure departs from the 3D guide's silhouette (the anime shape is slimmer)."""
    gm = p.root / "draw" / "guide.npz"
    if not gm.exists() or not subjects:
        return "the 3D guide: pixelcanvas render draws it (faded under the drawing in the views)"
    try:
        z = np.load(gm, allow_pickle=False)
        fig = z["fig"]
        R = sc["R"]
        fig_l = cv2.resize(fig.astype(np.uint8), (R.W, R.H), interpolation=cv2.INTER_NEAREST) > 0
        mine = np.isin(R.lab, [k for k, pt in enumerate(sc["parts"]) if pt["subj"] in subjects])
        a3, a2 = float(fig_l.sum()), float(mine.sum())
        if a3 <= 0:
            return ""
        inter = float((fig_l & mine).sum())
        return (f"against the 3D guide: the 2D figures cover {a2 / a3 * 100:.0f}% of its area ({inter / max(a2, 1) * 100:.0f}% "
                f"of the drawing lies inside it): slimmer limbs and trunk, smaller hands and feet, locks for hair")
    except Exception:  # noqa: BLE001
        return ""


def _register(p, table: List[dict], regions: Dict[str, np.ndarray]) -> None:
    """Each drawn material is a plan part with its colour as a swatch (blocks: a swatch)."""
    d = dc.dstate(p)
    from .regions import clean_name
    seen = set()
    for t in table:
        rn = clean_name(t["region"])
        if rn in seen or rn not in p.state.get("regions", {}) or t["region"] not in regions:
            continue
        seen.add(rn)
        d["palette"]["swatches"][rn] = dc.to_hex(tuple(t["rgb"]))
        if t.get("block") or t["subj"].startswith("@"):
            continue
        m = regions[t["region"]]
        if rn not in d["parts"]:
            box = list(coords.px_box_to_units(coords.mask_bbox_px(m), p.W, p.H))
            focus = 2 if t["mat"] in ("hair",) + tuple(F3.GARMENTS) else 1
            d["parts"][rn] = {"of": t["subj"], "box": box, "focus": focus, "swatch": rn, "d2d": True}
        if d["parts"][rn].get("d2d") or not d["parts"][rn].get("swatch"):
            d["parts"][rn]["swatch"] = rn


def cmd_draw(ctx, args):
    from .cli import Spec, parse
    p = ctx.project
    a = parse(args, Spec(USAGE["draw"], ["who"], {"part": "value"}, alias={"parts": "part", "only": "part"},
                         min_pos=0))
    who = str(a.get("who") or "all").lower()
    groups = None
    if a.get("part"):
        groups = set()
        for w in str(a["part"]).replace(",", " ").split():
            w = w.lower()
            w = {"arms": "arm", "legs": "leg", "hands": "hand", "feet": "foot", "clothing": "clothes",
                 "body": "torso"}.get(w, w)
            if w in ("arm", "leg", "hand", "foot"):
                groups |= {f"{w}-r", f"{w}-l"}
            elif w in GROUPS:
                groups.add(w)
            else:
                raise UsageError(f"--part is one of {', '.join(GROUPS)}", USAGE["draw"])
        if who in ("all", "scene"):
            raise UsageError("--part redraws one figure's part: name the figure", "pixelcanvas draw girl --part hair")
    return do_draw(ctx, who, groups, label=f"draw {who}" + (f" --part {a['part']}" if a.get("part") else ""))


# ============================================================================================ flat: areas from the drawing

def drawn_corrections(p, labels: np.ndarray, table: List[dict]) -> Dict[int, Tuple[str, str]]:
    """area -> (part, swatch) from the 2D drawing's parts: the region most of the area lies in."""
    mp = load_maps(p)
    if mp is None or not drawn(p):
        return {}
    lab = mp["lab"]
    tb = mp["table"]
    Hl, Wl = lab.shape
    small = cv2.resize(labels.astype(np.int32), (Wl, Hl), interpolation=cv2.INTER_NEAREST)
    regs = sorted({t["region"] for t in tb})
    ridx = {r: i for i, r in enumerate(regs)}
    part_reg = np.array([ridx[t["region"]] for t in tb] + [len(regs)], np.int64)
    rl = part_reg[np.where(lab >= 0, lab, len(tb))]
    nA = int(labels.max()) + 1
    K = len(regs) + 1
    hist = np.bincount((small.astype(np.int64) * K + rl).ravel(), minlength=nA * K).reshape(nA, K)
    from .regions import clean_name
    out = {}
    for r in table:
        n = r["n"]
        if n >= nA:
            continue
        hrow = hist[n]
        tot = hrow.sum()
        if tot == 0:
            continue
        j = int(np.argmax(hrow[:-1])) if len(regs) else -1
        if j < 0 or hrow[j] < 0.5 * tot:
            continue
        rn = clean_name(regs[j])
        out[n] = (rn, rn)
    return out


# ============================================================================================ cel shadows

# the scene's key light: one light per picture, from the scene kit and its time of day (a window by day, a low warm
# sun at sunset, lamps overhead at night); the shadow hue leans toward the ambient sky of that time
AMBIENT_HUE = {"day": 285.0, "sunset": 328.0, "night": 266.0}


def scene_light(p) -> Optional[dict]:
    """The key light of a scene kit's picture: ``deg`` / ``z`` (as ``plan light``), the light's colour ``key``, the
    rim's colour ``rim`` and the ambient hue ``amb`` the shadows lean toward (OKLCh degrees). None with no kit."""
    try:
        from .scene3d import scene_rec
        rec = scene_rec(p)
    except Exception:  # noqa: BLE001
        rec = None
    if not rec:
        return None
    o = rec.get("opts", {})
    t = str(o.get("time") or "day")
    sgn = 1.0 if str(o.get("light") or "left").lower().startswith("l") else -1.0
    if t == "sunset":
        # the sun low on one side: a raking warm key, most of the figure in magenta-purple shade, a warm rim
        return {"deg": 90.0 + 72.0 * sgn, "z": 0.2, "key": (255, 178, 112), "rim": (255, 196, 130),
                "amb": AMBIENT_HUE["sunset"], "time": t}
    if t == "night":
        lamp = o.get("lamp")
        lc = tuple(int(v) for v in coords.parse_colour(lamp)) if lamp else (255, 212, 150)
        # lamps overhead: the light from above, toward the lamps in the picture (or the kit's light side), warm;
        # deep blue shade
        deg = 90.0 + 25.0 * sgn
        ld = _lamp_direction(p)
        if ld is not None:
            deg = float(np.clip(ld, 40.0, 140.0))
        return {"deg": deg, "z": 0.35, "key": lc, "rim": lc, "amb": AMBIENT_HUE["night"], "time": t}
    # day: the window side, a little above
    return {"deg": 90.0 + 48.0 * sgn, "z": 0.5, "key": (255, 246, 228), "rim": (255, 250, 238),
            "amb": AMBIENT_HUE["day"], "time": t}


def _lamp_direction(p) -> Optional[float]:
    """The direction (plan light degrees) from the drawn figures toward the lamps of the scene, nearer lamps weighing
    more; None with no lamp in the picture."""
    try:
        from .scene3d import LIGHT_NPZ
        f = p.root / LIGHT_NPZ
        if not f.exists():
            return None
        lamps = np.asarray(np.load(f, allow_pickle=False)["lamps"], float).reshape(-1, 2)
    except Exception:  # noqa: BLE001
        return None
    if not len(lamps):
        return None
    cs = []
    for el in DP.figures(p):
        try:
            cs.append(np.mean(dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]]), 0))
        except Exception:  # noqa: BLE001
            continue
    c = np.mean(cs, 0) if cs else np.array([p.W / 2.0, p.H / 2.0])
    v = lamps - c[None, :]
    dist = np.linalg.norm(v, axis=1)
    ok = dist > 1.0
    if not ok.any():
        return None
    w = 1.0 / np.maximum(dist[ok], 0.05 * max(p.W, p.H))
    u = (v[ok] / dist[ok, None] * w[:, None]).sum(0)
    if np.linalg.norm(u) < 1e-6:
        return None
    return float(math.degrees(math.atan2(-u[1], u[0])) % 360.0)


def hair_base(rgb) -> Tuple[int, int, int]:
    """The flat colour of hair: black hair is painted a deep blue-grey (anime never fills hair with black, so its
    shadow and ring still read); other colours as given."""
    rgb = tuple(int(v) for v in rgb[:3])
    L, C, h = dc.rgb_to_lch(rgb)
    if L >= 27.0:
        return rgb
    return dc.lch_to_rgb(27.0, max(C, 7.0), _toward(h, 272.0, 0.5) if C > 3 else 272.0)


def ambient_hue(p) -> float:
    sl = dc.dstate(p).get("key_light") or {}
    return float(sl.get("amb", AMBIENT_HUE["day"]))


def _skin_shadow(rgb, depth: float = 1.0, amb: float = 285.0) -> Tuple[int, int, int]:
    """A cel skin shadow: rosy, warm-red shifted and a little more saturated (never brown or grey); a touch of the
    ambient hue at night or at sunset."""
    L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
    k = min(1.6, depth)
    h2 = _toward(h, 18.0, 0.85)
    if abs(((amb - 18.0 + 540) % 360) - 180) > 40:          # a cool or magenta ambient pulls the rose a little
        h2 = _toward(h2, amb, 0.15)
    return dc.lch_to_rgb(max(8.0, L - 11.0 * k), C * (1.0 + 0.45 * k) + 2.0 * k, h2)


def _toward(h, target, k):
    dh = ((target - h + 540) % 360) - 180
    return (h + k * dh) % 360


def do_cel_shade(ctx, who: str = "all"):
    from . import brush, cli_draw, workflow_draw
    from .draw_render import _block_shadow, _restore, _snapshot
    from .ops import Fill, mask_to_rle
    p = ctx.project
    d = dc.dstate(p)
    mp = load_maps(p)
    if mp is None:
        raise UsageError("nothing drawn over the 3D guide yet", "pixelcanvas draw all")
    subjects, with_blocks = _subjects(p, who)
    lab, z, nrm, s = mp["lab"], mp["z"], mp["nrm"], mp["s"]
    tb = mp["table"]
    lab = _desliver(lab, tb)
    Hl, Wl = lab.shape
    # one key light per picture: a scene kit's time and side give it unless `plan light` set one
    sl = scene_light(p)
    if sl is not None and not d["light"].get("set"):
        d["light"].update({"deg": sl["deg"], "z": sl["z"]})
    d["key_light"] = sl or {"amb": AMBIENT_HUE["day"], "time": "day"}
    amb = float(d["key_light"]["amb"])
    lv = dc.light_vec(d)
    lam = (nrm * lv[None, None, :].astype(np.float32)).sum(-1)
    S = float(max(p.W, p.H))
    ops = []
    figs = {el["subject"]: el for el in DP.figures(p)}
    keep = set(subjects) | ({"@" + b["name"] for b in DP.blocks_rec(p)} if with_blocks else set())
    body_ks = [k for k, t in enumerate(tb) if t["subj"] in keep and t["drawn"] and not t.get("block")
               and t["mat"] != "hair" and t["group"] != "head" and not t["group"].startswith("hand")
               and not str(t["mat"]).startswith("prop:")]
    # the 3D tube normals turn only across a limb; the drawn shape's own roundness (an inflated silhouette) turns
    # them along it too, so the shoulder's top faces up and a hem faces down: the terminator follows the form
    nrm = _inflated_normals(nrm, lab, body_ks, 0.75)
    # screen-space cast shadows: a pixel is shaded when, toward the light, a nearer part of the same figure is
    # in front (under bangs, a chin, an arm, a skirt)
    subj_of = np.array([t["subj"] for t in tb] + [""], object)
    lab_s = np.where(lab >= 0, lab, len(tb))
    L2 = np.array([lv[0], lv[1]], float)
    L2 = L2 / max(np.linalg.norm(L2), 1e-6)
    cast = np.zeros_like(lab, bool)          # long reach: an arm on the body, a skirt on the legs
    near = np.zeros_like(lab, bool)          # short reach: the bangs on the forehead, the chin on the neck
    occl = np.zeros_like(lab, bool)          # contact: right under a nearer part (the deeper tone)
    for subj in subjects:
        el = figs.get(subj)
        if el is None:
            continue
        body, J, F = DP._fig_state(el)
        hj = dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]])
        hpx = float(np.linalg.norm(hj[0] - hj[1])) * s
        mine = subj_of[lab_s] == subj
        zm = np.where(mine, z, 1e4).astype(np.float32)
        for dist, tgt in ((0.05, near), (0.1, cast), (0.18, cast)):
            dx, dy = L2 * hpx * dist
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])
            zs = cv2.warpAffine(zm, M, (Wl, Hl), flags=cv2.INTER_NEAREST, borderValue=1e4)
            tgt |= mine & (zs < z - body.h * 0.1)
        # occlusion: just under a nearer part of the same figure (a skirt hem on the thighs, the chin on the neck,
        # a sleeve on the wrist), the deeper second tone; a short reach straight down, whatever the light
        lab_m = np.where(mine, lab, -2).astype(np.float32)
        for frac in (0.03, 0.06, 0.09):
            r = max(1.0, hpx * frac)
            M = np.float32([[1, 0, 0], [0, 1, r]])
            zs = cv2.warpAffine(zm, M, (Wl, Hl), flags=cv2.INTER_NEAREST, borderValue=1e4)
            ls = cv2.warpAffine(lab_m, M, (Wl, Hl), flags=cv2.INTER_NEAREST, borderValue=-2)
            occl |= mine & (zs < z - body.h * 0.025) & (ls != lab) & (ls >= 0)
    # hair is shaded as one mass, not lock by lock: its normals smoothed over the whole hair of each figure
    lam_hair = lam.copy()
    lv_r = np.array([lv[0], lv[1], min(float(lv[2]), 0.25)], np.float64)    # a raking light on the hair too
    lv_r /= max(1e-6, float(np.linalg.norm(lv_r)))
    for subj in subjects:
        el = figs.get(subj)
        if el is None:
            continue
        hm = np.isin(lab, [k for k, t in enumerate(tb) if t["subj"] == subj and t["mat"] == "hair"])
        if not hm.any():
            continue
        hj = dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]])
        sig = max(1.0, float(np.linalg.norm(hj[0] - hj[1])) * s * 0.12)
        w = cv2.GaussianBlur(hm.astype(np.float32), (0, 0), sig)
        ns = np.stack([cv2.GaussianBlur((nrm[..., c] * hm).astype(np.float32), (0, 0), sig) for c in range(3)], -1)
        ns = ns / np.maximum(w[..., None], 1e-4)
        ns /= np.maximum(np.linalg.norm(ns, axis=-1, keepdims=True), 1e-4)
        # and the mass as one pillow: its far edge turns away from the light (smoothing alone leaves it flat)
        ns = _inflated_normals(ns, np.where(hm, 0, -1).astype(np.int32), [0], 1.3)
        lh = (ns * lv_r[None, None, :].astype(np.float32)).sum(-1)
        lam_hair[hm] = lh[hm]
    # one light, simple shapes: the lighting is smoothed inside each part before it is cut, so the terminator
    # runs as one calm curve along a limb or the torso (no wobble from the tube's facets, no patches)
    # the cut uses a raking version of the plan light (an illustrator's light comes from the side, so every form
    # gets a readable shadow side; a light from the front alone leaves the limbs flat)
    lv_c = np.array([lv[0], lv[1], min(float(lv[2]), 0.12)], np.float64)
    lv_c /= max(1e-6, float(np.linalg.norm(lv_c)))
    lam_c = (nrm * lv_c[None, None, :].astype(np.float32)).sum(-1)
    lam_s = _part_smoothed(lam_c, lab, [k for k, t in enumerate(tb) if t["subj"] in keep and t["drawn"]
                                      and not t.get("block") and t["mat"] != "hair"], max(1.0, 0.012 * max(Hl, Wl)))
    far_parts = _far_limbs(lab, z, tb, subjects)
    # the trunk (bare or clothed) is lit more from the front than a limb: the light wraps round the chest and the
    # shadow is the far side's curved band plus the shapes other forms cast on it (the bust, the collar, the arm)
    trunk_ks = [k for k in body_ks if _is_trunk(tb[k])]
    lam_t, trunk_cast, trunk_occl = _trunk_light(p, lab, z, nrm, lv, tb, trunk_ks, subjects, figs, s)
    trunk_regions = {tb[k]["region"] for k in trunk_ks}
    hpx_of = {}
    for subj in subjects:
        if subj in figs:
            hj = dc.u2px(p, [figs[subj]["j2d"]["head-top"], figs[subj]["j2d"]["chin"]])
            hpx_of[subj] = float(np.linalg.norm(hj[0] - hj[1])) * s
    fold_sh, fold_lit = _fold_shadows(mp, lab, lam_s, 0.12, L2, hpx_of)
    shade_parts: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[int, int, int]]] = {}
    skin_regions: set = set()
    for k, t in enumerate(tb):
        if t["subj"] not in keep or not t["drawn"]:
            continue
        rn = t["region"]
        m = lab == k
        if not m.any():
            continue
        if k in far_parts and t["mat"] != "hair" and t["group"] != "head":
            if rn not in shade_parts:
                shade_parts[rn] = (np.zeros_like(m), np.zeros_like(m), tuple(t["rgb"]))
            shade_parts[rn][0][...] |= m            # the far leg: in shadow as one shape
            continue
        if rn not in shade_parts:
            shade_parts[rn] = (np.zeros_like(m), np.zeros_like(m),
                               hair_base(tuple(t["rgb"])) if t["mat"] == "hair" else tuple(t["rgb"]))
        if t["mat"] == "skin":
            skin_regions.add(rn)
        sm, dm, _ = shade_parts[rn]
        if t.get("block"):
            if float(np.median(lam[m])) < 0.12:
                sm |= m
            continue
        thr = 0.12                               # one terminator for skin and cloth alike: one consistent light
        if t["mat"] == "hair":
            # the hair mass's own shadow side (its normals smoothed as one mass) and the short cast shadows of the
            # locks in front; its under-layer and the ring come from _hair_underlayer / _hair_bands
            sm |= m & ((lam_hair < -0.08) | near)
        elif str(t["mat"]).startswith("prop:"):
            # a held thing (an umbrella, a sword): one tone per part, its ribs and edges do not band it
            if float(np.median(lam_s[m])) < thr:
                sm |= m
        elif t["group"].startswith("hand"):
            sm |= m & ((lam_s < -0.25) | cast | near)   # a hand's normals are flat: no half-shaded fist
        elif t["group"] == "head":
            # the face stays lit: a thin edge on its far side, the shadow under the bangs and the chin
            sm |= m & ((lam < (-0.35 if t["name"] != "head" else -0.72)) | near)
            hair_m = np.isin(lab, [j for j, u in enumerate(tb) if u["subj"] == t["subj"] and u["mat"] == "hair"])
            if t["name"] == "head" and hair_m.any():
                # the bangs cast a hard band on the forehead (down and away from the light): the shape of their
                # tips, moved down
                ys_ = np.nonzero(m)[0]
                hh = float(ys_.max() - ys_.min() + 1)
                bm = hair_m & np.isin(lab, [j for j, u in enumerate(tb) if u["subj"] == t["subj"]
                                            and str(u["name"]).startswith("bangs")])
                if not bm.any():
                    bm = hair_m
                dy, dx = 0.17 * hh, -0.05 * hh * float(np.sign(L2[0]))
                Mb = np.float32([[1, 0, dx], [0, 1, dy]])
                band = cv2.warpAffine(bm.astype(np.uint8), Mb, (Wl, Hl), flags=cv2.INTER_NEAREST) > 0
                sm |= m & band & ~bm
            if t["name"] == "neck" and hair_m.any():
                # the hair's shadow on the neck: next to the hair hanging beside or behind it
                ys_ = np.nonzero(m)[0]
                r_ = max(1, int(0.35 * (ys_.max() - ys_.min() + 1)))
                sm |= m & (cv2.dilate(hair_m.astype(np.uint8), np.ones((r_, r_), np.uint8)) > 0)
            if t["name"] == "neck":
                # the chin's shadow on the neck: a band under the jaw line, as cel faces draw it
                hk_ = [j for j, u in enumerate(tb) if u["subj"] == t["subj"] and u["name"] == "head"]
                hm_ = np.isin(lab, hk_)
                if hm_.any():
                    ys_ = np.nonzero(hm_)[0]
                    dpx = max(1, int(0.07 * (ys_.max() - ys_.min())))
                    under = np.zeros_like(hm_)
                    for k_ in range(1, dpx + 1):
                        under[k_:] |= hm_[:-k_]
                    sm |= m & under
                    dm |= m & under & occl
        elif k in trunk_ks:
            sm |= m & ((lam_t < TRUNK_THR) | cast | near | trunk_cast)
            dm |= m & (occl | trunk_occl)
        else:
            own = (lam_s < thr) & ~fold_lit[k] if k in fold_lit else (lam_s < thr)
            sm |= m & (own | cast | near)
            if not t["group"].startswith("hand"):
                dm |= m & occl
        if k in fold_sh:
            sm |= m & fold_sh[k]
    files = ["layers/shade.png", "draw/r3d/shade2d.npz", "layers/light.png"]
    from .scene3d import scene_rec
    relit = scene_rec(p) is not None
    # the painted tone over the cel shapes (soft form gradients, roots, brow, mottle): a multiply map
    cool = np.asarray(dc.lch_to_rgb(92.0, 9.0, amb), np.float32) / 255.0
    cool = np.clip(cool / max(float(cool.max()), 1e-3), 0, 1) * 0.985
    tone = _tone_map(p, mp, lab, tb, subjects, figs, lam, occl, near, tuple(float(v) for v in cool))
    step = p.begin_step(files)
    try:
        cast = None
        if relit:
            # the scene's light on the figures again, now that their colour areas are final (it follows them to
            # their outlines), and each figure's shadow cast on its place along the key light
            from .scene3d import relight
            cast = _cast_multiply(p, mp, subjects)
            lit_map = cast
            if tone is not None:
                lit_map = tone if cast is None else cast * tone
            relight(p, cast=lit_map)
        elif tone is not None:
            from .scene3d import _light_layer
            _light_layer(p)
            la = np.ones((p.H, p.W, 4), np.float32)
            la[..., :3] = tone
            p._write_layer_file("light", la)
        r_px = 0.0028 * S         # a thin limb keeps its shadow side (a wider opening erased it)
        min_a = (0.011 * S) ** 2
        for rn, (sm, dm, rgb) in shade_parts.items():
            for mm, depth in ((sm, 1.0), (dm, 1.6)):
                if not mm.any():
                    continue
                big = cv2.resize(mm.astype(np.uint8), (p.W, p.H), interpolation=cv2.INTER_LINEAR) > 0
                from .regions import clean_name
                rc = clean_name(rn)
                reg = p.region_mask(rc) if rc in p.state.get("regions", {}) else big
                fine = depth > 1.0 or rn in skin_regions or rn in trunk_regions
                big = S2.clean_shape(big, 0.55 * r_px if fine else r_px, 0.3 * min_a if fine else min_a) & reg
                if big.sum() < 6:
                    continue
                col = _block_shadow(rgb) if rn in {t["region"] for t in tb if t.get("block")} else \
                    _skin_shadow(rgb, depth, amb) if rn in skin_regions else _cel_shadow(rgb, depth, amb)
                ops.append(Fill(mask_rle=mask_to_rle(big), color=tuple(int(c) for c in col), feather=0.6))
        ops = _hair_tips(p, lab, tb, subjects, shade_parts) + ops
        ops += _hair_underlayer(p, mp, subjects)
        ops += _hair_bands(p, mp, subjects, lv)
        if cast is None:
            ops += _figure_shadows(p, mp, subjects)
        arr = p.layer("shade").copy()
        arr = _restore(p, "shade2d", arr)
        a0 = arr.copy()
        if ops:
            brush.apply_ops(arr, ops)
        _snapshot(p, "shade2d", a0, arr)
        p._write_layer_file("shade", arr)
        sd = d.setdefault("shaded2d", {})
        for s_ in list(subjects) + (["@scene"] if with_blocks else []):
            sd[s_] = scene_key(p, s_)
        ticked = workflow_draw.refresh(p)
        p.end_step(step, {"cmd": ctx.cmdline, "layer": "shade", "ops": None, "n_ops": len(ops), "bbox": None})
    except Exception:
        p.abort_step(step)
        raise
    rep = cli_draw.DReport(mutated=True)
    rep.step = step
    rep.add(f"step {step}  shade {who}: {len(ops)} cel shapes (hard edges, two tones, a third on hair; a highlight band "
            f"on the hair; shadows cast by the hair, chin, arms and skirt; the light from "
            f"{dc.light_words(d['light'].get('deg', 135))})")
    if ticked:
        rep.add(f"todo ticked: {', '.join(map(str, ticked))}")
    cli_draw._tail(ctx, rep)
    rep.summary = f"shade {len(ops)} shapes"
    return rep


TRUNK_THR = 0.05
TRUNK_NAMES = set(A2.TOPS) | {"torso", "pants", "shorts"}
# the parts that cast a contact shadow on the trunk under them (the collar, the ribbon, the neck, the hair)
_COLLAR_WORDS = ("collar", "ribbon", "tie", "scarf", "bow", "neck", "hood")


def _is_trunk(t: dict) -> bool:
    n = str(t["name"])
    return n in TRUNK_NAMES or (n.endswith("-v") and n[:-2] in A2.OUTER)


def _sample_at(a: np.ndarray, v, border) -> np.ndarray:
    """``a`` read at each pixel + ``v`` (x, y): a mask or depth moved by -v."""
    H, W = a.shape
    M = np.float32([[1, 0, -float(v[0])], [0, 1, -float(v[1])]])
    return cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=border)


def _trunk_light(p, lab, z, nrm, lv, tb, trunk_ks, subjects, figs, s):
    """The trunk's own light and shadows (lab grid): ``lam`` (a light more frontal than the limbs' raking one, on
    normals rounded like a pillow, so the shadow is a curved band along the far side that wraps under the chest and
    over the hips instead of a straight split down the middle), ``cast`` (shadows cast on the trunk: under a girl's
    bust, under the collar / ribbon / neck / hair, beside a near arm) and ``occl`` (the deep contact tone right under
    the collar and the ribbon)."""
    Hl, Wl = lab.shape
    lam_t = np.ones(lab.shape, np.float32)
    cast = np.zeros(lab.shape, bool)
    occl = np.zeros(lab.shape, bool)
    if not trunk_ks:
        return lam_t, cast, occl
    lv_t = np.array([lv[0], lv[1], 0.3], np.float64)
    lv_t /= max(1e-6, float(np.linalg.norm(lv_t)))
    nt = _inflated_normals(nrm, lab, trunk_ks, 1.1)
    lam = (nt * lv_t[None, None, :].astype(np.float32)).sum(-1)
    lam_t = _part_smoothed(lam, lab, trunk_ks, max(1.0, 0.008 * max(Hl, Wl)))
    L2 = np.array([lv[0], lv[1]], float)
    L2 = L2 / max(np.linalg.norm(L2), 1e-6)
    for subj in subjects:
        el = figs.get(subj)
        ks = [k for k in trunk_ks if tb[k]["subj"] == subj]
        if el is None or not ks:
            continue
        body, _, _ = DP._fig_state(el)
        tm = np.isin(lab, ks)
        own = [k for k, t in enumerate(tb) if t["subj"] == subj and t["drawn"]]
        zm = np.where(np.isin(lab, own), z, 1e4).astype(np.float32)
        j = {n: dc.u2px(p, [v])[0] * s for n, v in el["j2d"].items()}
        hpx = float(np.linalg.norm(j["head-top"] - j["chin"]))
        if hpx < 4:
            continue

        def caster_cast(ks_c, v, margin):
            cm = np.isin(lab, ks_c)
            if not cm.any():
                return np.zeros_like(tm)
            zc = np.where(cm, zm, 1e4).astype(np.float32)
            zs = _sample_at(zc, v, 1e4)
            return tm & (zs < z + margin)

        # the collar, the ribbon, the neck and hair in front: a shadow just under them, straight down and away
        # from the light, the deep tone right at the edge
        coll = [k for k in own if k not in ks and (any(w_ in str(tb[k]["name"]) for w_ in _COLLAR_WORDS)
                                                    or tb[k]["mat"] == "hair")]
        down = np.array([-0.35 * L2[0], 1.0])
        down = down / np.linalg.norm(down)
        for r_, tgt in ((0.07, cast), (0.025, occl)):
            for f_ in (0.5, 1.0):
                tgt |= caster_cast(coll, -down * hpx * r_ * f_, 0.03 * body.h)
        # a near arm (or hand) beside the trunk: its shadow on the trunk's side, away from the light
        arms = [k for k in own if str(tb[k]["group"]).startswith(("arm-", "hand-")) and k not in ks]
        for f_ in (0.03, 0.06, 0.09):
            cast |= caster_cast(arms, (L2 + np.array([0.0, -0.3])) * hpx * f_, 0.02 * body.h)
        S_ = 0.5 * (j["shoulder-r"] + j["shoulder-l"])
        W_ = j["spine"]
        dv = W_ - S_
        if float(np.linalg.norm(dv)) <= 2:
            continue
        d = dv / np.linalg.norm(dv)
        a = np.array([-d[1], d[0]])
        hw = max(0.5 * abs(float((j["shoulder-l"] - j["shoulder-r"]) @ a)), 0.35 * hpx)
        yy, xx = np.nonzero(tm)
        q = np.stack([xx, yy], 1).astype(float) - S_[None]
        u = (q @ a) / hw
        v = (q @ dv) / float(dv @ dv)                 # 0 at the shoulders, 1 at the waist
        side = float(np.sign(a @ L2)) or 1.0
        # the chest is rounder than the waist: the shadow side reaches further in round the ribcage and draws back
        # at the waist, so the terminator is a curve, not a plumb line
        lam_t[yy, xx] -= 0.16 * np.exp(-((v - 0.45) / 0.3) ** 2) - 0.06 * np.exp(-((v - 1.0) / 0.2) ** 2)
        # under a girl's bust: a crescent across the lower chest, rising at the sides, thickest on the shadow side
        # and tapering to nothing toward the light
        if not A2.is_male(subj, el):
            vb = 0.6 - 0.16 * u * u
            shadow_side = np.clip(0.55 - 0.6 * u * side, 0.0, 1.0)
            th = 0.17 * shadow_side * np.clip(1.0 - (u / 0.95) ** 4, 0.0, 1.0)
            sel = (np.abs(u) < 0.95) & (v >= vb) & (v <= vb + th * (1.0 - 0.5 * u * u))
            cast[yy[sel], xx[sel]] = True
    return lam_t, cast, occl


def _fold_shadows(mp: dict, lab: np.ndarray, lam_s: np.ndarray, thr: float, L2: np.ndarray,
                  hpx_of: Dict[str, float]) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """part id -> the shadow shapes of its drawn folds (lab grid): beside each fold line a thin tapered wedge on the
    side away from the light; a pleated skirt shaded pleat by pleat (each panel between two pleat lines lit or in
    shadow as one plane, so the terminator runs down a pleat edge) with a drop shadow under each pleat edge that
    widens toward the hem."""
    s = mp["s"]
    tb = mp["table"]
    out: Dict[int, np.ndarray] = {}
    lit_of: Dict[int, np.ndarray] = {}           # a pleated skirt's lit panels (the smooth terminator is not used)
    Hl, Wl = lab.shape
    by_k: Dict[int, List[Tuple[str, np.ndarray]]] = {}
    for f in mp.get("folds") or []:
        k = int(f["k"])
        if k >= len(tb) or tb[k]["subj"] not in hpx_of:
            continue
        P = np.asarray(f["pts"], float) * s
        if len(P) >= 2:
            by_k.setdefault(k, []).append((f["kind"], P))
    for k, fl in by_k.items():
        hpx = hpx_of[tb[k]["subj"]]
        m = lab == k
        if not m.any():
            continue
        acc = np.zeros((Hl, Wl), np.uint8)
        pleats = []
        for kind, P in fl:
            if kind in ("pleat", "drape") and P[-1, 1] < P[0, 1]:
                P = P[::-1]
            if kind == "pleat":
                dy = abs(P[-1, 1] - P[0, 1])
                if dy > abs(P[-1, 0] - P[0, 0]) and dy > 0.15 * hpx:
                    pleats.append(P)
            T = np.gradient(P, axis=0)
            T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-6)
            N = np.stack([-T[:, 1], T[:, 0]], 1)
            if float((N.mean(0)) @ L2) > 0:              # the side away from the light
                N = -N
            t = np.linspace(0.0, 1.0, len(P))
            if kind in ("pleat", "drape"):
                # a pleat edge or a drape fold: the cloth swings out toward the hem, the shadow widens there
                w = (0.075 if kind == "pleat" else 0.09) * hpx * np.clip(t, 0.0, 1.0) ** 1.3
            else:
                w = 0.055 * hpx * np.sin(np.pi * t) ** 0.8
            poly = np.vstack([P, (P + N * w[:, None])[::-1]])
            cv2.fillPoly(acc, [np.round(poly).astype(np.int32)], 1)
        sh = (acc > 0) & m
        if len(pleats) >= 3:
            # the panels: which pleat lines lie left of each pixel (each line extended straight past its ends)
            yy, xx = np.nonzero(m)
            cnt = np.zeros(len(yy), np.int32)
            for P in pleats:
                order = np.argsort(P[:, 1])
                py, px = P[order, 1], P[order, 0]
                a_, b_ = np.polyfit(py, px, 1)
                xl = np.where((yy >= py[0]) & (yy <= py[-1]), np.interp(yy, py, px), a_ * yy + b_)
                cnt += (xl < xx).astype(np.int32)
            dark = lam_s[yy, xx] < thr
            lit = np.zeros_like(m)
            for c in np.unique(cnt):
                sel = cnt == c
                if dark[sel].mean() > 0.5:
                    sh[yy[sel], xx[sel]] = True
                else:
                    lit[yy[sel], xx[sel]] = True
            lit_of[k] = lit & ~(acc > 0)
        out[k] = sh
    return out, lit_of


def _cel_shadow(rgb, depth: float = 1.0, amb: float = 285.0) -> Tuple[int, int, int]:
    """The cel shadow tone of cloth (or anything not skin): darker, hue turned toward the scene's ambient hue
    (blue-violet by day, deep blue at night, magenta-purple at sunset), a little more saturated; never grey. White
    takes a clear tinted shade; navy and black keep a readable deep coloured step (not black)."""
    L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
    dl = (6.0 + 0.14 * L) * depth
    if L < 38.0:
        dl = L * (0.27 if depth <= 1.0 else 0.42)
    L2 = max(4.0, L - dl)
    # the ambient tint shows on light colours; dark ones (black boots, navy) keep their own hue, not a new colour
    add = 18.0 * max(0.0, 1.0 - C / 40.0) * min(depth, 1.3) * float(np.clip((L - 22.0) / 40.0, 0.0, 1.0))
    C2 = C * (1.1 if C < 25.0 else 1.0) + add
    if C < 6.0:
        h2 = amb
    elif 0 <= h < 120 or h > 345:
        h2 = _toward(h, amb, 0.08 * depth)                    # warm cloth: toward red-purple, slowly
    else:
        h2 = _toward(h, amb, 0.3 * depth)
    return dc.lch_to_rgb(L2, C2, h2)


def _inflated_normals(nrm: np.ndarray, lab: np.ndarray, ks: List[int], w: float) -> np.ndarray:
    """The normals with each part ``k`` of ``ks`` blended with its inflated silhouette: the shape seen as a pillow
    (a blurred mask as a height field), its slope as the normal. ``w`` = the pillow's weight."""
    out = nrm.copy()
    H, W = lab.shape
    for k in ks:
        m = lab == k
        if m.sum() < 30:
            continue
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        dist = cv2.distanceTransform(np.pad(m[y0:y1, x0:x1], 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
        R = float(dist.max())
        if R < 2:
            continue
        sig = max(1.0, 0.9 * R)
        pad = int(2.5 * sig) + 2
        Y0, Y1, X0, X1 = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
        mm = m[Y0:Y1, X0:X1]
        hgt = cv2.GaussianBlur(mm.astype(np.float32), (0, 0), sig)
        gy, gx = np.gradient(hgt)
        g = 1.6 * sig
        ni = np.stack([-gx * g, -gy * g, np.ones_like(gx)], -1)
        ni /= np.maximum(np.linalg.norm(ni, axis=-1, keepdims=True), 1e-6)
        sub = out[Y0:Y1, X0:X1]
        b = sub[mm] + w * ni[mm]
        sub[mm] = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
    return out


def _part_smoothed(val: np.ndarray, lab: np.ndarray, ks: List[int], sig: float) -> np.ndarray:
    """``val`` blurred inside each part ``k`` of ``ks`` on its own (no value crosses a part's contour)."""
    out = val.copy()
    pad = int(3 * sig) + 2
    H, W = lab.shape
    for k in ks:
        m = lab == k
        if m.sum() < 4:
            continue
        ys, xs = np.nonzero(m)
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
        mm = m[y0:y1, x0:x1].astype(np.float32)
        # never wider than a third of the part's own half width: a thin limb keeps its lit and its shadow side
        R = float(cv2.distanceTransform(np.pad(m[y0:y1, x0:x1], 1).astype(np.uint8), cv2.DIST_L2, 5).max())
        sg = max(0.8, min(sig, 0.35 * R))
        num = cv2.GaussianBlur(val[y0:y1, x0:x1].astype(np.float32) * mm, (0, 0), sg)
        den = cv2.GaussianBlur(mm, (0, 0), sg)
        sub = out[y0:y1, x0:x1]
        sel = mm > 0
        sub[sel] = (num / np.maximum(den, 1e-4))[sel]
    return out


def _far_limbs(lab: np.ndarray, z: np.ndarray, tb: List[dict], subjects: List[str]) -> set:
    """Part ids of each figure's far leg (and foot): the leg clearly behind the other one is shaded as a whole, as
    an illustrator separates the two legs."""
    out: set = set()
    for subj in subjects:
        zs = {}
        ids = {}
        for side in "rl":
            ks = [k for k, t in enumerate(tb) if t["subj"] == subj and t["group"] in (f"leg-{side}", f"foot-{side}")
                  and not t.get("block")]
            m = np.isin(lab, ks)
            if m.sum() < 20:
                break
            zs[side] = float(np.median(z[m]))
            ids[side] = ks
        if len(zs) < 2:
            continue
        hm = np.isin(lab, [k for k, t in enumerate(tb) if t["subj"] == subj and t["group"] == "head"])
        if not hm.any():
            continue
        ys, xs = np.nonzero(hm)
        head = float(max(np.ptp(ys), np.ptp(xs), 1))
        far, near_ = ("r", "l") if zs["r"] > zs["l"] else ("l", "r")
        # depth in scene units; a clear step only (legs side by side stay lit alike)
        if zs[far] - zs[near_] > 0.12:
            out |= set(ids[far])
    return out


def _hair_bands(p, mp: dict, subjects: List[str], lv) -> list:
    """The anime 'angel ring': one highlight band round the head's dome, concentric with the top of the hair seen in
    the picture, about a third of the way down from the crown, shifted toward the light, its lower edge in points
    (a row of teeth, one per lock), across the cap and the bangs alike; spiky hair gets none."""
    from .draw_render import look_of
    from .ops import Fill, mask_to_rle
    out = []
    cam = DP.camera_of(p)
    lab, tb, s = mp["lab"], mp["table"], mp["s"]
    for el in DP.figures(p):
        hair = look_of(el).get("hair") or {}
        if el["subject"] not in subjects or not hair or str(hair.get("style") or "") == "spiky":
            continue
        body, J, F = DP._fig_state(el)
        rig = F3.Rig(body, J, F)
        c = rig.cr_c
        hc, zh = cam.project(c[None])
        if float(zh[0]) <= 0.1:
            continue
        # the crown in sight: the head's up vector must not point away from the camera (seen from below)
        upv = rig.Hd @ np.array([0.0, 1.0, 0.0])
        top3 = c + upv * 0.5 * rig.h
        tq, _ = cam.project(top3[None])
        if float(tq[0, 1]) > float(hc[0, 1]):
            continue                    # upside down in the picture: no ring
        hair_ids = [k for k, t in enumerate(tb) if t["subj"] == el["subject"] and t["mat"] == "hair"]
        if not hair_ids:
            continue
        hm = _smooth_up(np.isin(lab, hair_ids), p)
        cx, cy = float(hc[0, 0]), float(hc[0, 1])
        # the dome's radius from the hair itself: the top of the hair right above the head's centre
        col_ = hm[:, int(np.clip(cx, 0, p.W - 1))]
        ys_ = np.nonzero(col_[: int(np.clip(cy, 1, p.H))])[0]
        if not len(ys_):
            continue
        R = cy - float(ys_.min())
        if R < 0.018 * max(p.W, p.H):
            continue                    # a small head on the canvas: no ring (it would read as crumbs)
        ang_up = math.atan2(-(float(tq[0, 1]) - cy), float(tq[0, 0]) - cx)     # the head's up in the picture
        side = 1.0 if lv[0] > 0 else -1.0
        th = np.linspace(-1.05, 1.05, 90)
        th0 = ang_up - side * 0.22     # turned toward the light
        r_out, r_in = 0.8 * R, 0.7 * R
        n_teeth = 8
        # teeth of uneven width and depth (strokes of a brush, not a saw)
        u_ = (th + 1.05) / 2.1
        u_ = u_ + 0.035 * np.sin(u_ * 17.0)
        teeth = np.abs(np.sin(u_ * math.pi * n_teeth)) ** 1.5 * (0.6 + 0.5 * np.abs(np.sin(3.7 * np.floor(u_ * n_teeth)
                                                                                           + 1.0)))
        outer = [(cx + r_out * math.cos(th0 + t), cy - r_out * math.sin(th0 + t)) for t in th]
        inner = [(cx + (r_in - 0.09 * R * tt) * math.cos(th0 + t), cy - (r_in - 0.09 * R * tt) * math.sin(th0 + t))
                 for t, tt in zip(th, teeth)]
        # the band thins out toward its two ends (a crescent): the ring is brightest where it faces the light
        taper = np.clip(1.0 - (np.abs(th) / 1.05) ** 2, 0.0, 1.0)
        outer = [(cx + (r_in + (r_out - r_in) * (0.25 + 0.75 * tp)) * math.cos(th0 + t),
                  cy - (r_in + (r_out - r_in) * (0.25 + 0.75 * tp)) * math.sin(th0 + t)) for t, tp in zip(th, taper)]
        band = dc.poly_mask(p.H, p.W, np.array(outer + inner[::-1]))
        for gk in (2, 5):               # two narrow gaps between locks: pieces, not a headband
            tg = -1.05 + (gk + 0.5) / n_teeth * 2.1
            a0, a1 = th0 + tg - 0.05, th0 + tg + 0.05
            wedge = [(cx, cy)] + [(cx + 1.2 * R * math.cos(a_), cy - 1.2 * R * math.sin(a_))
                                  for a_ in np.linspace(a0, a1, 6)]
            band &= ~dc.poly_mask(p.H, p.W, np.array(wedge))
        band &= hm
        # the ring lies on the locks: it breaks where one lock meets the next (not across the cap's own edge)
        locks_ = [k for k in hair_ids if tb[k]["name"] != "hair-cap"]
        if locks_:
            up_ = cv2.resize(lab, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
            lk_ = np.isin(up_, locks_)
            seam = np.zeros_like(lk_)
            seam[:, 1:] |= (up_[:, 1:] != up_[:, :-1]) & lk_[:, 1:] & lk_[:, :-1]
            seam[1:, :] |= (up_[1:] != up_[:-1]) & lk_[1:] & lk_[:-1]
            rr_ = max(1, int(round(0.004 * max(p.W, p.H))))
            band &= ~(cv2.dilate(seam.astype(np.uint8), np.ones((2 * rr_ + 1, 2 * rr_ + 1), np.uint8)) > 0)
        face = _smooth_up(np.isin(lab, [k for k, t in enumerate(tb) if t["subj"] == el["subject"]
                                        and t["group"] == "head"]), p)
        band &= ~face
        nlab, cl, st, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), 8)
        band = np.isin(cl, [i for i in range(1, nlab) if st[i, cv2.CC_STAT_AREA] >= (0.006 * max(p.W, p.H)) ** 2])
        if band.sum() < 10:
            continue
        hairc = hair_base(tuple(next(t["rgb"] for t in tb if t["subj"] == el["subject"] and t["mat"] == "hair")))
        ring = dc.light_of(hairc, 1.0)
        if dc.lum(hairc) < 40:          # dark hair: the hair's own hue, clearly lighter, a touch cool (not grey)
            L, C, h = dc.rgb_to_lch(hairc)
            ring = dc.lch_to_rgb(min(62.0, L + 20.0), C + 3.0, _toward(h, 265.0, 0.25) if C > 3 else 265.0)
        out.append(Fill(mask_rle=mask_to_rle(band), color=ring, feather=0.6))
    return out


def _desliver(lab: np.ndarray, tb: List[dict]) -> np.ndarray:
    """The label map without slivers: one or two pixel strips of a large part showing between two others (a shirt
    hem between a blazer and trousers) take the label of the part round them, so no white line or stray shadow
    shows on a uniform. Thin parts of their own (a ribbon, a strand, a finger) are kept."""
    out = lab.copy()
    sl = np.zeros(lab.shape, bool)
    ker = np.ones((3, 3), np.uint8)
    small = (0.03 * max(lab.shape)) ** 2
    for k, t in enumerate(tb):
        if t.get("block") or t["mat"] == "hair" or t["group"] in ("head", "face")                 or str(t["group"]).startswith("hand"):
            continue
        m = lab == k
        n = int(m.sum())
        if n < 60:
            continue
        rest = m
        if t["mat"] != "skin":
            op = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ker) > 0
            if op.sum() >= 0.5 * n:     # (a thin part of its own is kept whole)
                sl |= m & ~op
                rest = op
        # small pieces cut off from the part's main body (a shirt tail or the bare torso peeking between a blazer
        # hem and trousers): they read as holes in the clothes
        nc, cl, st, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), 8)
        if nc > 2:
            areas = st[1:, cv2.CC_STAT_AREA]
            big = float(areas.max())
            for i, a_ in enumerate(areas, 1):
                if a_ < 0.25 * big and a_ < small:
                    sl |= cl == i
        # an inner layer (a shirt, the bare torso) showing in small pieces walled in by the outer clothes (a blazer
        # hem and trousers): a hole in the uniform, not a garment; where it meets the skin (a collar's V) it stays
        if t["mat"] in ("shirt", "blouse", "sailor") or t.get("name") == "torso":
            for i in range(1, nc):
                pc = cl == i
                if st[i, cv2.CC_STAT_AREA] >= 0.25 * small:
                    # a long thin strip of it (a shirt line between the blazer hem and the trousers) reads as a
                    # white scratch on the uniform whatever its length
                    x_, y_, w_, h_ = st[i, :4]
                    sub_ = pc[y_:y_ + h_, x_:x_ + w_].astype(np.uint8)
                    if float(cv2.distanceTransform(np.pad(sub_, 1), cv2.DIST_L2, 3).max()) > 2.5:
                        continue
                ring = (cv2.dilate(pc.astype(np.uint8), ker, iterations=2) > 0) & ~pc
                nb = lab[ring]
                if not len(nb):
                    continue
                cloth = np.array([j >= 0 and j != k and tb[j]["subj"] == t["subj"] and tb[j]["mat"] not in
                                  ("skin", "hair", t["mat"]) and tb[j]["group"] != "head" for j in nb])
                if cloth.mean() > 0.8:
                    sl |= pc
    if not sl.any():
        return out
    _, (iy, ix) = ndi.distance_transform_edt(sl, return_indices=True)
    rep = lab[iy, ix]
    ok = sl & (rep >= 0)
    out[ok] = rep[ok]
    return out


def _hair_pockets(arr: np.ndarray, up: np.ndarray, tb: List[dict]) -> None:
    """Gaps the line art closes between hair and the body (a twintail beside the back) are background, not an
    area of their own: ``flat auto`` gives such a pocket a colour of its guess (skin); give it the colour of the
    background round it."""
    H, W = up.shape
    hair_ids = [k for k, t in enumerate(tb) if t["mat"] == "hair"]
    if not hair_ids:
        return
    empty = (up < 0).astype(np.uint8)
    n, cl, st, _ = cv2.connectedComponentsWithStats(empty, 4)
    border = set(np.unique(np.concatenate([cl[0], cl[-1], cl[:, 0], cl[:, -1]])).tolist())
    outside = np.isin(cl, [i for i in border if i > 0])
    near_hair = cv2.dilate(np.isin(up, hair_ids).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for i in range(1, n):
        if i in border or st[i, cv2.CC_STAT_AREA] > 0.03 * H * W:
            continue
        pk = cl == i
        if not (pk & near_hair).any():
            continue
        x, y, w, h = st[i, :4]
        g = int(0.15 * max(w, h)) + 4
        win = (slice(max(0, y - g), min(H, y + h + g)), slice(max(0, x - g), min(W, x + w + g)))
        ref = outside[win] & (arr[win][..., 3] > 0.5)
        if ref.sum() < 10:
            continue
        arr[pk, :3] = np.median(arr[win][ref][:, :3], 0)


def _smooth_up(m_low: np.ndarray, p) -> np.ndarray:
    """A label-map mask at canvas size with smooth edges (no stair steps of the low-res map)."""
    f = cv2.resize(m_low.astype(np.float32), (p.W, p.H), interpolation=cv2.INTER_LINEAR)
    k = max(1, int(round(0.002 * max(p.W, p.H)))) * 2 + 1
    return cv2.GaussianBlur(f, (k, k), 0) > 0.5


# ============================================================================================ painted tone

def _hair_tips(p, lab: np.ndarray, tb: List[dict], subjects: List[str], shade_parts: dict) -> list:
    """The lit hair lighter toward its tips: a soft gradient (from the hair's own colour halfway down the mass to a
    lighter, warmer tone at the ends), laid at part opacity under the cel shadow, so the shadow shapes stay crisp
    and the shade layer stays a shadow layer (its alpha under one half)."""
    from .ops import Fill, mask_to_rle
    out = []
    for rn, (sm, _dm, rgb) in shade_parts.items():
        ks = [k for k, t in enumerate(tb) if t["region"] == rn and t["mat"] == "hair" and t["subj"] in subjects
              and t["drawn"]]
        if not ks:
            continue
        m = np.isin(lab, ks)
        if m.sum() < 200:
            continue
        ys, xs = np.nonzero(m)
        y0, y1 = float(ys.min()), float(ys.max())
        if y1 - y0 < 8:
            continue
        lit = _smooth_up(m & ~sm, p)
        if lit.sum() < 50:
            continue
        s = p.H / float(lab.shape[0])
        cx = float(xs.mean()) * s
        L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
        tip = dc.lch_to_rgb(min(96.0, L + 9.0 + 0.1 * (100 - L)), C * 1.1 + 3.0, _toward(h, 70.0, 0.15))
        out.append(Fill(mask_rle=mask_to_rle(lit), color=tuple(int(v) for v in rgb), color2=tuple(int(v) for v in tip),
                        p0=(cx, (y0 + 0.45 * (y1 - y0)) * s), p1=(cx, y1 * s), opacity=0.45, feather=0.6))
    return out


def _smooth01(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tone_map(p, mp: dict, lab: np.ndarray, tb: List[dict], subjects: List[str], figs: dict, lam: np.ndarray,
              occl: np.ndarray, near: np.ndarray, skin_cool) -> Optional[np.ndarray]:
    """The painted tone of the figures over their cel shapes, as a multiply map [H,W,3] for the light layer (under
    the line art, so the lines stay clean): what a key visual lays over base + cel shadow with soft brushes.

    - a soft form gradient inside each part, darker toward its terminator (the lit side turns, it is not flat);
    - top-lit: each figure a little darker toward its feet, each cloth area darker toward its hem;
    - hair darker at the roots (the crown and under the bangs) and clear toward the tips;
    - skin cooler toward its shadow side (warm in the light, cool in the turn);
    - the face: a soft shade under the hairline (the brow in shade, the cheeks lit), a soft shade under the chin;
    - soft occlusion where one form presses on another (a hem on the thighs, an arm on the side);
    - a very faint painted mottle on large areas, so no area reads as a vector fill.
    None when nothing is drawn."""
    # the tone is smooth: worked at about 1000 px (a large label map is read every few pixels)
    st = max(1, int(np.ceil(max(lab.shape) / 1100.0)))
    lab, lam, occl, near = lab[::st, ::st], lam[::st, ::st], occl[::st, ::st], near[::st, ::st]
    s_lab = mp["s"] / st
    Hl, Wl = lab.shape
    S = float(max(Hl, Wl))
    out = np.ones((Hl, Wl, 3), np.float32)
    figm = np.zeros((Hl, Wl), bool)
    # the plan light (not the raking one the cel cut uses), smoothed as one form: a front-facing plane is lit
    lam_soft = cv2.GaussianBlur(lam.astype(np.float32), (0, 0), max(1.0, 0.01 * S))
    form = _smooth01(lam_soft, -0.12, 0.4)         # 1 on the lit core: the light stays clean, the turn darkens
    yy = np.arange(Hl, dtype=np.float32)[:, None]
    for subj in subjects:
        el = figs.get(subj)
        if el is None:
            continue
        ks = [k for k, t in enumerate(tb) if t["subj"] == subj and t["drawn"] and not t.get("block")]
        if not ks:
            continue
        fm = np.isin(lab, ks)
        if fm.sum() < 50:
            continue
        figm |= fm
        ys, _ = np.nonzero(fm)
        fy0, fy1 = float(ys.min()), float(ys.max()) + 1.0
        hj = dc.u2px(p, [el["j2d"]["head-top"], el["j2d"]["chin"]])
        hpx = max(4.0, float(np.linalg.norm(hj[0] - hj[1])) * s_lab)
        # the whole figure: top-lit, a little darker toward the feet (over at least two head heights)
        tf = np.clip((yy - fy0) / max(fy1 - fy0, 2.0 * hpx), 0, 1)
        g = np.broadcast_to(1.0 - TONE["figure"] * tf, (Hl, Wl)).astype(np.float32).copy()
        # the face turns as one egg: its light smoothed over a fifth of the head (no ring round the nose)
        head_g = np.isin(lab, [k for k in ks if tb[k]["group"] == "head"])
        form_f = form
        if head_g.any():
            lf = cv2.GaussianBlur(lam.astype(np.float32), (0, 0), max(1.0, 0.2 * hpx))
            form_f = np.where(head_g, _smooth01(lf, -0.12, 0.4), form)
        g_form = 1.0 - TONE["form"] * (1.0 - form_f)
        by_region: Dict[Tuple[str, str], List[int]] = {}
        for k in ks:
            by_region.setdefault((tb[k]["region"], str(tb[k]["mat"])), []).append(k)
        hair_m = np.zeros((Hl, Wl), bool)
        light_m = np.zeros((Hl, Wl), bool)          # white and pale cloth: its lights stay near white
        for (rn, mat), rks in by_region.items():
            m = np.isin(lab, rks)
            if not m.any():
                continue
            ry, _ = np.nonzero(m)
            y0, y1 = float(ry.min()), float(ry.max()) + 1.0
            if mat == "hair":
                hair_m |= m
                # the roots: the top of the mass in a soft shade, clear by about a head height down
                tr = np.clip((yy - y0) / max(0.9 * hpx, 1.0), 0, 1)
                gr = (1.0 - TONE["roots"] * (1.0 - _smooth01(tr, 0.0, 1.0))) * (1.0 - 0.7 * TONE["form"] * (1.0 - form))
                g = np.where(m, g * gr, g)
            elif mat == "skin":
                g = np.where(m, g * g_form, g)
                # warm in the light, cool in the turn: the skin's far side leans to the ambient
                u = ((1.0 - np.clip((form_f + 0.25) / 1.0, 0, 1)) * m)[..., None]
                c = np.asarray(skin_cool, np.float32)[None, None, :]
                out *= 1.0 - u * (1.0 - c)
            else:
                # cloth (and shoes): darker toward the hem, and the form gradient
                t = np.clip((yy - y0) / max(y1 - y0, 1.0), 0, 1)
                gc = 1.0 - TONE["hem"] * _smooth01(t, 0.15, 1.0)
                g = np.where(m, g * gc * g_form, g)
                if dc.rgb_to_lch(tuple(int(v) for v in tb[rks[0]]["rgb"][:3]))[0] > 82.0:
                    light_m |= m
        # the face: the brow under the hair in a soft shade, the cheeks lit; a soft shade under the chin on the neck
        head = np.isin(lab, [k for k in ks if tb[k]["name"] == "head"])
        if head.any() and hair_m.any():
            hb = cv2.GaussianBlur(hair_m.astype(np.float32), (0, 0), max(1.0, 0.09 * hpx))
            M = np.float32([[1, 0, 0], [0, 1, 0.05 * hpx]])        # it falls down from the hair (light above)
            hb = cv2.warpAffine(hb, M, (Wl, Hl), flags=cv2.INTER_LINEAR, borderValue=0)
            g = np.where(head, g * (1.0 - TONE["brow"] * np.clip(hb * 1.6, 0, 1)), g)
        neck = np.isin(lab, [k for k in ks if tb[k]["name"] == "neck"])
        if neck.any() and head.any():
            hb = cv2.GaussianBlur(head.astype(np.float32), (0, 0), max(1.0, 0.06 * hpx))
            g = np.where(neck, g * (1.0 - TONE["chin"] * np.clip(hb * 1.8, 0, 1)), g)
        # soft occlusion round the contact shadows (the hard second tone sits inside it)
        # (not on the face: its small forms would ring the nose and the eyes)
        face = np.isin(lab, [k for k in ks if tb[k]["group"] == "head" and tb[k]["name"] != "neck"])
        oc = cv2.GaussianBlur(((occl | near) & fm & ~face).astype(np.float32), (0, 0), max(1.0, 0.04 * hpx))
        g = g * (1.0 - TONE["occl"] * np.clip(oc * 1.5, 0, 1))
        g = np.where(light_m, 1.0 - 0.45 * (1.0 - g), g)
        out *= np.where(fm, g, 1.0)[..., None]
    if not figm.any():
        return None
    # a faint painted mottle (brush-sized, then a finer tooth), fixed per picture
    rng = np.random.default_rng(int(hashlib.md5(",".join(sorted(subjects)).encode()).hexdigest()[:8], 16))
    n1 = cv2.GaussianBlur(rng.standard_normal((Hl, Wl)).astype(np.float32), (0, 0), max(1.0, 0.003 * S))
    n1 /= max(float(n1.std()), 1e-6)
    n2 = cv2.GaussianBlur(rng.standard_normal((Hl, Wl)).astype(np.float32), (0, 0), max(0.7, 0.0012 * S))
    n2 /= max(float(n2.std()), 1e-6)
    # (a multiply map cannot lighten: the tooth's light half is cut, so whites lose almost nothing)
    mott = np.clip(1.0 + TONE["grain"] * np.clip(n2, -2.5, 2.5) - TONE["mottle"] * (n1 + 1.5), 0.9, 1.0)
    out *= np.where(figm, mott, 1.0)[..., None]
    out = np.clip(out, 0.0, 1.0)
    # to the canvas, inside the drawn areas only (the line art covers their edges; a tone laid past them would
    # bleed into the background under a blur)
    W, H = p.W, p.H
    big = cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)
    inside = cv2.resize(figm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    big = np.where(inside[..., None], big, 1.0)
    ef = p.root / "draw" / "r3d" / "eyes.npz"
    if ef.exists():
        # the eye whites and catch-lights stay clean
        ez = np.load(ef)
        em = np.unpackbits(ez["m"])[:int(np.prod(ez["shape"]))].reshape(tuple(ez["shape"])).astype(bool)
        if em.shape == (H, W):
            big[em] = 1.0
    return np.clip(big, 0.0, 1.0).astype(np.float32)


# the painted tone's strengths (multiply, 0 = none): the figure's top-to-feet falloff, the form gradient on the
# lit side, a cloth area's hem, the hair's roots, the brow under the hair, under the chin, soft occlusion, mottle
TONE = {"figure": 0.03, "form": 0.07, "hem": 0.05, "roots": 0.1, "brow": 0.08, "chin": 0.08, "occl": 0.07,
        "mottle": 0.002, "grain": 0.012}


def _hair_underlayer(p, mp: dict, subjects: List[str]) -> list:
    """The hair's cel shadow as flat shapes: the under-layer (hair behind the head, neck and shoulders) in the shadow
    tone, the bangs and the top mass left lit; drawn before the crown highlight."""
    from .draw_render import look_of
    from .ops import Fill, mask_to_rle
    out = []
    cam = DP.camera_of(p)
    lab, tb, zmap = mp["lab"], mp["table"], mp.get("z")
    if zmap is None:
        return out
    for el in DP.figures(p):
        if el["subject"] not in subjects or not (look_of(el).get("hair") or {}):
            continue
        body, J, F = DP._fig_state(el)
        rig = F3.Rig(body, J, F)
        _, zc = cam.project(rig.cr_c[None])
        hair_ids = [k for k, t in enumerate(tb) if t["subj"] == el["subject"] and t["mat"] == "hair"
                    and not str(t["name"]).startswith("bangs")]
        if not hair_ids:
            continue
        under = np.isin(lab, hair_ids) & (zmap > float(zc[0]) + 0.12 * rig.h)
        if under.sum() < 4:
            continue
        m = _smooth_up(under, p) & _smooth_up(np.isin(lab, hair_ids), p)
        m = S2.clean_shape(m, 0.004 * max(p.W, p.H), (0.01 * max(p.W, p.H)) ** 2)
        if m.sum() < 10:
            continue
        hairc = hair_base(tuple(next(t["rgb"] for t in tb if t["subj"] == el["subject"] and t["mat"] == "hair")))
        # the under-layer: the hair's shadow tone toward the scene's ambient, a step deeper; dark hair stays a
        # deep coloured tone (never a black hole under the hair)
        col = _cel_shadow(hairc, 1.25, ambient_hue(p))
        if dc.lum(hairc) < 40:
            L, C, h = dc.rgb_to_lch(hairc)
            col = dc.lch_to_rgb(max(8.0, L * 0.68), C + 6.0, _toward(h, ambient_hue(p), 0.35) if C > 3
                                else ambient_hue(p))
        out.append(Fill(mask_rle=mask_to_rle(m), color=tuple(int(c) for c in col), feather=0.6))
    return out


def _ground_shadow_colour(rgb) -> Tuple[int, int, int]:
    """A contact shadow on the ground: the ground's own colour darkened and a little desaturated, leaning toward the
    cool ambient tone (never a warmer, redder blob)."""
    L, C, h = dc.rgb_to_lch(tuple(int(v) for v in rgb))
    base = np.asarray(dc.lch_to_rgb(max(6.0, L * 0.7), C * 0.6, h), float)
    cool = np.array([72.0, 82.0, 108.0])
    return tuple(int(round(v)) for v in base * 0.8 + cool * 0.2)


# the cast shadow's multiply tones (shadow, contact) by the time of day: cool by day, violet at sunset, deep blue
# under a lamp at night
CAST_TONES = {"day": ((0.58, 0.59, 0.72), (0.44, 0.44, 0.55)), "sunset": ((0.64, 0.58, 0.76), (0.42, 0.38, 0.54)),
              "night": ((0.50, 0.52, 0.64), (0.34, 0.35, 0.46))}


def _cast_multiply(p, mp: dict, subjects: List[str]) -> Optional[np.ndarray]:
    """Every figure's shadow on the scene, as a multiply map [H,W,3] for the light layer: the figure's own shape
    projected along the key light (the sun, the window, or the nearest lamp) onto the floor, the walls, the
    furniture and the blocks; darkest and sharpest where the figure touches the surface, plus a small occlusion
    shadow under each planted shoe. None when nothing is cast."""
    from . import envlight as EL
    try:
        sh = EL.figure_shadow_masks(p, mp, subjects)
    except Exception:  # noqa: BLE001 - a shadow never stops the shading
        sh = None
    S = float(max(p.W, p.H))
    sl = scene_light(p) or {}
    tone, con = CAST_TONES.get(str(sl.get("time") or "day"), CAST_TONES["day"])
    mask = np.zeros((p.H, p.W), bool)
    gap = np.full((p.H, p.W), np.inf, np.float32)
    wgt = None
    if sh is not None:
        mask = cv2.resize(sh["mask"].astype(np.float32), (p.W, p.H), interpolation=cv2.INTER_LINEAR) > 0.5
        g = np.where(np.isfinite(sh["gap"]), sh["gap"], 50.0).astype(np.float32)
        gap = cv2.resize(g, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
        wgt = cv2.resize(sh["weight"], (p.W, p.H), interpolation=cv2.INTER_LINEAR)
    # the contact under each planted shoe: a tight dark sliver along the sole's bottom edge
    lab, tb = mp["lab"], mp["table"]
    up = cv2.resize(lab, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    figure_px = (up >= 0) & ~np.isin(up, [k for k, t in enumerate(tb) if t.get("block")])
    for el in DP.figures(p):
        if el["subject"] not in subjects:
            continue
        J = {k: np.asarray(v, float) for k, v in el["j3d"].items()}
        for s_ in "rl":
            if min(J[f"heel-{s_}"][1], J[f"foot-{s_}"][1]) > 0.04:
                continue
            ks_ = [k_ for k_, t_ in enumerate(tb) if t_["subj"] == el["subject"] and
                   t_["name"] in (f"foot-{s_}", f"sole-{s_}")]
            fm = np.isin(up, ks_) if ks_ else None
            if fm is None or fm.sum() < 12:
                continue
            ys, xs = np.nonzero(fm)
            y1 = int(ys.max())
            fh = max(2, int(ys.max() - ys.min()))
            low = ys >= y1 - 0.3 * fh
            xa, xb = float(xs[low].min()), float(xs[low].max())
            rxf = 0.5 * (xb - xa) + 0.08 * fh
            ryf = max(2.0, 0.16 * rxf)
            mf = np.zeros((p.H, p.W), np.uint8)
            cv2.ellipse(mf, (int(round(0.5 * (xa + xb))), int(round(y1 + 0.1 * ryf))), (int(round(rxf)),
                        int(round(ryf))), 0, 0, 360, 1, -1)
            c_ = mf > 0
            if sh is not None and np.linalg.norm(sh.get("dir", np.zeros(2))) > 1e-6:
                # the sole's footprint swept a few centimetres along the shadow: the cast shadow starts at the shoe
                v = np.asarray(sh["dir"], float) * 0.22
                sole = np.zeros((p.H, p.W), np.uint8)
                sole[ys[low], xs[low]] = 1
                sole = cv2.dilate(sole, np.ones((5, 5), np.uint8))
                for t_ in np.linspace(0.0, 1.0, 12):
                    M_ = np.float32([[1, 0, v[0] * t_], [0, 1, v[1] * t_ + 0.04 * fh]])
                    c_ |= cv2.warpAffine(sole, M_, (p.W, p.H), flags=cv2.INTER_NEAREST) > 0
            mask |= c_
            gap[c_] = 0.0
            if wgt is not None:
                wgt[c_] = 1.0
    # never over a figure as painted (its fills and lines); the label map's margin round it takes the shadow
    painted = np.zeros((p.H, p.W), bool)
    for ln_, thr_ in (("flat", 0.5), ("line", 0.1), ("paint", 0.5)):
        try:
            l_ = p.layer(ln_, create=False)
        except Exception:  # noqa: BLE001
            l_ = None
        if l_ is not None:
            painted |= l_[..., 3] > thr_
    painted &= cv2.dilate(figure_px.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    painted = painted | (figure_px & ~painted & (cv2.erode(figure_px.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0))
    mask &= ~painted
    if not mask.any():
        return None
    from . import envlight as EL2
    return EL2.shadow_multiply(mask, gap, S, tone, con, wgt)


def _figure_shadows(p, mp: dict, subjects: List[str]) -> list:
    """One compact contact shadow on the ground under each figure: a dark core ellipse round the feet with a soft
    edge, about as wide as the shoulders, a little off toward the side away from the light. A figure off the
    ground (a jump) gets a detached shadow on the ground below it, smaller and lighter the higher it is. With
    blocks the shadow lies on them; with no blocks it lies on the ground behind the figure (never over a figure)."""
    from .draw_render import _block_shadow
    from .ops import Fill, mask_to_rle
    from .render3d import light_world
    lab, tb = mp["lab"], mp["table"]
    block_ids = [k for k, t in enumerate(tb) if t.get("block")]
    from .scene3d import floor_mask
    sfl = floor_mask(p)                     # the floor of a scene kit (pixelcanvas scene) takes shadows too
    cam = DP.camera_of(p)
    L = light_world(cam, dc.light_vec(dc.dstate(p)))
    off = np.array([-L[0], 0.0, -L[2]])
    off = off / max(1e-6, float(np.linalg.norm(off))) if np.linalg.norm(off) > 1e-3 else np.zeros(3)
    up = cv2.resize(lab, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    figure_px = (up >= 0) & ~np.isin(up, block_ids)
    blocks = np.isin(up, block_ids) if block_ids else None
    if sfl is not None:
        # a scene kit's floor is the ground (with any blocks on it)
        blocks = (sfl[0] if blocks is None else (blocks | sfl[0])) & ~figure_px
    try:
        flat = p.layer("flat", create=False)
    except Exception:  # noqa: BLE001
        flat = None
    out = []
    for el in DP.figures(p):
        if el["subject"] not in subjects:
            continue
        J = {k: np.asarray(v, float) for k, v in el["j3d"].items()}
        feet = [J[f"heel-{s_}"] for s_ in "rl"] + [J[f"foot-{s_}"] for s_ in "rl"]
        lift = max(0.0, min(f[1] for f in feet))
        if block_ids and lift > 0.15:
            continue                    # sitting or standing on a block: no shadow on the floor far below
        if lift > 4.0:
            continue
        fc = np.mean([[f[0], 0.0, f[2]] for f in feet], 0)
        shoulders = float(np.linalg.norm((J["shoulder-r"] - J["shoulder-l"])[[0, 2]]))
        shoulders = max(shoulders, 0.12 * float(J["head-top"][1] - min(f[1] for f in feet)))
        sc_ = 1.0 / (1.0 + 2.0 * lift)
        spread = float(np.ptp([f[0] for f in feet])) * (0.4 if lift > 0.05 else 1.0)
        rx = max(0.6 * shoulders, 0.5 * spread + 0.08) * sc_
        rz = (0.26 * shoulders if lift > 0.05 else max(0.26 * shoulders, 0.5 * float(np.ptp([f[2] for f in feet]))
                                                              + 0.05)) * sc_
        if lift > 0.05:
            rx = 0.6 * shoulders * sc_
        # compact: a stride or a kneel never spreads it past the shoulders' width
        rx = min(rx, 1.0 * shoulders * sc_)
        rz = min(rz, 0.45 * shoulders * sc_)
        if lift > 0.05:
            fc = np.array([J["pelvis"][0] if "pelvis" in J else fc[0], 0.0, J["pelvis"][2] if "pelvis" in J
                           else fc[2]]) * 0.5 + fc * 0.5
        c = fc + off * 0.12 * rx
        ang = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ring = np.stack([c[0] + rx * np.cos(ang), np.zeros_like(ang), c[2] + rz * np.sin(ang)], 1)
        low = [J[k_] for k_ in ("head", "neck", "pelvis", "knee-r", "knee-l", "ankle-r", "ankle-l", "elbow-r",
                                 "elbow-l", "hand-r", "hand-l") if k_ in J and J[k_][1] < 0.4]
        if lift <= 0.05 and "pelvis" in J and J["pelvis"][1] < 0.4 and len(low) >= 4:
            # lying or sitting on the ground: the shadow runs under the whole body that rests there, not the feet
            P2 = np.array([[v[0], v[2]] for v in low])
            cen = P2.mean(0)
            _, _, Vt = np.linalg.svd(P2 - cen)
            a1, a2 = Vt[0], Vt[1]
            ra = float(np.ptp((P2 - cen) @ a1)) / 2 + 0.14
            rb = max(0.14, float(np.ptp((P2 - cen) @ a2)) / 2 + 0.08)
            cen = cen + off[[0, 2]] * 0.04
            ring = np.stack([cen[0] + ra * np.cos(ang) * a1[0] + rb * np.sin(ang) * a2[0], np.zeros_like(ang),
                             cen[1] + ra * np.cos(ang) * a1[1] + rb * np.sin(ang) * a2[1]], 1)
        q, z = cam.project(ring)
        if (z <= 0.1).any():
            continue
        m = np.zeros((p.H, p.W), np.uint8)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
        ell = m > 0
        ground = blocks if blocks is not None else ~figure_px
        sh = ell & ground
        if sh.sum() < 10:
            continue
        cx, cy = np.round(q.mean(0)).astype(int)
        if ground is blocks:
            k0 = up[int(np.clip(cy, 0, p.H - 1)), int(np.clip(cx, 0, p.W - 1))]
            if k0 >= 0 and tb[k0].get("block"):
                base = tuple(tb[k0]["rgb"])
            elif sfl is not None:
                base = tuple(int(v) for v in sfl[1](cx, cy))
            else:
                base = tuple(tb[block_ids[0]]["rgb"])
            col = _ground_shadow_colour(base)
        else:
            if flat is not None and (flat[..., 3][sh] > 0.5).any():
                base = tuple(int(v) for v in np.median(flat[..., :3][sh & (flat[..., 3] > 0.5)], 0) * 255)
            else:
                base = (225, 220, 205)
            col = _ground_shadow_colour(base)
        ry_px = max(2.0, float(np.ptp(q[:, 1])) / 2.0)
        op = float(np.clip(1.0 - 0.45 * lift, 0.45, 1.0))
        # one calm flat shape, a little soft at its rim (the anime contact shadow)
        out.append(Fill(mask_rle=mask_to_rle(sh), color=col, feather=max(1.2, 0.12 * ry_px), opacity=0.6 * op))
        # each foot planted on the ground: a tight darker shadow under the drawn shoe (where the weight sits), as
        # wide as the shoe's lowest part, hugging its bottom edge
        for s_ in "rl":
            if min(J[f"heel-{s_}"][1], J[f"foot-{s_}"][1]) > 0.04:
                continue
            ks_ = [k_ for k_, t_ in enumerate(tb) if t_["subj"] == el["subject"] and
                   t_["name"] in (f"foot-{s_}", f"sole-{s_}")]
            fm = np.isin(up, ks_) if ks_ else None
            if fm is None or fm.sum() < 12:
                continue
            ys, xs = np.nonzero(fm)
            y1 = int(ys.max())
            fh = max(2, int(ys.max() - ys.min()))
            low = ys >= y1 - 0.3 * fh
            xa, xb = float(xs[low].min()), float(xs[low].max())
            rxf = 0.5 * (xb - xa) + 0.12 * fh
            ryf = max(2.0, 0.22 * rxf)
            cxf = 0.5 * (xa + xb) + float(np.sign(off[0])) * 0.1 * rxf
            mf = np.zeros((p.H, p.W), np.uint8)
            cv2.ellipse(mf, (int(round(cxf)), int(round(y1 - 0.25 * ryf))), (int(round(rxf)), int(round(ryf))), 0, 0,
                        360, 1, -1)
            shf = (mf > 0) & ground
            if shf.sum() < 6:
                continue
            out.append(Fill(mask_rle=mask_to_rle(shf), color=_ground_shadow_colour(col), feather=max(1.0, 0.3 * ryf),
                            opacity=0.55))
    return out


def flat_drawn(ctx, rep) -> None:
    """After ``flat auto``: every part drawn over the guide takes its flat colour on exactly its shape (the areas
    the line art encloses can run into each other where a joint has no line)."""
    from . import brush
    from .draw_render import _restore, _snapshot
    from .ops import Fill, mask_to_rle
    from .regions import clean_name
    p = ctx.project
    mp = load_maps(p)
    if mp is None:
        return
    lab, tb = mp["lab"], mp["table"]
    lab = _desliver(lab, tb)
    keep = set(drawn(p))
    keep |= {"@" + b["name"] for b in DP.blocks_rec(p)} if "@scene" in keep else set()
    up = cv2.resize(lab, (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    by_reg: Dict[str, List[int]] = {}
    for k, t in enumerate(tb):
        if t["subj"] in keep and t["drawn"]:
            by_reg.setdefault(t["region"], []).append(k)
    ops = []
    masks = {}
    # blocks first, then the figures (a figure's colours win on its own shapes)
    for rn, ks in sorted(by_reg.items(), key=lambda kv: 0 if tb[kv[1][0]].get("block") else 1):
        m = np.isin(up, ks)
        if m.sum() < 4:
            continue
        rgb = tuple(tb[ks[0]]["rgb"])
        try:
            from .draw_plan import swatch
            rgb = swatch(p, clean_name(rn))
        except Exception:  # noqa: BLE001
            pass
        if tb[ks[0]]["mat"] == "hair":
            rgb = hair_base(rgb)
        ops.append(Fill(mask_rle=mask_to_rle(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0),
                        color=tuple(int(c) for c in rgb), feather=0.8))
        masks[clean_name(rn)] = m
    if not ops:
        return
    files = ["layers/flat.png", "draw/r3d/flat2d.npz"] + [f"regions/{n}.png" for n in set(masks) |
                                                           set(p.state.get("regions", {}))]
    step = p.begin_step(list(dict.fromkeys(files)))
    try:
        arr = p.layer("flat").copy()
        arr = _restore(p, "flat2d", arr)
        a0 = arr.copy()
        brush.apply_ops(arr, ops)
        for fm in far_limb_masks(mp, keep, p.W, p.H):      # the far limb of a same-colour pair: one step darker
            arr[fm, :3] *= 0.84
        _hair_pockets(arr, up, tb)
        _snapshot(p, "flat2d", a0, arr)
        p._write_layer_file("flat", arr)
        allm = np.zeros((p.H, p.W), bool)
        for rn, m in masks.items():
            allm |= m
        for rn, m in masks.items():
            p.save_region_mask(rn, m)
            info = p.state["regions"].setdefault(rn, {"focus": 1})
            info.update({"box": list(coords.px_box_to_units(coords.mask_bbox_px(m), p.W, p.H)),
                         "area": round(float(m.mean()), 4), "how": "2D over the 3D guide"})
        # areas outside the drawing keep theirs, minus the drawn shapes
        for rn in list(p.state.get("regions", {})):
            if rn in masks:
                continue
            try:
                om = p.region_mask(rn)
            except Exception:  # noqa: BLE001
                continue
            if (om & allm).any():
                nm = om & ~allm
                p.save_region_mask(rn, nm)
                p.state["regions"][rn]["area"] = round(float(nm.mean()), 4)
        from . import workflow_draw
        workflow_draw.refresh(p)
        p.end_step(step, {"cmd": ctx.cmdline + " (the drawn shapes)", "layer": "flat", "ops": None,
                          "n_ops": len(ops), "bbox": None})
    except Exception:
        p.abort_step(step)
        raise
    rep.add(f"step {step}: {len(ops)} drawn parts took their flat colour on exactly their shapes "
            f"({', '.join(sorted(masks))[:300]})")


def wrap_flat(orig):
    def run(ctx, args):
        rep = orig(ctx, args)
        sub = str(args[0]).lower() if args else ""
        if sub in ("auto", "refresh") and drawn(ctx.project) and getattr(rep, "mutated", True):
            flat_drawn(ctx, rep)
        return rep
    return run


def wrap_shade(orig):
    """``shade <who>|all`` on figures drawn over the 3D guide: cel shapes; anything else: the shade tool."""
    def run(ctx, args):
        p = ctx.project
        first = str(args[0]).lower() if args else ""
        dd = drawn(p)
        figs = [el["subject"] for el in DP.figures(p)]
        if dd and (first in ("all", "scene") or (first in figs and first in dd)):
            return do_cel_shade(ctx, first)
        return orig(ctx, args)
    return run


COMMANDS = {"draw": cmd_draw}
WRAP = {"shade": wrap_shade, "flat": wrap_flat}
