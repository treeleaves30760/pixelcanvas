"""The parts an anime illustrator draws over a 3D pose model: the skeleton says where each limb goes and what is in
front; the shapes are anime proportions (a slim neck, narrow shoulders, a waist, arms and legs that taper to thin
wrists and ankles, small hands, small pointed feet), clothes as shapes with hems, cuffs, collars, pleats and folds
at bent joints, hair as pointed locks with strand lines.

``figure_parts`` returns shape2d parts (see shape2d) for one posed figure. Pure: no disk, no project.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import figure3d as F3
from .shape2d import chain_tube, ell_samples, perp_basis, ring, unit

# radius profiles along each limb, in head heights (t from the near joint to the far one)
UPPER = [(0.0, 0.122), (0.22, 0.124), (0.6, 0.1), (1.0, 0.084)]
FORE = [(0.0, 0.084), (0.2, 0.092), (0.65, 0.066), (1.0, 0.05)]
THIGH = [(0.0, 0.21), (0.4, 0.19), (0.8, 0.14), (1.0, 0.118)]
SHIN = [(0.0, 0.112), (0.1, 0.108), (0.3, 0.13), (0.6, 0.094), (0.88, 0.06), (1.0, 0.06)]
NECK = 0.108
HAND_SCALE = 0.86

# one profile along the whole limb, u from the limb's top (0) over the knee / elbow (1) to the ankle / wrist (2):
# (u, radius, forward offset, outward offset) in head heights. The offsets move the axis so the two contours are not
# parallel: the thigh's front swells forward, the calf bulges behind and a little outward high up, the shin's front
# runs straight to a slim ankle; the forearm swells just below the elbow on its outer side.
# The widths follow anime proportions: a girl's thigh about 0.45 head heights across at the top (0.55-0.6 of the
# head's width), a knee about 0.27, a calf 0.31, an ankle 0.13; a boy's leg straighter and fuller below the knee.
LEG_PROF = [(0.0, 0.226, 0.0, 0.0), (0.25, 0.218, 0.012, 0.004), (0.55, 0.205, 0.014, 0.0), (0.85, 0.16, 0.006, -0.006),
            (1.0, 0.134, 0.008, -0.004), (1.12, 0.136, 0.0, 0.004), (1.3, 0.156, -0.024, 0.014),
            (1.5, 0.142, -0.02, 0.0), (1.72, 0.1, -0.008, -0.006), (1.9, 0.068, 0.0, -0.002), (2.0, 0.064, 0.0, 0.0)]
ARM_PROF = [(0.0, 0.128, 0.0, 0.0), (0.22, 0.134, 0.0, 0.008), (0.6, 0.114, 0.008, 0.0), (0.92, 0.094, 0.0, 0.0),
            (1.0, 0.09, -0.004, 0.0), (1.16, 0.104, 0.004, 0.01), (1.45, 0.09, 0.002, 0.005),
            (1.8, 0.066, 0.0, 0.0), (2.0, 0.056, 0.0, 0.0)]
# a limb bent less than this at the knee / elbow is drawn as one shape with one silhouette (no seam at the joint)
MERGE_BEND = 58.0

# clothes: ease (head heights) over the body
EASE = {"shirt": 0.012, "blouse": 0.014, "sailor": 0.016, "dress": 0.014, "blazer": 0.03, "jacket": 0.034,
        "hoodie": 0.045, "coat": 0.04, "pants": 0.026, "shorts": 0.03, "socks": 0.01, "thigh-highs": 0.01, "gloves": 0.006}
PROP_TONES = {"hilt": (52, 40, 44), "guard": (196, 160, 76), "string": (236, 232, 220), "arrow": (150, 110, 70),
              "leaf": (248, 244, 232)}
TOPS = ("shirt", "blouse", "sailor", "dress", "blazer", "jacket", "hoodie", "coat")
OUTER = ("blazer", "jacket", "hoodie", "coat")


def _prof(prof, h: float, k: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.array([a for a, _ in prof])
    r = np.array([b for _, b in prof]) * h * k
    return t, r


def _limb_axis(A, B, ts) -> np.ndarray:
    A, B = np.asarray(A, float), np.asarray(B, float)
    return np.array([A + t * (B - A) for t in ts])


def _part(name, kind, mat, subj, group, joints=None, rad=0.05, **kw) -> dict:
    d = {"name": name, "kind": kind, "mat": mat, "subj": subj, "group": group, "joints": joints or {},
         "rad": float(rad), "details": [], "bias": 0.0, "line": True}
    d.update(kw)
    return d


def _tube(name, mat, subj, group, axis, radii, joints, **kw) -> dict:
    frames = kw.pop("frames", None)
    rings = chain_tube(axis, radii, n_rings=kw.pop("n_rings", 14), n_pts=kw.pop("n_pts", 18),
                       round_start=kw.pop("round_start", True), round_end=kw.pop("round_end", True),
                       point_end=kw.pop("point_end", False), frames=frames,
                       depth_ratio=kw.pop("depth_ratio", None))
    # poly_only: the part is filled from its drawn outline (a hung sleeve, a trouser leg: dense rings whose notches
    # and sags must show in the fill); its depth comes from a few cones along it (dense cones are slow to ray-cast)
    flat = kw.pop("poly_only", False)
    part = _part(name, "tube", mat, subj, group, joints, rad=float(np.max(radii)), rings=rings, **kw)
    if flat:
        part["poly_fill"] = True
        n_ = len(axis)
        if n_ > 12:
            idx = np.unique(np.round(np.linspace(0, n_ - 1, 12)).astype(int))
            half = max(1, int(math.ceil((n_ - 1) / 22.0)))
            rr = np.asarray(radii, float)
            axis = [axis[i] for i in idx]
            radii = [float(rr[max(0, i - half):i + half + 1].max()) for i in idx]
    if frames is None:
        # round cross-sections: the exact solid is a chain of round cones (its depth and normals per pixel)
        from .render3d import rcone
        A = [np.asarray(q, float) for q in axis]
        r = [float(v) for v in radii]
        if part.get("open_end") and len(A) >= 2:
            A[-1] = A[-1] - unit(A[-1] - A[-2]) * min(r[-1] * 0.9, 0.45 * float(np.linalg.norm(A[-1] - A[-2])))
        if part.get("open_start") and len(A) >= 2:
            A[0] = A[0] + unit(A[1] - A[0]) * min(r[0] * 0.9, 0.45 * float(np.linalg.norm(A[1] - A[0])))
        part["prims"] = [rcone(A[i], A[i + 1], r[i], r[i + 1]) for i in range(len(A) - 1)
                         if np.linalg.norm(A[i + 1] - A[i]) > 1e-6]
    return part


def _solid(name, mat, subj, group, prims, joints=None, **kw) -> dict:
    """A part that is a few 3D solids (a head, an ear, a palm, a hair cap, a bow): drawn as their outline."""
    P, N = [], []
    for pr in prims:
        a, b = _prim_samples(pr, 80)
        P.append(a)
        N.append(b)
    return _part(name, "blob", mat, subj, group, joints, rad=kw.pop("rad", 0.05), prims=list(prims),
                 pts=np.vstack(P), nrm=np.vstack(N), **kw)


def _blob(name, mat, subj, group, P, N, joints=None, **kw) -> dict:
    return _part(name, "blob", mat, subj, group, joints, rad=kw.pop("rad", 0.05), pts=np.asarray(P),
                 nrm=np.asarray(N), **kw)


def _prim_samples(pr: dict, n: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    """Surface samples of a 3D primitive (ellipsoid, round cone, cylinder)."""
    from .render3d import _clipped
    if pr["t"] == "ell":
        A = np.asarray(pr["A"], float)

        def keep(q):
            return ~_clipped(pr, q)[0]
        return ell_samples(pr["c"], A, n, keep if pr.get("clip") else None)
    if pr["t"] in ("rcone", "cyl"):
        if pr["t"] == "rcone":
            a, b, ra, rb = pr["a"], pr["b"], pr["ra"], pr["rb"]
        else:
            A = np.asarray(pr["A"], float)
            a, b = pr["c"] - A[:, 1], pr["c"] + A[:, 1]
            ra = rb = float(np.linalg.norm(A[:, 0]))
        rings = chain_tube([a, b], [ra, rb], n_rings=6, n_pts=16)
        P = np.vstack([q for _, q in rings])
        N = np.vstack([unit(q - c) for c, q in rings])
        return P, N
    return np.zeros((0, 3)), np.zeros((0, 3))


# ============================================================================================ the body

MALE_WORDS = ("boy", "man", "male", "guy", "father", "dad", "king", "prince", "knight", "gentleman", "brother",
              "grandpa", "uncle", "husband", "son", "lad", "mr")
# half widths of the anime body in head heights: (child ~5 heads, teen ~7 heads) x (girl, boy)
TEMPLATE = {
    "child": {"girl": {"shoulder": 0.6, "chest": 0.48, "waist": 0.42, "hip": 0.5, "neck": 0.1},
              "boy": {"shoulder": 0.64, "chest": 0.5, "waist": 0.44, "hip": 0.48, "neck": 0.105}},
    "teen": {"girl": {"shoulder": 0.66, "chest": 0.55, "waist": 0.36, "hip": 0.6, "neck": 0.1},
             "boy": {"shoulder": 0.82, "chest": 0.64, "waist": 0.45, "hip": 0.52, "neck": 0.118}},
}


def is_male(subj: str, el: Optional[dict] = None) -> bool:
    if el and el.get("sex"):
        return str(el["sex"]).lower().startswith(("m", "b"))
    words = str(subj or "").lower().replace("_", "-").split("-")
    return any(w in MALE_WORDS for w in words)


def template(heads: float, male: bool) -> Dict[str, float]:
    """Half widths (head heights) of the anime trunk: a child (5-6 heads) is stockier, a teen (6.5-7) slimmer
    with a waist."""
    t = float(np.clip((heads - 5.0) / 2.0, 0.0, 1.0))
    a = TEMPLATE["child"]["boy" if male else "girl"]
    b = TEMPLATE["teen"]["boy" if male else "girl"]
    return {k: a[k] + t * (b[k] - a[k]) for k in a}


def fit_joints(J: Dict[str, np.ndarray], F, tpl: Dict[str, float], h: float, k: float) -> Dict[str, np.ndarray]:
    """The skeleton fitted to the template: each arm hangs from the template's shoulder (the whole arm moves
    across the chest). The legs, the trunk's length and every limb's direction stay as posed, so a limb that points
    at the viewer stays short and overlapping and the stride reads as in the 3D guide."""
    J = {n: np.asarray(v, float).copy() for n, v in J.items()}
    C = F["chest"]
    sh = 0.5 * (J["shoulder-r"] + J["shoulder-l"])
    r_up = UPPER[0][1] * h * k
    for s in "rl":
        cur = float((J[f"shoulder-{s}"] - sh) @ C[:, 0])
        sg = 1.0 if cur >= 0 else -1.0
        want = sg * max(0.05 * h, tpl["shoulder"] * h - r_up)
        d = C[:, 0] * (want - cur)
        # the shoulder girdle rises with the arm: an arm raised above the horizontal lifts its shoulder (and the
        # whole arm with it) and pulls it in a little toward the neck
        u = unit(J[f"elbow-{s}"] - J[f"shoulder-{s}"])
        elev = math.degrees(math.acos(float(np.clip(-(u @ C[:, 1]), -1.0, 1.0))))
        f = float(np.clip((elev - 70.0) / 90.0, 0.0, 1.0))
        d = d + C[:, 1] * 0.08 * h * f - C[:, 0] * sg * 0.025 * h * f
        for n in (f"shoulder-{s}", f"elbow-{s}", f"wrist-{s}", f"hand-{s}"):
            J[n] = J[n] + d
    return J


class Torso:
    """Elliptic cross-sections down the trunk (neck base, shoulders, chest, waist, hips, crotch) from the anime
    template."""

    def __init__(self, body, J, F, h: float, k: float, tpl: Optional[Dict[str, float]] = None, female: bool = False):
        C, S, P = F["chest"], F["spine"], F["pelvis"]
        tpl = tpl or template(body.heads, False)
        # a girl's chest: a little deeper and forward at the bust line (the profile curves out and back in)
        bust = 0.035 * h if female else 0.0
        sh = 0.5 * (J["shoulder-r"] + J["shoulder-l"])
        # the shoulder line tilts when one shoulder is lifted by a raised arm (fit_joints)
        dsh = J["shoulder-r"] - J["shoulder-l"]
        Xs = unit(C[:, 0] * max(float(dsh @ C[:, 0]), 0.2 * h) + C[:, 1] * float(dsh @ C[:, 1]))
        lv = [  # (centre, X, Z, a, b)
            (J["neck"] + C[:, 1] * 0.02 * h, C[:, 0], C[:, 2], tpl["neck"] * h, tpl["neck"] * h),
            (sh - C[:, 1] * 0.07 * h, Xs, C[:, 2], (tpl["shoulder"] - 0.07) * h, 0.22 * h),
            (sh + (J["spine"] - sh) * 0.42 + C[:, 2] * 0.5 * bust, C[:, 0], C[:, 2], tpl["chest"] * h, 0.27 * h + bust),
            (J["spine"], S[:, 0], S[:, 2], tpl["waist"] * h, 0.22 * h),
            (J["pelvis"] + P[:, 1] * 0.02 * h, P[:, 0], P[:, 2], tpl["hip"] * h, 0.26 * h),
            # the crotch: the pelvis narrows to a wedge between the thigh roots (not a round seat under them)
            (J["pelvis"] - P[:, 1] * 0.19 * h + P[:, 2] * 0.015 * h, P[:, 0], P[:, 2], 0.5 * tpl["hip"] * h, 0.17 * h),
        ]
        # a sideways bend (the chest leaning over the hips): the waist moves toward the compressed side, so that side
        # pinches in and the stretched side runs as one long curve from the ribs to the hip
        side = float(np.clip(C[:, 1] @ P[:, 0], -0.35, 0.35))
        if abs(side) > 0.05:
            d = np.clip(side * 3.0, -1.0, 1.0) * max(0.0, 0.5 * (tpl["chest"] + tpl["hip"]) - tpl["waist"]) * h * 0.8
            c3, X3, Z3, a3, b3 = lv[3]
            lv[3] = (c3 + P[:, 0] * d, X3, Z3, a3, b3)
        self.lv = lv
        self.h, self.k = h, k

    def at(self, t: float):
        """(centre, X, Z, a, b) at t in 0 (neck) .. 5 (crotch), interpolated."""
        t = float(np.clip(t, 0, len(self.lv) - 1))
        i = min(int(t), len(self.lv) - 2)
        f = t - i
        A, B = self.lv[i], self.lv[i + 1]
        c = A[0] + f * (B[0] - A[0])
        X = unit(A[1] + f * (B[1] - A[1]))
        Z = unit(A[2] + f * (B[2] - A[2]))
        # the widths follow a smooth curve through the levels (Catmull-Rom), not straight lines between them: the
        # ribcage rounds into the waist and the waist out to the hips, a bean instead of a box
        lv = self.lv
        j0, j3 = max(i - 1, 0), min(i + 2, len(lv) - 1)

        def cr(q):
            p0, p1, p2, p3 = lv[j0][q], A[q], B[q], lv[j3][q]
            return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f * f +
                          (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
        return c, X, Z, max(float(cr(3)), 0.5 * min(A[3], B[3])), max(float(cr(4)), 0.5 * min(A[4], B[4]))

    def tube(self, t0: float, t1: float, ease: float, n: int = 9, scale: float = 1.0, extra=None):
        n = max(n, int(round(abs(t1 - t0) * 3.2)) + 2)
        ts = np.linspace(t0, t1, n)
        L = [self.at(t) for t in ts]
        if extra:
            L += extra
        axis = [l[0] for l in L]
        a = [l[3] * scale + ease for l in L]
        b = [l[4] * scale + ease for l in L]
        frames = [(l[1], l[2]) for l in L]
        return axis, np.array(a), np.array(b) / np.array(a), frames

    def front(self, t: float, x: float, lift: float = 0.0) -> np.ndarray:
        """A point on the front of the trunk: t down the trunk, x across (-1 her left .. 1 her right)."""
        c, X, Z, a, b = self.at(t)
        x = float(np.clip(x, -0.98, 0.98))
        return c + X * a * x + Z * (b * math.sqrt(1 - x * x) + lift)


class Limbs:
    """The drawn arms and legs: one smooth axis and one radius profile per limb (LEG_PROF / ARM_PROF). A limb bent
    less than MERGE_BEND gets its axis rounded through the knee / elbow and is drawn as one shape; the clothes over
    it (sleeves, trouser legs, socks) follow the same axis, so cloth and skin stay concentric."""

    KEYS = {"arm": ("top-upperarm", "elbow", "wrist", "arm", "elbow"), "leg": ("top-thigh", "knee", "ankle", "leg", "knee")}

    def __init__(self, J, F, h: float, k: float, male: bool = False):
        from scipy.ndimage import gaussian_filter1d
        self.geo = {}
        self.h, self.k = h, k
        us = np.linspace(0.0, 2.0, 81)
        for limb, prof in (("arm", ARM_PROF), ("leg", LEG_PROF)):
            pu = np.array([q[0] for q in prof])
            pr = np.array([q[1] for q in prof]) * h * k * (1.08 if male and limb == "arm" else 1.0)
            if male and limb == "leg":
                pr = pr * np.where(pu < 1.0, 0.97, 1.07)         # a boy's thigh is straighter, his calf fuller
            pf = np.array([q[2] for q in prof]) * h * k
            po = np.array([q[3] for q in prof]) * h * k
            for s in "rl":
                sg = 1.0 if s == "r" else -1.0
                a, m, b, fa, fb = self.KEYS[limb]
                A = np.asarray(J.get(f"{a}-{s}", J[f"{'shoulder' if limb == 'arm' else 'hip'}-{s}"]), float)
                M, B = np.asarray(J[f"{m}-{s}"], float), np.asarray(J[f"{b}-{s}"], float)
                u1, u2 = unit(M - A), unit(B - M)
                bend = math.degrees(math.acos(float(np.clip(u1 @ u2, -1, 1))))
                merged = bend < MERGE_BEND
                w = us[:, None]
                P = np.where(w <= 1.0, A + w * (M - A), M + (w - 1.0) * (B - M))
                if merged and bend > 2.0:
                    # round the corner at the joint over about a joint's width, the ends held in place
                    L = float(np.linalg.norm(M - A) + np.linalg.norm(B - M))
                    sig = max(1.0, (2.2 * float(np.interp(1.0, pu, pr)) / max(L, 1e-6)) * 40.0)
                    Q = gaussian_filter1d(P, sig, axis=0, mode="nearest")
                    Q = Q + (A - Q[0]) * (1 - w / 2.0) + (B - Q[-1]) * (w / 2.0)
                    P = Q
                # the frames: the upper segment's below u = 1, the lower one's above it, blended over the joint
                bl = np.clip((us - 0.88) / 0.24, 0.0, 1.0)[:, None]
                fw = unit((1 - bl) * F[f"{fa}-{s}"][:, 2] + bl * F[f"{fb}-{s}"][:, 2])
                ow = unit((1 - bl) * F[f"{fa}-{s}"][:, 0] + bl * F[f"{fb}-{s}"][:, 0]) * sg
                P = P + fw * np.interp(us, pu, pf)[:, None] + ow * np.interp(us, pu, po)[:, None]
                self.geo[(limb, s)] = (us, P, np.interp(us, pu, pr), merged)

    def merged(self, limb: str, s: str) -> bool:
        return bool(self.geo[(limb, s)][3])

    def span(self, limb: str, s: str, u0: float, u1: float, n: int = 0, ease: float = 0.0, scale: float = 1.0):
        """(axis points, radii) from u0 to u1."""
        us, P, r, _ = self.geo[(limb, s)]
        n = n or max(3, int(round(abs(u1 - u0) * 9)) + 2)
        uu = np.linspace(u0, u1, n)
        ax = np.stack([np.interp(uu, us, P[:, j]) for j in range(3)], 1)
        return ax, np.interp(uu, us, r) * scale + ease

    def radius(self, limb: str, s: str, u: float) -> float:
        us, _, r, _ = self.geo[(limb, s)]
        return float(np.interp(u, us, r))


def _fold_lines(A, M, B, r: float, n: int, side_len: float, min_bend: float = 35.0) -> List[np.ndarray]:
    """Compression folds on the inside of the bend at M (between A-M and M-B): short curved lines across the
    tube near the joint (two for a nearly straight joint)."""
    u1, u2 = unit(A - M), unit(B - M)
    bend = math.degrees(math.acos(float(np.clip(-u1 @ u2, -1, 1))))
    if bend < min_bend:
        return []
    if bend < 35:
        n = min(n, 2)
    inner = unit(u1 + u2)
    out = []
    for i in range(n):
        along = (u2 if i % 2 == 0 else u1) * side_len * (0.35 + 0.45 * (i // 2))
        c = M + along + inner * r * 0.9
        x = unit(np.cross(inner, u2 if i % 2 == 0 else u1))
        pts = [c + x * r * s * 0.75 - inner * r * 0.35 * (s * s) for s in np.linspace(-1, 1, 7)]
        out.append(np.array(pts))
    return out


def _band(c, T, r: float, eye=None, n: int = 11, lift: float = 0.0) -> dict:
    """A line around a limb or trunk at ``c`` (a cuff, a seam, a waistband): the half ring that faces the viewer
    (``eye``), else the whole ring with its normals so only the front half is drawn."""
    c = np.asarray(c, float)
    T = unit(T)
    if eye is not None:
        tw = np.asarray(eye, float) - c
        z = unit(tw - T * float(tw @ T))
        x = unit(np.cross(T, z))
        th = np.linspace(0.08, math.pi - 0.08, n)
        pts = c + np.outer(np.cos(th) * r, x) + np.outer(np.sin(th) * r, z) + z * lift
        return {"pts": pts}
    x, z = perp_basis(T)
    th = np.linspace(0, 2 * math.pi, 2 * n)
    off = np.outer(np.cos(th), x) + np.outer(np.sin(th), z)
    return {"pts": c + off * r, "nrm": off}


def _front_line(tor: "Torso", ts, xs, lift: float, w: float = 0.45) -> dict:
    """A line on the front of the trunk (a lapel, a pocket, a waistband) that is drawn only where the front faces the
    viewer."""
    pts = np.array([tor.front(t, x, lift) for t, x in zip(ts, xs)])
    nrm = np.array([tor.at(t)[2] for t in ts])
    return {"pts": pts, "w": w, "nrm": nrm}


def _back_line(tor: "Torso", ts, xs, lift: float, w: float = 0.45) -> dict:
    """A line on the back of the trunk (a yoke seam, a back fold), drawn only where the back faces the viewer."""
    pts, nrm = [], []
    for t, x in zip(ts, xs):
        c, X, Z, a, b = tor.at(t)
        x = float(np.clip(x, -0.98, 0.98))
        pts.append(c + X * a * x - Z * (b * math.sqrt(1 - x * x) + lift))
        nrm.append(-Z)
    return {"pts": np.array(pts), "w": w, "nrm": np.array(nrm)}


def _back_folds(tor: "Torso", lift: float, tucked: bool) -> List[dict]:
    """The back of a shirt or blouse: the yoke seam across the shoulder blades, a box pleat under it, and long soft
    folds where the cloth hangs from the shoulder blades to the waist (bunched above a waistband when tucked)."""
    out = [_back_line(tor, [0.85, 0.8, 0.85], [-0.9, 0.0, 0.9], lift, 0.5),
           dict(_back_line(tor, [0.86, 1.4], [0.0, 0.0], lift, 0.45), fold="fold")]
    for x0, x1, t0, t1 in ((0.45, 0.32, 1.2, 2.6), (-0.5, -0.36, 1.25, 2.5), (0.15, 0.1, 1.9, 2.8)):
        out.append(dict(_back_line(tor, [t0, (t0 + t1) / 2, t1], [x0, (x0 + x1) / 2 + 0.03, x1], lift, 0.6),
                        fold="fold"))
    if tucked:
        for x in (-0.55, -0.2, 0.25, 0.6):
            out.append(dict(_back_line(tor, [2.85, 2.65], [x, x + 0.05], lift, 0.6), fold="fold"))
    return out


def _face_profile(rig, h: float) -> List[dict]:
    """The small solids that give the anime head its profile: a short pointed nose and a soft chin, set on the face
    surface (they show only where they pass the silhouette: in profile and three-quarter view)."""
    from .render3d import rcone
    Hd = rig.Hd
    nose_root, nose_tip = F3.face_surface(rig, np.array([[0.0, -0.1], [0.0, -0.2]]))
    # the nose: a narrow wedge from the bridge to a tip that juts forward and a little down
    tip = nose_tip + Hd[:, 2] * 0.055 * h - Hd[:, 1] * 0.01 * h
    out = []
    for a_, b_, ra, rb in ((nose_root - Hd[:, 2] * 0.02 * h, tip, 0.012 * h, 0.012 * h),
                           (nose_tip - Hd[:, 2] * 0.03 * h - Hd[:, 1] * 0.015 * h, tip, 0.016 * h, 0.011 * h)):
        out.append(rcone(a_, b_, ra, rb))
    # the lips for the side view
    from .render3d import ell_prim
    lip = F3.face_surface(rig, np.array([[0.0, -0.3]]))[0]
    # (the jaw's front wedge carries the chin: only a small lip bump, set mostly into the face)
    out.append(ell_prim(lip - Hd[:, 2] * 0.012 * h, Hd, (0.04 * h, 0.024 * h, 0.03 * h)))
    for pr in out:
        pr.update({"owner": "x", "piece": "head", "part": "head", "mat": "skin", "seam": "mat", "group": "head"})
    return out


def figure_parts(el: dict, body, J, F, look: dict, subj: str, held: Optional[List[dict]] = None,
                 eye: Optional[np.ndarray] = None, cam=None) -> List[dict]:
    """Every part of one posed figure (body, hands, feet, clothes, hair, held props). ``eye`` (the camera's
    position) turns the flat parts (hands, an umbrella) toward the viewer."""
    h = body.h
    k = body.k
    tpl = template(body.heads, is_male(subj, el))
    J = fit_joints(J, F, tpl, h, k)
    rig = F3.Rig(body, J, F)
    rig.male = is_male(subj, el)
    garments = (look or {}).get("garments") or {}
    tor = Torso(body, J, F, h, k, tpl, female=not is_male(subj, el))
    _limb_tops(J, F, tpl, h, k)
    parts: List[dict] = []
    rig_spec = el.get("rig") or {}
    motion, floating = F3.motion_of(rig_spec, F)
    hands = dict(zip("rl", F3.PRESET_HANDS.get(rig_spec.get("preset") or "stand", ("relaxed", "relaxed"))))
    grips: Dict[str, float] = {}
    for pr in held or []:
        hs = ("r", "l") if pr.get("hand") == "both" else (pr.get("hand"),)
        for s in hs:
            if s in hands:
                hands[s] = "grip"
                grips[s] = {"sword": 0.017, "umbrella": 0.012, "stick": 0.016, "bag": 0.01, "cup": 0.04,
                            "book": 0.02, "ball": 0.1}.get(pr.get("type"), 0.016)
    for s in "rl":
        v = (rig_spec.get("hands") or {}).get(s)
        if v:
            hands[s] = v

    # ---- head, ears, neck
    hp = F3.body_prims(rig, "x", hands, grips)
    head_pr = []
    for pr in hp:
        if pr["piece"] == "head":
            head_pr.append(pr)
    if eye is not None:
        # the nose's outline only near profile: in three-quarter view it would leave an arc past the far cheek
        to_eye = np.asarray(eye, float) - J["head"]
        if abs(float(rig.Hd[:, 0] @ to_eye)) > 0.9 * float(np.linalg.norm(to_eye)):
            head_pr += _face_profile(rig, h)
    # no joint shared with the neck: the chin's line is always drawn
    parts.append(_solid("head", "skin", subj, "head", head_pr, {"head": J["head"]}, rad=0.42 * h, bias=0.08 * h,
                        # the head shades as one rounded form (no creases where the cheeks and jaw meet the skull)
                        smooth_nrm=(rig.cr_c + rig.Hd[:, 1] * (-0.08 * h), rig.Hd @ np.diag([0.4, 0.55, 0.42]) * h)))
    for pr in hp:
        if pr["piece"].startswith("ear-"):
            parts.append(_solid(pr["piece"], "skin", subj, "head", [pr], {"ear": None}, rad=0.08 * h, bias=0.09 * h))
    # the neck: a cylinder that goes up behind the jaw into the skull (its top set back under the ears, so the chin
    # and jaw stand in front of it) and widens at its base into the slope of the trapezius
    Nn = F["neck"]
    n_top = J["neck-top"] + rig.Hd[:, 1] * 0.06 * h - rig.Hd[:, 2] * 0.03 * h
    n_base = J["neck"] - Nn[:, 1] * 0.02 * h
    parts.append(_tube("neck", "skin", subj, "head", [n_base, n_base + (n_top - n_base) * 0.3, n_top],
                       # an anime neck: about 0.35-0.4 of the head's width, a little slimmer for a girl
                       [tpl["neck"] * 1.5 * h * k, tpl["neck"] * 1.3 * h * k, tpl["neck"] * 1.2 * h * k],
                       {"neck": J["neck"], "neck-top": J["neck-top"]},
                       round_start=False, round_end=False, n_rings=6, bias=0.1 * h))

    # ---- trunk
    ax, a, dr, fr = tor.tube(0, 5, 0.0)
    parts.append(_tube("torso", "skin", subj, "torso", ax, a, {"neck": J["neck"], "shoulder-r": J["shoulder-r"],
                                                               "shoulder-l": J["shoulder-l"], "hip-r": J["hip-r"],
                                                               "hip-l": J["hip-l"]},
                       frames=fr, depth_ratio=dr, round_start=False, n_rings=18, n_pts=24))
    # the collar bones: from the pit of the neck out to each shoulder, a shallow S (seen where the trunk is bare)
    if _faces(tor, 0.6, 0.0, eye):
        for sg in (1.0, -1.0):
            parts[-1]["details"].append(_front_line(tor, [0.62, 0.58, 0.5, 0.42], [sg * 0.1, sg * 0.32, sg * 0.55,
                                                                                    sg * 0.74], 0.002 * h, 0.4))

    # ---- limbs
    limbs = Limbs(J, F, h, k, is_male(subj, el))
    tor.limbs = limbs
    for s in "rl":
        for limb, (kA, kM, kB), (nA, nB) in (("arm", ("shoulder", "elbow", "wrist"), ("upperarm", "forearm")),
                                             ("leg", ("hip", "knee", "ankle"), ("thigh", "shin"))):
            jA, jM, jB = (f"{q}-{s}" for q in (kA, kM, kB))
            if limbs.merged(limb, s):
                # one shape from the shoulder (hip) to the wrist (ankle): one silhouette, no seam at the joint
                ax, r = limbs.span(limb, s, 0.0, 2.0, 19)
                parts.append(_tube(f"{limb}-{s}", "skin", subj, f"{limb}-{s}", ax, r,
                                   {jA: J[jA], jM: J[jM], jB: J[jB]}, n_rings=30, n_pts=18))
                if limb == "leg" and "pants" not in garments and "thigh-highs" not in garments:
                    # a straight bare knee: the kneecap's lower edge, so the supporting knee reads
                    kh = _knee_hint(J, F, s, limbs.radius("leg", s, 1.0), eye)
                    if kh is not None:
                        parts[-1]["details"].append(kh)
                        # the kneecap a little proud of the leg's front: the knee's bump in profile
                        parts[-1]["prims"].append(kh.pop("prim"))
                        parts[-1]["mask_poly"] = True
                continue
            for nm, u0, u1, ja, jb in ((nA, 0.0, 1.0, jA, jM), (nB, 1.0, 2.0, jM, jB)):
                ax, r = limbs.span(limb, s, u0, u1, 10)
                parts.append(_tube(f"{nm}-{s}", "skin", subj, f"{limb}-{s}", ax, r, {ja: J[ja], jb: J[jb]}))
            kc = _kneecap2d(J, s, garments, h, k, limbs) if limb == "leg" else None
            if kc is not None:
                # the thigh ends in the kneecap: its outline follows the solid it draws (the knee's corner)
                th_ = parts[-2]
                th_["prims"].append(kc[0])
                th_["details"].append(kc[1])
                th_["mask_poly"] = True
        # hands: an anime hand silhouette for the hand shape, turned to the viewer, foreshortened with the hand
        W = J[f"wrist-{s}"]
        hmat = "gloves" if "gloves" in garments else "skin"
        if eye is not None:
            parts += _hand2d(rig, s, hands.get(s, "relaxed"), hmat, subj, eye, h, k, cam, grips.get(s))
            hprims = []
        else:
            hprims = F3.hand_prims(rig, "x", s, hands.get(s, "relaxed"), grips.get(s), mat=hmat)
        fingers: Dict[str, list] = {}
        for pr in hprims:
            if pr["piece"] == f"hand-{s}":
                pr = dict(pr, c=W + (np.asarray(pr["c"]) - W) * HAND_SCALE, A=np.asarray(pr["A"]) * HAND_SCALE)
                parts.append(_solid(f"hand-{s}", hmat, subj, f"hand-{s}", [pr], {f"wrist-{s}": W, f"palm-{s}": None},
                                    rad=0.08 * h))
            elif pr["t"] == "rcone":
                fingers.setdefault(pr["piece"], []).append(pr)
        for fn, chain in fingers.items():
            pts = [W + (c["a"] - W) * HAND_SCALE for c in chain] + [W + (chain[-1]["b"] - W) * HAND_SCALE]
            rr = [c["ra"] * HAND_SCALE * 0.88 for c in chain] + [chain[-1]["rb"] * HAND_SCALE * 0.8]
            parts.append(_tube(fn, hmat, subj, f"hand-{s}", pts, rr, {f"palm-{s}": None, fn: pts[0]},
                               n_rings=8, n_pts=12, bias=-0.002 * h))
        # feet: a heel and a toe box on a flat sole that rests on the ground under the foot, an instep up to the ankle
        parts += _foot2d(rig, J, s, garments, subj, h, k)

    # ---- clothes
    parts += _clothes(el, body, J, F, h, k, tor, garments, motion, hands, grips, rig, subj, eye=eye)

    # ---- hair
    hair = (look or {}).get("hair")
    if hair:
        parts += _hair(rig, hair, motion, floating, subj, h, eye=eye)

    # ---- held props
    for pe in held or []:
        from .pose3d import prop_prims
        solids: Dict[str, list] = {}
        for pr in prop_prims(pe["type"], pe["hand"], pe.get("length"), body, J, F, pe["id"]):
            nm = f"{pe['name']}-{pr['part'].split()[-1]}"
            if pr["part"].endswith("canopy") and eye is not None:
                parts.append(_canopy2d(pr, nm, f"prop:{pe['name']}", subj))
            elif pr["t"] in ("ell", "rcone", "cyl"):
                if nm not in solids:
                    # the pieces of one named part (a crook handle's segments) are one solid with one outline
                    solids[nm] = [len(parts)]
                    parts.append(None)
                solids[nm].append(pr)
            elif pr["t"] == "box":
                parts.append(_box2d(pr, nm, f"prop:{pe['name']}", subj, cam))
                if pe["type"] == "bag":
                    parts += _bag2d(pr, parts[-1], f"prop:{pe['name']}", subj)
        for nm, (ix, *prs) in solids.items():
            parts[ix] = _solid(nm, f"prop:{pe['name']}", subj, "props", prs, rad=0.05)
        for pt in parts:
            # the pieces of a prop in their own materials: a dark wrapped hilt, a brass guard, pale pages
            if pt is not None and pt.get("mat") == f"prop:{pe['name']}" and pt.get("tone") is None:
                piece = str(pt["name"]).rsplit("-", 1)[-1]
                tone = PROP_TONES.get(piece)
                if tone is not None:
                    pt["tone"] = tone
                    pt["subregion"] = f"{pe['name']}-{piece}"     # its own flat area in its own colour
    # the joints the folds and seams need
    for pt in parts:
        pt.setdefault("subj", subj)
    return parts


def _foot2d(rig, J, s: str, garments: dict, subj: str, h: float, k: float) -> List[dict]:
    """A foot or a shoe as one solid (one outline): a rounded heel and a longer, flatter toe box, both cut flat
    underneath so the sole lies on the ground plane, and the instep rising to the ankle. A shoe is fuller and
    rounder at the toe and stands on its own sole: a slab a little wider than the upper, thicker under the heel,
    in the sole's colour, so the sole plane reads from every side (a band from the side, a rim from above, the
    whole tread from below); a seam over the toe box marks the top of the foot. A bare or stockinged foot is
    slimmer and tapers to the toes."""
    from .render3d import ell_prim, rcone
    Ft = rig.F[f"foot-{s}"]
    up, side = unit(Ft[:, 1]), unit(Ft[:, 0])
    Gh, Gt = np.asarray(J[f"heel-{s}"], float), np.asarray(J[f"foot-{s}"], float)
    fw = unit(Gt - Gh)
    # the foot's up: square to the heel-toe line (a pointed foot tips with it)
    up = unit(up - fw * float(up @ fw))
    side = unit(np.cross(up, fw)) * (1.0 if float(np.cross(up, fw) @ side) >= 0 else -1.0)
    boots = garments.get("boots") is not None
    shoe = garments.get("shoes") is not None or boots
    fmat = "shoes" if "shoes" in garments else "boots" if "boots" in garments else \
        ("socks" if "socks" in garments else "thigh-highs" if "thigh-highs" in garments else "skin")
    hk = h * k
    L = float(np.linalg.norm(Gt - Gh)) * (1.0 if shoe else 0.86)
    ank = np.asarray(J[f"ankle-{s}"], float)
    # (width, height) half sizes of the heel and toe box
    hw, hh, tw, th = (0.1, 0.1, 0.128, 0.082) if shoe else (0.08, 0.085, 0.09, 0.052)
    hw, hh, tw, th = hw * hk, hh * hk, tw * hk, th * hk
    cut = -0.55
    R = np.stack([side, up, fw], 1)
    # a shoe's upper stands on its sole: lifted by the sole's thickness (thicker under the heel)
    st_h, st_t = ((0.09, 0.05) if boots else (0.08, 0.05)) if shoe else (0.0, 0.0)
    st_h, st_t = st_h * hk, st_t * hk
    heel_c = Gh + fw * 0.22 * L + up * ((-cut) * hh + st_h * 0.8)
    toe_c = Gh + fw * (0.64 if shoe else 0.62) * L + up * ((-cut) * th + st_t * 0.8)
    tl, hl = (0.37 if shoe else 0.36) * L, 0.23 * L
    prims = [ell_prim(heel_c, R, (hw, hh, hl), clip={"below": cut}),
             ell_prim(toe_c, R, (tw, th, tl), clip={"below": cut}),
             rcone(ank, Gh + fw * 0.42 * L + up * ((0.13 if shoe else 0.1) * hk + st_t), (0.07 if shoe else 0.062) * hk,
                   (0.084 if shoe else 0.066) * hk)]
    part = _solid(f"foot-{s}", fmat, subj, f"foot-{s}", prims, {f"ankle-{s}": ank}, rad=0.08 * h,
                  bias=-0.012 * h if shoe else 0.0)
    out = [part]
    if shoe:
        # the sole: the heel and toe ellipsoids a little wider and longer, cut to a slab from the ground up to the
        # upper's lower edge (a block under the heel, thinner under the ball of the foot)
        sw = 1.1
        y0h, y0t = cut - (st_h * 0.8) / hh, cut - (st_t * 0.8) / th
        sole = [ell_prim(heel_c, R, (hw * sw, hh, hl * 1.06), clip={"below": y0h, "above": cut + 0.22 * st_h / hh}),
                ell_prim(toe_c, R, (tw * sw, th, tl * 1.05), clip={"below": y0t, "above": cut + 0.22 * st_t / th})]
        out.append(_solid(f"sole-{s}", "sole", subj, f"foot-{s}", sole, {f"heel-{s}": Gh}, rad=0.06 * h,
                          bias=-0.011 * h))
        # the seam round the top of the toe box (a loafer's moc toe, a sneaker's toe cap): a U open toward the ankle
        pts, nrm = [], []
        for t in np.linspace(-1.0, 1.0, 15):
            x = 0.62 * t
            z = -0.25 + 0.8 * math.sqrt(max(0.0, 1.0 - t * t))
            y = math.sqrt(max(0.05, 1.0 - x * x - z * z))
            q = np.array([x, y, z])
            pts.append(toe_c + R @ (q * [tw, th, tl]) * 1.01)
            nrm.append(unit(R @ (q / [tw, th, tl])))
        part["details"].append({"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.42})
        # the heel counter: the back of the shoe from the collar down to the sole (a short seam up the heel)
        pts, nrm = [], []
        for yy in np.linspace(cut + 0.12, 0.55, 6):
            zz = -math.sqrt(max(0.0, 1.0 - yy * yy)) * 0.995
            q = np.array([0.0, yy, zz])
            pts.append(heel_c + R @ (q * [hw, hh, hl]))
            nrm.append(unit(R @ (q / [hw, hh, hl])))
        part["details"].append({"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.36})
    return out


def _kneecap2d(J, s: str, garments: dict, h: float, k: float, limbs: "Limbs") -> Optional[Tuple[dict, dict]]:
    """A bent knee's kneecap: a flat rounded pad on the front of the knee, a little proud of the round joint, so
    the knee's corner reads angular in profile, and its lower edge as a short U where it faces the viewer (the
    patella over the shin). (prim, detail) for the thigh's part; None under trousers or thigh-highs (the cloth
    bridges it) and on a leg bent less than 40 degrees."""
    from .render3d import ell_prim
    if "pants" in garments or "thigh-highs" in garments:
        return None
    H_, K, A = (np.asarray(J[f"{q}-{s}"], float) for q in ("hip", "knee", "ankle"))
    d1, d2 = unit(K - H_), unit(A - K)
    bend = math.degrees(math.acos(float(np.clip(d1 @ d2, -1, 1))))
    if bend < 40.0:
        return None
    hk = h * k
    a = unit(d1 - d2)                                      # the knee's corner points this way
    y = unit(d2 - a * float(d2 @ a))                       # down the shin
    x = unit(np.cross(y, a))
    rk = limbs.radius("leg", s, 1.0)
    c = K + a * (rk * 0.78)
    R = np.stack([x, y, a], 1)
    semi = np.array([0.076, 0.09, 0.05]) * hk
    pts, nrm = [], []
    for th in np.radians(np.linspace(-105, 105, 13)):
        q = np.array([0.8 * math.sin(th), 0.8 * math.cos(th), 0.6])
        pts.append(c + R @ (q * semi) * 1.01)
        nrm.append(unit(R @ (q / semi)))
    return ell_prim(c, R, tuple(semi)), {"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.38}


# ============================================================================================ clothes

def _knee_hint(J, F, s: str, r: float, eye) -> Optional[dict]:
    """A straight leg's kneecap: the patella's lower edge as a small U on the front of the knee (drawn only where
    the front of the knee faces the viewer)."""
    if eye is None:
        return None
    K, A, H_ = (np.asarray(J[f"{q}-{s}"], float) for q in ("knee", "ankle", "hip"))
    d1, d2 = unit(K - H_), unit(A - K)
    if math.degrees(math.acos(float(np.clip(d1 @ d2, -1, 1)))) > 40:
        return None
    y = unit(d1 + d2)
    fw = np.asarray(F[f"leg-{s}"], float)[:, 2]
    a = unit(fw - y * float(fw @ y))
    x = unit(np.cross(y, a))
    c = K + a * r * 0.62 + y * r * 0.15
    semi = np.array([0.55, 0.62, 0.42]) * r
    R = np.stack([x, y, a], 1)
    pts, nrm = [], []
    for th in np.radians(np.linspace(-95, 95, 11)):
        q = np.array([0.8 * math.sin(th), 0.8 * math.cos(th), 0.6])
        pts.append(c + R @ (q * semi))
        nrm.append(unit(R @ (q / semi)))
    from .render3d import ell_prim
    prim = ell_prim(K + a * r * 0.72 + y * r * 0.1, R, tuple(np.array([0.5, 0.62, 0.4]) * r))
    return {"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.34, "prim": prim}


def _waist_folds(F, tor: "Torso", lift: float) -> List[dict]:
    """Where the trunk bends sideways (the shoulder line against the hip line): two short folds at the waist on the
    compressed side."""
    C, P = F["chest"], F["pelvis"]
    out = []
    # a twist (the ribcage turned against the pelvis): the side the chest turns toward overlaps the hip, one long
    # curve sweeping from the side of the ribs down over the waist
    tw = float(C[:, 2] @ P[:, 0])
    if abs(tw) > math.sin(math.radians(12)):
        sw = 1.0 if tw > 0 else -1.0
        out.append(dict(_front_line(tor, [2.6, 2.95, 3.3, 3.55], [sw * 0.98, sw * 0.9, sw * 0.72, sw * 0.5], lift,
                                    0.8), fold="fold"))
    side = float(C[:, 1] @ P[:, 0])                  # the chest leans toward +X: that side compresses
    if abs(side) < math.sin(math.radians(8)):
        return out
    sg = 1.0 if side > 0 else -1.0
    for t0 in (2.75, 3.15):
        out.append(dict(_front_line(tor, [t0 - 0.08, t0, t0 + 0.06], [sg * 0.97, sg * 0.82, sg * 0.66], lift, 0.75),
                        fold="fold"))
    return out


def _tube_point(ax: np.ndarray, rs: np.ndarray, u: float, X: np.ndarray, ang: float, lift: float = 1.02):
    """A point on a limb tube (axis ``ax``, radii ``rs``) at u (0..1 along it), at angle ``ang`` from ``X`` round
    the axis; and the surface normal there."""
    n = len(ax)
    f = float(np.clip(u, 0.0, 1.0)) * (n - 1)
    i = min(int(f), n - 2)
    w = f - i
    c = ax[i] * (1 - w) + ax[i + 1] * w
    r = float(rs[i] * (1 - w) + rs[i + 1] * w)
    T = unit(ax[i + 1] - ax[i])
    x = unit(X - T * float(X @ T))
    y = np.cross(T, x)
    d = x * math.cos(ang) + y * math.sin(ang)
    return c + d * r * lift, d


def _armpit_folds(axs: np.ndarray, rs: np.ndarray, tor: "Torso", s: str) -> List[dict]:
    """A short pull fold from the armpit down the sleeve's inner side (cloth gathers where the arm meets the
    trunk)."""
    X = unit(tor.at(1.4)[0] - axs[0])                 # toward the trunk: the inside of the arm
    out = []
    for a0, a1, u1 in ((0.4, 0.85, 0.3),):
        for sg in (1.0, -1.0):
            pts, nrm = [], []
            for t in np.linspace(0.0, 1.0, 5):
                q, d = _tube_point(axs, rs, 0.08 + t * u1, X, sg * (a0 + t * (a1 - a0)))
                pts.append(q)
                nrm.append(d)
            out.append({"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.75, "fold": "fold"})
    return out


def _trouser_folds(axs: np.ndarray, rs: np.ndarray, J, s: str, eye) -> List[dict]:
    """A straight trouser leg: a zigzag of short diagonal folds over the knee and one where the cloth bunches above
    the ankle."""
    if eye is None:
        return []
    out = []
    K = np.asarray(J[f"knee-{s}"], float)
    X = unit(np.asarray(eye, float) - K)              # the side toward the viewer
    uk = 1.0 / 1.98                                   # the knee: u 1 of the leg's 0 .. 1.98
    for u0, u1, a0, a1 in ((uk - 0.08, uk - 0.03, -1.0, 0.25), (uk + 0.0, uk + 0.05, 0.9, -0.2),
                           (0.86, 0.9, -0.8, 0.6)):
        pts, nrm = [], []
        for t in np.linspace(0.0, 1.0, 5):
            q, d = _tube_point(axs, rs, u0 + t * (u1 - u0), X, a0 + t * (a1 - a0))
            pts.append(q)
            nrm.append(d)
        out.append({"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.75, "fold": "fold"})
    return out


DOWN = np.array([0.0, -1.0, 0.0])


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _side_dirs(ax: np.ndarray, eye) -> Tuple[np.ndarray, np.ndarray]:
    """Per axis point: the unit tangent and the direction across the limb in the picture plane (the direction whose
    two ends are the limb's two drawn contours)."""
    T = unit(np.gradient(ax, axis=0))
    if eye is None:
        V = np.tile(np.array([0.0, 0.0, 1.0]), (len(ax), 1))
    else:
        V = unit(np.asarray(eye, float)[None] - ax)
    D = np.cross(T, V)
    bad = np.linalg.norm(D, axis=1) < 1e-4
    if bad.any():
        D[bad] = np.array([perp_basis(t)[0] for t in T[bad]])
    return T, unit(D)


def _hang(ax: np.ndarray, rs: np.ndarray, eye, h: float, name: str, *, sag: float = 0.0, flare: float = 0.0,
          bend_u: Optional[float] = None, bend_dir=None, bunch: float = 0.0, notches: int = 3,
          notch_depth: float = 0.03, motion=None, drop: Optional[Tuple[float, float]] = None,
          lead: float = 0.0, n: int = 0) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    """Cloth that hangs from a limb instead of wrapping it: the tube (``ax``, ``rs``, u 0..1 along it) resampled
    densely and moved so its two drawn contours depart from the body.

    - sag: where the limb runs across gravity the cloth rests on its top and droops below it (the axis drops and the
      radius grows by the same amount, so the top contour stays on the limb and the lower one hangs); the cloth also
      trails the figure's motion.
    - flare: the opening widens toward the end (a cuff the wrist sits inside, a trouser hem over the shoe).
    - bunch: cloth gathers at the bend (``bend_u``): fuller there, most on the inside of the bend (``bend_dir``).
    - notches: where a fold meets the contour the edge swells and steps back (the fold's edge overlapping the cloth
      below it), one side at a time, and a short fold line runs from the step into the cloth (returned as details).
    - lead: the tube starts this many radii before ``ax[0]`` (a sleeve's top caps the shoulder it is sewn to).
    - drop: (u0, u1) over which the tube's lower contour falls straight (a trouser leg from the seat to the hem)
      instead of following the calf.

    Returns (axis, radii, fold details)."""
    ax = np.asarray(ax, float)
    rs = np.asarray(rs, float)
    n = n or max(24, int(round(float(np.linalg.norm(np.diff(ax, axis=0), axis=1).sum()) / (0.035 * h))))
    s0 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ax, axis=0), axis=1))])
    if s0[-1] <= 1e-9:
        return ax, rs, []
    if lead > 0:
        t0 = unit(ax[1] - ax[0])
        ax = np.vstack([ax[0] - t0 * lead * rs[0], ax])
        rs = np.concatenate([[rs[0]], rs])
        s0 = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(ax, axis=0), axis=1))])
    uu = np.linspace(0.0, 1.0, n)
    A = np.stack([np.interp(uu, s0 / s0[-1], ax[:, j]) for j in range(3)], 1)
    r = np.interp(uu, s0 / s0[-1], rs)
    if drop is not None:
        # a straight fall: the radius never narrows below a straight line from u0's to u1's width
        d0, d1 = drop
        ra, rb = float(np.interp(d0, uu, r)), float(np.interp(d1, uu, r))
        lin = ra + (rb - ra) * np.clip((uu - d0) / max(d1 - d0, 1e-6), 0.0, 1.0)
        r = np.where((uu >= d0) & (uu <= d1), np.maximum(r, lin), r)
    T, D = _side_dirs(A, eye)
    g = DOWN.copy()
    if motion is not None and float(np.linalg.norm(motion)) > 0.2:
        g = g - 0.45 * np.asarray(motion, float) / max(1.0, float(np.linalg.norm(motion)))
    g = unit(g)
    gp = g[None] - T * (T @ g)[:, None]              # gravity across the limb: zero along a hanging limb
    gm = np.linalg.norm(gp, axis=1)
    gdir = gp / np.maximum(gm, 1e-6)[:, None]
    off = np.zeros_like(A)
    dr = np.zeros(n)
    if sag > 0:
        # the cloth hangs between where it rests: the shoulder (or the seat) and, when the limb bends, the elbow
        prof = np.sin(np.pi * np.clip(uu / max(bend_u or 1.0, 1e-3), 0, 1)) ** 1.5 * 0.7
        if bend_u is not None:
            prof = np.where(uu > bend_u, np.sin(np.pi * np.clip((uu - bend_u) / max(1.0 - bend_u, 1e-3), 0, 1) *
                                                0.75) * 1.0, prof)
        d = sag * h * prof * gm ** 1.2
        off += gdir * d[:, None]
        dr += d
    if flare > 0:
        dr += flare * h * _smooth01((uu - 0.72) / 0.28) ** 1.4
    if bunch > 0 and bend_u is not None:
        b = np.exp(-0.5 * ((uu - bend_u) / 0.07) ** 2)
        dr += bunch * h * b
        if bend_dir is not None:
            # toward the inside of the bend, as much as the joint is bent (|bend_dir| is 0 for a straight one)
            bd = np.asarray(bend_dir, float)
            k_ = min(1.0, float(np.linalg.norm(bd)))
            bd = bd[None] - T * (T @ bd)[:, None]
            off += unit(bd) * (0.6 * bunch * h * k_ * b)[:, None]
    # the notches: hashed along the tube, alternating sides, the steeper side toward the limb's end
    details: List[dict] = []
    seed = sum(ord(c) * (i + 7) for i, c in enumerate(name))
    eL = np.zeros(n)
    eR = np.zeros(n)
    marks = []
    for i in range(notches):
        u0 = 0.15 + 0.62 * ((i + 0.35 + 0.5 * _hash01(seed, i)) / max(notches, 1))    # clear of the hem
        if bend_u is not None and i == 0:
            u0 = bend_u + 0.04
        side = 1.0 if (i + seed) % 2 == 0 else -1.0
        dep = notch_depth * h * (0.7 + 0.6 * _hash01(seed, i + 11))
        # the fold's edge stands out of the contour and ends in a step: it swells gradually down the limb toward
        # u0, then drops back sharply (outward only, so the body under the cloth never shows through the notch)
        x = (uu - u0) / 0.045
        prof = np.where(x < 0, np.exp(-(x / 1.3) ** 2), np.exp(-(x / 0.3) ** 2))
        (eL if side > 0 else eR)[:] += dep * prof
        marks.append((u0, side))
    # (offsets along +D: eL; along -D: eR): shift the axis by the difference, the radius by the mean
    off += D * (0.5 * (eL - eR))[:, None]
    dr += 0.5 * (eL + eR)
    A = A + off
    r = np.maximum(r + dr, 0.3 * r)
    if eye is not None:
        T2, D2 = _side_dirs(A, eye)
        for u0, side in marks:
            j = int(round(u0 * (n - 1)))
            j = min(max(j, 1), n - 2)
            c, rr = A[j], r[j]
            V = unit(np.asarray(eye, float) - c)
            V = unit(V - T2[j] * float(V @ T2[j]))
            sd = D2[j] * side
            pts, nrm = [], []
            ln = 0.45 + 0.3 * _hash01(seed, int(u0 * 100))
            for t in np.linspace(0.0, 1.0, 6):
                a = math.radians(12 + 70 * ln * t)
                dvec = sd * math.cos(a) + V * math.sin(a)
                # the fold slants down the limb as it leaves the contour
                along = T2[j] * rr * (0.55 * t)
                pts.append(c + along + dvec * rr * 1.02)
                nrm.append(dvec)
            details.append({"pts": np.array(pts), "nrm": np.array(nrm), "w": 0.7, "fold": "fold"})
    return A, r, details


def _top_folds(g: str, garments: dict, tor: "Torso", lift: float, female: bool) -> List[dict]:
    """The folds of a top at its tension points: pull folds from each armpit toward the chest (longer over a
    girl's bust), and where a blouse or shirt is tucked into a skirt or trousers, the cloth bunching in short
    curved folds just above the waistband."""
    out = []
    for sg in (1.0, -1.0):
        ln = 1.0 if female else 0.7
        out.append(dict(_front_line(tor, [1.02, 1.02 + 0.32 * ln, 1.02 + 0.62 * ln],
                                    [sg * 0.94, sg * (0.94 - 0.16 * ln), sg * (0.94 - 0.36 * ln)], lift, 0.75),
                        fold="fold"))
        out.append(dict(_front_line(tor, [1.3, 1.3 + 0.26 * ln], [sg * 0.96, sg * (0.96 - 0.2 * ln)], lift, 0.7),
                        fold="fold"))
    if g in ("blouse", "shirt", "sailor") and any(x in garments for x in ("skirt", "pants", "shorts")):
        # the waistband: a skirt's sits a little above the waist joint, trousers' at it
        t0 = 2.86 if "skirt" in garments else 3.06
        for i, x in enumerate((-0.64, -0.24, 0.16, 0.54)):
            dt = 0.04 * (i % 2)
            out.append(dict(_front_line(tor, [t0 + 0.02, t0 - 0.16 - dt, t0 - 0.3 - dt], [x - 0.07, x, x + 0.06],
                                        lift, 0.75), fold="fold"))
    return out


def _limb_tops(J, F, tpl: Dict[str, float], h: float, k: float) -> None:
    """Where the drawn upper arm and thigh start (``top-upperarm-<s>``, ``top-thigh-<s>`` in J): the arm's round
    top sits a little below the shoulder line, so the trunk's shoulder runs into a deltoid instead of a ball above
    it; the thigh starts inside the hip, so the thigh's outer edge continues the hip line instead of bulging out
    of it. The knees and elbows stay as posed."""
    C, P = F["chest"], F["pelvis"]
    r_th = THIGH[0][1] * h * k
    for s in "rl":
        J[f"top-upperarm-{s}"] = J[f"shoulder-{s}"] - C[:, 1] * 0.14 * h
        H = J[f"hip-{s}"]
        cur = float((H - J["pelvis"]) @ P[:, 0])
        want = math.copysign(max(0.12 * h, min(abs(cur), tpl["hip"] * h - 0.92 * r_th)), cur if cur else 1.0)
        # the thigh root sits a little in front of the hip joint: the leg grows from the front of the pelvis
        J[f"top-thigh-{s}"] = H + P[:, 0] * (want - cur) - P[:, 1] * 0.03 * h + P[:, 2] * 0.025 * h


def _limb_cover(limbs: Limbs, J, s, kind, t0, t1, ease, scale=1.08):
    """A garment piece over a limb: t0..t1 along ``kind`` (upperarm / forearm / thigh / shin), or along the whole
    limb with kind "arm" / "leg" (t from 0 at the top to 2 at the wrist / ankle). Its joints: the limb's joints at
    or inside its span (the top joint for a piece that starts above the knee / elbow)."""
    limb = {"upperarm": "arm", "forearm": "arm", "thigh": "leg", "shin": "leg", "arm": "arm", "leg": "leg"}[kind]
    off = 1.0 if kind in ("forearm", "shin") else 0.0
    u0, u1 = off + t0, off + t1
    keys = ("shoulder", "elbow", "wrist") if limb == "arm" else ("hip", "knee", "ankle")
    js = {f"{q}-{s}": J[f"{q}-{s}"] for i, q in enumerate(keys)
          if (i == 0 and u0 < 1.0) or (i > 0 and u0 - 1e-6 <= i <= u1 + 0.05)}
    ax, r = limbs.span(limb, s, u0, u1, 0, ease, scale)
    return ax, r, js


def _clothes(el, body, J, F, h, k, tor: Torso, garments: dict, motion, hands, grips, rig, subj,
             eye=None) -> List[dict]:
    out: List[dict] = []
    L = tor.limbs
    order = sorted(garments, key=lambda g: F3.LAYER.get(g, 3))
    inner_top = next((g for g in ("sailor", "blouse", "shirt", "dress") if g in garments), None)
    for g in order:
        o = garments[g] or {}
        ease = EASE.get(g, 0.02) * h
        lay = F3.LAYER.get(g, 3)
        bias = -0.007 * h * (lay + 1)
        loose = str(o.get("fit") or ("loose" if g in ("hoodie", "coat") else "tight")) == "loose"
        if loose:
            ease *= 1.6
        if g in TOPS:
            outer = g in OUTER
            # a blazer or jacket ends at the hip bone, a hoodie at the hips, a coat below the crotch
            t1 = {"blazer": 4.15, "jacket": 3.8, "hoodie": 4.1, "coat": 5.3}.get(g, 3.0 if g == "dress" else 4.6)
            extra = []
            if g == "coat":
                c, X, Z, a, b = tor.at(5.0)
                c2 = c - F["pelvis"][:, 1] * 0.08 * h
                extra = [(c2, X, Z, tor.at(4.0)[3] * 1.0, b * 1.05)]
            tb1 = min(t1, 5.0) - (0.27 if g == "hoodie" else 0.0)      # a hoodie ends in its ribbed band
            ax, a, dr, fr = tor.tube(0, tb1, ease, n=9 if outer else 8, extra=extra)
            if outer:
                a, dr = _boxy(g, a, dr, tb1, len(ax) - len(extra), h)
            elif g != "dress" and not any(x in garments for x in OUTER):
                a, dr = _loose_top(g, a, dr, tb1, len(ax) - len(extra),
                                   any(x in garments for x in ("skirt", "pants", "shorts")), loose,
                                   band=2.8 if "skirt" in garments else 3.0)
            body_part = _tube(g, g, subj, "clothes", ax, a, {"neck": J["neck"], "shoulder-r": J["shoulder-r"],
                                                               "shoulder-l": J["shoulder-l"], "hip-r": J["hip-r"],
                                                               "hip-l": J["hip-l"], "waist": J["spine"]},
                              frames=fr, depth_ratio=dr, round_start=False, round_end=False, open_end=True,
                              open_start=True, n_rings=16, n_pts=24, bias=bias)
            out.append(body_part)
            body_part["details"] += _waist_folds(F, tor, ease + 0.004 * h)
            body_part["details"] += _top_folds(g, garments, tor, ease + 0.004 * h, not is_male(subj, el))
            if g in ("shirt", "blouse", "sailor", "dress") and not any(x in garments for x in OUTER):
                body_part["details"] += _back_folds(tor, ease + 0.004 * h,
                                                    any(x in garments for x in ("skirt", "pants", "shorts")))
            if g == "sailor":
                out += _sailor_collar(tor, J, h, subj, ease, eye)
            if g in ("blouse", "shirt", "blazer", "jacket", "coat") and (g == inner_top or not inner_top):
                # the collar wraps the neck: a band round the neck base, set back so the neck stays in front and
                # the band shows at its sides and behind it
                rn = NECK * h * k
                Yn = unit(J["neck-top"] - J["neck"])
                b0 = J["neck"] - Yn * 0.01 * h
                band = _tube(f"{g}-collar-band", g if g == inner_top else "collar", subj, "clothes",
                             [b0, b0 + Yn * 0.075 * h], [rn * 1.5, rn * 1.38], {"collar": None},
                             round_start=False, round_end=False, open_end=True, open_start=True, n_rings=4,
                             bias=0.5 * rn + 0.004 * h)
                out.append(band)
            # sleeves
            sleeve = str(o.get("sleeve") or ("short" if g == "dress" else "long"))
            trim = g in ("blazer", "coat") and o.get("trim", True) is not False
            pj = g == "shirt" and loose          # a loose shirt (pajamas): white piping at the cuffs, a placket
            s_end = 0.85 if g == "hoodie" else 0.97          # a hoodie's sleeve ends in its ribbed cuff
            for s in "rl":
                if sleeve == "none":
                    continue
                sc = 1.05 if outer else 1.03
                if sleeve == "short":
                    axs, rs, js = _limb_cover(L, J, s, "upperarm", 0.0, 0.5, ease, sc)
                    # a short sleeve stands off the arm: its opening wider than the arm, drooping on the low side
                    axs, rs, fd = _hang(axs, rs, eye, h, f"{subj}-{g}-{s}", sag=0.075, flare=0.0875, notches=0, lead=0.35,
                                        motion=motion)
                    out.append(_tube(f"{g}-sleeve-{s}", g, subj, f"arm-{s}", axs, rs, js, round_end=False,
                                     open_end=True, bias=bias - 0.002 * h, n_rings=len(axs), poly_only=True))
                    out[-1]["details"] += fd
                    continue
                axs, rs, js = _limb_cover(L, J, s, "upperarm", 0.0, 1.0, ease, sc)
                axf, rf, jf = _limb_cover(L, J, s, "forearm", 0.0, s_end, ease * 1.15, sc * 1.05)
                # cloth hangs off the elbow: the sleeve narrows little toward the cuff (wider than the wrist, a
                # cuff opening the hand comes out of), a jacket's least
                loose_k = 0.92 if outer else 0.8
                rf = np.maximum(rf, float(rf[0]) * loose_k)
                # how the sleeve hangs: a jacket's stiff cloth least, a loose shirt (pajamas) most
                hang = {"blazer": 0.6, "coat": 0.7, "jacket": 0.8, "hoodie": 1.2}.get(g, 1.0) * (1.15 if loose else 1.0)
                Ew = J[f"elbow-{s}"]
                inner = unit(J[f"shoulder-{s}"] - Ew) + unit(J[f"wrist-{s}"] - Ew)
                if L.merged("arm", s):
                    # a straight-ish arm: one sleeve from the shoulder to the cuff, a little looser toward the wrist
                    axm, rm, jm = _limb_cover(L, J, s, "arm", 0.0, 1.0 + s_end, ease, sc)
                    rm = rm * np.linspace(1.0, 1.05, len(rm)) + np.linspace(0.0, 0.15 * ease, len(rm))
                    u_ = np.linspace(0.0, 1.0 + s_end, len(rm))
                    rm = np.where(u_ > 1.0, np.maximum(rm, float(np.interp(1.0, u_, rm)) * loose_k), rm)
                    axm, rm, fd = _hang(axm, rm, eye, h, f"{subj}-{g}-{s}", sag=0.075 * hang, flare=0.05 * hang, lead=0.35,
                                        bend_u=1.0 / (1.0 + s_end), bend_dir=inner, bunch=0.03 * hang,
                                        notches=3, motion=motion)
                    up = _tube(f"{g}-sleeve-{s}", g, subj, f"arm-{s}", axm, rm, jm, round_end=False, open_end=True,
                               bias=bias - 0.002 * h, n_rings=len(axm), poly_only=True)
                    up["details"] += fd
                    lo = up
                    r_end = float(rm[-1])
                else:
                    axs, rs, fd = _hang(axs, rs, eye, h, f"{subj}-{g}-u{s}", sag=0.0625 * hang, notches=1, lead=0.35,
                                        motion=motion)
                    rf = rf * np.linspace(1.0, 1.06, len(rf))
                    axf, rf, fd2 = _hang(axf, rf, eye, h, f"{subj}-{g}-f{s}", sag=0.05 * hang, flare=0.05 * hang,
                                         bend_u=0.0, bend_dir=inner, bunch=0.035 * hang, notches=2, motion=motion)
                    r_end = float(rf[-1])
                    up = _tube(f"{g}-sleeve-{s}", g, subj, f"arm-{s}", axs, rs, js, bias=bias - 0.002 * h,
                               n_rings=len(axs), poly_only=True)
                    lo = _tube(f"{g}-forearm-{s}", g, subj, f"arm-{s}", axf, rf, jf,
                               round_end=False, open_end=True, bias=bias - 0.003 * h, n_rings=len(axf), poly_only=True)
                    up["details"] += fd
                    lo["details"] += fd2
                    # compression folds inside a hard-bent elbow
                    for fl in _fold_lines(J[f"shoulder-{s}"], J[f"elbow-{s}"], J[f"wrist-{s}"], float(rs[-1]), 2,
                                          0.18 * h, min_bend=60.0):
                        lo["details"].append({"pts": fl, "w": 0.75, "fold": "fold"})
                # the armpit: two short folds fanning from the inside of the sleeve's top down the arm
                up["details"] += _armpit_folds(axs, rs, tor, s)
                # a cuff band at the wrist (no seam ring round the shoulder: that reads as a mannequin's joint)
                cax, crr = (axm, rm) if lo is up else (axf, rf)
                jc_ = int(round(0.94 * (len(cax) - 1)))
                cuff = _band(cax[jc_], cax[-1] - cax[jc_ - 2], float(crr[jc_]) * 1.03, eye)
                lo["details"].append(dict(cuff, w=0.55))
                out += [up] if lo is up else [up, lo]
                if trim or g == "sailor" or pj:
                    # a trim band (a blazer), the sailor's cuff in the collar colour, a pajama cuff's piping
                    c0 = 0.88 if trim else 0.9 if pj else 0.8
                    _, _, jc = _limb_cover(L, J, s, "forearm", c0, 0.96, ease * 1.15 + 0.003 * h, sc * 1.05)
                    # on the hung sleeve's own end, so the band sits on its opening
                    us_ = np.linspace(0.0, 1.0, len(cax))
                    f0 = 1.0 - (1.0 - c0) * (s_end / (1.0 + s_end) if lo is up else 1.0) * 1.1
                    sel = us_ >= f0
                    axc, rc = cax[sel], crr[sel] + 0.004 * h
                    if len(axc) < 2:
                        axc, rc = cax[-2:], crr[-2:] + 0.004 * h
                    out.append(_tube(f"{g}-trim-{s}", "trim" if trim else "collar" if pj else "sailor-collar", subj,
                                     f"arm-{s}", axc,
                                     rc, jc, round_start=False, round_end=False, open_end=True, open_start=True, bias=bias - 0.006 * h,
                                     n_rings=5))
            # the front: an open V shows the shirt; lapels, buttons; a blouse collar
            if outer and g != "hoodie" and _faces(tor, 1.2, 0.0, eye):
                # a jacket over nothing named closes over a white shirt (never a bare chest)
                style = str(o.get("style") or ("open" if g == "jacket" and inner_top else "closed"))
                apex_t = 1.9 if style == "closed" else 4.4
                lift = ease + 0.006 * h
                vpts = [tor.front(0.15, 0.62, lift), tor.front(0.15, -0.62, lift)]
                vpts += [tor.front(apex_t * f + 0.15 * (1 - f), -0.62 * (1 - f), lift) for f in np.linspace(0.2, 1, 5)]
                vpts += [tor.front(apex_t * f + 0.15 * (1 - f), 0.62 * (1 - f), lift) for f in np.linspace(1, 0.2, 5)[1:]]
                inner_mat = inner_top or "collar"
                P_, N_ = _fan_samples(np.array(vpts), tor.at(1.5)[2])
                out.append(_blob(f"{g}-v", inner_mat, subj, "clothes", P_, N_, {"neck": J["neck"]}, rad=0.1 * h,
                                 hull=False, poly3=np.array(vpts), decal=[g]))
                lapels: List[dict] = []
                lap_end = min(apex_t, 2.0)
                for sg in (1.0, -1.0):
                    # the notched lapel: a panel folded back along the V from the collar to the top button, a
                    # step lighter than the cloth (it catches the light), the notch cut between collar and lapel
                    tx = [(0.15 + (lap_end - 0.15) * f, sg * 0.62 * (1 - f) + sg * 0.03 * f)
                          for f in np.linspace(0.0, 1.0, 6)]
                    tx += [(lap_end * 0.97, sg * 0.1), (1.35, sg * 0.66), (0.92, sg * 0.9), (0.8, sg * 0.66),
                           (0.7, sg * 0.9), (0.38, sg * 0.98), (0.12, sg * 0.9)]
                    lp = np.array([tor.front(t, x, lift + 0.002 * h) for t, x in tx])
                    P_, N_ = _fan_samples(lp, tor.at(1.0)[2])
                    lap = _blob(f"{g}-lapel-{'r' if sg > 0 else 'l'}", g, subj, "clothes", P_, N_,
                                {"lapel": None}, rad=0.1 * h, hull=False, poly3=lp, decal=[g],
                                dl=5.0, subregion=f"{subj}-lapels")
                    # the gorge: the seam where the collar meets the lapel, from the notch toward the V
                    lap["details"].append(_front_line(tor, [0.8, 0.62], [sg * 0.66, sg * 0.5], lift + 0.003 * h,
                                                      0.45))
                    lapels.append(lap)
                    # hip pockets: a flap line on each side
                    if t1 > 3.9:
                        body_part["details"].append(_front_line(tor, [3.55, 3.6], [sg * 0.3, sg * 0.72], lift,
                                                                0.42))
                # a breast pocket on her left
                body_part["details"].append(_front_line(tor, [1.45, 1.42], [-0.32, -0.66], lift, 0.42))
                if style == "closed":
                    # the front edge from the top button to the hem, a little off the middle
                    ts_ = np.linspace(apex_t, min(t1, 5.0) - 0.05, 6)
                    body_part["details"].append(_front_line(tor, ts_, [0.04 + 0.03 * (tt - apex_t) / 3 for tt in ts_],
                                                            lift, 0.5))
                if not inner_top:
                    # the shirt's collar points inside the V
                    for sg in (1.0, -1.0):
                        cpts = np.array([tor.front(0.1, sg * 0.6, lift * 0.9), tor.front(0.75, sg * 0.42, lift * 0.9),
                                         tor.front(0.5, sg * 0.05, lift * 0.9), tor.front(0.12, sg * 0.04, lift * 0.9)])
                        P_, N_ = _fan_samples(cpts, tor.at(0.5)[2])
                        out.append(_blob(f"{g}-shirt-collar-{'r' if sg > 0 else 'l'}", "collar", subj, "clothes", P_,
                                         N_, {"collar": None}, rad=0.08 * h, poly3=cpts,
                                         decal=[g, f"{g}-v"]))
                out += lapels
                if style == "closed":
                    for tt in (apex_t + 0.35, apex_t + 1.1):
                        if tt < 5.0:
                            c = tor.front(tt, 0.0, lift)
                            from .render3d import ell_prim
                            out.append(_solid(f"{g}-button", "trim" if trim else "button", subj, "clothes",
                                              [ell_prim(c, np.eye(3), (0.028 * h,) * 3)], rad=0.03 * h,
                                              bias=bias - 0.02 * h))
            if pj and not any(x in garments for x in OUTER) and _faces(tor, 1.2, 0.0, eye):
                # the pajama top's front: a placket from the collar to the hem and its white buttons
                lift = ease + 0.006 * h
                t_end = 3.0 if any(x in garments for x in ("pants", "skirt", "shorts")) else min(t1, 5.0)
                ts_ = np.linspace(0.55, t_end - 0.08, 7)
                body_part["details"].append(_front_line(tor, ts_, [0.05] * len(ts_), lift, 0.55))
                from .render3d import ell_prim
                for tt in np.linspace(0.9, t_end - 0.35, 4):
                    out.append(_solid(f"{g}-button", "collar", subj, "clothes",
                                      [ell_prim(tor.front(tt, 0.05, lift), np.eye(3), (0.026 * h,) * 3)],
                                      rad=0.03 * h, bias=bias - 0.02 * h))
            if g in ("blouse", "shirt") and _faces(tor, 0.4, 0.0, eye):
                # the collar points (inside a jacket's V they sit narrower, under its lapels)
                kx = 0.62 if any(x in garments for x in OUTER if x != "hoodie") else 1.0
                for sg in (1.0, -1.0):
                    cpts = np.array([tor.front(0.0, sg * 0.9 * kx, ease + 0.01 * h),
                                     tor.front(0.75, sg * 0.75 * kx, ease + 0.012 * h),
                                     tor.front(0.55, sg * 0.08, ease + 0.012 * h), tor.front(0.05, sg * 0.05, ease + 0.01 * h)])
                    P_, N_ = _fan_samples(cpts, tor.at(0.5)[2])
                    out.append(_blob(f"{g}-collar-{'r' if sg > 0 else 'l'}", g, subj, "clothes", P_, N_,
                                     {"collar": None}, rad=0.08 * h, poly3=cpts,
                                     decal=[g] + [f"{x}-v" for x in OUTER] + list(OUTER)))
            if g == "dress":
                out += _shell_parts(F3.garment_prims(rig, "x", "skirt", {"length": o.get("length", "knee"),
                                                                       "style": "flared"}, motion, hands, grips),
                                    g, subj, tor, h, bias + 0.002 * h, legs=_legs_of(J, h, k, L))
            if g == "hoodie":
                out += _hoodie_parts(tor, J, F, L, h, subj, ease, bias, eye, body_part, t1)
            if g == "coat":
                out += _shell_parts(F3.garment_prims(rig, "x", "coat", o, motion, hands, grips), g, subj, tor, h,
                                    bias - 0.03 * h, only="coat-tails", legs=_legs_of(J, h, k, L))
        elif g == "skirt":
            out += _shell_parts(F3.garment_prims(rig, "x", "skirt", o, motion, hands, grips), g, subj, tor, h, bias,
                                legs=_legs_of(J, h, k, L))
        elif g in ("pants", "shorts"):
            # the seat hugs the hips (shorts a little closer than trousers: no balloon over the hips)
            ax, a, dr, fr = tor.tube(3.0, 5.0, ease * (0.4 if g == "shorts" else 0.6), n=5)
            out.append(_tube(g, g, subj, "clothes", ax, a, {"hip-r": J["hip-r"], "hip-l": J["hip-l"],
                                                             "waist": J["spine"]},
                             frames=fr, depth_ratio=dr, round_start=False, round_end=True, n_rings=8, n_pts=20,
                             bias=bias))
            # the waistband and the fly (drawn only where nothing covers them)
            lift_p = ease * 0.6 + 0.004 * h
            xs_ = np.linspace(-0.92, 0.92, 9)
            out[-1]["details"].append(_front_line(tor, [3.28] * 9, xs_, lift_p, 0.45))
            if g == "pants":
                out[-1]["details"].append(_front_line(tor, [3.3, 3.8, 4.3, 4.55], [0.12, 0.13, 0.1, 0.02], lift_p,
                                                      0.42))
            for s in "rl":
                t1 = 0.55 if g == "shorts" else 1.0
                whole = g == "pants" and L.merged("leg", s)
                if whole:
                    # a straight-ish leg: one trouser leg from the hip to the hem, its line falling straight from
                    # the front of the thigh over the knee (cloth does not follow the calf)
                    axs, rs, js = _limb_cover(L, J, s, "leg", 0.0, 1.98, ease, 1.06)
                    u = np.linspace(0.0, 1.98, len(rs))
                    rs = np.maximum(rs, np.interp(u, [0.0, 0.9, 1.3, 1.98], [0.0, 1.0, 0.98, 0.82]) *
                                    L.radius("leg", s, 0.9) * 1.1 + ease)
                    rs[-1] *= 1.12
                    Kn = J[f"knee-{s}"]
                    inner = unit(J[f"hip-{s}"] - Kn) + unit(J[f"ankle-{s}"] - Kn)
                    # the leg falls straight from the seat over the knee to a break over the shoe; zigzag folds
                    # notch its back behind the knee
                    axs, rs, fd = _hang(axs, rs, eye, h, f"{subj}-{g}-{s}", sag=0.05, flare=0.045,
                                        bend_u=1.0 / 1.98, bend_dir=inner, bunch=0.02, notches=3,
                                        notch_depth=0.025, motion=motion, drop=(0.15, 0.95))
                    th = _tube(f"{g}-{s}", g, subj, f"leg-{s}", axs, rs, js, round_end=False, open_end=True,
                               bias=bias - 0.002 * h, n_rings=len(axs), poly_only=True)
                    th["details"] += fd
                else:
                    axs, rs, js = _limb_cover(L, J, s, "thigh", 0.0, t1, ease * (0.6 if g == "shorts" else 1.0),
                                              1.02 if g == "shorts" else 1.06)
                    # a thigh across gravity (sitting, a raised knee): the cloth droops under it; shorts flare
                    axs, rs, fd = _hang(axs, rs, eye, h, f"{subj}-{g}-{s}", sag=0.05,
                                        flare=0.075 if g == "shorts" else 0.0, notches=1, notch_depth=0.0225,
                                        motion=motion)
                    th = _tube(f"{g}-{s}", g, subj, f"leg-{s}", axs, rs, js, round_end=False, open_end=g == "shorts",
                               bias=bias - 0.002 * h, n_rings=len(axs), poly_only=True)
                    th["details"] += fd
                out.append(th)
                if whole:
                    jb = int(round(0.93 * (len(axs) - 1)))
                    sa = unit(axs[-1] - axs[jb - 3])
                    brk = _band(axs[jb], sa, float(rs[jb]) * 1.02, eye, n=9)
                    if eye is not None:
                        q = brk["pts"][2:7].copy()
                        q[1:4] -= sa * float(rs[jb]) * np.array([0.25, 0.45, 0.25])[:, None]
                        th["details"].append({"pts": q, "w": 0.75, "fold": "fold"})
                    th["details"] += _trouser_folds(axs, rs, J, s, eye)
                elif g == "pants":
                    axl, rl, jl = _limb_cover(L, J, s, "shin", 0.0, 0.98, ease * 1.2, 1.12)
                    # the hem widens a little and breaks over the shoe
                    rl = np.maximum(rl, float(rl[0]) * 0.93)      # a straight drop from the knee, not the calf
                    rl[-1] *= 1.18
                    rl[-2] *= 1.06
                    Kn = J[f"knee-{s}"]
                    inner = unit(J[f"hip-{s}"] - Kn) + unit(J[f"ankle-{s}"] - Kn)
                    axl, rl, fd = _hang(axl, rl, eye, h, f"{subj}-{g}-sh{s}", sag=0.0375, flare=0.03, bend_u=0.0,
                                        bend_dir=inner, bunch=0.03, notches=2, notch_depth=0.025, motion=motion)
                    lo = _tube(f"{g}-shin-{s}", g, subj, f"leg-{s}", axl, rl, jl, round_end=False, open_end=True,
                               bias=bias - 0.003 * h, n_rings=len(axl), poly_only=True)
                    lo["details"] += fd
                    for fl in _fold_lines(J[f"hip-{s}"], J[f"knee-{s}"], J[f"ankle-{s}"], float(rl[0]), 2, 0.22 * h):
                        lo["details"].append({"pts": fl, "w": 0.8, "fold": "fold"})
                    sa = unit(axl[-1] - axl[0])
                    brk = _band(axl[0] + (axl[-1] - axl[0]) * 0.9, sa, float(rl[-2]) * 1.02, eye, n=9)
                    if eye is not None:
                        q = brk["pts"][2:7].copy()
                        q[1:4] -= sa * float(rl[-2]) * np.array([0.25, 0.45, 0.25])[:, None]
                        lo["details"].append({"pts": q, "w": 0.75, "fold": "fold"})
                    out.append(lo)
        elif g in ("socks", "thigh-highs"):
            for s in "rl":
                if g == "thigh-highs":
                    axs, rs, js = _limb_cover(L, J, s, "thigh", 0.45, 1.0, ease, 1.0)
                    out.append(_tube(f"{g}-thigh-{s}", g, subj, f"leg-{s}", axs, rs, js, round_start=False,
                                     open_start=True, bias=bias))
                    t0 = 0.0
                else:
                    t0 = 0.42
                if g == "thigh-highs" and L.merged("leg", s):
                    # one stocking from mid-thigh to the ankle: no seam at the knee
                    out.pop()
                    axs, rs, js = _limb_cover(L, J, s, "leg", 0.45, 2.0, ease, 1.0)
                    out.append(_tube(f"{g}-{s}", g, subj, f"leg-{s}", axs, rs, js, round_start=False,
                                     open_start=True, bias=bias, n_rings=24))
                    continue
                axs, rs, js = _limb_cover(L, J, s, "shin", t0, 1.0, ease, 1.0)
                out.append(_tube(f"{g}-{s}", g, subj, f"leg-{s}", axs, rs, js, round_start=g == "thigh-highs",
                                 open_start=g == "socks", bias=bias))
        elif g == "boots":
            for s in "rl":
                axs, rs, js = _limb_cover(L, J, s, "shin", 0.5, 1.0, 0.03 * h, 1.1)
                out.append(_tube(f"{g}-{s}", g, subj, f"foot-{s}", axs, rs, js, round_start=False, open_start=True,
                                 bias=bias))
        elif g in ("tie", "ribbon"):
            continue                    # tied at the collar after the tops (see _neckwear)
        elif g == "scarf":
            for i, pr in enumerate(F3.garment_prims(rig, "x", g, o, motion, hands, grips)):
                if pr["t"] not in ("ell", "rcone", "cyl"):
                    continue
                # on the slim trunk: pulled in toward the spine as much as the trunk is slimmer
                pr = _slim_prim(pr, tor)
                out.append(_solid(f"{g}-{pr['piece']}-{i}", g, subj, "clothes", [pr], rad=0.05 * h, bias=-0.03 * h))
    out += _neckwear(garments, tor, J, h, subj, inner_top, eye)
    out += _hem_shadow(garments, tor, h, subj, eye)
    return out


HEM_T = {"blazer": 4.15, "jacket": 3.8, "hoodie": 4.1}


def _hem_shadow(garments: dict, tor: "Torso", h: float, subj: str, eye) -> List[dict]:
    """The shadow a jacket's hem casts on the trousers (or skirt) under it: a dark band following the hem, so the
    jacket reads as a layer standing off the body, not one suit with the legs."""
    top = next((g for g in ("blazer", "jacket", "hoodie") if g in garments), None)
    low = [g for g in ("pants", "shorts", "skirt") if g in garments]
    if not top or not low or not _faces(tor, HEM_T[top], 0.0, eye):
        return []
    t1 = HEM_T[top]
    lift = EASE.get(low[0], 0.02) * h + 0.01 * h
    xs = np.linspace(-0.97, 0.97, 13)
    # deeper in the middle, where the hem stands furthest off the body; a little lower at the sides
    up = [tor.front(t1 - 0.05, x, lift) for x in xs]
    dn = [tor.front(t1 + 0.2 + 0.08 * (1 - x * x), x, lift) for x in xs[::-1]]
    P3 = np.array(up + dn)
    P_, N_ = _fan_samples(P3, tor.at(t1)[2], 3)
    over = [n for g in low for n in (g, f"{g}-r", f"{g}-l", f"{g}-shin-r", f"{g}-shin-l")]
    return [_blob(f"{top}-hem-shadow", low[0], subj, "clothes", P_, N_, {"waist": None}, rad=0.1 * h, hull=False,
                  poly3=P3, decal=over, line=False, dl=-9.0, subregion=f"{subj}-{low[0]}-shadow")]


# ============================================================================================ neckwear

def _faces(tor: "Torso", t: float, x: float, eye, back: bool = False, min_cos: float = 0.05) -> bool:
    """Whether the trunk's surface at (t, x) (its front, or its back) faces the viewer: a flat mark painted on the
    trunk (an open V, a lapel, a collar flap) is drawn only on the side that shows."""
    if eye is None:
        return not back
    c, X, Z, a, b = tor.at(t)
    x = float(np.clip(x, -0.98, 0.98))
    zs = math.sqrt(1 - x * x) * (-1.0 if back else 1.0)
    p = c + X * a * x + Z * b * zs
    n = unit(X * x / max(a, 1e-6) + Z * zs / max(b, 1e-6))
    return float(n @ unit(np.asarray(eye, float) - p)) > min_cos


def _front_plane(tor: "Torso", t: float, lift: float, x0: float = 0.0):
    """(centre, X her right, Y up, Z out) of the plane that touches the trunk's front at (t, x0)."""
    c = tor.front(t, x0, lift)
    _, X, Z, _, _ = tor.at(t)
    Y = unit(np.cross(Z, X))
    return c, X, Y, Z


def _flat(name: str, mat: str, subj: str, P3: np.ndarray, normal: np.ndarray, rad: float, bias: float,
          joints=None, **kw) -> dict:
    """A flat piece of cloth (a ribbon loop, a tie, a collar flap): a 3D polygon with one normal."""
    P3 = np.asarray(P3, float)
    n = unit(normal)
    return _part(name, "blob", mat, subj, "clothes", joints or {"collar": None}, rad=rad, flat3=P3, normal=n,
                 pts=P3, nrm=np.repeat(n[None], len(P3), 0), bias=bias, **kw)


def _smooth_closed2(P: np.ndarray, n: int = 40) -> np.ndarray:
    """A closed 2D polygon rounded through its corners (Catmull-Rom), ``n`` points."""
    from .shape2d import _catmull
    P = np.asarray(P, float)
    Q = _catmull(np.vstack([P, P[:1]]), n + 1)
    return Q[:-1]


# a bow in head heights (u to her right, v up), drawn as an anime illustrator draws it: two rounded loops pinched
# into a knot, two tails hanging from the knot with a V-cut end
BOW_LOOP = [(0.03, 0.028), (0.09, 0.075), (0.17, 0.085), (0.21, 0.03), (0.2, -0.035), (0.15, -0.07), (0.08, -0.05),
            (0.03, -0.022)]
BOW_TAIL = [(0.012, -0.02), (0.05, -0.025), (0.1, -0.19), (0.082, -0.172), (0.06, -0.205), (0.022, -0.03)]
BOW_KNOT = [(-0.04, 0.034), (0.04, 0.034), (0.034, -0.034), (-0.034, -0.034)]


def bow_parts(name: str, mat: str, subj: str, c: np.ndarray, X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
              size: float, bias: float) -> List[dict]:
    """A ribbon bow lying on a surface at ``c`` (frame X her right, Y up, Z out): tails behind the loops, the knot
    in front; ``size`` = the head height (metres) the shape above is measured in."""
    def lift(uv, dz):
        uv = np.asarray(uv, float) * size
        return c + np.outer(uv[:, 0], X) + np.outer(uv[:, 1], Y) + Z * dz * size
    out = []
    for sg, tag, tilt in ((1.0, "r", 0.0), (-1.0, "l", 0.012)):
        tail = np.array([(sg * u + sg * tilt * v / 0.2, v) for u, v in BOW_TAIL])
        out.append(_flat(f"{name}-tail-{tag}", mat, subj, lift(tail, 0.0), Z, 0.05 * size,
                         bias - 0.002 * size))
    for sg, tag in ((1.0, "r"), (-1.0, "l")):
        loop = _smooth_closed2(np.array([(sg * u, v) for u, v in BOW_LOOP]), 28)
        out.append(_flat(f"{name}-loop-{tag}", mat, subj, lift(loop, 0.003), Z, 0.08 * size,
                         bias - 0.004 * size))
        # the crease where the loop pinches into the knot
        out[-1]["details"].append({"pts": lift([(sg * 0.05, 0.02), (sg * 0.1, 0.0), (sg * 0.05, -0.015)],
                                               0.0035), "w": 0.6, "fold": "fold"})
    knot = _smooth_closed2(np.array(BOW_KNOT), 16)
    out.append(_flat(f"{name}-knot", mat, subj, lift(knot, 0.006), Z, 0.04 * size, bias - 0.006 * size))
    return out


def _hoodie_parts(tor: "Torso", J, F, L: "Limbs", h: float, subj: str, ease: float, bias: float, eye,
                  body: dict, t1: float) -> List[dict]:
    """What makes a hoodie read as one: the hood bunched in a thick roll round the back and sides of the neck (its
    bulk hanging on the back), two drawstrings with tips down the chest, a kangaroo pocket on the belly with slanted
    hand openings, and ribbed bands at the cuffs and the hem that gather the loose cloth."""
    out: List[dict] = []
    c, X, Z, a, b = tor.at(0.3)
    Y = unit(np.cross(Z, X))
    rn = max(a, b) * 1.0 + 0.04 * h
    # the hood's roll: a horseshoe round the neck, thick at the back, thinner where it ends beside the throat
    ang = np.linspace(-1.0, 1.0, 13)
    pts, rad = [], []
    for u in ang:
        th = u * math.radians(132)
        # the back of the roll rises behind the neck (the hood's bulk), its front ends lie on the collarbones
        pts.append(c - Z * math.cos(th) * rn * 0.95 + X * math.sin(th) * rn +
                   Y * (0.12 * h * max(0.0, math.cos(th)) ** 2 - 0.02 * h))
        rad.append((0.09 + 0.07 * max(0.0, math.cos(th)) ** 2) * h)
    hood = _tube("hood", "hoodie", subj, "clothes", pts, rad, {"collar": None}, n_rings=20, n_pts=16,
                 bias=bias - 0.004 * h)
    out.append(hood)
    if _faces(tor, 0.8, 0.0, eye, back=True):
        # the hood lying on the back: a rounded panel from the neck down over the shoulder blades
        def back(t, x):
            c_, X_, Z_, a_, b_ = tor.at(t)
            x = float(np.clip(x, -0.98, 0.98))
            return c_ + X_ * a_ * x - Z_ * (b_ * math.sqrt(1 - x * x) + ease + 0.012 * h)
        tx = [(0.1, -0.62), (0.7, -0.66), (1.3, -0.5), (1.6, 0.0), (1.3, 0.5), (0.7, 0.66), (0.1, 0.62)]
        P3 = np.array([back(t, x) for t, x in tx])
        P_, N_ = _fan_samples(P3, -tor.at(0.8)[2])
        hb = _blob("hood-back", "hoodie", subj, "clothes", P_, N_, {"collar": None}, rad=0.12 * h, hull=False,
                   poly3=P3, decal=["hoodie"])
        hb["details"].append({"pts": np.array([back(t, 0.0) for t in (0.3, 0.8, 1.3)]), "w": 0.5, "fold": "fold"})
        out.append(hb)
    if _faces(tor, 1.2, 0.0, eye):
        lift = ease + 0.006 * h
        # the drawstrings from the hood's ends, falling a little apart, each ending in a tip
        for sg in (1.0, -1.0):
            body["details"].append(_front_line(tor, [0.4, 0.9, 1.4, 1.75], [sg * 0.22, sg * 0.25, sg * 0.27,
                                                                            sg * 0.26], lift, 0.8))
            body["details"].append(_front_line(tor, [1.78, 1.95], [sg * 0.26, sg * 0.255], lift, 1.6))
        # the kangaroo pocket: a band across the belly, its sides slanted openings for the hands
        top_t, bot_t = t1 - 1.25, t1 - 0.32
        body["details"].append(_front_line(tor, [top_t] * 5, list(np.linspace(-0.42, 0.42, 5)), lift, 0.55))
        for sg in (1.0, -1.0):
            body["details"].append(_front_line(tor, [top_t, top_t + 0.45, bot_t],
                                               [sg * 0.42, sg * 0.66, sg * 0.72], lift, 0.55))
            body["details"].append(dict(_front_line(tor, [top_t + 0.12, top_t + 0.5], [sg * 0.48, sg * 0.64],
                                                    lift, 0.4), fold="fold"))
    # the ribbed hem band: a little narrower than the body (the cloth blouses over it), rib lines across
    axh, ah, drh, frh = tor.tube(t1 - 0.3, t1 + 0.02, ease * 0.75, n=4)
    hem = _tube("hoodie-hem", "hoodie", subj, "clothes", axh, ah, {"hip-r": J["hip-r"], "hip-l": J["hip-l"]},
                frames=frh, depth_ratio=drh, round_start=False, round_end=False, open_start=True, open_end=True,
                n_rings=5, n_pts=24, bias=bias - 0.003 * h)
    for x in np.linspace(-0.85, 0.85, 11):
        hem["details"].append({**_front_line(tor, [t1 - 0.26, t1 - 0.03], [x, x], ease * 0.75 + 0.002 * h, 0.3),
                               "fold": "fold"})
    out.append(hem)
    # ribbed cuffs: snug at the wrist, the sleeve bunching over them
    for s in "rl":
        axc, rc, jc = _limb_cover(L, J, s, "forearm", 0.82, 0.98, 0.012 * h, 1.04)
        cuff = _tube(f"hoodie-cuff-{s}", "hoodie", subj, f"arm-{s}", axc, rc, jc, round_start=False,
                     round_end=False, open_start=True, open_end=True, n_rings=5, bias=bias - 0.008 * h)
        fa = unit(axc[-1] - axc[0])
        for f in np.linspace(0.15, 0.85, 4):
            q = axc[0] + (axc[-1] - axc[0]) * f
            cuff["details"].append(dict(_band(q, fa, float(np.mean(rc)) * 1.02, eye, n=7), w=0.3, fold="fold"))
        out.append(cuff)
    return out


SAILOR_V_T = 1.45          # where a sailor collar's V closes on the chest (trunk t: 0 neck .. 1 shoulders .. 3 waist)


def _band_poly(outer: np.ndarray, inner: np.ndarray, f0: float, f1: float) -> np.ndarray:
    """The strip between fractions f0 and f1 of the way from ``outer`` to ``inner`` (two paths, same length)."""
    a = outer + (inner - outer) * f0
    b = outer + (inner - outer) * f1
    return np.vstack([a, b[::-1]])


def _sailor_collar(tor: "Torso", J, h: float, subj: str, ease: float, eye) -> List[dict]:
    """A sailor collar (seifuku): in front two wide lapels from the shoulders down to a V on the chest, at the back a
    square flap over the shoulder blades; both in the collar colour (``sailor-collar``) edged with two white stripes.
    Each is a flat mark on the top, drawn on the side of the trunk that shows."""
    out: List[dict] = []
    lift = ease + 0.006 * h
    over = ["sailor", "sailor-sleeve-r", "sailor-sleeve-l"]
    V = SAILOR_V_T
    for sg in (1.0, -1.0):
        if not _faces(tor, 0.7, sg * 0.5, eye):
            continue
        tag = "r" if sg > 0 else "l"
        fs = np.linspace(0.0, 1.0, 9)
        # the neckline (inner edge) from behind the neck down to the V; the outer edge from the shoulder top
        inner = np.array([(V * f ** 1.25, sg * 0.92 * (1 - f) ** 1.1) for f in fs])
        outer_ = np.array([(0.62 + (V + 0.1 - 0.62) * f, sg * (0.96 * (1 - f) ** 0.75 + 0.02)) for f in fs])
        poly = np.vstack([outer_, inner[::-1]])
        P3 = np.array([tor.front(t, x, lift) for t, x in poly])
        P_, N_ = _fan_samples(P3, tor.at(0.8)[2])
        out.append(_blob(f"sailor-collar-{tag}", "sailor-collar", subj, "clothes", P_, N_, {"collar": None},
                         rad=0.1 * h, hull=False, poly3=P3, decal=over))
        for i, (f0, f1) in enumerate(((0.1, 0.16), (0.23, 0.29))):
            st = _band_poly(outer_, inner, f0, f1)
            S3 = np.array([tor.front(t, x, lift + 0.001 * h) for t, x in st])
            P_, N_ = _fan_samples(S3, tor.at(0.8)[2], 3)
            out.append(_blob(f"sailor-stripe-{tag}{i}", "collar", subj, "clothes", P_, N_, {"collar": None},
                             rad=0.02 * h, hull=False, poly3=S3, decal=[f"sailor-collar-{tag}"], line=False))
    if _faces(tor, 0.8, 0.0, eye, back=True):
        # the square flap on the back: from the shoulders to below the shoulder blades
        def back(t, x, lf=lift):
            c, X, Z, a, b = tor.at(t)
            x = float(np.clip(x, -0.98, 0.98))
            return c + X * a * x - Z * (b * math.sqrt(1 - x * x) + lf)
        bot = 1.75
        outer_ = [(0.62, 0.97), (1.0, 0.88), (bot, 0.8), (bot, -0.8), (1.0, -0.88), (0.62, -0.97)]
        neck = [(0.0, -0.85), (0.0, 0.85)]
        P3 = np.array([back(t, x) for t, x in outer_ + neck])
        P_, N_ = _fan_samples(P3, -tor.at(0.9)[2])
        out.append(_blob("sailor-flap", "sailor-collar", subj, "clothes", P_, N_, {"collar": None}, rad=0.12 * h,
                         hull=False, poly3=P3, decal=over))
        for i, d in enumerate((0.07, 0.14)):
            # a U of stripe along the sides and the bottom, inset by d (trunk units)
            o_ = [(0.62, 0.97 - d), (bot - d, 0.8 - d), (bot - d, -0.8 + d), (0.62, -0.97 + d)]
            i_ = [(0.62, -0.97 + d + 0.05), (bot - d - 0.06, -0.8 + d + 0.05), (bot - d - 0.06, 0.8 - d - 0.05),
                  (0.62, 0.97 - d - 0.05)]
            S3 = np.array([back(t, x, lift + 0.001 * h) for t, x in o_ + i_])
            P_, N_ = _fan_samples(S3, -tor.at(0.9)[2], 3)
            out.append(_blob(f"sailor-flap-stripe{i}", "collar", subj, "clothes", P_, N_, {"collar": None},
                             rad=0.02 * h, hull=False, poly3=S3, decal=["sailor-flap"], line=False))
    return out


def _neckwear(garments: dict, tor: "Torso", J, h: float, subj: str, inner_top: Optional[str],
              eye=None) -> List[dict]:
    """A tie and a ribbon tied at the collar of the drawn trunk (not floating on the mannequin's chest): a tie
    knotted under the collar points with its blade down the shirt front (only where the shirt shows: in a jacket's
    open V, over the shirt), a ribbon bow under the chin (at a sailor collar's V)."""
    out: List[dict] = []
    outer = next((g for g in OUTER if g in garments and g != "hoodie"), None)
    ease = EASE.get(inner_top or "shirt", 0.012) * h
    if "tie" in garments and _faces(tor, 1.0, 0.0, eye):
        lift = ease + 0.007 * h
        over = [x for x in (inner_top, "shirt", "blouse", "sailor", f"{outer}-v" if outer else None) if x]
        over += [f"{x}-shirt-collar-{s}" for x in OUTER for s in "rl"]
        # the knot: a small trapezoid just under the collar points
        knot_ts = [(0.34, -0.1), (0.34, 0.1), (0.6, 0.065), (0.6, -0.065)]
        kp = np.array([tor.front(t, x * 0.6, lift) for t, x in knot_ts])
        out.append(_flat("tie-knot", "tie", subj, kp, tor.at(0.5)[2], 0.03 * h, -0.006 * h, decal=over))
        # the blade: widening down the shirt front to a point above the belt
        ts = np.linspace(0.58, 2.55, 8)
        wid = np.interp(ts, [0.58, 2.3, 2.55], [0.055, 0.105, 0.105]) * h
        right = [tor.front(t, w / max(tor.at(t)[3], 1e-6), lift) for t, w in zip(ts, wid)]
        left = [tor.front(t, -w / max(tor.at(t)[3], 1e-6), lift) for t, w in zip(ts, wid)]
        tip = tor.front(2.78, 0.0, lift)
        blade = np.array(right + [tip] + left[::-1])
        tie = _flat("tie", "tie", subj, blade, tor.at(1.6)[2], 0.05 * h, -0.005 * h, decal=over)
        # the knot's dimple and a soft centre crease down the blade
        tie["details"].append({"pts": np.array([tor.front(t, 0.0, lift + 0.001 * h) for t in (0.75, 1.1, 1.5)]),
                               "w": 0.4, "fold": "fold"})
        out.append(tie)
    if "ribbon" in garments and _faces(tor, 0.6, 0.0, eye, min_cos=0.15):
        # tied in front of the collar (over the neck's base and the collar points): drawn on the front side only
        sailor = "sailor" in garments
        t0 = SAILOR_V_T + 0.02 if sailor else 0.5
        lift = ease + 0.03 * h
        c, X, Y, Z = _front_plane(tor, t0, lift)
        size = h * (1.3 if sailor else 1.05)
        out += bow_parts("ribbon", "ribbon", subj, c, X, Y, Z, size, -0.05 * h)
    return out


def _loose_top(g: str, a: np.ndarray, dr: np.ndarray, t1: float, n: int, tucked: bool,
               loose: bool, band: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """A shirt, blouse or dress bodice is cloth, not skin: below the chest it does not follow the waist in. Tucked
    into a skirt or trousers it blouses out a little over the waistband; worn out, it falls from the chest to the
    hem and opens a little there. ``band``: where the waistband it is tucked into sits (t down the trunk)."""
    a = np.asarray(a, float).copy()
    b = a * np.asarray(dr, float)
    ts = np.linspace(0.0, t1, n)
    i_ch = int(np.argmin(np.abs(ts - 1.9)))
    a_ch, b_ch = a[i_ch], b[i_ch]
    keep = 0.95 if loose else 0.9
    for i, t in enumerate(ts):
        if t <= 1.9 or (tucked and g != "dress" and t > band):
            continue                    # tucked in: under the waistband it stays inside the skirt or trousers
        f = min(1.0, (t - 1.9) / 0.6)
        a[i] = max(a[i], a[i] + (a_ch * keep - a[i]) * f)
        b[i] = max(b[i], b[i] + (b_ch * keep - b[i]) * f)
        if tucked and g != "dress" and band - 0.55 <= t <= band:
            a[i] *= 1.0 + 0.05 * math.sin(math.pi * (t - band + 0.55) / 0.55)   # the blouson over the waistband
        elif not tucked and g != "dress" and t > 3.4:
            a[i] *= 1.0 + 0.06 * min(1.0, (t - 3.4) / 1.0)                # the open hem
    return a, b / np.maximum(a, 1e-9)


def _boxy(g: str, a: np.ndarray, dr: np.ndarray, t1: float, n: int, h: float) -> Tuple[np.ndarray, np.ndarray]:
    """An outer top is cut, not skin-tight: padded shoulders (a blazer, a coat), and from the chest down it drops
    nearly straight to a boxy hem instead of following the waist in (a hoodie a little blouson)."""
    a = np.asarray(a, float).copy()
    b = a * np.asarray(dr, float)
    ts = np.linspace(0.0, t1, n)
    pad = {"blazer": 0.035, "jacket": 0.03, "coat": 0.035, "hoodie": 0.02}.get(g, 0.0) * h
    keep = {"blazer": 0.93, "jacket": 0.95, "coat": 0.95, "hoodie": 0.97}.get(g, 0.9)
    i_ch = int(np.argmin(np.abs(ts - 2.0)))
    a_ch, b_ch = a[i_ch], b[i_ch]
    for i, t in enumerate(ts):
        if 0.7 <= t <= 1.5:
            a[i] += pad * (1.0 - abs(t - 1.05) / 0.45) if abs(t - 1.05) < 0.45 else 0.0
        if t > 2.0:
            a[i] = max(a[i], a_ch * keep)
            b[i] = max(b[i], b_ch * keep)
    return a, b / np.maximum(a, 1e-9)


def _slim_prim(pr: dict, tor: Torso) -> dict:
    """A primitive made for the 3D mannequin's chest, moved onto the slimmer drawn trunk (toward the spine)."""
    c, X, Z, a, b = tor.at(1.3)
    Y = np.cross(Z, X)

    def mv(P):
        q = np.asarray(P, float) - c
        return c + X * (q @ X) * 0.8 + Z * (q @ Z) * 0.9 + Y * (q @ Y)
    out = dict(pr)
    for key in ("c", "a", "b"):
        if key in out:
            out[key] = mv(out[key])
    return out


def ndi_gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(x, float), sigma, mode="wrap")


def _fan_samples(poly3: np.ndarray, normal: np.ndarray, n: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Samples inside a small 3D polygon (a fan from its middle) with one normal."""
    c = poly3.mean(0)
    P = [c]
    m = len(poly3)
    for i in range(m):
        a, b = poly3[i], poly3[(i + 1) % m]
        for u in np.linspace(0, 1, n):
            for v in np.linspace(0, 1, n):
                if u + v <= 1:
                    P.append(c + u * (a - c) + v * (b - c))
    P = np.asarray(P)
    return P, np.repeat(unit(normal)[None], len(P), 0)


def _legs_of(J, h: float, k: float, limbs: Optional[Limbs] = None) -> List[tuple]:
    """The drawn thighs (down to just past the knee) as capsules (start, end, start radius, end radius) for the cloth
    to lie on: a chain along the drawn leg's axis, so the cloth clears the thigh's swell."""
    out = []
    for s in "rl":
        if limbs is not None:
            ax, r = limbs.span("leg", s, 0.0, 1.15, 7)
            out += [(ax[i], ax[i + 1], float(r[i]), float(r[i + 1])) for i in range(len(ax) - 1)]
            continue
        A = J.get(f"top-thigh-{s}", J[f"hip-{s}"])
        out.append((np.asarray(A, float), np.asarray(J[f"knee-{s}"], float), LEG_PROF[0][1] * h * k,
                    float(np.interp(1.0, [q[0] for q in LEG_PROF], [q[1] for q in LEG_PROF])) * h * k))
    return out


def _drape(P: np.ndarray, legs: List[tuple], margin: float) -> np.ndarray:
    """Cloth points pushed out of the thighs onto their surface (a skirt lies on a raised or seated thigh instead of
    the thigh poking through it)."""
    P = np.asarray(P, float).copy()
    for A, B, ra, rb in legs:
        d = B - A
        L2 = float(d @ d)
        if L2 < 1e-12:
            continue
        t = np.clip(((P - A) @ d) / L2, 0.0, 1.0)
        Q = A + t[:, None] * d
        v = P - Q
        dist = np.linalg.norm(v, axis=1)
        r = ra + (rb - ra) * t + margin
        hit = dist < r
        if hit.any():
            P[hit] = Q[hit] + v[hit] / np.maximum(dist[hit], 1e-9)[:, None] * r[hit, None]
    return P


def _seated(legs: Optional[List[tuple]]) -> bool:
    """Whether the thighs run out level (sitting): the first capsules of each leg chain point mostly sideways."""
    if not legs:
        return False
    ys = [abs(float(unit(B - A)[1])) for A, B, _, _ in legs if np.linalg.norm(B - A) > 1e-9]
    return bool(ys) and float(np.mean(ys)) < 0.5


def _rest_on(P: np.ndarray, legs: List[tuple], margin: float, widen: float = 1.3) -> np.ndarray:
    """Cloth points that hang below the top of a level thigh, inside the thigh's footprint seen from above, lifted
    onto it: a skirt lies on the lap and only falls where the thighs end (over the knees, at the sides). Next to a
    thigh (between the knees) the cloth sags from the thigh's top in a shallow hammock instead of a curtain; over
    the seat (behind the thigh roots) it lies on what she sits on."""
    P = np.asarray(P, float).copy()
    sup = np.full(len(P), -np.inf)
    for A, B, ra, rb in legs:
        d = (B - A) * np.array([1.0, 0.0, 1.0])
        L2 = float(d @ d)
        if L2 < 1e-12:
            continue
        t = ((P - A) @ d) / L2
        ok = (t >= -0.05) & (t <= 1.05)
        tc = np.clip(t, 0.0, 1.0)
        Q = A + tc[:, None] * (B - A)
        dh = np.linalg.norm((P - Q) * np.array([1.0, 0.0, 1.0]), axis=1)
        r = ra + (rb - ra) * tc
        rw = r * widen
        top = Q[:, 1] + r * np.sqrt(np.clip(1.0 - (dh / np.maximum(rw, 1e-9)) ** 2, 0.0, 1.0)) + margin
        # beside the thigh: a sag that deepens away from it (about half the distance, never below the thigh's axis
        # by more than its radius)
        sag = Q[:, 1] - np.clip(0.6 * (dh - rw), 0.0, r)
        tier = np.where(dh < rw, top, np.where(dh < 3.2 * r, sag, -np.inf))
        sup = np.where(ok, np.maximum(sup, tier), sup)
    lift = np.isfinite(sup) & (P[:, 1] < sup)
    P[lift, 1] = sup[lift]
    # over the seat, behind the thigh roots: nothing hangs below the thighs' undersides
    tops = [legs[0], legs[len(legs) // 2]]
    for A, B, ra, _ in tops:
        d = (B - A) * np.array([1.0, 0.0, 1.0])
        L2 = float(d @ d)
        if L2 < 1e-12:
            continue
        behind = ((P - A) @ d) / L2 < 0.2
        P[behind, 1] = np.maximum(P[behind, 1], float(A[1]) - ra - margin)
    return P


def _shell_parts(prims: List[dict], mat: str, subj: str, tor: Torso, h: float, bias: float,
                 only: Optional[str] = None, legs: Optional[List[tuple]] = None) -> List[dict]:
    """A skirt (or coat tails) from the 3D cloth shell: rings from the waist to the hem, narrowed at the waist to
    the drawn trunk, with pleat lines on the front. With ``legs`` the cloth flares less and lies on the thighs (it
    lifts over a raised thigh and drapes over the lap when seated)."""
    out = []
    seated = only != "coat-tails" and _seated(legs)
    for pr in prims:
        if pr["t"] != "shell" or (only and pr["piece"] != only):
            continue
        A = np.asarray(pr["A"], float)
        c = np.asarray(pr["c"], float)
        r0 = float(np.linalg.norm(A[:, 0]))
        hem_r = r0 * (1 + abs(pr["flare"]))
        waist_a = tor.at(3.4)[3] + 0.02 * h
        f = waist_a / max(r0, 1e-6)
        flare = max(0.0, hem_r / max(r0 * f, 1e-6) - 1)
        if legs and only != "coat-tails":
            # a skirt lies on the thighs (a coat keeps its flare); moving, it swings out from them
            # (a flared skirt or dress is cut as a bell: an A-line wider than a pleated skirt's)
            base_cap = 0.75 if int(pr.get("pleats", 0)) or mat == "skirt" else 1.0
            flare = min(flare, base_cap + 0.35 * min(float(pr.get("swing", 0.0)), 1.3))
        Ax = A[:, 0] * f
        Az = A[:, 2] * f
        Ay = A[:, 1]
        tilt = np.asarray(pr.get("hem_tilt", [0.0, 0.0]), float)
        pleated = bool(int(pr.get("pleats", 0)) or mat == "skirt")
        m_ = max(8, int(pr.get("pleats", 0)) or 12)
        n = 8 * m_ if pleated else 24
        th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        cs, sn = np.cos(th), np.sin(th)
        y_hem = -1.0 + np.maximum(0.0, tilt[0] * cs + tilt[1] * sn)
        # pleats: each fold edge (where a pleat line runs) stands out a little and hangs a little lower, so the hem
        # reads as a row of pleats instead of one smooth curve
        tri = np.zeros(n)
        if pleated:
            u = th * m_ / (2 * math.pi) - 0.5
            tri = 1.0 - 2.0 * np.abs(u - np.round(u))
            y_hem = y_hem - 0.07 * tri
        # a flared skirt or dress: the hem is a wavy line with depth, not a ring: soft flutes (godets) swing out
        # and hang a little lower, the cloth folds in between them (the drape fold lines run down those troughs);
        # the lobes differ in size so the edge does not read as a gear
        m_w = 7
        ph = 0.3 + 0.17 * (sum(map(ord, subj)) % 7)
        wv = np.zeros(n)
        if not pleated:
            wv = np.cos(m_w * th + ph) * (1.0 + 0.45 * np.sin(3 * th + 1.3 + ph))
            y_hem = y_hem - 0.05 * np.maximum(wv, -0.4)
        fl_k = np.ones(n)
        if seated:
            # sitting on it: the back of the skirt is sat on and hugs the seat (short, no flare); only the front
            # spreads over the lap
            m_th = sum((B - A) for A, B, _, _ in legs) * np.array([1.0, 0.0, 1.0])
            m_th = unit(m_th) if np.linalg.norm(m_th) > 1e-9 else unit(Az)
            fwd = np.array([float(unit(np.cos(a_) * Ax + np.sin(a_) * Az) @ m_th) for a_ in th])
            fl_k = np.clip(0.15 + 0.85 * fwd, 0.15, 1.0)
            y_hem = y_hem * np.clip(0.4 + 0.6 * fwd, 0.4, 1.0)
        rings = []
        for kk in range(10):
            fy = kk / 9.0
            y = y_hem * fy
            rr = (1 + flare * fl_k * np.abs(y)) * (1 + 0.1 * fy * fy * tri) * (1 + 0.085 * fy ** 1.6 * wv)
            P = c[None] + np.outer(rr * cs, Ax) + np.outer(y, Ay) + np.outer(rr * sn, Az)
            if legs and kk:
                D = (_rest_on(P, legs, 0.012 * h) if seated else _drape(P, legs, 0.012 * h)) - P
                D = np.stack([ndi_gauss(D[:, q], 1.5) for q in range(3)], 1)
                P = P + D
            rings.append((P.mean(0), P))
        part = _part(pr["piece"], "tube", mat, subj, "clothes", {"waist": None, "hip-r": None, "hip-l": None},
                     rad=hem_r, rings=rings, open_end=True, bias=bias)
        # pleats: lines from below the waist band to the hem
        if pleated:
            for j in range(m_):
                a_ = 2 * math.pi * (j + 0.5) / m_
                yh = -1.0 + max(0.0, tilt[0] * math.cos(a_) + tilt[1] * math.sin(a_)) - 0.07
                ys = np.linspace(-0.3, yh * 0.985, 6)
                rr = (1 + flare * np.abs(ys)) * (1 + 0.1 * (ys / yh) ** 2)
                pts = c[None] + np.outer(rr * math.cos(a_), Ax) + np.outer(ys, Ay) + np.outer(rr * math.sin(a_), Az)
                if legs:
                    pts = _rest_on(pts, legs, 0.014 * h) if seated else _drape(pts, legs, 0.014 * h)
                part["details"].append({"pts": pts, "w": 0.5, "fold": "pleat",
                                        "nrm": unit(np.outer(math.cos(a_), Ax) +
                                                    np.outer(math.sin(a_), Az)).repeat(len(pts), 0)})
        else:
            # a flared skirt, a dress or coat tails: a few soft drape folds falling from the hips to the hem, where
            # the cloth swings out
            m_f = m_w
            for j in range(m_f):
                a_ = (math.pi - ph + 2 * math.pi * j) / m_w          # a trough between two flutes
                yh = -1.0 + max(0.0, tilt[0] * math.cos(a_) + tilt[1] * math.sin(a_))
                wa = math.cos(m_w * a_ + ph) * (1.0 + 0.45 * math.sin(3 * a_ + 1.3 + ph))
                yh = yh - 0.05 * max(wa, -0.4)
                ys = np.linspace(-0.45 - 0.1 * (j % 2), yh * 0.99, 6)
                rr = (1 + flare * np.abs(ys)) * (1 + 0.085 * np.abs(ys / yh) ** 1.6 * wa)
                pts = c[None] + np.outer(rr * math.cos(a_), Ax) + np.outer(ys, Ay) + np.outer(rr * math.sin(a_), Az)
                if legs:
                    pts = _drape(pts, legs, 0.014 * h)
                part["details"].append({"pts": pts, "w": 0.7, "fold": "drape",
                                        "nrm": unit(np.outer(math.cos(a_), Ax) +
                                                    np.outer(math.sin(a_), Az)).repeat(len(pts), 0)})
        out.append(part)
    return out


# ============================================================================================ hair

def _turn_tail_into_view(rig, prims: List[dict], eye) -> List[dict]:
    """A ponytail tied at the back of the head is hidden behind it when the face turns toward the viewer; the way
    an illustrator places it, the tie (with its tail and the pulled hair) turns round the head's axis to the edge
    of the head in sight, where it shows."""
    from .render3d import rcone
    if eye is None:
        return prims
    up = unit(rig.Hd[:, 1])
    b = -rig.Hd[:, 2]
    v = np.asarray(eye, float) - rig.cr_c
    v = v - up * float(v @ up)
    if np.linalg.norm(v) < 1e-6:
        return prims
    v = unit(v)
    b = unit(b - up * float(b @ up))
    th = math.acos(float(np.clip(b @ v, -1, 1)))
    want = math.radians(98.0)            # just past the edge: the tie on the outline, the tail beside the head
    if th <= want:
        return prims
    sg = 1.0 if float(np.cross(b, v) @ up) > 0 else -1.0
    a = sg * (th - want)
    K = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    Rm = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)
    c0 = rig.cr_c

    def rot(p):
        return c0 + Rm @ (np.asarray(p, float) - c0)
    out = []
    for pr in prims:
        pc = str(pr.get("piece", ""))
        if not (pc.startswith("tail") or pc.startswith("tie") or pc.startswith("hair-pull") or pc.startswith("bow")):
            out.append(pr)
            continue
        q = dict(pr)
        if pr["t"] == "rcone":
            extra = {k_: v_ for k_, v_ in pr.items() if k_ not in ("t", "a", "b", "ra", "rb", "c", "A")}
            q = rcone(rot(pr["a"]), rot(pr["b"]), pr["ra"], pr["rb"], **extra)
        elif "c" in pr and "A" in pr:
            q["c"] = rot(pr["c"])
            q["A"] = Rm @ np.asarray(pr["A"], float)
        out.append(q)
    return out


def _hair(rig, hair: dict, motion, floating: bool, subj: str, h: float, eye=None) -> List[dict]:
    prims = F3.hair_prims(rig, "x", hair, motion, floating)
    if str(hair.get("style") or "") == "ponytail":
        prims = _turn_tail_into_view(rig, prims, eye)
    out: List[dict] = []
    locks: Dict[str, list] = {}
    acc: Dict[str, list] = {}
    pulls: Dict[str, list] = {}
    for pr in prims:
        if str(pr["piece"]).startswith("hair-pull"):
            pulls.setdefault(pr["piece"], []).append(pr)    # ridges on the cap toward a tie: lines, not locks
        elif pr["piece"] == "hair-cap":
            out.append(_solid("hair-cap", "hair", subj, "hair", [pr], {"scalp": None}, rad=0.45 * h,
                              bias=-0.004 * h))
        elif pr["t"] == "rcone" and pr["mat"] == "hair":
            locks.setdefault(pr["piece"], []).append(pr)
        elif pr["piece"] in ("hairband", "hairpin", "hair-bow", "hair-bow-knot"):
            acc.setdefault(pr["piece"], []).append(pr)      # one solid: a band, not a row of beads
        elif pr["t"] in ("ell", "rcone", "cyl"):
            # a tie sits over the bundle it gathers (in front of the tail's root)
            tie = pr["mat"] == "hair-tie"
            out.append(_solid(pr["piece"], pr["mat"], subj, "hair", [pr], rad=0.05 * h,
                              bias=(-0.08 if tie else -0.006) * h))
    for name, prs in acc.items():
        out.append(_solid(name, prs[0]["mat"], subj, "hair", prs, rad=0.04 * h, bias=-0.03 * h))
    cap_part = next((q for q in out if q["name"] == "hair-cap"), None)
    if cap_part is not None:
        for prs in pulls.values():
            P = np.array([c["a"] for c in prs] + [prs[-1]["b"]], float)
            N = np.array([unit(q - rig.cr_c) for q in P])
            cap_part["details"].append({"pts": P, "nrm": N, "w": 0.45})
    style = str(hair.get("style") or "medium")
    clumps = _clumps(rig, locks, style, h, hair.get("wind"))
    for ci, cl in enumerate(clumps):
        pts, rr, bang, kind = cl
        # bangs are named apart: the crown highlight and the shading leave them out; a stray lock or a split tip
        # is a "strand" (no strand lines of its own)
        frames, dr = _lock_frames(rig, pts, bang)
        part = _tube(f"{kind}{ci}", "hair", subj, "hair", pts, rr, {"scalp": pts[0]},
                     point_end=True, n_rings=max(10, 3 * len(pts)), n_pts=14, bias=-0.002 * h, frames=frames,
                     depth_ratio=dr)
        # inner strand lines: one or two confident lines per clump, from near its root toward the tip
        P = np.asarray(pts)
        L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        n_lines = int(np.clip(round(L / (1.0 * h)) + 1, 1, 2)) if L > 3.0 * float(np.max(rr)) else 0
        if kind == "strand":
            n_lines = 0
        for li in range(n_lines):
            off = (0.3 if ci % 2 else -0.3, -0.05 if ci % 2 else 0.1)[li]
            t0, t1 = 0.1 + 0.12 * li, 0.55 + 0.12 * ((ci + li) % 3)
            idx = np.linspace(t0, t1, 7) * (len(P) - 1)
            base = np.array([P[int(np.floor(x))] + (P[min(int(np.floor(x)) + 1, len(P) - 1)] - P[int(np.floor(x))]) *
                             (x - np.floor(x)) for x in idx])
            rad = np.interp(idx, np.arange(len(rr)), rr)
            X, _ = perp_basis(P[-1] - P[0])
            part["details"].append({"pts": base + X[None] * (rad * off)[:, None], "w": 0.38})
        out.append(part)
    return out


def _lock_frames(rig, pts, bang: bool):
    """A drawn lock is a flat ribbon lying on the head and back, not a round tube: wide across the hair surface,
    thin along its outward normal (bangs thinnest, so from the side they are an edge on the brow, not a visor)."""
    P = np.asarray(pts, float)
    T = np.gradient(P, axis=0)
    up = rig.Hd[:, 1]
    frames = []
    for i in range(len(P)):
        d = P[i] - rig.cr_c
        n = d - 0.7 * up * float(d @ up)
        if np.linalg.norm(n) < 1e-6:
            n = d
        X = np.cross(T[i], n)
        if np.linalg.norm(X) < 1e-9:
            X = perp_basis(T[i])[0]
        frames.append((unit(X), unit(n)))
    return frames, np.full(len(P), 0.45 if bang else 0.5)


CLUMPS = {"long": 10, "medium": 9, "bob": 7, "short": 11, "ponytail": 7, "twintails": 10, "braid": 6, "bun": 6,
          "buns": 6, "braids": 6}


def _resample_chain(P: np.ndarray, r: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] <= 1e-9:
        return np.repeat(P[:1], n, 0), np.repeat(r[:1], n)
    ts = np.linspace(0, s[-1], n)
    return np.stack([np.interp(ts, s, P[:, c]) for c in range(3)], 1), np.interp(ts, s, r)


def _kmeans(X: np.ndarray, k: int, iters: int = 20) -> np.ndarray:
    n = len(X)
    if k >= n:
        return np.arange(n)
    cent = [X[0]]
    for _ in range(1, k):                                   # farthest-point start: the same clumps every time
        d = np.min([np.sum((X - c) ** 2, 1) for c in cent], 0)
        cent.append(X[int(np.argmax(d))])
    C = np.array(cent)
    lab = np.zeros(n, int)
    for _ in range(iters):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        for c in range(k):
            if (lab == c).any():
                C[c] = X[lab == c].mean(0)
    return lab


def _taper(t: np.ndarray, bang: bool = False) -> np.ndarray:
    """Width profile of a drawn lock along its length (0 root .. 1 tip): a little narrower at the root, widest about
    a quarter of the way down, then a long narrowing to a sharp point (a leaf, not a sausage or a slab)."""
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    peak = 0.3 if bang else 0.28
    # a bang is full width from its root (the fringe is one mass at the top, the gaps only between the tips)
    rise = (1.0 if bang else 0.8) + (0.1 if bang else 0.3) * np.sin(0.5 * np.pi * np.clip(t / peak, 0, 1))
    u = np.clip((t - peak) / (1.0 - peak), 0.0, 1.0)
    fall = (1.0 - u ** 1.5) * (1.0 - u) ** 0.45
    return np.maximum(rise * fall, 0.0) + 0.004


def _hash01(i: int, salt: int) -> float:
    """A fixed pseudo-random number in 0..1 for clump ``i`` (the same hair every time)."""
    x = math.sin(i * 12.9898 + salt * 78.233) * 43758.5453
    return x - math.floor(x)


def _cut_chain(P: np.ndarray, frac: float) -> np.ndarray:
    """The first ``frac`` of a chain's length (above 1: the chain goes on the way its last third points),
    resampled to the same number of points."""
    P = np.asarray(P, float)
    n = len(P)
    if frac > 1.001 and n >= 3:
        d = P[-1] - P[-1 - n // 3]
        P = np.vstack([P, P[-1] + d * (frac - 1.0) * 3.0])
        frac = 1.0
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    if s[-1] <= 1e-9:
        return P[:n]
    ts = np.linspace(0, s[-1] * min(frac, 1.0), n)
    return np.stack([np.interp(ts, s, P[:, c]) for c in range(3)], 1)


def _across(rig, P: np.ndarray) -> np.ndarray:
    """Per point, the direction across the hair surface (perpendicular to the lock and to the outward normal)."""
    T = np.gradient(P, axis=0)
    out = []
    for i in range(len(P)):
        n = P[i] - rig.cr_c
        x = np.cross(T[i], n)
        out.append(unit(x) if np.linalg.norm(x) > 1e-9 else perp_basis(T[i])[0])
    return np.array(out)


def _outward(rig, p: np.ndarray) -> np.ndarray:
    """The horizontal direction from the head's axis out to ``p`` (where a tip flicks away from the face)."""
    up = rig.Hd[:, 1]
    d = p - rig.cr_c
    d = d - up * float(d @ up)
    return unit(d) if np.linalg.norm(d) > 1e-9 else rig.Hd[:, 0]


def _shape_lock(rig, P: np.ndarray, r_root: float, ci: int, h: float, *, bang: bool = False, lf: float = 1.0,
                s_amp: float = 0.45, flick: float = 0.0, wind=None, sink: bool = True, flow=None,
                phase: Optional[float] = None):
    """One drawn lock from a chain: cut to ``lf`` of its length, given an S-curve across the hair, a tip that
    flicks out (secondary motion; with wind, toward the wind) and the leaf taper. ``flow`` (a world direction) and
    ``phase`` make the locks of one mass wave together: every S swings along the same direction in step, so the
    mass moves as one (no locks splaying apart like tentacles)."""
    P = _cut_chain(np.asarray(P, float), lf)
    t = np.linspace(0, 1, len(P))
    rr = r_root * _taper(t, bang)
    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    X = _across(rig, P)
    ph = 2 * math.pi * _hash01(ci, 3) if phase is None else float(phase)
    sgn = (1.0 if ci % 2 == 0 else -1.0) if phase is None else 1.0
    # an S across the lock: zero at the root, the swing grows toward the tip
    # waves of about a head and a half whatever the lock's length (a long lock is two or three S's, visible in a
    # close-up too), growing from the root over its first half head
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    lam = max(0.6 * L, 1.6 * h) if L > 1.6 * h else L / 0.9
    amp = s_amp * (float(np.mean(rr)) + 0.06 * min(L, 1.6 * h))
    s = sgn * amp * np.sin(2 * math.pi * arc / max(lam, 1e-6) + ph) * np.clip(arc / (0.5 * h), 0, 1)
    # the swing is across the lock and out from the head (a lock beside the face waves in the picture, not
    # toward the viewer)
    out_ = np.array([_outward(rig, q) for q in P])
    if flow is not None and not bang:
        # one swing direction for the whole mass: the flow, square to the lock where it is
        T = np.gradient(P, axis=0)
        Xs = []
        for i in range(len(P)):
            tt = unit(T[i]) if np.linalg.norm(T[i]) > 1e-9 else rig.Hd[:, 1]
            v = flow - tt * float(flow @ tt)
            Xs.append(unit(v) if np.linalg.norm(v) > 1e-6 else X[i])
        Xs = np.array(Xs)
    else:
        Xs = X if bang else np.array([unit(0.5 * x_ + o_) for x_, o_ in zip(X, out_)])
    P = P + Xs * s[:, None]
    if flick and L > 0:
        tip = np.clip((t - 0.55) / 0.45, 0, 1) ** 2
        d = _outward(rig, P[-1])
        if wind is not None:
            d = unit(d * 0.15 + wind)           # every tip curls the same way: with the wind
        P = P + d[None] * (flick * L * tip)[:, None]
    if sink and not bang:
        # the root sinks under the cap: the crown outline stays one smooth curve, the tips carry the rhythm
        P = P.copy()
        P[0] = P[0] + unit(rig.cr_c - P[0]) * 0.7 * float(rr[0])
    return P, rr


def _clumps(rig, locks: Dict[str, list], style: str, h: float, wind=None) -> List[tuple]:
    """The 3D locks gathered into a few big clumps per mass (bangs, the back and sides, a tail), each an S-curve
    lock with a pointed tip, of varied widths and lengths so the silhouette breaks into locks; a few split tips and
    thin stray locks on long hair; a tail is a bundle of separate locks. Each item: (points, radii, bang, kind)."""
    chains, names = [], []
    for name, chain in locks.items():
        P = np.array([c["a"] for c in chain] + [chain[-1]["b"]], float)
        r = np.array([c["ra"] for c in chain] + [max(chain[-1]["rb"], 0.004)], float)
        chains.append(_resample_chain(P, r, 10))
        names.append(name)
    if not chains:
        return []
    Hd = rig.Hd
    wv = None
    if wind is not None:
        wv = np.array([float(wind[0]), -float(wind[1]), 0.0])
        wv = unit(wv) if np.linalg.norm(wv) > 1e-6 else None
    tail = [i for i, n in enumerate(names) if n.startswith("tail")]
    front, rest = [], []
    for i, (P, r) in enumerate(chains):
        if i in tail:
            continue
        q = Hd.T @ (P[0] - rig.J["head"])
        # bangs: roots on the front of the crown (a braid's tail end down on the chest is not a bang)
        (front if (q[2] > 0.12 * h and q[1] > 0.0 and (Hd.T @ (P[-1] - P[0]))[1] < 0) else rest).append(i)
    out = []
    if style == "spiky":
        # a few big spikes, not a hedgehog: the locks behind the fringe gathered into about ten spikes, ranked
        # big / medium / small round the head, with a clean silhouette between the points; the fringe is drawn
        # as bangs like any cut
        sp = rest
        rest = []
        if sp:
            X = np.array([chains[i][0].ravel() / h for i in sp])
            lab = _kmeans(X, min(9, len(sp)))
            cls_ = sorted(set(lab.tolist()))

            def ang_s(c):
                q = Hd.T @ (np.mean([chains[sp[i]][0][0] for i in np.flatnonzero(lab == c)], 0) - rig.cr_c)
                return math.atan2(float(q[0]), float(q[1]))
            ranks = [1.2, 0.8, 1.05, 0.7, 1.15, 0.85, 1.0, 0.75, 1.1]
            for j, c in enumerate(sorted(cls_, key=ang_s)):
                mem = [chains[sp[i]] for i in np.flatnonzero(lab == c)]
                Pm = np.mean([m[0] for m in mem], 0)
                spread = np.max([np.linalg.norm(m[0] - Pm, axis=1) + m[1] for m in mem], 0)
                r_root = min(float(np.max(spread[:3])) * 0.75, 0.15 * h)
                wf = ranks[j % len(ranks)]
                lf = 0.75 + 0.3 * (wf - 0.7)
                P2, rr = _shape_lock(rig, Pm, r_root * wf, c, h, bang=True, lf=lf, s_amp=0.25, flick=0.0,
                                     sink=False)
                out.append((P2, rr, False, "clump"))
    # ---- bangs: clumps of different widths in a fixed rhythm (narrow, wide, narrow at the centre, wide, narrow);
    # the clumps over the eyes end higher, the centre and the temples reach lower, so the eyes stay in the gaps
    if front:
        front.sort(key=lambda i: float((Hd.T @ (chains[i][0][0] - rig.cr_c))[0]))
        n = len(front)
        cuts = [0, 1, 3, 4, 6, 7] if n == 7 else sorted({0, n} | {round(n * f) for f in (0.15, 0.42, 0.58, 0.85)})
        groups = [front[a:b] for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        G = len(groups)
        for gi, g in enumerate(groups):
            mem = [chains[i] for i in g]
            Pm = np.mean([m[0] for m in mem], 0)
            spread = np.max([np.linalg.norm(m[0] - Pm, axis=1) + m[1] for m in mem], 0)
            r_root = float(np.max(np.maximum(spread * 0.62, np.mean([m[1] for m in mem], 0) * 1.25)[:4]))
            edge = gi in (0, G - 1)
            centre = G >= 3 and gi == G // 2
            lf = 1.06 if edge else (1.04 if centre else 0.88)
            Pm, rr = _shape_lock(rig, Pm, r_root * (1.05 if (edge or centre) else 1.3), 40 + gi, h, bang=True,
                                 lf=lf, s_amp=0.3, flick=0.0)
            out.append((Pm, rr, True, "bangs"))
    # one flow for the whole hair: every lock of a mass swings the same way in step (the wind's way, or across the
    # head when the air is calm), so the hair reads as a few big ribbons moving together
    flow = wv if wv is not None else Hd[:, 0]
    base_ph = 0.6
    # ---- the back and sides: k-means clumps ranked into a hierarchy (one or two big ribbons, a few medium ones,
    # small accents), every one shaped with the mass's flow
    if rest:
        k = CLUMPS.get(style, 8)
        X = np.array([chains[i][0].ravel() / h for i in rest])
        lab = _kmeans(X, min(k, len(rest)))
        # a boy's medium cut is a short cut: a clean silhouette, no long ribbons, under-layer or flyaways
        longish = style == "long" or (style == "medium" and not bool(getattr(rig, "male", False)))
        cls_ = sorted(set(lab.tolist()))

        def ang(c):
            P0 = np.mean([chains[rest[i]][0][0] for i in np.flatnonzero(lab == c)], 0)
            q = Hd.T @ (P0 - rig.cr_c)
            return math.atan2(float(q[0]), -float(q[2]))
        order = sorted(cls_, key=ang)
        # sizes round the head: big, small, medium, accent, big, ... (70/20/10: a few big shapes carry the mass)
        ranks = [1.3, 0.72, 1.0, 0.6, 1.22, 0.8, 0.95, 0.66, 1.12, 0.76, 0.9]
        size = {c: ranks[j % len(ranks)] for j, c in enumerate(order)}
        for c in cls_:
            mem = [chains[rest[i]] for i in np.flatnonzero(lab == c)]
            Pm = np.mean([m[0] for m in mem], 0)
            spread = np.max([np.linalg.norm(m[0] - Pm, axis=1) + m[1] for m in mem], 0)
            rr0 = np.maximum(spread * 0.5, np.mean([m[1] for m in mem], 0) * 1.3)
            r_root = float(np.max(rr0[:max(2, len(rr0) // 3)]))
            if style == "short":
                r_root = min(r_root, 0.12 * h)       # a short cut hugs the skull: no puffs
            r_root = min(r_root, 0.17 * h)
            wf = size[c]
            big = wf >= 1.1
            if longish:
                lf = 1.0 if big else (0.9 if wf >= 0.85 else 0.78)
            else:
                lf = 1.0 if big else (0.94 if wf >= 0.85 else 0.86)
            flick = (0.05 if big else 0.035) if longish else 0.02
            if wv is not None:
                flick *= 2.0
            # calm straight hair: gentle S's; hair in the wind: stronger waves, all in step
            sa = (0.5 if wv is not None else 0.3) if longish else 0.2
            ph = base_ph + 0.5 * (_hash01(c, 3) - 0.5)
            P2, rr = _shape_lock(rig, Pm, r_root * wf, c, h, lf=lf, s_amp=sa, flick=flick,
                                 wind=wv, flow=flow, phase=ph)
            out.append((P2, rr, False, "clump"))
            if longish:
                # the back layer: a wider, calmer copy of the clump set back behind it, so the gaps between the
                # clumps in front show hair (the darker under-layer), not the sky through a curtain of slats
                Pu = np.asarray(Pm, float) - Hd[:, 2][None] * 0.9 * r_root
                Pu, ru = _shape_lock(rig, Pu, r_root * 1.3, c, h, lf=min(1.0, lf * 0.9),
                                     s_amp=sa, flick=flick, wind=wv, flow=flow, phase=ph)
                out.append((Pu, ru, False, "under"))
            L = float(np.sum(np.linalg.norm(np.diff(P2, axis=0), axis=1)))
            if longish and big and L > 6 * r_root:
                # a split tip on a big ribbon: a thinner lock leaves it low down and ends beside its point,
                # curling the same way
                j0 = int(len(P2) * 0.6)
                Q = P2[j0:].copy()
                t = np.linspace(0, 1, len(Q))
                X3 = np.array([unit(flow - unit(d_) * float(flow @ unit(d_))) if np.linalg.norm(d_) > 1e-9 else flow
                               for d_ in np.gradient(Q, axis=0)])
                Q = Q + X3 * (0.7 * float(rr[j0]) * t ** 1.4)[:, None]
                Q = _cut_chain(Q, 0.95)
                out.append((Q, 0.5 * float(rr[j0]) * _taper(t), False, "strand"))
        # one flyaway at the edge of long hair, flowing with the mass
        if longish and style == "long":
            def reach(i):
                v = chains[rest[i]][0][-1] - rig.cr_c
                return -float(np.linalg.norm(v - Hd[:, 1] * float(v @ Hd[:, 1])))
            i = sorted(range(len(rest)), key=reach)[0]
            P, r = chains[rest[i]]
            Q, rq = _shape_lock(rig, P, float(r[0]) * 0.4, 60, h, lf=0.8, s_amp=0.7, flick=0.08, wind=wv,
                                flow=flow, phase=base_ph + 0.4)
            out.append((Q, rq, False, "strand"))
    # ---- a tail (ponytail, twintails): one big ribbon from the tie with two medium locks and a small accent
    # inside its silhouette, all flowing the same way and gathered at the tie (no fan of separate claws)
    groups_: Dict[str, List[int]] = {}
    for i in tail:
        groups_.setdefault(names[i].split("_")[0], []).append(i)
    for gi, (gname, ids) in enumerate(sorted(groups_.items())):
        Ps = [chains[i][0] for i in ids]
        rs = [chains[i][1] for i in ids]
        Pm = np.mean(Ps, 0)
        r0 = float(np.mean([np.max(r[:3]) for r in rs]))
        ph = base_ph + 0.3 * gi
        Pa, ra = _shape_lock(rig, Pm, r0 * 1.3, 80 + gi * 10, h, lf=1.0, s_amp=0.6, flick=0.06, wind=wv,
                             sink=False, flow=flow, phase=ph)
        # gathered at the tie: the bundle starts narrow inside the tie and swells out of it
        tt = np.linspace(0, 1, len(ra))
        ra = ra * (0.5 + 0.5 * np.clip(tt / 0.18, 0, 1))
        out.append((Pa, ra, False, "clump"))
        picks = [(1, 0.8, 0.9), (len(ids) // 2 + 1, 0.75, 0.82), (len(ids) - 1, 0.45, 0.7)]
        for j, (ix, wfac, lfac) in enumerate(picks):
            if ix >= len(ids):
                continue
            Q = Pm + 0.55 * (Ps[ix] - Pm)        # inside the bundle: the locks gather toward the main ribbon
            Qb, rq = _shape_lock(rig, Q, r0 * wfac, 81 + gi * 10 + j, h, lf=lfac, s_amp=0.45, flick=0.07,
                                 wind=wv, sink=False, flow=flow, phase=ph + 0.25 * (j - 1))
            rq = rq * (0.4 + 0.6 * np.clip(np.linspace(0, 1, len(rq)) / 0.22, 0, 1))
            out.append((Qb, rq, False, "clump" if wfac >= 0.7 else "strand"))
    return out


def _hand2d(rig, s: str, shape: str, mat: str, subj: str, eye: np.ndarray, h: float, k: float,
            cam=None, grip_r: Optional[float] = None) -> List[dict]:
    """The drawn hand of side s (see hand2d): one part, or two for a hand gripping a prop."""
    from .hand2d import hand_parts
    return hand_parts(rig, s, shape, mat, subj, eye, h, k, cam, grip_r)


def _box2d(pr: dict, name: str, mat: str, subj: str, cam=None) -> dict:
    """A box prop (a blade, a guard, a book, a bag): its outline is the hull of its corners as the camera sees them
    (corner normals along the box's own diagonals, so a thin long box keeps both ends); a blade gets one highlight
    line along its edge."""
    A = np.asarray(pr["A"], float)
    c = np.asarray(pr["c"], float)
    q = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    P_ = c + q @ A.T
    ax = A / np.maximum(np.linalg.norm(A, axis=0), 1e-9)
    N_ = unit(q @ ax.T)
    # many samples on the faces so the front faces always have some
    f = np.linspace(-1, 1, 5)
    S, SN = [P_], [N_]
    for k in range(3):
        for sg in (-1.0, 1.0):
            g = np.array([[a, b] for a in f for b in f])
            Q = np.zeros((len(g), 3))
            o = [j for j in range(3) if j != k]
            Q[:, o[0]], Q[:, o[1]], Q[:, k] = g[:, 0], g[:, 1], sg
            S.append(c + Q @ A.T)
            SN.append(np.repeat((sg * ax[:, k])[None], len(g), 0))
    kw = {}
    if cam is not None:
        import cv2
        qq, zz = cam.project(P_)
        if (zz > 0.05).all():
            hull = cv2.convexHull(qq.astype(np.float32), returnPoints=False).ravel()
            kw["poly3"] = P_[hull]
    part = _blob(name, mat, subj, "props", np.vstack(S), np.vstack(SN), rad=0.05, hull=True, bias=-0.01, **kw)
    if name.endswith("blade"):
        L = np.linalg.norm(A, axis=0)
        i = int(np.argmax(L))
        j = int(np.argsort(L)[1])
        # a flat blade tapering to its point (the far end along the blade from the guard)
        Ai, Aj = A[:, i], A[:, j]
        part["poly3"] = np.array([c - Ai - Aj, c + 0.78 * Ai - Aj, c + Ai - 0.08 * Aj, c + 0.78 * Ai + Aj,
                                  c - Ai + Aj])
        part["details"].append({"pts": np.array([c - A[:, i] * 0.92 + A[:, j] * 0.35, c + A[:, i] * 0.9 + A[:, j] * 0.35]),
                                "w": 0.45})
    return part


def _bag2d(pr: dict, part: dict, mat: str, subj: str) -> List[dict]:
    """A school bag on a box prop: the flap over the front (its edge rounded at the corners, a clasp at its middle)
    on both broad faces (the one toward the viewer draws), and a carrying handle arching off the top edge."""
    A = np.asarray(pr["A"], float)
    c = np.asarray(pr["c"], float)
    half = np.linalg.norm(A, axis=0)
    t, l = int(np.argmin(half)), int(np.argmax(half))
    m = 3 - t - l
    U = A / np.maximum(half, 1e-9)
    path = [(-0.9, 1.0), (-0.9, -0.1), (-0.84, -0.26), (-0.7, -0.32), (0.7, -0.32), (0.84, -0.26), (0.9, -0.1),
            (0.9, 1.0)]
    for sg in (-1.0, 1.0):
        def at(lv, mv, tv=sg * 1.01):
            q = np.zeros(3)
            q[l], q[m], q[t] = lv, mv, tv
            return c + A @ q
        nrm_ = U[:, t] * sg
        P = np.array([at(a, b) for a, b in path])
        part["details"].append({"pts": P, "nrm": np.repeat(nrm_[None], len(P), 0), "w": 0.5})
        # the clasp: a small tab hanging from the flap's edge
        cl = np.array([at(-0.12, -0.3), at(-0.12, -0.52), at(0.12, -0.52), at(0.12, -0.3)])
        part["details"].append({"pts": cl, "nrm": np.repeat(nrm_[None], len(cl), 0), "w": 0.4})
    # the seam round the sides, halfway through the bag's thickness (where the front panel meets the gusset)
    ring_ = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)]
    for (l0, m0), (l1, m1) in zip(ring_, ring_[1:]):
        sp = np.linspace(0.0, 1.0, 6)[:, None]
        lm = np.array([l0, m0]) * (1 - sp) + np.array([l1, m1]) * sp
        q = np.zeros((len(sp), 3))
        q[:, l], q[:, m] = lm[:, 0] * 1.01, lm[:, 1] * 1.01
        nrm_ = unit(U[:, l] * (l0 + l1) * 0.5 + U[:, m] * (m0 + m1) * 0.5)
        part["details"].append({"pts": c + q @ A.T, "nrm": np.repeat(nrm_[None], len(q), 0), "w": 0.4})
    # the handle: a slim loop off the middle of the top edge, standing up on an upright bag, flopped down against
    # the side on a bag held flat
    upw = np.array([0.0, 1.0, 0.0])
    d = U[:, m] if float(U[:, m] @ upw) > 0.5 else unit(-upw - U[:, l] * float(-upw @ U[:, l]))
    base = c + U[:, m] * half[m] * 1.03
    ls = np.linspace(-1.0, 1.0, 9)
    bump = 0.09
    ax = np.array([base + U[:, l] * half[l] * 0.32 * v + d * bump * math.sqrt(max(0.0, 1 - v * v)) for v in ls])
    r = 0.01
    handle = _tube(part["name"] + "-handle", mat, subj, "props", ax, [r] * len(ax), {}, n_rings=10, n_pts=10,
                   bias=0.0)
    return [handle]


def _canopy2d(pr: dict, name: str, mat: str, subj: str) -> dict:
    """An umbrella's canopy: eight ribs from the top to a scalloped rim."""
    A = np.asarray(pr["A"], float)
    c = np.asarray(pr["c"], float)
    up = unit(A[:, 1])
    R = float(np.linalg.norm(A[:, 0]))
    x, z = unit(A[:, 0]), unit(A[:, 2])
    apex = c + up * 0.32 * R
    th = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    tips = np.array([c + R * (math.cos(a) * x + math.sin(a) * z) - up * 0.06 * R for a in th])
    return _part(name, "blob", mat, subj, "props", {}, rad=R, canopy={"apex": apex, "tips": tips, "c": c, "up": up},
                 bias=-0.01)
