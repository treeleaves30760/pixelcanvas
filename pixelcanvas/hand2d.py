"""Anime hands drawn over the posed skeleton.

A hand is built in 3D from the wrist frame (wrist, finger direction u, thumb side t, palm normal n): a palm wedge,
a thumb and four fingers of three phalanges each, curled by the hand shape. Every piece is projected (in
perspective, from the eye) onto one plane facing the viewer, rasterised into a small depth buffer, and the drawing
is read off that buffer the way an illustrator draws a hand:

- the silhouette: the outline of everything, closed and smoothed (fingers closer than a pixel or two on the canvas
  merge, so a small hand reads as a mitten with a thumb and an index finger);
- inner lines by priority, as many as the hand's size on the canvas carries (one on a mitten-sized hand, two on a
  full-shot hand, four on a close one): the thumb's own edge first (what tells a hand from a mitten), then for a
  curled hand the knuckle arc, then the separations between fingers. Fingers closer than about two lines' width
  are closed into one shape with a thin separation line (no slit filled with ink).

The part returned is a flat shape2d blob (``flat3`` outline, ``details`` lines) lying in that plane, so it
foreshortens exactly as the posed hand does, front or back, left or right. A hand gripping a prop is two parts:
the fingers in front of the shaft and the palm and thumb behind it (when the palm faces the viewer).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import figure3d as F3
from .shape2d import unit

# finger curls (degrees at the three joints, index .. pinky), spread (degrees toward the thumb, index .. pinky),
# thumb (two segment directions in (u, t, n): along the fingers, toward the thumb side, out of the palm)
_FIST_THUMB = ((0.7, 0.05, 0.7), (0.26, -0.94, 0.21))
SHAPES: Dict[str, dict] = {
    # relaxed: a gentle curl that grows from the index to the little finger (never a hook: a claw)
    "relaxed": {"curl": [(12, 18, 8), (22, 26, 12), (28, 30, 14), (34, 34, 16)], "spread": (7, 0, -3, -6),
                "thumb": ((0.8, 0.48, 0.35), (0.92, 0.08, 0.38))},       # along the index, a little forward
    "open": {"curl": [(4, 6, 4), (3, 5, 3), (4, 6, 4), (6, 8, 5)], "spread": (10, 2, -5, -12), "thumb": ((0.5, 0.85, 0.08), (0.7, 0.7, 0.0))},
    "spread": {"curl": [(2, 3, 2)] * 4, "spread": (18, 4, -9, -24), "thumb": ((0.3, 0.95, 0.0), (0.5, 0.86, 0.0))},
    "flat": {"curl": [(0, 2, 1)] * 4, "spread": (3, 0, -1, -3), "thumb": ((0.72, 0.62, 0.0), (0.92, 0.38, 0.0))},
    "reach": {"curl": [(10, 14, 8), (12, 16, 9), (15, 18, 10), (18, 22, 12)], "spread": (11, 2, -5, -12),
              "thumb": ((0.5, 0.78, 0.3), (0.75, 0.5, 0.25))},
    "fist": {"curl": [(92, 100, 70)] * 4, "spread": (2, 0, -1, -3), "thumb": _FIST_THUMB, "tlen": (0.32, 0.22)},
    "point": {"curl": [(0, 3, 2), (92, 100, 70), (92, 100, 70), (92, 100, 70)], "spread": (3, 0, -1, -3),
              "thumb": _FIST_THUMB},
    "peace": {"curl": [(0, 2, 2), (0, 2, 2), (92, 100, 70), (92, 100, 70)], "spread": (10, -9, -1, -3),
              "thumb": _FIST_THUMB},
    "cup": {"curl": [(30, 24, 14)] * 4, "spread": (3, 0, -2, -4), "thumb": ((0.7, 0.4, 0.55), (0.8, 0.0, 0.55))},
    # fingers curled down over an edge (a ledge, a desk, a railing), the thumb along the edge apart from them
    "ledge": {"curl": [(62, 22, 10), (66, 24, 10), (66, 24, 10), (62, 22, 10)], "spread": (4, 0, -2, -5),
              "thumb": ((0.45, 0.88, 0.12), (0.75, 0.66, 0.0))},
    # fingers wrapped over a forearm or an upper arm (arms crossed, hugging): a loose grip, the thumb apart
    "wrap": {"curl": [(40, 35, 18), (44, 38, 20), (46, 40, 20), (48, 40, 22)], "spread": (4, 0, -2, -5),
             "thumb": ((0.6, 0.75, 0.2), (0.85, 0.5, 0.15))},
    # a hand holding up a flat object (a bag over the head) by its edge: the back of the hand to the viewer, the
    # fingers over the object's front face, the thumb under it
    "lift": {"curl": [(22, 16, 8), (26, 18, 8), (26, 18, 8), (24, 16, 8)], "spread": (4, 0, -2, -5),
             "thumb": ((0.6, 0.75, 0.2), (0.85, 0.5, 0.15))},
    # a hand resting on the thigh or the lap: palm down, fingers following the curve, the index a little apart
    "drape": {"curl": [(18, 16, 8), (26, 20, 12), (28, 22, 12), (30, 24, 14)], "spread": (9, 0, -3, -6),
              "thumb": ((0.8, 0.5, 0.25), (0.9, 0.25, 0.3))},
}
SHAPES["grip"] = SHAPES["fist"]
ALIASES = {"wave": "spread", "rest": "drape", "lap": "drape", "edge": "ledge", "hip": "flat", "palm": "flat", "reach-out": "reach", "claw": "cup",
           "v": "peace", "hold": "grip"}

# the hand in hand lengths (L): palm outline (x along the fingers, y toward the thumb), knuckles, finger lengths
# a box-ish palm about as wide as it is long at the knuckles, the knuckle line an arc peaking at the middle finger
PALM = [(-0.08, -0.13), (0.2, -0.195), (0.43, -0.195), (0.5, -0.07), (0.51, 0.07), (0.47, 0.19), (0.2, 0.2),
        (-0.08, 0.13)]
KNUCKLES = [(0.47, 0.15), (0.5, 0.05), (0.49, -0.05), (0.45, -0.145)]
FINGER_LEN = (0.42, 0.46, 0.43, 0.34)
FINGER_R = (0.048, 0.049, 0.047, 0.041)
PHALANX = (0.45, 0.3, 0.25)
MITTEN_PX = 0.022          # a hand shorter than this share of the canvas is drawn as a mitten (one inner line)
DETAIL_PX = 0.06           # below this share a hand takes two inner lines (the thumb, the knuckles), above it four
GRID = 300                 # depth-buffer size across the hand (px)


# how each shape is shown, the way an artist turns a hand for its clearest silhouette: (phi, max roll, strength).
# The hand turns about the forearm (pronation, within ``max roll`` degrees) so that the direction
# cos(phi) * palm normal + sin(phi) * thumb side faces the viewer as nearly as it can: an open hand shows its palm,
# a fist its curled fingers with the thumb across them, a relaxed hand its thumb side with the index apart.
# A hand on a surface (ledge, drape) turns its palm down onto it instead.
PRESENT = {"open": (0, 100, 1.0), "spread": (0, 100, 1.0), "reach": (10, 90, 1.0), "cup": (20, 80, 0.8),
           "fist": (35, 90, 1.0), "point": (60, 80, 0.8), "peace": (0, 90, 1.0), "relaxed": (100, 70, 0.7),
           "ledge": (0, 120, 1.0), "drape": (0, 120, 1.0), "lift": (180, 120, 1.0), "wrap": (180, 110, 1.0)}
ONTO = {"ledge": (0.0, -1.0, 0.0), "drape": (0.0, -1.0, 0.0)}
SCALE = 1.2                # an anime hand is drawn a little larger than life: it reads at full-shot size


def _rot(axis, deg: float) -> np.ndarray:
    a = math.radians(deg)
    x, y, z = unit(np.asarray(axis, float))
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def present(W, u, t, n, name: str, eye):
    """The hand frame turned toward the viewer for its shape (see PRESENT): a roll about the forearm, and a wrist
    bend of up to 35 degrees out of the line of sight when the fingers point at or away from the viewer (a hand seen
    end-on reads as a stump)."""
    if name not in PRESENT:
        return u, t, n
    v = unit(np.asarray(eye, float) - np.asarray(W, float))
    view = v
    if name in ONTO:
        v = np.array(ONTO[name])                             # the palm onto the surface it rests on
    phi, lim, k = PRESENT[name]
    best, bs = 0.0, -9.0
    for th in np.arange(-lim, lim + 0.1, 5.0):
        R = _rot(u, th)
        a = math.cos(math.radians(phi)) * (R @ n) + math.sin(math.radians(phi)) * (R @ t)
        sc = float(a @ v) - 0.0015 * abs(th)                 # the smallest turn that shows the shape
        if sc > bs:
            best, bs = th, sc
    R = _rot(u, k * best)
    t, n = R @ t, R @ n
    v = view
    c = float(u @ v)
    if abs(c) > 0.6 and name in ("open", "spread", "reach", "peace", "relaxed", "cup"):
        ax = np.cross(u, v)
        if np.linalg.norm(ax) > 1e-6:
            cur = math.degrees(math.acos(min(1.0, abs(c))))
            want = math.degrees(math.acos(0.6))
            ang = min(35.0, want - cur) * (1.0 if c > 0 else -1.0)
            R = _rot(ax, -ang)
            u, t, n = R @ u, R @ t, R @ n
    return unit(u), unit(t), unit(n)


def shape_of(shape: str) -> Tuple[str, dict]:
    s = str(shape or "relaxed").lower()
    s = ALIASES.get(s, s)
    if s not in SHAPES:
        s = "relaxed"
    return s, SHAPES[s]


def _curls_for_grip(R: float, L: float) -> List[Tuple[float, float, float]]:
    out = []
    for fl in FINGER_LEN:
        ph = np.array(PHALANX) * fl * L
        out.append(tuple(min(105.0, math.degrees(v / R)) for v in ph))
    return out


def hand_pieces(W, u, t, n, L: float, shape: str, grip_r: Optional[float] = None) -> List[dict]:
    """The hand's pieces in 3D: {"kind": "poly"|"cap", "label", "pts" (poly) or "a","b","ra","rb" (capsule)}."""
    name, sp = shape_of(shape)
    curls = sp["curl"]
    spread = sp["spread"]
    shift = np.zeros(3)
    if name == "grip" and grip_r:
        R = float(grip_r) + FINGER_R[1] * L
        curls = _curls_for_grip(R, L)
        spread = (2, 0, -1, -3)

    def P(x, y, z=0.0):
        return W + shift + u * (x * L) + t * (y * L) + n * (z * L)
    out = []
    # the wrist: a short capsule the forearm overlaps
    out.append({"kind": "cap", "label": 1, "a": P(-0.12, 0.0), "b": P(0.02, 0.0), "ra": 0.112 * L, "rb": 0.115 * L})
    # the palm: a flat wedge with a little thickness
    poly = [P(x, y, z) for z in (-0.065, 0.065) for x, y in PALM]
    out.append({"kind": "poly", "label": 1, "pts": np.array(poly)})
    # the thenar mound and the thumb
    tb = P(0.06, 0.12, 0.03)
    d1 = unit(sp["thumb"][0][0] * u + sp["thumb"][0][1] * t + sp["thumb"][0][2] * n)
    d2 = unit(sp["thumb"][1][0] * u + sp["thumb"][1][1] * t + sp["thumb"][1][2] * n)
    l1, l2 = sp.get("tlen", (0.25, 0.2))
    m = tb + d1 * l1 * L
    out.append({"kind": "cap", "label": 10, "a": P(0.02, 0.06, 0.02), "b": m, "ra": 0.09 * L, "rb": 0.058 * L})
    out.append({"kind": "cap", "label": 11, "a": m, "b": m + d2 * l2 * L, "ra": 0.057 * L, "rb": 0.05 * L})
    # the fingers
    for i in range(4):
        kx, ky = KNUCKLES[i]
        p = P(kx - 0.04, ky, 0.0)
        a = math.radians(spread[i])
        d = unit(math.cos(a) * u + math.sin(a) * t)
        nn = n.copy()
        r = FINGER_R[i] * L
        for j, (frac, bend) in enumerate(zip(PHALANX, curls[i])):
            b = math.radians(bend)
            d, nn = unit(math.cos(b) * d + math.sin(b) * nn), unit(-math.sin(b) * d + math.cos(b) * nn)
            q = p + d * (FINGER_LEN[i] * frac * L + (0.04 * L if j == 0 else 0.0))
            kb = 1.15 if (j == 0 and curls[i][0] > 60) else 1.0       # a curled finger's knuckle: a bump
            out.append({"kind": "cap", "label": 20 + 4 * i + j, "a": p, "b": q, "ra": r * (1 - 0.07 * j) * kb,
                        "rb": (r * (0.93 - 0.1 * j) if j < 2 else r * 0.86) * kb})
            p = q
    return out


class _Plane:
    """The plane facing the viewer through C: perspective projection of 3D points onto it, and back."""

    def __init__(self, eye, C):
        self.E = np.asarray(eye, float)
        self.C = np.asarray(C, float)
        self.v = unit(self.E - self.C)                       # toward the eye
        up = np.array([0.0, 1.0, 0.0])
        if abs(float(up @ self.v)) > 0.95:
            up = np.array([0.0, 0.0, 1.0])
        self.a = unit(np.cross(up, self.v))
        self.b = unit(np.cross(self.v, self.a))
        self.d0 = float((self.E - self.C) @ self.v)

    def depth(self, X) -> np.ndarray:
        return (self.E - np.atleast_2d(X)) @ self.v

    def xy(self, X) -> Tuple[np.ndarray, np.ndarray]:
        """Plane coordinates (m at the plane) and the scale factor (plane size / true size)."""
        X = np.atleast_2d(np.asarray(X, float))
        d = self.depth(X)
        s = self.d0 / np.maximum(d, 1e-6)
        Y = self.E + (X - self.E) * s[:, None]
        q = Y - self.C
        return np.stack([q @ self.a, q @ self.b], 1), s

    def lift(self, xy, depth: Optional[float] = None) -> np.ndarray:
        """3D points on the plane (or on the parallel plane at ``depth`` that projects to the same picture)."""
        xy = np.asarray(xy, float)
        Y = self.C + np.outer(xy[:, 0], self.a) + np.outer(xy[:, 1], self.b)
        if depth is None:
            return Y
        return self.E + (Y - self.E) * (float(depth) / self.d0)


def _raster(pieces: List[dict], pl: _Plane, px: float, org: np.ndarray, shape: Tuple[int, int]):
    """Depth buffer (m) and label buffer of the pieces; px = grid pixels per plane metre."""
    H, Wd = shape
    zb = np.full(shape, np.inf)
    lb = np.full(shape, -1, int)
    yy, xx = np.mgrid[0:H, 0:Wd]
    G = np.stack([xx.ravel() / px + org[0], yy.ravel() / px + org[1]], 1)
    for pc in pieces:
        if pc["kind"] == "poly":
            q, _ = pl.xy(pc["pts"])
            g = ((q - org) * px).astype(np.float32)
            hull = cv2.convexHull(g)
            m = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(m, hull.astype(np.int32), 1)
            # depth: the plane through the mid layer of the palm (least squares)
            dz = pl.depth(pc["pts"])
            A = np.c_[q, np.ones(len(q))]
            co, *_ = np.linalg.lstsq(A, dz, rcond=None)
            z = (np.c_[G, np.ones(len(G))] @ co).reshape(shape)
            sel = (m > 0) & (z < zb)
        else:
            (qa, qb), s = pl.xy(np.stack([pc["a"], pc["b"]]))
            za, zb_ = pl.depth(np.stack([pc["a"], pc["b"]]))
            ra, rb = pc["ra"] * s[0], pc["rb"] * s[1]
            ab = qb - qa
            ll = float(ab @ ab)
            tt = np.clip(((G - qa) @ ab) / ll, 0, 1) if ll > 1e-12 else np.zeros(len(G))
            dist = np.linalg.norm(G - (qa + tt[:, None] * ab), axis=1)
            r = ra + (rb - ra) * tt
            inside = dist < r
            bulge = np.sqrt(np.clip(1 - (dist / np.maximum(r, 1e-9)) ** 2, 0, 1)) * r
            z = (za + (zb_ - za) * tt - bulge).reshape(shape)
            sel = inside.reshape(shape) & (z < zb)
        zb[sel] = z[sel]
        lb[sel] = pc["label"]
    return zb, lb


def _finger_of(lab: np.ndarray) -> np.ndarray:
    """Which digit a label belongs to: 0 palm, 1 thumb, 2.. index .. pinky."""
    f = np.where(lab >= 20, 2 + (lab - 20) // 4, np.where(lab >= 10, 1, 0))
    return np.where(lab < 0, -1, f)


def _edges(zb, lb, cover, thr: float, max_sep: bool, margin: int = 2) -> np.ndarray:
    E = np.zeros(lb.shape, bool)
    f = _finger_of(lb)
    for ax in (0, 1):
        a_l, b_l = lb, np.roll(lb, -1, ax)
        a_f, b_f = f, np.roll(f, -1, ax)
        a_z, b_z = zb, np.roll(zb, -1, ax)
        diff = (a_l != b_l) & (a_l >= 0) & (b_l >= 0)
        with np.errstate(invalid="ignore"):
            dz = np.abs(np.where(np.isfinite(a_z) & np.isfinite(b_z), a_z - b_z, 0))
        sep = (a_f != b_f) & (a_f >= 2) & (b_f >= 2)             # two neighbouring fingers
        thumb = ((a_f == 1) & (b_f >= 2)) | ((b_f == 1) & (a_f >= 2))
        same = a_f == b_f                                         # two phalanges of one finger
        e = diff & ((dz > np.where(same, 2.5 * thr, thr)) | (sep & max_sep) | thumb)
        # the front pixel carries the line
        front = np.where(a_z <= b_z, 0, 1)
        E |= e & (front == 0)
        E |= np.roll(e & (front == 1), 1, ax)
    inner = cv2.erode(cover.astype(np.uint8), np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)) > 0
    return E & inner


def _longest_path(pts: set) -> List[Tuple[int, int]]:
    """The longest shortest path through a set of 8-connected pixels (two breadth-first sweeps)."""
    from collections import deque
    nbr = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))

    def bfs(src):
        prev = {src: None}
        q = deque([src])
        last = src
        while q:
            cur = q.popleft()
            last = cur
            y, x = cur
            for dy, dx in nbr:
                nx_ = (y + dy, x + dx)
                if nx_ in pts and nx_ not in prev:
                    prev[nx_] = cur
                    q.append(nx_)
        return last, prev
    far, _ = bfs(next(iter(pts)))
    end, prev = bfs(far)
    path = [end]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path


def _trace(mask: np.ndarray, min_len: float) -> List[np.ndarray]:
    """Polylines (grid px, x y) along the thin lines of a mask, longest first: each connected web of edges gives its
    longest run first (through the forks where three edges meet), then the longest run of what is left, and so on."""
    from skimage.morphology import skeletonize
    sk = skeletonize(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    labels, n = ndi.label(sk, np.ones((3, 3)))
    out = []
    for c in range(1, n + 1):
        ys, xs = np.nonzero(labels == c)
        if len(xs) < min_len:
            continue
        left = set(zip(ys.tolist(), xs.tolist()))
        for _ in range(6):
            if len(left) < min_len:
                break
            # the longest run of each remaining piece
            pieces, seen = [], set()
            for p0 in list(left):
                if p0 in seen:
                    continue
                comp, stack = {p0}, [p0]
                while stack:
                    y, x = stack.pop()
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            q_ = (y + dy, x + dx)
                            if q_ in left and q_ not in comp:
                                comp.add(q_)
                                stack.append(q_)
                seen |= comp
                if len(comp) >= min_len:
                    pieces.append(comp)
            if not pieces:
                break
            got = False
            for comp in pieces:
                path = _longest_path(comp)
                for (y, x) in path:                      # the run and the pixels touching it are used up
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            left.discard((y + dy, x + dx))
                if len(path) < min_len:
                    continue
                got = True
                P = np.array([(x, y) for y, x in path], float)
                P = np.stack([ndi.gaussian_filter1d(P[:, k], 2.0, mode="nearest") for k in range(2)], 1)
                out.append(P[::3] if len(P) > 9 else P)
            if not got:
                break
    out.sort(key=lambda p: -len(p))
    return out


def _chain(pieces, i: int) -> np.ndarray:
    """The 3D midline of finger i (0 index .. 3 little), knuckle to tip."""
    cs = [pc for pc in pieces if pc["kind"] == "cap" and pc["label"] >= 20 and (pc["label"] - 20) // 4 == i]
    return np.array([cs[0]["a"]] + [c["b"] for c in cs])


def _runs(ok) -> List[List[int]]:
    out, cur = [], []
    for m, v in enumerate(ok):
        if v:
            cur.append(m)
        elif cur:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def hand_parts(rig, s: str, shape: str, mat: str, subj: str, eye, h: float, k: float, cam=None,
               grip_r: Optional[float] = None, prop_axis=None) -> List[dict]:
    """The drawn hand of side s as shape2d parts (one, or two for a grip around a prop)."""
    from .anime2d import _part
    W, u, t, n = F3.hand_frame(rig, s)
    W = np.asarray(W, float)
    L = 0.5 * h * min(k, 1.15) * 1.05 * SCALE      # wrist to fingertip a little over half the head
    name, _ = shape_of(shape)
    eye = np.asarray(eye, float)
    if not (name == "grip" and grip_r):
        u, t, n = present(W, u, t, n, name, eye)
    shift = np.zeros(3)
    G = None
    if name == "grip" and grip_r:
        # the fingers wrap the shaft at the prop's grip point: the hand sits behind it by the shaft's radius
        G = W + u * 0.45 * rig.b.Lh
        R = float(grip_r) + FINGER_R[1] * L
        shift = G - n * R - (W + u * (0.48 * L))
    pieces = hand_pieces(W + shift, u, t, n, L, shape, grip_r)
    allp = np.vstack([np.vstack([pc["a"], pc["b"]]) if pc["kind"] == "cap" else pc["pts"] for pc in pieces])
    C = allp.mean(0)
    pl = _Plane(eye, C)
    q, _ = pl.xy(allp)
    lo, hi = q.min(0) - 0.2 * L, q.max(0) + 0.2 * L
    ext = float((hi - lo).max())
    px = GRID / ext
    shp = (int((hi[1] - lo[1]) * px) + 1, int((hi[0] - lo[0]) * px) + 1)
    zb, lb = _raster(pieces, pl, px, lo, shp)
    cover = lb >= 0
    # how big the hand is on the canvas: the gap that still reads as a gap
    canvas_px = None
    small = False
    medium = False
    if cam is not None:
        z = float(cam.project(np.asarray([W]))[1][0])
        if z > 1e-6:
            canvas_px = cam.f * L / z
            small = canvas_px < MITTEN_PX * max(cam.W, cam.H)
            medium = canvas_px < DETAIL_PX * max(cam.W, cam.H)
    grid_per_canvas = (GRID / (ext / L)) / canvas_px if canvas_px else 1.0
    # a slit between two fingers narrower than about two of the hand's lines would fill with ink: it is closed and
    # drawn as one thin separation line instead
    close_r = int(max(1, round((2.0 if (small or medium) else 1.4) * grid_per_canvas)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    covm = cv2.morphologyEx(cover.astype(np.uint8), cv2.MORPH_CLOSE, ker)
    gL = GRID / (ext / L)                                   # grid px per hand length
    if name in ("relaxed", "flat", "reach", "cup", "wrap", "drape", "ledge"):
        # the anime grouping: middle, ring and little finger one tapered shape (the index stays apart)
        grp = np.isin(_finger_of(lb), [3, 4, 5]).astype(np.uint8)
        rg = int(max(2, round((0.11 if small else 0.07) * gL)))
        gk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rg + 1, 2 * rg + 1))
        gclosed = cv2.morphologyEx(grp, cv2.MORPH_CLOSE, gk)
        gap = (gclosed > 0) & ~cover                        # the wedges between the grouped fingers: finger lines
        covm = np.maximum(covm, gclosed)
    else:
        gap = np.zeros(cover.shape, bool)
    # the closed slits between fingers (not the notch between the thumb and the index: that stays open)
    slit = (covm > 0) & ~cover & (cv2.dilate((_finger_of(lb) >= 2).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    gap = gap | slit
    thr = 0.6 * FINGER_R[1] * L
    mg = int(max(2, round(0.025 * gL)))
    edges = _edges(zb, lb, covm > 0, thr, max_sep=True, margin=mg)
    edges |= gap & (cv2.erode(covm, np.ones((2 * mg + 1, 2 * mg + 1), np.uint8)) > 0)
    lines = _trace(edges, 0.09 * GRID / (ext / L))
    fo = _finger_of(lb)
    thumbish = cv2.dilate((fo == 1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def on_thumb(ln):
        q = np.round(ln).astype(int)
        q[:, 0] = np.clip(q[:, 0], 0, lb.shape[1] - 1)
        q[:, 1] = np.clip(q[:, 1], 0, lb.shape[0] - 1)
        return float(thumbish[q[:, 1], q[:, 0]].mean()) > 0.6

    def straightish(ln):
        return np.linalg.norm(ln[-1] - ln[0]) > 0.45 * float(np.sum(np.linalg.norm(np.diff(ln, axis=0), axis=1)))
    # the thumb's own edge first (the line that tells a hand from a mitten), then the rest, longest first
    thumb_lines = [ln for ln in lines if on_thumb(ln)]
    other = [ln for ln in lines if not on_thumb(ln)]
    lines = thumb_lines[:1] + other + thumb_lines[1:]
    curled_shape = name in ("fist", "point", "peace", "grip")
    palm_faces0 = float(n @ unit(eye - W)) > 0.15
    arc = None
    if curled_shape:
        # the curled fingers' fold: a curve through the middle knuckles (the line every drawn fist has)
        curled = [i for i in range(4) if SHAPES[name]["curl"][i][0] > 45 or name == "grip"]
        inner = cv2.erode(covm, np.ones((5, 5), np.uint8)) > 0

        def knuckle_arc(key, end):
            pk = [pc[end] for pc in pieces if pc["kind"] == "cap" and pc["label"] >= 20
                  and (pc["label"] - 20) % 4 == key and (pc["label"] - 20) // 4 in curled]
            if len(pk) < 2:
                return None
            g, _ = pl.xy(np.array(pk))
            g = (g - lo) * px
            ok = [q for q in g if 0 <= int(q[1]) < inner.shape[0] and 0 <= int(q[0]) < inner.shape[1]
                  and inner[int(q[1]), int(q[0])]]
            if len(ok) < 2 or np.linalg.norm(ok[-1] - ok[0]) <= 0.12 * gL:
                return None
            # one smooth arc from the first knuckle to the last, bowed to the middle
            a0, a1, cm = ok[0], ok[-1], np.mean(ok, 0)
            ctl = 2 * cm - 0.5 * (a0 + a1)
            tt = np.linspace(0, 1, 9)[:, None]
            return (1 - tt) ** 2 * a0 + 2 * (1 - tt) * tt * ctl + tt ** 2 * a1
        # the fold through the middle knuckles; seen from the back, the knuckle line across the back of the hand
        arc = knuckle_arc(0, "b")
        if arc is None and not thumb_lines:
            arc = knuckle_arc(0, "a")
        # the thumb, the knuckle arc, then the separations of the curled fingers (never a loop round them: a box)
        rest = [ln for ln in other if straightish(ln)]
        if G is not None and palm_faces0:
            # fingers wrapped round a shaft: the rows of fingers across it read, a knuckle box does not
            lines = thumb_lines[:1] + rest
        else:
            # a curled hand seen from the back at full-shot size: the thumb and the knuckle line say it all
            # (more straight separations there box the fist in)
            lines = thumb_lines[:1] + ([arc] if arc is not None else []) +                 (rest if (palm_faces0 or not (small or medium)) else [])
    if not lines and name not in ("fist", "point", "grip"):
        # no edge to read (a hand seen from its side): the separation between the index and the middle finger
        def chain(i):
            cs = [pc for pc in pieces if pc["kind"] == "cap" and pc["label"] >= 20 and (pc["label"] - 20) // 4 == i]
            return np.array([cs[0]["a"]] + [c["b"] for c in cs])
        mid = 0.5 * (chain(0) + chain(1))
        mid = np.array([mid[0] + (mid[1] - mid[0]) * f for f in (0.3, 0.7)] + list(mid[1:]))
        g, _ = pl.xy(mid)
        g = (g - lo) * px
        inner = cv2.erode(covm, np.ones((3, 3), np.uint8)) > 0
        ok = [q for q in g if 0 <= int(q[1]) < inner.shape[0] and 0 <= int(q[0]) < inner.shape[1]
              and inner[int(q[1]), int(q[0])]]
        if len(ok) >= 2 and np.linalg.norm(ok[-1] - ok[0]) > 0.12 * gL:
            lines.append(np.array(ok))
    lines = lines[:(2 if curled_shape else 1)] if small else (lines[:2] if medium else lines[:4])
    wd = 0.62 if (small or medium) else 0.48          # few inner lines on a small hand, each one firm enough to read

    def outline(m):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float)
        c = np.stack([ndi.gaussian_filter1d(c[:, j], max(2.5, 0.022 * gL), mode="wrap") for j in range(2)], 1)
        step = max(1, len(c) // 120)
        return c[::step]

    def to_plane(P):
        return np.asarray(P, float) / px + lo

    d_near = float(pl.depth(allp).min())
    view = pl.v
    parts = []
    poly = outline(covm)
    if poly is None:
        return []
    palm_faces = float(n @ unit(eye - W)) > 0.15
    joints = {f"wrist-{s}": W}
    if G is not None and palm_faces:
        dG = float(pl.depth(G[None])[0])
        fing = np.isin(_finger_of(lb), [2, 3, 4, 5])
        fm = cv2.morphologyEx(fing.astype(np.uint8), cv2.MORPH_CLOSE, ker)
        fpoly = outline(fm)
        back_d = dG + float(grip_r) + 0.004 * h
        part = _part(f"hand-{s}", "blob", mat, subj, f"hand-{s}", joints, rad=0.12 * h,
                     flat3=pl.lift(to_plane(poly), back_d), normal=view, bias=-0.004 * h, mitten=small)
        parts.append(part)
        if fpoly is not None:
            front_d = dG - 1.5 * float(grip_r) - 0.02 * h          # over the hilt or handle (often thicker)
            fpart = _part(f"fingers-{s}", "blob", mat, subj, f"hand-{s}", {f"fingers-{s}": None}, rad=0.08 * h,
                          flat3=pl.lift(to_plane(fpoly), front_d), normal=view, bias=-0.004 * h, mitten=small)
            # the rows of wrapped fingers: the line between two neighbours where it passes in front of the
            # shaft (2 groups on a small hand, 3 on a full-shot one, 4 close up)
            fin = cv2.erode(fm, np.ones((3, 3), np.uint8)) > 0
            pairs = [(1, 2)] if small else ([(0, 1), (2, 3)] if medium else [(0, 1), (1, 2), (2, 3)])
            for i, j in pairs:
                mid = 0.5 * (_chain(pieces, i) + _chain(pieces, j))
                dense = np.vstack([a + (b - a) * f for a, b in zip(mid[:-1], mid[1:]) for f in np.linspace(0, 1, 8,
                                                                                                         endpoint=False)])
                g, _ = pl.xy(dense)
                g = (g - lo) * px
                dz = pl.depth(dense)
                ok = np.array([dz[m] < dG and 0 <= int(q[1]) < fin.shape[0] and 0 <= int(q[0]) < fin.shape[1]
                               and fin[int(q[1]), int(q[0])] for m, q in enumerate(g)])
                best = max(_runs(ok), key=len, default=[])
                if len(best) >= 3 and np.linalg.norm(g[best[-1]] - g[best[0]]) > 0.08 * gL:
                    fpart["details"].append({"pts": pl.lift(to_plane(g[best]), front_d - 0.001 * h), "w": wd})
            parts.append(fpart)
        return parts
    # in front of the wrist's end of the forearm, so the hand is never cut by the cloth it hangs beside
    depth = min(d_near, float(pl.depth(W[None])[0]) - 0.03 * h) - 0.004 * h
    if G is not None:
        depth = min(depth, float(pl.depth(G[None])[0]) - 1.5 * float(grip_r) - 0.02 * h)
    if name == "lift":
        depth -= 1.6 * h                                    # the fingers over the front of what it holds up
    part = _part(f"hand-{s}", "blob", mat, subj, f"hand-{s}", joints, rad=0.12 * h,
                 flat3=pl.lift(to_plane(poly), depth), normal=view, bias=-0.004 * h, mitten=small)
    for ln in lines:
        part["details"].append({"pts": pl.lift(to_plane(ln), depth - 0.001 * h), "w": wd})
    parts.append(part)
    return parts
