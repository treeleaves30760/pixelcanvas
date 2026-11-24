"""Light that ties the figures to their place.

Pure functions on numpy arrays, called by ``scene3d.render`` (sun patches through windows, light shafts, cast
shadows of the kit's furniture, wet reflections of lamps), by ``shade`` (each figure's cast shadow on the floor,
the walls and the furniture, projected along the key light, darkest at the contact) and by ``polish`` (bounce
light from the ground and the sky in the figures' shadows, lamp halos, a figure mirrored in a wet street).

The key light of a scene is one direction for the whole picture: the scene's sun patches, its furniture shadows and
the figures' cast shadows all follow the plan light the figures are shaded with.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# the key light of each time of day, as ``plan light`` (degrees from the right, counter-clockwise, and the height z
# toward the viewer); the sign of the side comes from --light left|right
KEY = {"day": (48.0, 0.5), "sunset": (72.0, 0.2)}


def key_screen(o: dict) -> Optional[Tuple[float, float]]:
    """(deg, z) of the sun for a scene's options; None at night (lamps light the scene)."""
    t = str(o.get("time") or "day")
    if t not in KEY:
        return None
    sgn = 1.0 if str(o.get("light") or "left").lower().startswith("l") else -1.0
    a, z = KEY[t]
    return 90.0 + a * sgn, z


def screen_to_world(cam, deg: float, z: float) -> np.ndarray:
    """The plan light (degrees, height) as a world direction toward the light (as ``render3d.light_world``)."""
    a = math.radians(deg)
    v = np.array([math.cos(a), -math.sin(a), z], float)
    v /= np.linalg.norm(v)
    w = v[0] * cam.right + (-v[1]) * cam.up + (-v[2]) * cam.fwd
    return w / (np.linalg.norm(w) + 1e-12)


def sun_world(o: dict, cam) -> Optional[np.ndarray]:
    ks = key_screen(o)
    return None if ks is None else screen_to_world(cam, ks[0], ks[1])


# ============================================================================================ shadow maps

def _basis(Ls: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([0.0, 1.0, 0.0]) if abs(Ls[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    U = np.cross(Ls, ref)
    U /= np.linalg.norm(U)
    V = np.cross(Ls, U)
    return U, V / np.linalg.norm(V)


class SunMap:
    """An orthographic depth map seen from a directional light: for each spot across the light, how far toward
    the light the nearest occluder lies (``P . L``). A point is in shadow when an occluder lies nearer the light
    on its line."""

    def __init__(self, Ls: np.ndarray, lo: np.ndarray, hi: np.ndarray, cell: float):
        self.L = np.asarray(Ls, float) / np.linalg.norm(Ls)
        self.U, self.V = _basis(self.L)
        self.lo = np.asarray(lo, float)
        self.cell = float(cell)
        n = np.maximum(1, np.ceil((np.asarray(hi, float) - self.lo) / self.cell).astype(int) + 1)
        self.shape = (int(min(n[1], 4096)), int(min(n[0], 4096)))
        self.map = np.full(self.shape, -1e9, np.float32)

    @classmethod
    def around(cls, Ls, pts: np.ndarray, cell: float, pad: float = 0.2) -> "SunMap":
        L = np.asarray(Ls, float) / np.linalg.norm(Ls)
        U, V = _basis(L)
        uv = np.stack([pts @ U, pts @ V], 1)
        lo, hi = uv.min(0) - pad, uv.max(0) + pad
        cell = max(cell, float((hi - lo).max()) / 4000.0)
        return cls(L, lo, hi, cell)

    def uv(self, P: np.ndarray) -> np.ndarray:
        return (np.stack([P @ self.U, P @ self.V], -1) - self.lo) / self.cell

    def add_polygon(self, P: np.ndarray) -> None:
        """A flat polygon as an occluder: its depth toward the light interpolated over its plane."""
        P = np.asarray(P, float)
        if len(P) < 3:
            return
        n = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(n) < 1e-12 and len(P) > 3:
            n = np.cross(P[2] - P[0], P[3] - P[0])
        nn = float(np.linalg.norm(n))
        if nn < 1e-12:
            return
        n /= nn
        q = self.uv(P)
        H, W = self.shape
        x0, y0 = np.floor(q.min(0)).astype(int)
        x1, y1 = np.ceil(q.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((q - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        if not m.any():
            # thinner than a cell seen from the light: its outline
            cv2.polylines(m, [np.round((q - [x0, y0]) * 16).astype(np.int32)], True, 1, 1, cv2.LINE_8, 4)
        nl = float(n @ self.L)
        if abs(nl) < 0.08:
            d = np.full(m.shape, float((P @ self.L).max()), np.float32)
        else:
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            u = self.lo[0] + (xx + 0.5) * self.cell
            v = self.lo[1] + (yy + 0.5) * self.cell
            c = float(n @ P[0])
            d = ((c - u * float(n @ self.U) - v * float(n @ self.V)) / nl).astype(np.float32)
            lo_, hi_ = float((P @ self.L).min()), float((P @ self.L).max())
            d = np.clip(d, lo_, hi_)
        sub = self.map[y0:y1, x0:x1]
        np.maximum(sub, np.where(m > 0, d, -1e9).astype(np.float32), out=sub)

    def add_points(self, P: np.ndarray, r_cells: int = 2) -> None:
        """Points of a surface (a figure's visible skin and cloth) splatted as occluders, the gaps closed."""
        if len(P) == 0:
            return
        q = np.floor(self.uv(P)).astype(int)
        d = (P @ self.L).astype(np.float32)
        H, W = self.shape
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        m = np.full(self.shape, -1e9, np.float32)
        np.maximum.at(m, (q[ok, 1], q[ok, 0]), d[ok])
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cells + 1, 2 * r_cells + 1))
        m = cv2.dilate(m, k)
        cov = (m > -1e8).astype(np.uint8)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r_cells + 1, 4 * r_cells + 1))
        closed = cv2.morphologyEx(cov, cv2.MORPH_CLOSE, k2) > 0
        big = cv2.dilate(m, k2)
        m = np.where(cov > 0, m, np.where(closed, big, -1e9)).astype(np.float32)
        np.maximum(self.map, m, out=self.map)

    def gap(self, P: np.ndarray) -> np.ndarray:
        """How far (m, along the light) the nearest occluder lies in front of each point; -inf where none."""
        q = np.floor(self.uv(P)).astype(int)
        H, W = self.shape
        ok = (q[..., 0] >= 0) & (q[..., 0] < W) & (q[..., 1] >= 0) & (q[..., 1] < H)
        occ = np.full(P.shape[:-1], -1e9, np.float32)
        occ[ok] = self.map[q[ok][:, 1], q[ok][:, 0]]
        return np.where(occ > -1e8, occ - (P @ self.L).astype(np.float32), -np.inf)


class LampMap:
    """The same for a point light (a lamp): a perspective map from the lamp, nearness = minus the distance."""

    def __init__(self, Lp: np.ndarray, toward: np.ndarray, fov_tan: float = 3.0, res: int = 2048):
        self.Lp = np.asarray(Lp, float)
        A = np.asarray(toward, float) - self.Lp
        self.A = A / max(np.linalg.norm(A), 1e-9)
        self.U, self.V = _basis(self.A)
        self.k = res / (2.0 * fov_tan)
        self.res = res
        self.map = np.full((res, res), -1e9, np.float32)

    def _proj(self, P):
        D = P - self.Lp
        a = D @ self.A
        ok = a > 0.05
        a = np.maximum(a, 0.05)
        q = np.stack([(D @ self.U) / a, (D @ self.V) / a], -1) * self.k + self.res / 2.0
        return q, -np.linalg.norm(D, axis=-1), ok

    def add_points(self, P: np.ndarray, r_cells: int = 3) -> None:
        q, d, ok = self._proj(P)
        q = np.floor(q).astype(int)
        ok &= (q[:, 0] >= 0) & (q[:, 0] < self.res) & (q[:, 1] >= 0) & (q[:, 1] < self.res)
        m = np.full(self.map.shape, -1e9, np.float32)
        np.maximum.at(m, (q[ok, 1], q[ok, 0]), d[ok].astype(np.float32))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cells + 1, 2 * r_cells + 1))
        m = cv2.dilate(m, k)
        cov = (m > -1e8).astype(np.uint8)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r_cells + 1, 4 * r_cells + 1))
        closed = cv2.morphologyEx(cov, cv2.MORPH_CLOSE, k2) > 0
        big = cv2.dilate(m, k2)
        m = np.where(cov > 0, m, np.where(closed, big, -1e9)).astype(np.float32)
        np.maximum(self.map, m, out=self.map)

    def gap(self, P: np.ndarray) -> np.ndarray:
        q, d, ok = self._proj(P)
        q = np.floor(q).astype(int)
        ok &= (q[..., 0] >= 0) & (q[..., 0] < self.res) & (q[..., 1] >= 0) & (q[..., 1] < self.res)
        occ = np.full(P.shape[:-1], -1e9, np.float32)
        occ[ok] = self.map[q[ok][:, 1], q[ok][:, 0]]
        return np.where(occ > -1e8, occ - d.astype(np.float32), -np.inf)


# ============================================================================================ geometry helpers

def grid_normals(P: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Unit normals [H,W,3] of a surface given as world points on the pixel grid (cross of the neighbours'
    differences), turned toward the camera side; zero where a neighbour is missing or a depth step lies."""
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = np.cross(dx, dy)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(ln, 1e-9)
    ok = valid.copy()
    ok[:, 1:-1] &= valid[:, 2:] & valid[:, :-2]
    ok[1:-1] &= valid[2:] & valid[:-2]
    ok[:, [0, -1]] = False
    ok[[0, -1], :] = False
    # a depth step (an edge between two surfaces): no normal there
    step = np.maximum(np.linalg.norm(dx, axis=-1), np.linalg.norm(dy, axis=-1))
    med = float(np.median(step[ok])) if ok.any() else 1.0
    ok &= step < 12.0 * med + 1e-6
    return np.where(ok[..., None], n, 0.0).astype(np.float32)


def _facing(nrm: np.ndarray, toward: np.ndarray, cam_dir: np.ndarray) -> np.ndarray:
    """n . toward for normals turned to face the camera (``cam_dir``: per pixel, from the point to the camera)."""
    s_ = np.sign(np.sum(nrm * cam_dir, -1, keepdims=True))
    s_[s_ == 0] = 1.0
    return np.sum(nrm * s_ * toward, -1)

def _in_poly(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Points (x, y) inside a 2D polygon (crossing number)."""
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        c = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
        inside ^= c
    return inside


def _plane_frame(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(origin, normal, horizontal in-plane axis, vertical in-plane axis) of a vertical polygon."""
    n = np.cross(P[1] - P[0], P[2] - P[0])
    n /= max(np.linalg.norm(n), 1e-12)
    h = np.cross(np.array([0.0, 1.0, 0.0]), n)
    if np.linalg.norm(h) < 1e-6:
        h = np.array([1.0, 0.0, 0.0])
    h /= np.linalg.norm(h)
    v = np.cross(n, h)
    return P[0], n, h, v


def window_panes(kit) -> List[dict]:
    """The glass panes of a kit's windows (vertical faces of the window region that glow by day), each with the
    bars across it (the frame's mullion and transom faces lying on it; a middle mullion on a wide pane without)."""
    glass = [f for f in kit.faces if f["region"] == "window" and (f.get("sheen") or f.get("emit"))]
    bars = [f for f in kit.faces if f["region"] == "window" and not (f.get("sheen") or f.get("emit"))]
    out = []
    for g in glass:
        P = np.asarray(g["P"], float)
        if len(P) < 3:
            continue
        o, n, h, v = _plane_frame(P)
        if abs(n[1]) > 0.3:
            continue
        uv = np.stack([(P - o) @ h, (P - o) @ v], 1)
        area = float(np.ptp(uv[:, 0]) * np.ptp(uv[:, 1]))
        bl = []
        for b in bars:
            Q = np.asarray(b["P"], float)
            if np.abs((Q - o) @ n).max() > 0.06:
                continue
            qb = np.stack([(Q - o) @ h, (Q - o) @ v], 1)
            if float(np.ptp(qb[:, 0]) * np.ptp(qb[:, 1])) > 0.5 * area:
                continue                       # the frame behind the glass, not a bar across it
            bl.append(qb)
        if not bl and np.ptp(uv[:, 0]) > 1.2:
            mid = float(uv[:, 0].mean())
            y0, y1 = float(uv[:, 1].min()), float(uv[:, 1].max())
            bl.append(np.array([[mid - 0.035, y0], [mid + 0.035, y0], [mid + 0.035, y1], [mid - 0.035, y1]]))
        out.append({"o": o, "n": n, "h": h, "v": v, "poly": uv, "bars": bl, "P": P})
    return out


def through_windows(Pw: np.ndarray, Ls: np.ndarray, panes: List[dict]) -> np.ndarray:
    """Points the sun reaches through a window: the line from the point toward the sun crosses a pane (not a
    bar) from the room's side."""
    lit = np.zeros(len(Pw), bool)
    for w in panes:
        nl = float(w["n"] @ Ls)
        if abs(nl) < 1e-3:
            continue
        s = ((w["o"] - Pw) @ w["n"]) / nl
        ok = s > 0.02
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        hit = Pw[idx] + s[idx, None] * Ls[None, :]
        x = (hit - w["o"]) @ w["h"]
        y = (hit - w["o"]) @ w["v"]
        inn = _in_poly(x, y, w["poly"])
        for b in w["bars"]:
            inn &= ~_in_poly(x, y, b)
        lit[idx[inn]] = True
    return lit


OCCLUDER_SKIP = ("floor", "ceiling", "wall", "back-wall", "end-wall", "wainscot", "window", "lamp", "sky", "ground",
                 "road", "pavement", "building", "roof", "platform", "far-platform", "shop", "awning", "sign",
                 "track-bed", "sea", "sand", "concrete", "road-mark", "edge-line", "blackboard", "notice", "clock",
                 "door", "arch", "arch-frame", "path", "stairs", "handrail", "hill", "tree", "cloud", "skyline")


def kit_occluders(kit) -> List[np.ndarray]:
    """The kit's free-standing things that cast a shadow in the sun (furniture, poles, benches, parapets)."""
    out = []
    for f in kit.faces:
        if f.get("emit") or f["region"] in OCCLUDER_SKIP:
            continue
        P = np.asarray(f["P"], float)
        if P[:, 1].max() < 0.02:
            continue
        out.append(P)
    return out


# ============================================================================================ the scene's sun

def sun_on_scene(kit, img: np.ndarray, depth: np.ndarray, rid: np.ndarray, regions: List[str], cs, Ls: np.ndarray,
                 indoor: bool, S: float) -> np.ndarray:
    """Sunlight on the kit's surfaces, painted into ``img`` (float RGB 0..255) in place. Indoors: patches of sun
    through the windows on the floor, the furniture and the far wall (the window's shape with its bars, projected
    along the sun; a hard edge with a slight falloff), a faint shaft of light in the air, the furniture's shadows
    cutting the patches. Outdoors: the shadows cast by the kit's furniture, poles and parapets. Returns the
    sunlit mask (float 0..1, at ``img``'s size)."""
    Hs, Ws = depth.shape
    emit_ids = [regions.index(r) for r in ("lamp", "arch", "window", "sky", "cloud") if r in regions]
    surf = (depth < 1e3) & ~np.isin(rid, emit_ids)
    if not surf.any():
        return np.zeros((Hs, Ws), np.float32)
    # half resolution on a large canvas: the light's edge is softened a little anyway
    k = 2 if max(Hs, Ws) > 2000 else 1
    h2, w2 = (Hs + k - 1) // k, (Ws + k - 1) // k
    vv, uu = np.mgrid[0:h2, 0:w2].astype(np.float32)
    uu = (uu + 0.5) * k
    vv = (vv + 0.5) * k
    sv = surf[::k, ::k]
    dv = depth[::k, ::k]
    rays = cs.rays(uu[sv], vv[sv]).astype(np.float32)
    Pw = (cs.C[None, :].astype(np.float32) + rays * dv[sv][:, None]).astype(np.float32)
    del rays
    occl = kit_occluders(kit)
    shadow_pts = np.zeros(len(Pw), bool)
    if occl:
        allP = np.concatenate(occl, 0)
        sm = SunMap.around(Ls, np.concatenate([allP, Pw[::97]], 0), cell=0.01)
        for P in occl:
            sm.add_polygon(P)
        shadow_pts = sm.gap(Pw) > 0.08
    lit_small = np.zeros((h2, w2), np.float32)
    sh_small = np.zeros((h2, w2), np.float32)
    panes = window_panes(kit) if indoor else []
    if indoor:
        lit = through_windows(Pw, Ls, panes) & ~shadow_pts
        lit_small[sv] = lit
    else:
        # only on surfaces that face the sun: a surface turned away is in its own shade already
        Pg = np.zeros((h2, w2, 3), np.float32)
        Pg[sv] = Pw
        ng = grid_normals(Pg, sv)
        cd = cs.C[None, None, :] - Pg
        fac = _facing(ng, Ls[None, None, :], cd)[sv]
        sh_small[sv] = shadow_pts * np.clip((fac - 0.3) / 0.2, 0, 1)
    def up(a):
        a = cv2.resize(a, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(a, (0, 0), max(0.6, 0.0009 * S))
    warm = np.array([255.0, 244.0, 214.0], np.float32)
    if indoor and lit_small.any():
        a = up(lit_small) * surf
        # the patch: a clear step lighter and warmer than the room round it
        scr = 255.0 - (255.0 - img) * (1.0 - 0.32 * warm[None, None, :] / 255.0)
        scr = scr * 1.03
        img[:] = img * (1 - a[..., None]) + np.clip(scr, 0, 255) * a[..., None]
        _shafts(img, panes, Ls, cs, S)
        return a
    if sh_small.any():
        a = up(sh_small) * surf
        cool = np.array([70.0, 78.0, 118.0], np.float32)
        dark = img * 0.72 + cool * 0.08
        img[:] = img * (1 - a[..., None]) + dark * a[..., None]
    return np.zeros((Hs, Ws), np.float32)


def _shafts(img: np.ndarray, panes: List[dict], Ls: np.ndarray, cs, S: float) -> None:
    """A faint beam of sunlight in the air from each pane down to its patch on the floor."""
    Hs, Ws = img.shape[:2]
    beam = np.zeros((Hs, Ws), np.float32)
    if Ls[1] <= 0.05:
        return
    for w in panes:
        P = w["P"]
        F = P - (P[:, 1] / Ls[1])[:, None] * Ls[None, :]          # the corners carried down to the floor
        Q = np.concatenate([P, F], 0)
        q, z = cs.project(Q)
        if (z < 0.3).any() or not np.isfinite(q).all():
            continue
        hull = cv2.convexHull(np.round(q * 4).astype(np.int32))
        cv2.fillPoly(beam, [hull], 1.0, cv2.LINE_AA, 2)
    if not beam.any():
        return
    beam = cv2.GaussianBlur(beam, (0, 0), 0.006 * S) * 0.07
    warm = np.array([255.0, 246.0, 222.0], np.float32)
    img[:] = img * (1 - beam[..., None]) + warm[None, None, :] * beam[..., None]


# ============================================================================================ wet ground

WET = ("road", "pavement", "ground", "platform", "floor", "road-mark", "concrete", "edge-line", "path")


def wet_reflections(kit, rid: np.ndarray, regions: List[str], cs, S: float) -> np.ndarray:
    """Reflections of the lamps in wet ground: a broken vertical streak below each lamp, down to the lamp's mirror
    image (strongest there), on the ground only. Returns the streak strength [H,W] 0..1."""
    Hs, Ws = rid.shape
    out = np.zeros((Hs, Ws), np.float32)
    ids = [regions.index(r) for r in WET if r in regions]
    if not ids or not kit.lamps:
        return out
    ground = np.isin(rid, ids)
    rng = np.random.default_rng(29)
    for Lp, _ in kit.lamps:
        Lp = np.asarray(Lp, float)
        if Lp[1] < 0.3:
            continue
        base = np.array([Lp[0], 0.0, Lp[2]])
        mir = np.array([Lp[0], -Lp[1], Lp[2]])
        q, z = cs.project(np.stack([base, mir, Lp]))
        if (z < 0.4).any():
            continue
        u0, vb = float(q[0, 0]), float(q[0, 1])
        vm = float(q[1, 1])
        if vm <= vb + 2:
            continue
        r = max(1.5, 0.28 * cs.f / float(z[2]))                   # the lamp's half width in pixels
        L = vm - vb
        y0, y1 = int(max(0, vb)), int(min(Hs, vm + 0.35 * L))
        x0, x1 = int(max(0, u0 - 4 * r)), int(min(Ws, u0 + 4 * r + 1))
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        t = (yy - vb) / L
        along = np.exp(-((t - 1.0) / 0.5) ** 2) * np.clip(t * 3.0, 0, 1)
        # the streak widens a little toward its foot; broken by ripples into short bars
        wid = r * (0.7 + 0.5 * np.clip(t, 0, 1.3))
        # broken by ripples into short bars of uneven length that wobble sideways
        per = max(3.0, 0.005 * S)
        nrow = y1 - y0
        rn = cv2.GaussianBlur(rng.random((nrow, 1)).astype(np.float32), (0, 0), 0.1, sigmaY=0.6 * per)[:, 0] if nrow > 3 else             np.ones(nrow, np.float32)
        rn = (rn - rn.min()) / max(1e-6, float(np.ptp(rn)))
        wob = (rng.random(nrow).astype(np.float32) - 0.5) * 0.6 * r
        wob = cv2.GaussianBlur(wob[:, None], (0, 0), 0.1, sigmaY=0.4 * per)[:, 0]
        across = np.exp(-((xx - u0 - wob[:, None]) / wid) ** 2)
        rip = np.where(rn[:, None] > 0.42, 1.0, 0.18).astype(np.float32)
        s_ = along * across * rip * 0.95
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], s_.astype(np.float32))
    return out * ground


# ============================================================================================ figure shadows

def figure_shadow_masks(p, mp: dict, subjects: Sequence[str], ao: bool = True) -> Optional[dict]:
    """Each drawn figure's cast shadow on its place, at the label map's size: a mask where some figure stands
    between the surface and the key light (the sun or the plan light; the nearest lamp at night), and the gap (m)
    between the surface and the figure along the light (small = the contact, darkest and sharpest). Surfaces are
    the scene kit's (floor, walls, furniture), the blocks, else the ground plane. None when nothing is cast."""
    from . import draw_core as dc
    from . import draw_pose as DP
    from .render3d import light_world
    lab, tb, zl = mp["lab"], mp["table"], mp["z"]
    Hl, Wl = lab.shape
    cam = DP.camera_of(p)
    cl = cam.resized(Wl, Hl)
    fig_ids = [k for k, t in enumerate(tb) if not t.get("block") and not str(t["subj"]).startswith("@")]
    use = [k for k in fig_ids if tb[k]["subj"] in subjects]
    if not use:
        return None
    vv, uu = np.mgrid[0:Hl, 0:Wl].astype(np.float32)
    figm = np.isin(lab, fig_ids)
    occm = np.isin(lab, use) & (zl < 1e3)
    if not occm.any():
        return None
    # receivers: the scene's surfaces (or the ground plane), the blocks as drawn
    try:
        from .scene3d import depth_map
        zb = depth_map(p, (Hl, Wl), 80.0)
    except Exception:  # noqa: BLE001
        zb = None
    if zb is None:
        d = cl.rays(uu + 0.5, vv + 0.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(d[..., 1] < -1e-6, -cl.C[1] / d[..., 1], 1e4)
        zb = np.where(np.isfinite(t), t, 1e4).astype(np.float32)
    recv_z = np.where((lab >= 0) & ~figm, zl, zb)
    recv = recv_z < 79.0                      # behind a figure too: its painted shape covers it later
    if not recv.any():
        return None
    rays_r = cl.rays(uu[recv] + 0.5, vv[recv] + 0.5)
    Pr = cl.C[None, :] + rays_r * recv_z[recv][:, None]
    rays_o = cl.rays(uu[occm] + 0.5, vv[occm] + 0.5)
    Po = cl.C[None, :] + rays_o * zl[occm][:, None]
    # the light: the nearest lamp above the figures at night, else the plan light the figures are shaded with
    sl = None
    try:
        from .draw_figure2d import scene_light
        sl = scene_light(p)
    except Exception:  # noqa: BLE001
        sl = None
    lamp = None
    if sl is not None and sl.get("time") == "night":
        lamp = _nearest_lamp(p, Po)
    if lamp is not None:
        sm = LampMap(lamp, Po.mean(0))
        cell_r = 3
        sm.add_points(Po, cell_r)
    else:
        lv = dc.light_vec(dc.dstate(p))
        if sl is not None and not dc.dstate(p).get("light", {}).get("set"):
            lv = np.array([math.cos(math.radians(sl["deg"])), -math.sin(math.radians(sl["deg"])), sl["z"]])
            lv /= np.linalg.norm(lv)
        Lw = light_world(cam, lv)
        if Lw[1] < 0.42:
            # a low sun: the cast shadow kept compact (as an illustrator draws it), not stretched to infinity
            h_ = np.array([Lw[0], 0.0, Lw[2]])
            h_ /= max(np.linalg.norm(h_), 1e-9)
            Lw = h_ * math.sqrt(1 - 0.42 ** 2) + np.array([0.0, 0.42, 0.0])
        # one cell about a pixel of the label map at the figure's distance
        zf = float(np.median(zl[occm]))
        cell = max(0.006, 1.2 * zf / cl.f)
        sm = SunMap.around(Lw, Po, cell, pad=0.3)
        sm.add_points(Po, 2)
    g = sm.gap(Pr)
    hit = np.isfinite(g) & (g > 0.02)
    # a receiving surface that turns away from the light is in its own shade: no cast shadow drawn there
    Pg = np.zeros((Hl, Wl, 3), np.float32)
    Pg[recv] = Pr
    ng = grid_normals(Pg, recv)
    if lamp is not None:
        tow = np.asarray(lamp, float)[None, None, :] - Pg
        tow /= np.maximum(np.linalg.norm(tow, axis=-1, keepdims=True), 1e-6)
    else:
        tow = np.broadcast_to(sm.L[None, None, :], Pg.shape)
    fac = _facing(ng, tow, cl.C[None, None, :] - Pg)[recv]
    # a surface edge-on to the light (a wall under a low sun) is dim already: no cast shadow drawn there
    hit &= fac > 0.25
    wgt_r = np.clip((fac - 0.25) / 0.25, 0.5, 1.0)
    # the occlusion where the figure rests on or nearly touches a surface (a ledge under the thighs, a wall
    # behind dangling legs, the floor under the shoes): darkest at the touch, gone a hand's width away
    from scipy.spatial import cKDTree
    tree = cKDTree(Po[:: max(1, len(Po) // 60000)])
    lo_, hi_ = Po.min(0) - 0.25, Po.max(0) + 0.25
    near_ = np.all((Pr >= lo_) & (Pr <= hi_), 1)
    if ao and near_.any():
        dd, _ = tree.query(Pr[near_], distance_upper_bound=0.09)
        idx_ = np.flatnonzero(near_)
        ok_ = np.isfinite(dd) & (dd < 0.09)
        ao_i = idx_[ok_]
        gd = dd[ok_].astype(np.float32)
        cast_ = hit[ao_i].copy()
        g[ao_i] = np.where(cast_, np.minimum(g[ao_i], gd), gd)
        hit[ao_i] = True
        wgt_r = np.asarray(wgt_r, np.float32).copy()
        aow = 0.95 * np.exp(-dd[ok_] / 0.03)
        wgt_r[ao_i] = np.where(cast_, np.maximum(wgt_r[ao_i], aow), aow)
    if not hit.any():
        return None
    mask = np.zeros((Hl, Wl), bool)
    gap = np.full((Hl, Wl), np.inf, np.float32)
    wgt = np.ones((Hl, Wl), np.float32)
    ys, xs = np.nonzero(recv)
    mask[ys[hit], xs[hit]] = True
    gap[ys[hit], xs[hit]] = g[hit]
    wgt[ys, xs] = wgt_r
    # tidy: smooth stair-steps of the map away, no specks, no pinholes
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5) > 0.5
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    gap = np.where(mask & ~np.isfinite(gap), cv2.dilate(np.where(np.isfinite(gap), gap, 0), k), gap)
    # the direction the shadow falls on the ground, on the canvas (pixels per metre along it, at the figure)
    c0 = Po.mean(0) * np.array([1.0, 0.0, 1.0])
    if lamp is not None:
        dirw = c0 - np.asarray(lamp, float) * np.array([1.0, 0.0, 1.0])
    else:
        dirw = -sm.L * np.array([1.0, 0.0, 1.0])
    dirw /= max(np.linalg.norm(dirw), 1e-9)
    q, zq = cam.project(np.stack([c0, c0 + dirw]))
    v2 = (q[1] - q[0]) if (zq > 0.1).all() else np.zeros(2)
    return {"mask": mask, "gap": np.where(mask, gap, np.inf).astype(np.float32), "lamp": lamp is not None,
            "dir": v2, "weight": wgt}


def _nearest_lamp(p, Po: np.ndarray) -> Optional[np.ndarray]:
    try:
        from .scene3d import LIGHT_NPZ
        f = p.root / LIGHT_NPZ
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        if "lamps3d" not in z.files:
            return None
        L3 = np.asarray(z["lamps3d"], float).reshape(-1, 3)
    except Exception:  # noqa: BLE001
        return None
    if not len(L3):
        return None
    top = float(Po[:, 1].max())
    c = Po.mean(0)
    best, bd = None, 1e9
    try:
        from . import draw_pose as DP
        cam = DP.camera_of(p)
        q, zq = cam.project(L3)
        seen = (zq > 0.3) & (q[:, 0] >= 0) & (q[:, 0] < cam.W) & (q[:, 1] >= 0) & (q[:, 1] < cam.H)
    except Exception:  # noqa: BLE001
        seen = np.ones(len(L3), bool)
    for i, Lp in enumerate(L3):
        if Lp[1] < top + 0.3:
            continue
        # a lamp the viewer sees counts as nearer: the shadow falls away from the light in the picture
        d = float(np.hypot(Lp[0] - c[0], Lp[2] - c[2])) * (1.0 if seen[i] else 2.5)
        if d < bd:
            best, bd = Lp, d
    if best is None or bd > 12.0:
        return None
    return best


def shadow_multiply(mask_big: np.ndarray, gap_big: np.ndarray, S: float, tone: Tuple[float, float, float],
                    contact: Tuple[float, float, float], weight: Optional[np.ndarray] = None) -> np.ndarray:
    """The cast shadow as a multiply colour [H,W,3]: ``tone`` over the shadow, deepening to ``contact`` where the
    figure touches the surface; a crisp edge at the contact that softens a little with the distance."""
    m = mask_big.astype(np.float32)
    g = np.where(np.isfinite(gap_big), gap_big, 3.0).astype(np.float32)
    sharp = cv2.GaussianBlur(m, (0, 0), max(0.7, 0.0008 * S))
    soft = cv2.GaussianBlur(m, (0, 0), max(1.2, 0.0022 * S))
    gs = cv2.GaussianBlur(np.where(mask_big, g, 0).astype(np.float32), (0, 0), max(1.5, 0.004 * S))
    ws = cv2.GaussianBlur(m, (0, 0), max(1.5, 0.004 * S))
    gsm = np.where(ws > 1e-3, gs / np.maximum(ws, 1e-3), 3.0)
    far = np.clip(gsm / 1.5, 0, 1)
    a = sharp * (1 - far) + soft * far
    # strength: full at the contact, about two thirds a couple of metres away
    k = 0.86 + 0.14 * np.exp(-gsm / 0.35)
    if weight is not None:
        sw = max(1.0, 0.002 * S)
        wn = cv2.GaussianBlur((weight * m).astype(np.float32), (0, 0), sw)
        wd = cv2.GaussianBlur(m, (0, 0), sw)
        k = k * np.where(wd > 1e-3, wn / np.maximum(wd, 1e-3), 0.0)
    core = np.exp(-gsm / 0.12)
    tone_ = np.asarray(tone, np.float32)
    con = np.asarray(contact, np.float32)
    col = tone_[None, None, :] * (1 - core[..., None]) + con[None, None, :] * core[..., None]
    f = 1.0 - (1.0 - col) * (a * k)[..., None]
    return np.clip(f, 0, 1).astype(np.float32)


# ============================================================================================ polish

def bounce(img: np.ndarray, figs: dict, shade_a: Optional[np.ndarray], nrm_big: Optional[np.ndarray],
           ground_rgb, sky_rgb, amount: float = 1.0, keep: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Ambient light bounced from the surroundings into the figures' shadows: the ground's colour (warm wood, grass,
    pavement) on the shadow planes that face down and on the lower body, the sky's (or the room's) colour on the
    ones that face up, about a tenth of the way; strongest near the shadow's edge toward the lit side."""
    if shade_a is None:
        return img, 0.0
    H, W = img.shape[:2]
    S = float(max(H, W))
    gc = np.asarray(ground_rgb, np.float32) / 255.0
    sc = np.asarray(sky_rgb, np.float32) / 255.0
    tot = np.zeros((H, W), np.float32)
    out = img.copy()
    for subj, m in figs.items():
        if not m.any():
            continue
        sh = m & (shade_a > 0.5)
        if keep is not None:
            sh &= ~keep
        if not sh.any():
            continue
        ys, xs = np.nonzero(m)
        y0, y1 = float(ys.min()), float(ys.max())
        low = np.clip((np.arange(H, dtype=np.float32) - y0) / max(1.0, y1 - y0), 0, 1)[:, None] ** 1.5
        if nrm_big is not None:
            ny = nrm_big[..., 1]
            down = np.clip(ny + 0.15, 0, 1)
            upf = np.clip(-ny - 0.1, 0, 1)
        else:
            down = np.zeros((H, W), np.float32)
            upf = np.zeros((H, W), np.float32)
        # near the shadow's edge (the terminator and the silhouette), fading inward
        d = cv2.distanceTransform(sh.astype(np.uint8), cv2.DIST_L2, 3)
        edge = np.exp(-d / max(2.0, 0.012 * S))
        wg = (0.55 * down + 0.45 * low) * (0.45 + 0.55 * edge) * 0.16 * amount
        wsky = upf * (0.45 + 0.55 * edge) * 0.10 * amount
        wg = wg * sh
        wsky = wsky * sh
        # lighten toward the bounce colour (a screen of the colour times the shadow's own colour)
        lift_g = 1.0 - (1.0 - out) * (1.0 - gc[None, None, :] * 0.85)
        lift_s = 1.0 - (1.0 - out) * (1.0 - sc[None, None, :] * 0.85)
        out = out * (1 - wg[..., None]) + lift_g * wg[..., None]
        out = out * (1 - wsky[..., None]) + lift_s * wsky[..., None]
        tot = np.maximum(tot, wg + wsky)
    return out, float((tot > 0.02).mean())


def lamp_halos(img: np.ndarray, lamp_mask: np.ndarray, rgb, amount: float, wet: bool = False) -> np.ndarray:
    """A soft halo round each lamp at night (larger in rain: the wet air scatters the light): a bright core and a
    wide faint glow, screened over the picture."""
    H, W = img.shape[:2]
    S = float(max(H, W))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(lamp_mask.astype(np.uint8), 8)
    if n <= 1:
        return img
    g = np.zeros((H, W), np.float32)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 3:
            continue
        r = max(0.006 * S, math.sqrt(area / math.pi))
        cx, cy = cent[i]
        R = int(min(0.12 * S, 3.2 * r * (1.5 if wet else 1.0)))
        cv2.circle(g, (int(cx), int(cy)), max(1, R), 1.0, -1, cv2.LINE_AA)
    g1 = cv2.GaussianBlur(g, (0, 0), 0.008 * S)
    g2 = cv2.GaussianBlur(g, (0, 0), 0.03 * S)
    glow = np.clip(0.55 * g1 + 0.45 * g2, 0, 1) * amount
    col = np.asarray(rgb, np.float32) / 255.0
    return 1.0 - (1.0 - img) * (1.0 - glow[..., None] * col[None, None, :] * 0.85)


def wet_figure_reflection(img: np.ndarray, figs: dict, ground: np.ndarray, foot_y: dict, amount: float,
                          S: float) -> Tuple[np.ndarray, float]:
    """Each figure mirrored upside down in a wet street below its feet: smeared downward in vertical streaks,
    broken by ripples, faint, on the ground only (never over a figure)."""
    H, W = img.shape[:2]
    out = img.copy()
    anyfig = np.zeros((H, W), bool)
    for m in figs.values():
        anyfig |= m
    tot = np.zeros((H, W), np.float32)
    for subj, m in figs.items():
        if not m.any() or subj not in foot_y:
            continue
        yf = int(foot_y[subj])
        ys, xs = np.nonzero(m)
        h = int(min(yf - ys.min(), H - yf))
        if h < 8:
            continue
        # the figure above its foot line, flipped below it
        src = img[max(0, yf - h):yf][::-1]
        ms = m[max(0, yf - h):yf][::-1].astype(np.float32)
        hh = src.shape[0]
        dst = np.zeros_like(img)
        da = np.zeros((H, W), np.float32)
        dst[yf:yf + hh] = src
        da[yf:yf + hh] = ms
        # smear downward (rain on the ground breaks the mirror into vertical streaks)
        k = max(3, int(0.02 * S)) | 1
        ker = np.zeros((k, 1), np.float32)
        ker[k // 2:, 0] = 1.0
        ker /= ker.sum()
        num = cv2.filter2D(dst * da[..., None], -1, ker)
        den = cv2.filter2D(da, -1, ker)
        col = num / np.maximum(den[..., None], 1e-4)
        rows = np.arange(H, dtype=np.float32)[:, None]
        fade = np.clip(1.0 - (rows - yf) / max(1.0, 0.8 * h), 0, 1) * (rows >= yf)
        per = max(3.0, 0.005 * S)
        rip = 0.55 + 0.45 * (np.sin(rows / per * 2 * math.pi + 0.7 * np.sin(rows / (3.1 * per))) > -0.2)
        a = np.clip(den, 0, 1) * fade * rip * ground * ~anyfig * 0.32 * amount
        out = out * (1 - a[..., None]) + col * a[..., None]
        tot = np.maximum(tot, a)
    return out, float((tot > 0.02).mean())
