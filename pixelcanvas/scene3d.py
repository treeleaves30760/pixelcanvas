"""``pixelcanvas scene <kit>``: a finished 2D background in the exact perspective of ``camera``.

A kit (corridor, room, classroom, street, platform, outdoor, field, beach, rooftop, stairs) is built as 3D geometry
in camera space (the ground is y = 0, the camera at x = 0 looking along +z, the same space ``pose`` and ``block``
use, so feet and contact shadows sit on its floor and its horizon is the camera's) and drawn as 2D: flat colour
per surface, a two-tone cel shade by the surface's side to the light, one soft depth haze (far things lighter and
thinner-lined), one light pool per lamp, and straight confident lines of one weight that thin with distance.

The picture goes on the paper layer (under every drawn figure; ``draw all``, ``flat auto`` and ``shade all`` leave
it alone), each surface is a region (wall, wainscot, floor, ceiling, door, window, lamp, sky, ground, ...) so
``recolor``, ``flat`` and the checks know it. The kit and its options are kept, so ``scene`` alone redraws it (after
the camera moved, for instance).

  pixelcanvas scene corridor [--time day|sunset|night] [--depth 24] [--width 3.2] [--height 3]
                   [--wall #e6dcc4] [--trim #7a4e30] [--floor #b07a4a] [--ceiling #f2ece0]
                   [--doors left|right|both|none] [--windows left|right|both|none] [--lamps 4] [--arch|--no-arch]
                   [--shift 0] [--light left|right]
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import coords
from . import draw_core as dc
from .coords import UsageError

KITS = ("corridor", "room", "classroom", "bedroom", "street", "platform", "outdoor", "field", "beach", "rooftop",
        "stairs", "park", "track", "studio", "sky", "underwater", "kitchen", "cliff")
KIT_LINES = {
    "corridor": "walls, wainscot, boards, doors, windows, arch, hanging lamps  [--doors --windows --arch "
                "--lamp-every m --no-polish]",
    "room": "four walls, boards, a door, ceiling lights  [--windows --width --depth]",
    "classroom": "blackboard, desks in rows, windows on the left  [--windows --board --desk]",
    "bedroom": "a bed against the right wall, a curtained window, boards  [--bed --curtain]",
    "street": "road, pavements, building fronts with window rows, lamp poles  [--time night lights the windows]",
    "platform": "station platform, safety line, rails, roof on pillars, lamps  [--side left|right]",
    "outdoor": "ground, sky, clouds  [--far hills|trees|mountains|sea|skyline --slope --flowers n --water]",
    "field": "grass rows to the horizon, far trees  [--far]",
    "beach": "sand, wet sand, foam, sea  [--shore m; --water: shallow water to the camera]",
    "rooftop": "concrete floor, parapet, wire fence, far skyline",
    "stairs": "a flight of steps between walls, handrails, a lamp  [--steps n]",
    "park": "a paved path between slim trees, grass, far trees  [--blossom for pink cherry trees]",
    "track": "a running track with white lanes across the picture, infield, far stands  [--track]",
    "studio": "a plain backdrop curving into the floor, one soft gradient (character-only pictures)  [--wall]",
    "sky": "only sky and clouds (a jump seen from below)",
    "underwater": "deep blue to the light surface, soft light shafts, bubbles  [--sea]",
    "kitchen": "back wall with tiles, a counter with cupboards and a sink, a window, a fridge  [--counter --tile]",
    "cliff": "a grey rock face on one side, a ledge, sky and far hills  [--side left|right --rock]",
}
USAGE = {"scene": "pixelcanvas scene corridor --time day --wall #e6dcc4 --trim #7a4e30 --floor #b07a4a --arch"}
SS = 2                                # supersampling: polygons and lines are drawn at 2x and reduced (clean edges)

# the base colours of each kit (any of them can be given as an option)
DEFAULTS = {
    "wall": "#e8dcc2", "trim": "#7c5034", "floor": "#b9814f", "ceiling": "#f3ede0", "door": "#8a5a3a",
    "window": "#bcd6ea", "lamp": "#fff1c8", "sky": "#8ec3ec", "ground": "#93b864", "road": "#6c6e76",
    "pavement": "#b8b2a6", "building": "#d8c8b0", "pole": "#5a5e66", "roof": "#5c6470", "platform": "#b4ada2",
    "edge": "#e6c23a", "rail": "#7a7068", "sand": "#ecd9a8", "sea": "#4f9ed0", "hill": "#7fa860",
    "tree": "#4f8a4a", "trunk": "#7a5a40", "fence": "#9aa4ac", "board": "#3e5a48", "desk": "#c89a64",
    "stairs": "#cfc4b0", "cloud": "#ffffff", "bench": "#8a6040", "line": "#3a2c26", "concrete": "#b8b4ac",
    "bed": "#9ab8d8", "curtain": "#e8d6b0", "track": "#b8523c", "counter": "#e8e4dc", "tile": "#f2f0ea",
    "cupboard": "#a8c4b8", "rock": "#8c8a88", "fridge": "#dfe2e6",
}
TIMES = {
    # sky top, sky at the horizon, multiplier on surface colours, haze colour weight, lamp strength
    "day": ((112, 172, 232), (214, 234, 246), (1.0, 1.0, 1.0), 1.0, 0.5),
    "sunset": ((96, 84, 150), (248, 178, 120), (1.0, 0.86, 0.78), 1.0, 0.6),
    "night": ((14, 20, 44), (42, 52, 86), (0.34, 0.36, 0.52), 0.6, 1.0),
}


def _rgb(c) -> np.ndarray:
    if isinstance(c, str):
        return np.asarray(coords.parse_colour(c), float)
    return np.asarray(c, float)


def _mix(a, b, k) -> np.ndarray:
    return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k


# ============================================================================================ the scene as 3D items

class Kit:
    """3D faces (flat polygons with a colour and a region) and lines, in the order a painter lays them."""

    def __init__(self, opts: dict):
        self.o = opts
        self.faces: List[dict] = []
        self.lines: List[dict] = []
        self.lamps: List[Tuple[np.ndarray, float]] = []        # (position, reach in m)
        self.sky = False
        self.ground: Optional[dict] = None                    # an infinite ground plane under the horizon
        self.clouds: List[Tuple[float, float, float]] = []    # (x, y, size) in 0-1000 units, above the horizon
        self.far: List[dict] = []                             # far silhouettes (hills, skyline, trees) in 2D units
        self.floor_y: Optional[float] = None                  # a floor that mirrors the lamps (polished)
        self.underwater = False
        self.anchors: List[dict] = []                         # things to sit / stand / lean on: pose --on <name>
        self.item: Optional[str] = None                       # the piece of furniture the next boxes belong to
        self.scatter: List[dict] = []                         # small things strewn on the ground (flowers, tufts)
        self.tex: Dict[str, tuple] = {}                       # region -> surface paint (SURFACE_TEX overrides)

    def anchor(self, name: str, kind: str, pos, size, rot: float = 0.0, steps: int = 6) -> None:
        """A kit surface a figure can use (``pose girl --on ledge``): a block that the kit itself draws."""
        self.anchors.append({"name": name, "type": kind, "pos": [float(v) for v in pos],
                             "size": [float(v) for v in size], "rot": float(rot), "steps": int(steps)})

    def col(self, key: str) -> np.ndarray:
        return _rgb(self.o.get(key) or DEFAULTS[key])

    def face(self, pts, rgb, region: str, order: int = 1, outline: bool = True, emit: bool = False,
             lw: float = 1.0) -> dict:
        P = np.asarray(pts, float)
        f = {"P": P, "rgb": np.asarray(rgb, float), "region": region, "order": order, "outline": outline,
             "emit": emit, "lw": lw, "lines": []}
        self.faces.append(f)
        return f

    def line(self, a, b, order: int = 2, lw: float = 1.0, rgb=None, region: str = "") -> None:
        self.lines.append({"a": np.asarray(a, float), "b": np.asarray(b, float), "order": order, "lw": lw,
                           "rgb": rgb, "region": region})

    def box(self, x0, y0, z0, x1, y1, z1, rgb, region: str, order: int = 3, lw: float = 1.0) -> None:
        """An axis-aligned box: its six faces (the hidden ones are culled when drawn)."""
        X, Y, Z = (x0, x1), (y0, y1), (z0, z1)
        c = lambda i, j, k: [X[i], Y[j], Z[k]]  # noqa: E731
        quads = [([c(0, 0, 0), c(0, 1, 0), c(0, 1, 1), c(0, 0, 1)], (-1, 0, 0)),
                 ([c(1, 0, 0), c(1, 0, 1), c(1, 1, 1), c(1, 1, 0)], (1, 0, 0)),
                 ([c(0, 0, 0), c(0, 0, 1), c(1, 0, 1), c(1, 0, 0)], (0, -1, 0)),
                 ([c(0, 1, 0), c(1, 1, 0), c(1, 1, 1), c(0, 1, 1)], (0, 1, 0)),
                 ([c(0, 0, 0), c(1, 0, 0), c(1, 1, 0), c(0, 1, 0)], (0, 0, -1)),
                 ([c(0, 0, 1), c(0, 1, 1), c(1, 1, 1), c(1, 0, 1)], (0, 0, 1))]
        grp = len(self.faces)
        for q, n in quads:
            f = self.face(q, rgb, region, order, lw=lw)
            f["normal"] = np.asarray(n, float)
            f["cull"] = True
            f["group"] = grp
            if self.item:
                f["item"] = self.item


def _opts_time(o: dict):
    return TIMES.get(str(o.get("time") or "day"), TIMES["day"])


def _side(o: dict, key: str, default: str) -> Tuple[bool, bool]:
    s = str(o.get(key) or default).lower()
    return s in ("left", "both", "l"), s in ("right", "both", "r")


def kit_corridor(k: Kit) -> None:
    o = k.o
    W = float(o.get("width") or 3.2)
    Hc = float(o.get("height") or 3.0)
    D = float(o.get("depth") or 24.0)
    sx = float(o.get("shift") or 0.0)
    xl, xr = sx - W / 2, sx + W / 2
    z0 = 0.3
    wall, trim, floor, ceil = k.col("wall"), k.col("trim"), k.col("floor"), k.col("ceiling")
    wh = 0.95                                   # the wainscot's height
    k.floor_y = 0.0
    k.face([[xl, 0, z0], [xr, 0, z0], [xr, 0, D], [xl, 0, D]], floor, "floor", 0)
    k.face([[xl, Hc, z0], [xl, Hc, D], [xr, Hc, D], [xr, Hc, z0]], ceil, "ceiling", 0)
    for x, nx in ((xl, 1), (xr, -1)):
        k.face([[x, wh, z0], [x, Hc, z0], [x, Hc, D], [x, wh, D]], wall, "wall", 0, outline=False)["normal"] = \
            np.array([nx, 0, 0.0])
        k.face([[x, 0, z0], [x, wh, z0], [x, wh, D], [x, 0, D]], trim, "wainscot", 0, outline=False)["normal"] = \
            np.array([nx, 0, 0.0])
        # the dado rail, the skirting and the wall's corners as lines
        # the dado rail: a darker moulding along the top of the wainscot
        k.face([[x + 0.004 * nx, wh, z0], [x + 0.004 * nx, wh + 0.07, z0], [x + 0.004 * nx, wh + 0.07, D],
                [x + 0.004 * nx, wh, D]], _mix(trim, (0, 0, 0), 0.25), "wainscot", 1, lw=0.8)["normal"] =             np.array([nx, 0, 0.0])
        k.line([x, 0, z0], [x, 0, D], 1, 1.1)
        k.line([x, Hc, z0], [x, Hc, D], 1, 1.1)
        # wainscot panels: vertical joints every 0.9 m
        for z in np.arange(z0 + 0.9, D, 0.9):
            k.line([x, 0.08, z], [x, wh - 0.08, z], 1, 0.45)
    k.face([[xl, 0, D], [xr, 0, D], [xr, Hc, D], [xl, Hc, D]], _mix(wall, (0, 0, 0), 0.04), "end-wall", 0)
    k.face([[xl, 0, D], [xr, 0, D], [xr, wh, D], [xl, wh, D]], trim, "wainscot", 0)
    # floor boards converging to the vanishing point, staggered end joints
    nb = max(6, int(round(W / 0.2)))
    k.tex["floor"] = ("wood", W / nb, xl)
    xs = np.linspace(xl, xr, nb + 1)[1:-1]
    for i, x in enumerate(xs):
        k.line([x, 0, z0], [x, 0, D], 1, 0.7)
        for z in np.arange(z0 + (i % 3) * 0.6 + 0.4, D, 1.8):
            a, b = xs[i - 1] if i else xl, x
            k.line([a, 0, z], [b, 0, z], 1, 0.4)
    # the arched doorway in the end wall
    if o.get("arch", True):
        aw, ah = min(1.6, 0.5 * W), min(2.4, 0.8 * Hc)
        r = aw / 2
        pts = [[sx - r, 0, D - 0.01], [sx - r, ah - r, D - 0.01]]
        pts += [[sx + r * math.cos(t), ah - r + r * math.sin(t), D - 0.01] for t in np.linspace(math.pi, 0, 24)]
        pts += [[sx + r, 0, D - 0.01]]
        beyond = _mix(_mix(wall, (255, 248, 230), 0.5), (255, 255, 255), 0.25)
        # the moulding: a band of the trim colour round the opening
        R2 = r + 0.14
        outer = [[sx - R2, 0, D - 0.004], [sx - R2, ah - r, D - 0.004]]
        outer += [[sx + R2 * math.cos(t), ah - r + R2 * math.sin(t), D - 0.004] for t in np.linspace(math.pi, 0, 28)]
        outer += [[sx + R2, 0, D - 0.004]]
        k.face(outer, trim, "arch-frame", 1)["normal"] = np.array([0, 0, -1.0])
        f = k.face(pts, beyond, "arch", 1, emit=str(o.get("time")) == "night")
        f["normal"] = np.array([0, 0, -1.0])
        # the floor going on beyond the arch: a lighter trapezoid at the opening's foot
        fl2 = _mix(floor, (255, 240, 210), 0.35)
        g = k.face([[sx - r, 0, D - 0.012], [sx + r, 0, D - 0.012], [sx + 0.45 * r, 0.32 * ah, D - 0.012],
                    [sx - 0.45 * r, 0.32 * ah, D - 0.012]], fl2, "arch", 1, outline=False)
        g["normal"] = np.array([0, 0, -1.0])
        g["emit"] = f["emit"]
        k.line([sx - 0.45 * r, 0.32 * ah, D - 0.013], [sx + 0.45 * r, 0.32 * ah, D - 0.013], 2, 0.5)
    # doors on the side walls
    dl, dr = _side(o, "doors", "right")
    wl, wr = _side(o, "windows", "left")
    for x, on_d, on_w, nx in ((xl, dl, wl, 1), (xr, dr, wr, -1)):
        e = 0.012 * nx
        if on_d:
            for z in np.arange(3.0 + (0.0 if nx > 0 else 1.5), D - 1.5, 6.0):
                dw, dh = 1.0, 2.15
                f = k.face([[x + e, 0, z], [x + e, dh, z], [x + e, dh, z + dw], [x + e, 0, z + dw]], k.col("door"),
                           "door", 1)
                f["normal"] = np.array([nx, 0, 0.0])
                fr = 0.07
                k.face([[x + 2 * e, dh, z - fr], [x + 2 * e, dh + fr, z - fr], [x + 2 * e, dh + fr, z + dw + fr],
                        [x + 2 * e, dh, z + dw + fr]], trim, "door", 1)["normal"] = np.array([nx, 0, 0.0])
                for za, zb in ((z - fr, z), (z + dw, z + dw + fr)):       # the side posts of the frame
                    k.face([[x + 2 * e, 0, za], [x + 2 * e, dh, za], [x + 2 * e, dh, zb], [x + 2 * e, 0, zb]],
                           _mix(trim, (0, 0, 0), 0.1), "door", 1)["normal"] = np.array([nx, 0, 0.0])
                # two recessed panels and a handle
                pc = _mix(k.col("door"), (0, 0, 0), 0.12)
                for ya, yb in ((0.18, 0.95), (1.1, dh - 0.16)):
                    k.face([[x + 1.5 * e, ya, z + 0.14], [x + 1.5 * e, yb, z + 0.14], [x + 1.5 * e, yb, z + dw - 0.14],
                            [x + 1.5 * e, ya, z + dw - 0.14]], pc, "door", 2, lw=0.6)["normal"] =                         np.array([nx, 0, 0.0])
                hz_ = z + dw - 0.1 if nx < 0 else z + 0.1
                k.face([[x + 2.5 * e, 0.98, hz_ - 0.025], [x + 2.5 * e, 1.06, hz_ - 0.025],
                        [x + 2.5 * e, 1.06, hz_ + 0.025], [x + 2.5 * e, 0.98, hz_ + 0.025]], (214, 178, 92),
                       "door", 3, lw=0.6)["normal"] = np.array([nx, 0, 0.0])
        if on_w:
            for z in np.arange(2.0 + (0.0 if nx > 0 else 1.0), D - 1.5, 4.0):
                ww, y0, y1 = 2.0, wh + 0.35, min(Hc - 0.35, 2.5)
                frc = _mix(k.col("ceiling"), (255, 255, 255), 0.3)
                fw = 0.08
                k.face([[x + 0.5 * e, y0 - fw, z - fw], [x + 0.5 * e, y1 + fw, z - fw],
                        [x + 0.5 * e, y1 + fw, z + ww + fw], [x + 0.5 * e, y0 - fw, z + ww + fw]], frc, "window", 1,
                       lw=0.8)["normal"] = np.array([nx, 0, 0.0])
                f = k.face([[x + e, y0, z], [x + e, y1, z], [x + e, y1, z + ww], [x + e, y0, z + ww]],
                           k.col("window"), "window", 1, emit=str(o.get("time")) != "night", lw=0.7)
                f["normal"] = np.array([nx, 0, 0.0])
                f["sheen"] = True
                # the mullion, the transom and a sill, as bars of the frame's colour
                m_ = 0.035
                for q in ([[x + 2 * e, y0, z + ww / 2 - m_], [x + 2 * e, y1, z + ww / 2 - m_],
                           [x + 2 * e, y1, z + ww / 2 + m_], [x + 2 * e, y0, z + ww / 2 + m_]],
                          [[x + 2 * e, y1 - 0.45 - m_, z], [x + 2 * e, y1 - 0.45 + m_, z],
                           [x + 2 * e, y1 - 0.45 + m_, z + ww], [x + 2 * e, y1 - 0.45 - m_, z + ww]]):
                    k.face(q, frc, "window", 2, lw=0.5)["normal"] = np.array([nx, 0, 0.0])
                k.box(min(x, x + nx * 0.1), y0 - fw - 0.05, z - fw - 0.05, max(x, x + nx * 0.1), y0 - fw,
                      z + ww + fw + 0.05, frc, "window", 2, 0.6)
    # hanging lamps on the ceiling's middle line
    # evenly spaced from 4 m: the first one inside the picture, the rest shrinking toward the far end
    every = float(o.get("lamp_every") or 4.0)
    zs = np.arange(4.0, 0.8 * D, every)
    if o.get("lamps") is not None:
        zs = np.linspace(4.0, D - 2.0, int(o["lamps"])) if int(o["lamps"]) > 1 else zs[:int(o["lamps"])]
    for z in zs:
        _hanging_lamp(k, sx, Hc, z, 0.7)


def _hanging_lamp(k: Kit, x: float, top: float, z: float, drop: float, r: float = 0.22) -> None:
    """A cord from the ceiling and a rounded shade facing the camera; it lights a pool on the floor."""
    y = top - drop
    k.line([x, top, z], [x, y + r, z], 4, 0.5)
    pts = [[x + r * 0.55 * math.cos(t), y + r * 0.9 * math.sin(t) + 0.2 * r, z] for t in np.linspace(0, 2 * math.pi,
                                                                                                    36)[:-1]]
    pts = [[px, max(py, y - 0.5 * r), pz] for px, py, pz in pts]
    f = k.face(pts, k.col("lamp"), "lamp", 4, emit=True)
    f["normal"] = np.array([0, 0, -1.0])
    f["billboard"] = True
    k.lamps.append((np.array([x, y, z]), 2.6))
    if k.o.get("polish", True) and k.floor_y is not None:
        # a polished floor mirrors the lamp: the same shape upside down under the floor, faint, no outline
        fy = k.floor_y
        ref = [[x + (px - x) * 1.3, fy - (py - fy - (y - fy)) * 0.0 - (y - fy) - (py - y) * 3.0, pz]
               for px, py, pz in pts]
        g = k.face(ref, _mix(k.col("floor"), k.col("lamp"), 0.6), "floor", 1, outline=False)
        g["normal"] = np.array([0, 0, -1.0])
        g["billboard"] = True
        g["glow"] = 0.3


def kit_room(k: Kit, classroom: bool = False, bedroom: bool = False) -> None:
    o = k.o
    W = float(o.get("width") or (6.4 if classroom else 5.0 if bedroom else 8.0))
    Hc = float(o.get("height") or 3.0)
    D = float(o.get("depth") or (9.0 if classroom else 7.0))
    sx = float(o.get("shift") or 0.0)
    xl, xr = sx - W / 2, sx + W / 2
    z0 = 0.3
    wall, floor = k.col("wall"), k.col("floor")
    k.face([[xl, 0, z0], [xr, 0, z0], [xr, 0, D], [xl, 0, D]], floor, "floor", 0)
    k.tex["floor"] = ("wood", 0.3, xl)
    k.face([[xl, Hc, z0], [xl, Hc, D], [xr, Hc, D], [xr, Hc, z0]], k.col("ceiling"), "ceiling", 0)
    for x, nx in ((xl, 1), (xr, -1)):
        k.face([[x, 0, z0], [x, Hc, z0], [x, Hc, D], [x, 0, D]], wall, "wall", 0)["normal"] = np.array([nx, 0, 0.0])
    k.face([[xl, 0, D], [xr, 0, D], [xr, Hc, D], [xl, Hc, D]], _mix(wall, (0, 0, 0), 0.03), "back-wall", 0)
    for x in np.arange(xl + 0.3, xr, 0.3):
        k.line([x, 0, z0], [x, 0, D], 1, 0.5)
    k.line([xl, 0.1, D - 0.01], [xr, 0.1, D - 0.01], 1, 0.6)
    wl, wr = _side(o, "windows", "left")
    for x, on, nx in ((xl, wl, 1), (xr, wr, -1)):
        if not on:
            continue
        e = 0.012 * nx
        for z in np.arange(1.2, D - 1.0, 2.2):
            y0, y1 = 0.9, 2.5
            f = k.face([[x + e, y0, z], [x + e, y1, z], [x + e, y1, z + 1.8], [x + e, y0, z + 1.8]], k.col("window"),
                       "window", 1, emit=True)
            f["normal"] = np.array([nx, 0, 0.0])
            f["sheen"] = True
            k.line([x + 2 * e, y0, z + 0.9], [x + 2 * e, y1, z + 0.9], 2, 0.8)
    if bedroom:
        # a bed with its side against the right wall, a curtained window in the back wall
        bx = xr - 0.02
        z_b = max(2.5, D * 0.45)
        wood = _mix(k.col("desk"), (0, 0, 0), 0.2)
        k.item = "anchor bed"                  # a figure can sit on it (pose --on bed): never cleared away
        k.box(bx - 2.0, 0, z_b, bx, 0.42, z_b + 1.5, wood, "bed", 2, 0.9)
        k.box(bx - 2.06, 0, z_b - 0.04, bx - 1.98, 0.95, z_b + 1.54, wood, "bed", 2, 0.9)       # headboard
        k.box(bx - 1.95, 0.42, z_b + 0.05, bx - 0.05, 0.6, z_b + 1.45, (248, 248, 252), "bed", 2, 0.8)
        k.box(bx - 1.45, 0.6, z_b + 0.03, bx - 0.03, 0.68, z_b + 1.47, k.col("bed"), "blanket", 2, 0.8)
        # the blanket's folded-back top edge and its hem hanging over the side of the mattress
        k.box(bx - 1.5, 0.6, z_b + 0.02, bx - 1.36, 0.71, z_b + 1.48, _mix(k.col("bed"), (255, 255, 255), 0.35),
              "blanket", 2, 0.7)
        k.box(bx - 1.45, 0.38, z_b - 0.0, bx - 0.03, 0.68, z_b + 0.03, k.col("bed"), "blanket", 2, 0.7)
        k.box(bx - 1.92, 0.6, z_b + 0.25, bx - 1.55, 0.76, z_b + 1.25, (240, 240, 246), "pillow", 2, 0.7)
        k.box(bx - 1.3, 0.68, z_b + 0.9, bx - 0.95, 0.9, z_b + 1.15, (236, 196, 150), "pillow", 2, 0.7)  # a plush
        k.item = None
        k.anchor("bed", "box", [bx - 1.0, 0.0, z_b], [2.0, 1.5, 0.62])
        # a rug in the middle of the floor, a desk and chair at the left wall, a shelf of books by the window
        rug = _mix(k.col("curtain"), (200, 120, 130), 0.35)
        k.face([[sx - 1.3, 0.004, 1.6], [sx + 0.9, 0.004, 1.6], [sx + 0.9, 0.004, 3.4], [sx - 1.3, 0.004, 3.4]],
               rug, "rug", 1, lw=0.7)
        k.face([[sx - 1.15, 0.005, 1.75], [sx + 0.75, 0.005, 1.75], [sx + 0.75, 0.005, 3.25],
                [sx - 1.15, 0.005, 3.25]], _mix(rug, (255, 255, 255), 0.25), "rug", 1, lw=0.5)
        dk = k.col("desk")
        zd = max(3.2, D * 0.55)
        k.item = "desk bedroom"
        k.box(xl + 0.02, 0.72, zd, xl + 0.62, 0.76, zd + 1.2, dk, "desk", 3, 0.8)
        k.box(xl + 0.02, 0, zd, xl + 0.6, 0.72, zd + 0.45, _mix(dk, (0, 0, 0), 0.12), "desk", 3, 0.7)
        k.box(xl + 0.5, 0, zd + 1.12, xl + 0.56, 0.72, zd + 1.18, _mix(dk, (0, 0, 0), 0.2), "desk", 3, 0.6)
        k.box(xl + 0.08, 0.76, zd + 0.7, xl + 0.36, 1.08, zd + 0.98, (60, 64, 76), "desk", 3, 0.6)      # a lamp
        k.item = None
        _chair(k, xl + 0.85, zd + 0.6, _mix(dk, (255, 255, 255), 0.1))
        k.item = "shelf bedroom"
        shx0, shx1 = sx + 1.15, sx + 1.95
        sh = _mix(dk, (255, 255, 255), 0.15)
        k.box(shx0, 0, D - 0.36, shx1, 1.5, D - 0.02, sh, "shelf", 2, 0.8)
        rng = np.random.default_rng(5)
        spines = [(196, 84, 84), (84, 120, 176), (232, 196, 96), (120, 160, 110), (170, 120, 180), (240, 240, 232)]
        for yb in (0.08, 0.55, 1.02):
            x_ = shx0 + 0.06
            while x_ < shx1 - 0.12:
                w_ = float(rng.uniform(0.035, 0.07))
                hb = float(rng.uniform(0.26, 0.38))
                k.box(x_, yb, D - 0.38, x_ + w_, yb + hb, D - 0.1, spines[int(rng.integers(len(spines)))], "shelf",
                      2, 0.5)
                x_ += w_ + 0.006
            k.box(shx0, yb - 0.03, D - 0.38, shx1, yb, D - 0.02, sh, "shelf", 2, 0.6)
        k.item = None
        # a poster on the left wall
        f = k.face([[xl + 0.012, 1.45, 2.2], [xl + 0.012, 2.15, 2.2], [xl + 0.012, 2.15, 2.75],
                    [xl + 0.012, 1.45, 2.75]], (236, 170, 180), "poster", 2, lw=0.7)
        f["normal"] = np.array([1, 0, 0.0])
        y0, y1 = 0.9, 2.3
        f = k.face([[sx - 1.0, y0, D - 0.01], [sx + 1.0, y0, D - 0.01], [sx + 1.0, y1, D - 0.01],
                    [sx - 1.0, y1, D - 0.01]], k.col("window"), "window", 1, emit=True)
        f["sheen"] = True
        k.line([sx, y0, D - 0.02], [sx, y1, D - 0.02], 2, 0.8)
        for cx_ in (sx - 1.2, sx + 1.2):
            k.face([[cx_ - 0.3, 0.6, D - 0.03], [cx_ + 0.3, 0.6, D - 0.03], [cx_ + 0.3, 2.45, D - 0.03],
                    [cx_ - 0.3, 2.45, D - 0.03]], k.col("curtain"), "curtain", 2)
    if classroom:
        bw = min(4.0, 0.55 * W)
        k.face([[sx - bw / 2, 0.9, D - 0.02], [sx + bw / 2, 0.9, D - 0.02], [sx + bw / 2, 2.2, D - 0.02],
                [sx - bw / 2, 2.2, D - 0.02]], k.col("board"), "blackboard", 1)
        k.box(sx - bw / 2, 0.86, D - 0.12, sx + bw / 2, 0.9, D - 0.02, k.col("trim"), "blackboard", 2)
        # rows of desks in the back half of the room
        dk = k.col("desk")
        rng_d = np.random.default_rng(int(o.get("seed") or 23))
        for z in np.arange(max(2.6, D * 0.45), D - 2.0, 1.3):
            for x in np.arange(xl + 1.0, xr - 0.9, 1.4):
                if abs(x - sx) < 0.5 and z < D * 0.6:
                    continue
                # rows kept, but no two desks alike: a few cm off the grid, turned a few degrees
                xj, zj = x + float(rng_d.uniform(-0.06, 0.06)), z + float(rng_d.uniform(-0.06, 0.06))
                _desk(k, xj, zj, dk, rng_d, float(rng_d.uniform(-0.06, 0.06)))
                # the chair pulled out a little or a lot, turned
                pull = float(rng_d.choice([0.0, 0.05, 0.12, 0.22]))
                _chair(k, xj + float(rng_d.uniform(-0.05, 0.05)), zj - 0.42 - pull, dk,
                       float(rng_d.uniform(-0.25, 0.25)) * (1.0 if pull > 0.04 else 0.3))
        k.item = None
        # chalk on the board: a title line, a few written lines, a date column at the right
        chalk = (236, 240, 232)
        zb = D - 0.03
        bx0 = sx - bw / 2
        rng = np.random.default_rng(14)
        def glyph(gx, gy, sz, lw_=0.5, col_=chalk):
            # one hand-written character: two to four short connected strokes in a small cell
            pts = [(gx + float(rng.uniform(0, sz)), gy + float(rng.uniform(0, sz)))]
            for _ in range(int(rng.integers(2, 5))):
                if rng.random() < 0.3:                         # a pen lift: a separate stroke
                    pts = [(gx + float(rng.uniform(0, sz)), gy + float(rng.uniform(0, sz)))]
                q_ = (gx + float(rng.uniform(0, sz)), gy + float(rng.uniform(0, sz)))
                if rng.random() < 0.5:                         # mostly horizontal / vertical, like kana and kanji
                    q_ = (q_[0], pts[-1][1]) if rng.random() < 0.5 else (pts[-1][0], q_[1])
                k.line([pts[-1][0], pts[-1][1], zb], [q_[0], q_[1], zb], 2, lw_, rgb=col_)
                pts.append(q_)
        for row, (y_, ln) in enumerate(((1.98, 0.42), (1.76, 0.6), (1.6, 0.52), (1.44, 0.34), (1.28, 0.5))):
            x_ = bx0 + 0.25 + (0.0 if row == 0 else 0.12)
            sz = 0.11 if row == 0 else 0.085
            while x_ < bx0 + 0.25 + ln * bw * 0.75:
                glyph(x_, y_, sz, 0.95 if row == 0 else 0.8)
                x_ += sz * float(rng.uniform(1.15, 1.45)) + (0.06 if rng.random() < 0.15 else 0.0)
        # a circled word and an underline in yellow chalk
        yc_ = (236, 214, 110)
        k.line([bx0 + 0.3, 1.94, zb], [bx0 + 0.25 + 0.42 * bw * 0.7, 1.935, zb], 2, 0.5, rgb=yc_)
        for y_ in np.arange(2.02, 1.25, -0.11):              # the vertical date / duty column
            glyph(bx0 + bw - 0.26, y_ - 0.08, 0.075, 0.75)
        k.line([bx0 + bw - 0.4, 2.12, zb], [bx0 + bw - 0.4, 1.0, zb], 2, 0.4, rgb=chalk)
        # a chalk tray with a few sticks and an eraser
        for i_ in range(3):
            cx_ = bx0 + 0.6 + 0.12 * i_
            k.box(cx_, 0.9, D - 0.1, cx_ + 0.08, 0.915, D - 0.085, [(240, 240, 236), (236, 214, 110),
                                                                   (230, 130, 130)][i_], "blackboard", 3, 0.3)
        k.box(bx0 + bw - 0.7, 0.9, D - 0.11, bx0 + bw - 0.5, 0.94, D - 0.05, (60, 60, 80), "blackboard", 3, 0.4)
        # a clock above the board, a teacher's lectern before it
        cyc = 2.55
        ring = [[sx + 0.16 * math.cos(t), cyc + 0.16 * math.sin(t), D - 0.02] for t in np.linspace(0, 6.28, 20)[:-1]]
        k.face(ring, (246, 244, 236), "clock", 2, lw=0.8)["normal"] = np.array([0, 0, -1.0])
        k.line([sx, cyc, D - 0.03], [sx, cyc + 0.11, D - 0.03], 3, 0.6)
        k.line([sx, cyc, D - 0.03], [sx + 0.07, cyc - 0.04, D - 0.03], 3, 0.6)
        # the teacher's dais along the front wall, the teacher's desk on it (both stand on the floor plane)
        dh_ = 0.2
        _floor_shadow(k, sx - bw / 2 - 0.62, D - 1.33, sx + bw / 2 + 0.66, D - 1.2, 0.35, 0.003)
        k.box(sx - bw / 2 - 0.6, 0, D - 1.25, sx + bw / 2 + 0.6, dh_, D - 0.01, _mix(k.col("floor"), (0, 0, 0), 0.12),
              "dais", 2, 0.8)
        k.item = "lectern"
        lc = _mix(dk, (0, 0, 0), 0.18)
        k.box(sx - 0.5, dh_, D - 1.05, sx + 0.5, dh_ + 0.95, D - 0.7, lc, "lectern", 3, 0.8)
        k.box(sx - 0.56, dh_ + 0.95, D - 1.1, sx + 0.56, dh_ + 1.0, D - 0.62, _mix(dk, (255, 255, 255), 0.05),
              "lectern", 3, 0.8)
        k.box(sx + 0.12, dh_ + 1.0, D - 1.0, sx + 0.36, dh_ + 1.03, D - 0.8, (236, 232, 220), "lectern", 4, 0.5)
        k.item = None
        # notices pinned on the right wall
        for i, zz in enumerate(np.arange(D * 0.35, D - 1.0, 0.9)):
            c_ = [(250, 246, 236), (236, 244, 250), (250, 236, 226)][i % 3]
            f = k.face([[xr - 0.012, 1.35, zz], [xr - 0.012, 1.85, zz], [xr - 0.012, 1.85, zz + 0.38],
                        [xr - 0.012, 1.35, zz + 0.38]], c_, "notice", 2, lw=0.6)
            f["normal"] = np.array([-1, 0, 0.0])
    else:
        if o.get("door", True):
            e = -0.012
            k.face([[xr + e, 0, D - 2.4], [xr + e, 2.1, D - 2.4], [xr + e, 2.1, D - 1.4], [xr + e, 0, D - 1.4]],
                   k.col("door"), "door", 1)["normal"] = np.array([-1, 0, 0.0])
    n = int(o.get("lamps") if o.get("lamps") is not None else 2)
    for i in range(n):
        z = z0 + (i + 1) * (D - z0) / (n + 1)
        k.face([[sx - 0.6, Hc - 0.01, z - 0.12], [sx + 0.6, Hc - 0.01, z - 0.12], [sx + 0.6, Hc - 0.01, z + 0.12],
                [sx - 0.6, Hc - 0.01, z + 0.12]], k.col("lamp"), "lamp", 2, emit=True)
        k.lamps.append((np.array([sx, Hc - 0.1, z]), 3.0))


def _tree(k: Kit, x: float, z: float, h: float, crown) -> None:
    """A slim trunk and a round lumpy crown facing the camera."""
    r = 0.1
    k.box(x - r, 0, z - r, x + r, 0.55 * h, z + r, k.col("trunk"), "trunk", 3, 0.7)
    R = 0.26 * h
    cy = 0.66 * h
    pts = []
    for t in np.linspace(0, 2 * math.pi, 48)[:-1]:
        rr = R * (1.0 + 0.07 * math.sin(7 * t + x))
        pts.append([x + rr * math.cos(t), cy + 0.85 * rr * math.sin(t), z - 0.15])
    f = k.face(pts, crown, "tree", 3, lw=0.8)
    f["normal"] = np.array([0, 0, -1.0])
    f["billboard"] = True


def kit_park(k: Kit) -> None:
    o = k.o
    _sky_ground(k, "ground")
    k.far.append({"kind": "trees"})
    sx = float(o.get("shift") or 0.0)
    D = float(o.get("depth") or 60.0)
    pw = float(o.get("width") or 2.6)
    k.face([[sx - pw / 2, 0.003, 0.3], [sx + pw / 2, 0.003, 0.3], [sx + pw / 2, 0.003, D], [sx - pw / 2, 0.003, D]],
           k.col("pavement"), "path", 1)
    for z in np.arange(0.9, D, 0.6):
        k.line([sx - pw / 2, 0.004, z], [sx + pw / 2, 0.004, z], 1, 0.3)
    crown = _rgb("#f4b6c8") if o.get("blossom") else k.col("tree")
    for side in (-1, 1):
        for z in np.arange(3.0 + (2.5 if side > 0 else 0), D * 0.7, 5.0):
            _tree(k, sx + side * (pw / 2 + 1.6), z, 4.5, crown)
    # a park bench beside the path facing the camera (pose --on bench)
    bxc, bz = sx - pw / 2 - 1.0, float(o.get("bench_at") or 4.2)
    _bench(k, bxc, bz, k.col("bench"))
    k.anchor("bench", "bench", [bxc, 0.0, bz], [1.5, 0.45, 0.45])
    k.clouds = [(200, 0.4, 1.0), (760, 0.3, 1.2)]


def kit_track(k: Kit) -> None:
    o = k.o
    _sky_ground(k, "ground")
    z0 = float(o.get("at") or 4.0)
    lanes, lw, W = 6, 1.22, 300.0
    k.face([[-W, 0.002, z0], [W, 0.002, z0], [W, 0.002, z0 + lanes * lw], [-W, 0.002, z0 + lanes * lw]],
           k.col("track"), "track", 1, outline=False)
    for i in range(lanes + 1):
        z = z0 + i * lw
        k.line([-W, 0.003, z], [W, 0.003, z], 1, 0.9, rgb=(250, 250, 250))
    zf = z0 + lanes * lw + 30.0
    k.box(-W, 0, zf, W, 5.0, zf + 6, k.col("concrete"), "stands", 2, 0.8)
    for y in np.arange(1.0, 5.0, 1.0):
        k.line([-W, y, zf - 0.01], [W, y, zf - 0.01], 2, 0.4)
    k.clouds = [(250, 0.4, 1.0), (700, 0.55, 1.3)]


def kit_studio(k: Kit) -> None:
    """A cyclorama: the floor curves up into the backdrop, no edges, one soft gradient."""
    o = k.o
    D = float(o.get("depth") or 7.0)
    wall = k.col("wall") if o.get("wall") else _rgb("#eceaf0")
    floor = k.col("floor") if o.get("floor") else _mix(wall, (120, 120, 140), 0.12)
    W, n, rad = 60.0, 14, 1.5
    prev = (0.0, D - rad)
    for i in range(1, n + 1):
        a = i / n * math.pi / 2
        y, z = rad * (1 - math.cos(a)), D - rad + rad * math.sin(a)
        k.face([[-W, prev[0], prev[1]], [W, prev[0], prev[1]], [W, y, z], [-W, y, z]], _mix(floor, wall, i / n),
               "backdrop", 0, outline=False)
        prev = (y, z)
    k.face([[-W, 0, 0.3], [W, 0, 0.3], [W, 0, D - rad], [-W, 0, D - rad]], floor, "floor", 0, outline=False)
    k.face([[-W, rad, D], [W, rad, D], [W, 40, D], [-W, 40, D]], wall, "backdrop", 0, outline=False)
    k.o.setdefault("haze_m", 400.0)


def kit_kitchen(k: Kit) -> None:
    """A kitchen seen from its middle: a tiled back wall, a counter with cupboards and a sink, a window above it,
    a fridge at the right, wall cupboards."""
    o = k.o
    W = float(o.get("width") or 5.0)
    Hc = float(o.get("height") or 2.7)
    D = float(o.get("depth") or 4.5)
    sx = float(o.get("shift") or 0.0)
    xl, xr = sx - W / 2, sx + W / 2
    z0 = 0.3
    wall, tile = k.col("wall"), k.col("tile")
    k.face([[xl, 0, z0], [xr, 0, z0], [xr, 0, D], [xl, 0, D]], k.col("floor"), "floor", 0)
    k.face([[xl, Hc, z0], [xl, Hc, D], [xr, Hc, D], [xr, Hc, z0]], k.col("ceiling"), "ceiling", 0)
    for x, nx in ((xl, 1), (xr, -1)):
        k.face([[x, 0, z0], [x, Hc, z0], [x, Hc, D], [x, 0, D]], wall, "wall", 0)["normal"] = np.array([nx, 0, 0.0])
    k.face([[xl, 0, D], [xr, 0, D], [xr, Hc, D], [xl, Hc, D]], wall, "back-wall", 0)
    for x in np.arange(xl + 0.3, xr, 0.3):
        k.line([x, 0, z0], [x, 0, D], 1, 0.4)
    # the tiled splashback between counter and wall cupboards
    k.face([[xl, 0.9, D - 0.01], [xr, 0.9, D - 0.01], [xr, 1.5, D - 0.01], [xl, 1.5, D - 0.01]], tile, "tiles", 1)
    for y in np.arange(1.05, 1.5, 0.15):
        k.line([xl, y, D - 0.012], [xr, y, D - 0.012], 1, 0.3)
    for x in np.arange(xl + 0.15, xr, 0.15):
        k.line([x, 0.9, D - 0.012], [x, 1.5, D - 0.012], 1, 0.3)
    cnt, cup = k.col("counter"), k.col("cupboard")
    dz = 0.62
    k.box(xl, 0.1, D - dz + 0.04, xr - 0.9, 0.86, D, cup, "cupboard", 2, 0.8)
    k.box(xl, 0.86, D - dz, xr - 0.9, 0.9, D, cnt, "counter", 2, 0.8)
    for x in np.arange(xl + 0.6, xr - 0.9, 0.6):
        k.line([x, 0.12, D - dz + 0.035], [x, 0.84, D - dz + 0.035], 3, 0.5)
    k.face([[sx - 0.45, 0.901, D - 0.52], [sx + 0.15, 0.901, D - 0.52], [sx + 0.15, 0.901, D - 0.12],
            [sx - 0.45, 0.901, D - 0.12]], _mix(cnt, (90, 100, 110), 0.35), "sink", 3, lw=0.7)
    k.box(xl, 1.55, D - 0.35, sx - 0.5, 2.2, D, cup, "cupboard", 2, 0.8)
    f = k.face([[sx - 0.3, 1.6, D - 0.01], [sx + 0.9, 1.6, D - 0.01], [sx + 0.9, 2.3, D - 0.01],
                [sx - 0.3, 2.3, D - 0.01]], k.col("window"), "window", 1, emit=True)
    f["sheen"] = True
    k.line([sx + 0.3, 1.6, D - 0.02], [sx + 0.3, 2.3, D - 0.02], 2, 0.7)
    k.box(xr - 0.85, 0, D - 0.7, xr - 0.05, 1.85, D, k.col("fridge"), "fridge", 2, 0.9)
    k.line([xr - 0.85, 1.25, D - 0.705], [xr - 0.05, 1.25, D - 0.705], 3, 0.6)
    k.lamps.append((np.array([sx, Hc - 0.1, D * 0.5]), 3.0))


def kit_cliff(k: Kit) -> None:
    """A grey rock face rising on one side close to the camera, a ledge to stand on, sky and far hills beyond."""
    o = k.o
    _sky_ground(k, "ground")
    k.ground = None
    k.far.append({"kind": str(o.get("far") or "hills")})
    k.far.append({"kind": "valley"})
    left = str(o.get("side") or "left").lower().startswith("l")
    sg = -1 if left else 1
    rock = k.col("rock")
    rng = np.random.default_rng(17)
    # the face: a jagged wall from near to far on one side, lit and shadowed facets
    zs = np.linspace(0.3, 30, 14)
    xs = [sg * (2.4 + rng.uniform(-0.3, 0.3)) for _ in zs]
    for i in range(len(zs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        h0, h1 = 14 + rng.uniform(-2, 2), 14 + rng.uniform(-2, 2)
        c = rock * (1.0 if i % 2 else 0.86)
        k.face([[x0, -8, zs[i]], [x0, h0, zs[i]], [x1, h1, zs[i + 1]], [x1, -8, zs[i + 1]]], c, "rock", 1, lw=0.9)
    for i in range(1, len(zs) - 1, 2):                       # cracks
        k.line([xs[i], 0.4, zs[i]], [xs[i] - sg * 0.05, 4 + 3 * rng.random(), zs[i] + 0.3], 2, 0.5)
    # the ledge: a strip of rock along the face, falling away beyond its edge
    ex = -sg * 1.2
    k.face([[xs[0], 0, 0.3], [ex, 0, 0.3], [ex, 0, 30], [xs[-1], 0, 30]], _mix(rock, (255, 255, 255), 0.15), "ledge", 1)
    k.face([[ex, 0, 0.3], [ex, -6, 0.3], [ex, -6, 30], [ex, 0, 30]], rock * 0.7, "rock", 1)
    k.clouds = [(300, 0.4, 1.0), (760, 0.55, 1.3)]


def _floor_shadow(k: Kit, x0: float, z0: float, x1: float, z1: float, strength: float = 0.35,
                  soft: float = 0.004) -> None:
    """A soft darker patch on the floor under a piece of furniture (its contact / occlusion shadow)."""
    f = k.face([[x0, 0.002, z0], [x1, 0.002, z0], [x1, 0.002, z1], [x0, 0.002, z1]], (0, 0, 0), "floor-shadow", 1,
               outline=False)
    f["normal"] = np.array([0, 1.0, 0])
    if k.item:
        f["item"] = k.item                               # it goes with its furniture when that is cleared
    f["shadow"] = strength
    f["soft"] = soft


def _turn_since(k: Kit, nf: int, nl: int, cx: float, cz: float, ang: float) -> None:
    """Turn the faces and lines added since (``nf``, ``nl``) about the vertical axis through (cx, cz)."""
    if abs(ang) < 1e-6:
        return
    c, s_ = math.cos(ang), math.sin(ang)
    R = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    o = np.array([cx, 0.0, cz])
    for f in k.faces[nf:]:
        f["P"] = (f["P"] - o) @ R.T + o
        if f.get("normal") is not None:
            f["normal"] = f["normal"] @ R.T
    for ln in k.lines[nl:]:
        ln["a"] = (ln["a"] - o) @ R.T + o
        ln["b"] = (ln["b"] - o) @ R.T + o


def _desk(k: Kit, x: float, z: float, rgb, rng=None, ang: float = 0.0) -> None:
    """A school desk on its four legs on the floor: a wooden top and a book shelf under it; with ``rng`` its wood
    a shade different and sometimes a book, a pencil case or a bag on it."""
    nf, nl = len(k.faces), len(k.lines)
    k.item = f"desk {x:.2f} {z:.2f}"
    w, d, h, t = 0.65, 0.48, 0.72, 0.04
    if rng is not None:
        rgb = np.asarray(rgb, float) * float(rng.uniform(0.92, 1.06))
    leg = _mix(k.col("pole"), (255, 255, 255), 0.2)
    for lx in (x - w / 2 + 0.03, x + w / 2 - 0.06):
        k.box(lx, 0, z + d - 0.06, lx + 0.03, h - t, z + d - 0.03, leg, "desk", 3, 0.6)
        k.box(lx, 0, z + 0.03, lx + 0.03, h - t, z + 0.06, leg, "desk", 3, 0.6)
    _floor_shadow(k, x - w / 2 + 0.02, z + 0.02, x + w / 2 + 0.05, z + d + 0.03, 0.3)
    k.box(x - w / 2, h - t, z, x + w / 2, h, z + d, rgb, "desk", 3, 0.8)
    k.box(x - w / 2 + 0.04, h - 0.22, z + 0.04, x + w / 2 - 0.04, h - t, z + d - 0.04, _mix(rgb, (0, 0, 0), 0.35),
          "desk", 3, 0.6)
    if rng is not None:
        u = float(rng.random())
        if u < 0.35:                                     # a closed book lying a little askew
            bc = _rgb(["#c85a4a", "#4a78b0", "#e8c060", "#5a9a6a", "#f0ece0"][int(rng.integers(0, 5))])
            bx, bz = x + float(rng.uniform(-0.15, 0.1)), z + float(rng.uniform(0.08, 0.2))
            n2, l2 = len(k.faces), len(k.lines)
            k.box(bx, h, bz, bx + 0.21, h + 0.025, bz + 0.15, bc, "desk", 4, 0.5)
            _turn_since(k, n2, l2, bx + 0.1, bz + 0.07, float(rng.uniform(-0.5, 0.5)))
        elif u < 0.5:                                    # a pencil case
            bx, bz = x + float(rng.uniform(-0.2, 0.05)), z + float(rng.uniform(0.1, 0.3))
            k.box(bx, h, bz, bx + 0.19, h + 0.045, bz + 0.06, _rgb(["#7a5ac8", "#e07a90", "#4aa0a0"][
                int(rng.integers(0, 3))]), "desk", 4, 0.5)
        elif u < 0.65:                                   # a school bag hung on the desk's side hook
            side = -1 if rng.random() < 0.5 else 1
            bx = x + side * (w / 2 + 0.005)
            k.box(min(bx, bx + side * 0.1), 0.25, z + 0.12, max(bx, bx + side * 0.1), 0.6, z + 0.38,
                  _rgb(["#2a2c38", "#5a3a2a", "#3a4a6a"][int(rng.integers(0, 3))]), "desk", 4, 0.6)
    k.item = f"desk {x:.2f} {z:.2f}"
    _turn_since(k, nf, nl, x, z + d / 2, ang)


def _bench(k: Kit, x: float, z: float, rgb, w: float = 1.5, d: float = 0.45, h: float = 0.45) -> None:
    """A slatted wooden bench on iron legs, its back away from the camera; the same shape as block <name> bench."""
    k.item = f"anchor bench {x:.2f}"
    iron = _mix(k.col("pole"), (0, 0, 0), 0.2)
    for lx in (x - w / 2 + 0.06, x + w / 2 - 0.1):
        k.box(lx, 0, z + 0.04, lx + 0.04, h, z + d - 0.04, iron, "bench", 3, 0.6)
        k.box(lx, h, z + d - 0.07, lx + 0.04, h + 0.48, z + d - 0.03, iron, "bench", 3, 0.6)
    for i in range(3):
        z0 = z + i * d / 3
        k.box(x - w / 2, h - 0.04, z0 + 0.01, x + w / 2, h, z0 + d / 3 - 0.01, rgb, "bench", 3, 0.7)
    for yb in (h + 0.14, h + 0.32):
        k.box(x - w / 2, yb, z + d - 0.06, x + w / 2, yb + 0.12, z + d - 0.03, rgb, "bench", 3, 0.7)
    k.item = None


def _chair(k: Kit, x: float, z: float, rgb, ang: float = 0.0) -> None:
    """A school chair on the camera's side of its desk: a wooden seat and back on a steel frame."""
    nf, nl = len(k.faces), len(k.lines)
    k.item = f"chair {x:.2f} {z:.2f}"
    leg = _mix(k.col("pole"), (255, 255, 255), 0.2)
    w, d, h = 0.4, 0.38, 0.42
    for lx in (x - w / 2 + 0.02, x + w / 2 - 0.04):
        for lz in (z - d / 2 + 0.02, z + d / 2 - 0.04):
            k.box(lx, 0, lz, lx + 0.025, h, lz + 0.025, leg, "chair", 3, 0.5)
    _floor_shadow(k, x - w / 2 + 0.02, z - d / 2 + 0.02, x + w / 2 + 0.04, z + d / 2 + 0.02, 0.26)
    k.box(x - w / 2, h, z - d / 2, x + w / 2, h + 0.03, z + d / 2, rgb, "chair", 3, 0.7)
    zb = z - d / 2
    for lx in (x - w / 2 + 0.02, x + w / 2 - 0.045):
        k.box(lx, h, zb, lx + 0.025, h + 0.42, zb + 0.025, leg, "chair", 3, 0.5)
    k.box(x - w / 2, h + 0.24, zb - 0.01, x + w / 2, h + 0.42, zb + 0.02, rgb, "chair", 3, 0.7)
    _turn_since(k, nf, nl, x, z, ang)


def _sky_ground(k: Kit, ground_key: str = "ground") -> None:
    k.sky = True
    k.ground = {"rgb": k.col(ground_key), "region": ground_key}


def kit_outdoor(k: Kit, kind: str = "outdoor") -> None:
    o = k.o
    _sky_ground(k, "sand" if kind == "beach" else "ground")
    far = str(o.get("far") or {"outdoor": "hills", "field": "trees", "beach": "sea"}.get(kind, "hills")).lower()
    for w in far.replace(",", " ").split():
        k.far.append({"kind": w})
    if kind == "beach" or o.get("water"):
        k.far.append({"kind": "sea"})
    if o.get("slope"):
        k.far.append({"kind": "slope"})
    if kind == "field" or o.get("flowers"):
        g = k.col("ground")
        nfl = int(o.get("flowers_n") or (900 if kind == "field" else 260))
        k.scatter.append({"kind": "patch", "z": (1.5, 40.0), "n": 60 if kind == "field" else 25,
                          "colors": [_mix(g, (30, 70, 30), 0.18), _mix(g, (255, 250, 200), 0.12)],
                          "size": 2.2, "half_w": 0.8, "seed": 30})
        k.scatter.append({"kind": "flower", "z": (0.8, 7.0), "n": 260 if kind == "field" else 60, "clump": True,
                          "colors": [(250, 248, 240), (246, 206, 84), (238, 120, 146), (250, 170, 190)],
                          "size": 0.045, "half_w": 0.9, "seed": 33})
        k.scatter.append({"kind": "tuft", "z": (0.8, 45.0), "n": 2600 if kind == "field" else 700,
                          "colors": [_mix(g, (20, 60, 20), 0.35), _mix(g, (255, 255, 200), 0.2)],
                          "size": 0.14, "half_w": 0.9, "seed": 31})
        k.scatter.append({"kind": "flower", "z": (1.2, 40.0), "n": nfl, "clump": True,
                          "colors": [(250, 248, 240), (246, 206, 84), (238, 120, 146), (250, 170, 190)],
                          "size": 0.04, "half_w": 0.9, "seed": 32})
    k.clouds = [(160, 0.45, 1.0), (520, 0.3, 0.8), (820, 0.55, 1.2)]


def kit_street(k: Kit) -> None:
    o = k.o
    _sky_ground(k, "road")
    sx = float(o.get("shift") or 0.0)
    D = float(o.get("depth") or 90.0)
    rw = float(o.get("width") or 7.0)
    pw = 3.0
    if str(o.get("weather") or "") == "rain" or o.get("puddles"):
        # puddles on the road: flat pools that mirror the sky by day and the lamps' warm light at night
        night = str(o.get("time")) == "night"
        sky_c = (250, 210, 140) if night else (200, 216, 236)
        k.scatter.append({"kind": "puddle", "z": (1.0, 30.0), "n": 34, "colors": [sky_c],
                          "size": 0.9, "half_w": 0.12, "seed": 41})
    road, pave, bld = k.col("road"), k.col("pavement"), k.col("building")
    z0 = 0.3
    for side in (-1, 1):
        xa, xb = sx + side * rw / 2, sx + side * (rw / 2 + pw)
        lo, hi = min(xa, xb), max(xa, xb)
        k.box(lo, 0, z0, hi, 0.15, D, pave, "pavement", 0, 0.8)
        for z in np.arange(z0 + 1.5, D, 1.5):
            k.line([lo, 0.151, z], [hi, 0.151, z], 1, 0.35)
        # building fronts: a row of boxes of varied height, windows in a grid
        rng = np.random.default_rng(11 if side < 0 else 12)
        z = z0
        while z < D:
            w = float(rng.uniform(7, 12))
            h = float(rng.uniform(7, 16))
            x_front = sx + side * (rw / 2 + pw)
            x_back = x_front + side * 6
            col = _mix(bld, rng.choice([(255, 255, 255), (150, 120, 100), (120, 130, 150)]), 0.18)
            k.box(min(x_front, x_back), 0, z, max(x_front, x_back), h, z + w - 0.2, col, "building", 2, 0.9)
            if rng.random() < 0.6:
                # a shop front: a dark glass window and a striped awning sloping out over the pavement
                e = -side * 0.02
                k.face([[x_front + e, 0.3, z + 0.8], [x_front + e, 2.4, z + 0.8], [x_front + e, 2.4, z + w - 1.2],
                        [x_front + e, 0.3, z + w - 1.2]], _mix(k.col("window"), (40, 50, 70), 0.45), "shop", 3,
                       lw=0.7)["normal"] = np.array([-side, 0, 0.0])
                aw = _rgb(["#c8463c", "#3c7ab8", "#3c9a64", "#d89a30"][int(rng.integers(0, 4))])
                xo = x_front - side * 1.1
                k.face([[x_front + e, 3.0, z + 0.5], [xo, 2.5, z + 0.5], [xo, 2.5, z + w - 0.9],
                        [x_front + e, 3.0, z + w - 0.9]], aw, "awning", 4, lw=0.8)
            night = str(o.get("time")) == "night"
            style = int(rng.integers(0, 3))                     # window rows: tall pairs, wide bands, small squares
            for fy in np.arange(3.0, h - 1.0, 3.0):
                for fz in np.arange(z + 1.2, z + w - 1.6, 2.2):
                    e = -side * 0.02
                    wh_, ww_ = ((1.4, 1.1), (1.0, 1.8), (0.9, 0.9))[style]
                    if fz + ww_ > z + w - 0.6:
                        continue
                    u_ = float(rng.random())
                    wc = k.col("window") if u_ < 0.55 else _mix(k.col("window"), (40, 50, 70), 0.35) if u_ < 0.8 \
                        else _mix(k.col("window"), (240, 210, 170), 0.55)     # glass, dark, a curtain drawn
                    q = [[x_front + e, fy, fz], [x_front + e, fy + wh_, fz], [x_front + e, fy + wh_, fz + ww_],
                         [x_front + e, fy, fz + ww_]]
                    f = k.face(q, wc, "window", 3, emit=night and u_ < 0.7, lw=0.6)
                    f["normal"] = np.array([-side, 0, 0.0])
            # the roof's edge: a lighter cornice band
            k.box(min(x_front, x_back) - 0.05, h - 0.25, z, max(x_front, x_back) + 0.05, h, z + w - 0.2,
                  _mix(col, (255, 255, 255), 0.25), "building", 3, 0.6)
            if rng.random() < 0.55 and z > 3.0:
                # a vertical shop sign sticking out from the front, a coloured board with light letter bars
                sc_ = _rgb(["#e8e0c8", "#c8463c", "#3c6ab0", "#f0c040", "#40a080"][int(rng.integers(0, 5))])
                zs_ = z + 0.4
                xo_ = x_front - side * 0.9
                k.box(min(x_front, xo_), 3.4, zs_, max(x_front, xo_), 3.4 + float(rng.uniform(2.0, 3.6)), zs_ + 0.12,
                      sc_, "sign", 4, 0.7)
            z += w
        for z in np.arange(6.0, D, 14.0):
            x = sx + side * (rw / 2 + 0.4)
            _pole(k, x, z, 6.5, lamp_to=-side)
        if side < 0 or o.get("wires", True):
            # utility poles with sagging wires along the pavement's outer edge
            xp = sx + side * (rw / 2 + pw - 0.35)
            zs = list(np.arange(3.0, min(D, 80.0), 11.0))
            for zp in zs:
                k.box(xp - 0.11, 0, zp - 0.11, xp + 0.11, 9.0, zp + 0.11, _mix(k.col("pole"), (255, 255, 255), 0.15),
                      "pole", 3, 0.7)
                k.box(xp - side * 0.8, 8.3, zp - 0.05, xp + side * 0.25, 8.4, zp + 0.05, k.col("pole"), "pole", 3, 0.5)
            for a_, b_ in zip(zs[:-1], zs[1:]):
                for dx_, y_ in ((-side * 0.7, 8.4), (0.0, 8.4), (side * 0.2, 8.4), (0.0, 7.6)):
                    pts = []
                    for t in np.linspace(0, 1, 9):
                        pts.append([xp + dx_, y_ - 0.55 * 4 * t * (1 - t), a_ + t * (b_ - a_)])
                    for p0, p1 in zip(pts[:-1], pts[1:]):
                        k.line(p0, p1, 4, 0.45, rgb=(50, 52, 60))
    # lane marks
    for z in np.arange(2.0, D, 6.0):
        k.face([[sx - 0.08, 0.002, z], [sx + 0.08, 0.002, z], [sx + 0.08, 0.002, z + 3.0], [sx - 0.08, 0.002, z + 3.0]],
               (236, 232, 220), "road-mark", 1, outline=False)


def _pole(k: Kit, x: float, z: float, h: float, lamp_to: int = 0) -> None:
    r = 0.07
    k.box(x - r, 0, z - r, x + r, h, z + r, k.col("pole"), "pole", 3, 0.8)
    if lamp_to:
        x2 = x + lamp_to * 1.0
        k.box(min(x, x2), h - 0.08, z - 0.04, max(x, x2), h, z + 0.04, k.col("pole"), "pole", 3, 0.6)
        k.box(x2 - 0.25, h - 0.18, z - 0.12, x2 + 0.25, h - 0.08, z + 0.12, k.col("lamp"), "lamp", 3, 0.6)
        for f in k.faces[-6:]:
            f["emit"] = True
        k.lamps.append((np.array([x2, h - 0.2, z]), 4.0))


def kit_platform(k: Kit) -> None:
    o = k.o
    _sky_ground(k, "ground")
    k.ground["rgb"] = _mix(k.col("rail"), (0, 0, 0), 0.25)
    k.ground["region"] = "track-bed"
    sx = float(o.get("shift") or 0.0)
    D = float(o.get("depth") or 40.0)
    left = str(o.get("side") or "left").lower().startswith("l")     # the tracks' side
    sgn = -1 if left else 1
    edge_x = sx + sgn * 2.0                       # the platform edge
    far_x = sx - sgn * 4.0                        # the platform's back wall side
    lo, hi = min(edge_x, far_x), max(edge_x, far_x)
    z0 = 0.3
    # the platform sits 1 m above the track bed: the figures stand on its top (y = 0), so the tracks are below
    k.box(lo, -1.0, z0, hi, 0.0, D, k.col("platform"), "platform", 0, 1.0)
    # the yellow safety line along the edge
    e0, e1 = edge_x - sgn * 0.5, edge_x - sgn * 0.35
    k.face([[min(e0, e1), 0.002, z0], [max(e0, e1), 0.002, z0], [max(e0, e1), 0.002, D], [min(e0, e1), 0.002, D]],
           k.col("edge"), "edge-line", 1, outline=False)
    for z in np.arange(z0 + 1.2, D, 1.2):
        k.line([lo, 0.001, z], [hi, 0.001, z], 1, 0.3)
    # rails in the bed below the edge
    for dx in (1.2, 2.7):
        x = edge_x + sgn * dx
        k.line([x, -0.98, z0], [x, -0.98, D * 3], 1, 1.0, rgb=(150, 150, 160))
    for z in np.arange(z0, D * 2, 0.7):
        a, b = edge_x + sgn * 0.9, edge_x + sgn * 3.0
        k.line([a, -1.0, z], [b, -1.0, z], 1, 0.5)
    # the back wall of the platform
    k.face([[far_x, 0, z0], [far_x, 3.6, z0], [far_x, 3.6, D], [far_x, 0, D]], k.col("wall"), "wall", 0)["normal"] = \
        np.array([sgn * 1.0, 0, 0])
    # the roof on pillars, lamps hanging under it
    rh = 3.6
    k.box(lo - (1.0 if left else 0), rh, z0, hi + (0 if left else 1.0), rh + 0.25, D, k.col("roof"), "roof", 2, 1.0)
    px = far_x + sgn * 1.2
    for z in np.arange(5.0, D, 7.0):
        k.box(px - 0.12, 0, z - 0.12, px + 0.12, rh, z + 0.12, k.col("pole"), "pillar", 3, 0.9)
    for z in np.arange(3.0, D, 7.0):
        _hanging_lamp(k, (edge_x + far_x) / 2, rh, z, 0.55, r=0.2)
    # roof beams across the platform, a ridge line along it
    beam = _mix(k.col("roof"), (0, 0, 0), 0.25)
    for z in np.arange(2.0, D, 3.5):
        k.box(lo, rh - 0.18, z - 0.06, hi, rh, z + 0.06, beam, "roof", 3, 0.6)
    # station name boards hanging from the roof, benches against the back wall, a vending machine
    for i, z in enumerate(np.arange(8.5, D, 14.0)):
        xm = (edge_x + far_x) / 2 + sgn * 0.8
        k.box(xm - 0.9, rh - 0.95, z, xm + 0.9, rh - 0.55, z + 0.05, (244, 246, 248), "sign", 3, 0.8)
        k.box(xm - 0.9, rh - 0.6, z - 0.005, xm + 0.9, rh - 0.55, z + 0.055, (40, 110, 70), "sign", 3, 0.5)
        rng_s = np.random.default_rng(50 + i)
        for j in range(5):                                       # the station's name: five bold characters
            xa = xm - 0.62 + j * 0.25
            for _ in range(int(rng_s.integers(3, 5))):
                if rng_s.random() < 0.5:
                    yy_ = rh - 0.9 + float(rng_s.uniform(0, 0.17))
                    k.line([xa, yy_, z - 0.01], [xa + float(rng_s.uniform(0.08, 0.16)), yy_, z - 0.01], 4, 0.9,
                           rgb=(40, 44, 52))
                else:
                    xx_ = xa + float(rng_s.uniform(0.0, 0.15))
                    k.line([xx_, rh - 0.91, z - 0.01], [xx_ + float(rng_s.uniform(-0.03, 0.03)), rh - 0.72, z - 0.01],
                           4, 0.9, rgb=(40, 44, 52))
        for xh in (xm - 0.7, xm + 0.7):
            k.line([xh, rh - 0.55, z + 0.02], [xh, rh, z + 0.02], 3, 0.5)
    xb = far_x + sgn * 0.45
    for z in np.arange(6.0, D, 7.0):
        k.box(min(xb, xb + sgn * 0.4), 0, z, max(xb, xb + sgn * 0.4), 0.42, z + 1.6, k.col("bench"), "bench", 3, 0.7)
        k.box(min(far_x, far_x + sgn * 0.08), 0.42, z, max(far_x, far_x + sgn * 0.08) + 0.0, 0.85, z + 1.6,
              _mix(k.col("bench"), (0, 0, 0), 0.15), "bench", 3, 0.6)
    vm = far_x + sgn * 0.45
    k.box(min(vm, vm + sgn * 0.7), 0, 3.5, max(vm, vm + sgn * 0.7), 1.8, 4.5, (200, 60, 60), "vending", 3, 0.8)
    k.face([[vm + sgn * 0.71, 0.9, 3.6], [vm + sgn * 0.71, 1.65, 3.6], [vm + sgn * 0.71, 1.65, 4.4],
            [vm + sgn * 0.71, 0.9, 4.4]], (230, 236, 240), "vending", 4, emit=True, lw=0.6)["normal"] = \
        np.array([sgn * 1.0, 0, 0])
    # the opposite platform across the tracks, with its own fence
    op = edge_x + sgn * 4.0
    olo, ohi = min(op, op + sgn * 3.0), max(op, op + sgn * 3.0)
    k.box(olo, -1.0, z0 + 2.0, ohi, 0.0, D * 3, _mix(k.col("platform"), (0, 0, 0), 0.1), "far-platform", 1, 0.8)
    fx_ = op + sgn * 2.6
    for z in np.arange(z0 + 2.0, D * 3, 3.0):
        k.line([fx_, 0.0, z], [fx_, 1.2, z], 2, 0.5)
    k.line([fx_, 1.2, z0 + 2.0], [fx_, 1.2, D * 3], 2, 0.6)
    k.line([fx_, 0.6, z0 + 2.0], [fx_, 0.6, D * 3], 2, 0.4)
    # far: the opposite platform's lights and a dark city line
    k.far.append({"kind": "skyline"})


def kit_rooftop(k: Kit) -> None:
    o = k.o
    _sky_ground(k, "concrete")
    D = float(o.get("depth") or 9.0)
    W = 14.0
    sx = float(o.get("shift") or 0.0)
    k.ground = None
    k.face([[sx - W, 0, 0.3], [sx + W, 0, 0.3], [sx + W, 0, D], [sx - W, 0, D]], k.col("concrete"), "floor", 0)
    k.tex["floor"] = ("concrete",)
    for z in np.arange(1.5, D, 1.5):
        k.line([sx - W, 0, z], [sx + W, 0, z], 1, 0.35)
    for x in np.arange(sx - W, sx + W, 1.5):
        k.line([x, 0, 0.3], [x, 0, D], 1, 0.35)
    lh = float(o.get("ledge") or 0.3)                            # the parapet's height (sit on it: --ledge 0.9)
    ld = 0.35
    k.box(sx - W, 0, D, sx + W, lh, D + ld, _mix(k.col("concrete"), (0, 0, 0), 0.1), "parapet", 1, 0.9)
    k.box(sx - W, lh, D - 0.03, sx + W, lh + 0.05, D + ld + 0.03, _mix(k.col("concrete"), (255, 255, 255), 0.12),
          "parapet", 2, 0.8)                                       # the coping on top
    k.anchor("ledge", "box", [sx, 0.0, D - 0.03], [2 * W, ld + 0.06, lh + 0.05])
    # the parapet's cast concrete: the shadow under the coping's lip, panel joints, rows of form-tie holes
    pc = _mix(k.col("concrete"), (0, 0, 0), 0.1)
    k.face([[sx - W, lh - 0.05, D - 0.003], [sx + W, lh - 0.05, D - 0.003], [sx + W, lh, D - 0.003],
            [sx - W, lh, D - 0.003]], _mix(pc, (40, 30, 50), 0.22), "parapet", 2, outline=False)["normal"] =         np.array([0, 0, -1.0])
    for x in np.arange(sx - W + 0.9, sx + W, 0.9):
        k.line([x, 0.02, D - 0.002], [x, lh - 0.06, D - 0.002], 2, 0.3 if round(x / 0.9) % 2 else 0.45,
               rgb=_mix(pc, (0, 0, 0), 0.35))
    hc = _mix(pc, (30, 26, 34), 0.35)
    for x in np.arange(sx - W + 0.225, sx + W, 0.45):
        for y in ([0.25, 0.65] if lh > 0.5 else [lh / 2]):
            if y < lh - 0.1:
                r_ = 0.008
                k.face([[x + r_ * math.cos(t_), y + r_ * math.sin(t_), D - 0.004] for t_ in np.linspace(0, 6.28, 9)[:-1]],
                       hc, "parapet", 3, outline=False)["normal"] = np.array([0, 0, -1.0])
    k.far.append({"kind": "city-below"})
    fc = k.col("fence") if str(o.get("fence") or "").lower() != "none" else None
    fh = 2.0
    if fc is not None:
        y0 = lh + 0.05
        for x in np.arange(sx - W, sx + W + 0.01, 2.0):
            k.box(x - 0.04, y0, D + 0.1, x + 0.04, fh + y0, D + 0.18, fc, "fence", 3, 0.7)
        for y in (y0 + 0.05, fh + y0 - 0.05):
            k.box(sx - W, y, D + 0.12, sx + W, y + 0.05, D + 0.16, fc, "fence", 3, 0.6)
        for x in np.arange(sx - W, sx + W, 0.25):                  # the mesh: a diagonal lattice
            k.line([x, y0 + 0.05, D + 0.14], [x + 1.9, fh + y0 - 0.05, D + 0.14], 3, 0.25,
                   rgb=_mix(fc, (60, 60, 70), 0.3))
            k.line([x + 1.9, y0 + 0.05, D + 0.14], [x, fh + y0 - 0.05, D + 0.14], 3, 0.25,
                   rgb=_mix(fc, (60, 60, 70), 0.3))
    k.far.append({"kind": "skyline-low"})
    k.clouds = [(200, 0.35, 1.0), (700, 0.5, 1.3), (900, 0.2, 0.7)]


def kit_stairs(k: Kit) -> None:
    o = k.o
    W = float(o.get("width") or 2.4)
    sx = float(o.get("shift") or 0.0)
    n = int(o.get("steps") or 12)
    z0 = float(o.get("at") or 3.0)
    run, rise = 0.3, 0.17
    xl, xr = sx - W / 2, sx + W / 2
    st = k.col("stairs")
    D = z0 + n * run + 6
    Hc = n * rise + 3.0
    k.face([[xl, 0, 0.3], [xr, 0, 0.3], [xr, 0, z0], [xl, 0, z0]], k.col("floor"), "floor", 0)
    for x, nx in ((xl, 1), (xr, -1)):
        k.face([[x, 0, 0.3], [x, Hc, 0.3], [x, Hc, D], [x, 0, D]], k.col("wall"), "wall", 0)["normal"] = \
            np.array([nx, 0, 0.0])
        # the handrail rising with the steps: a band on the wall on brackets
        xe = x + 0.07 * nx
        zt = z0 + n * run
        a0, a1 = [xe, 0.9, z0 - 0.2], [xe, 0.9 + n * rise, zt]
        k.face([a0, [xe, 0.96, z0 - 0.2], [xe, 0.96 + n * rise, zt], a1], k.col("trim"), "handrail", 2,
               lw=0.7)["normal"] = np.array([nx, 0, 0.0])
        for i in range(0, n + 1, 3):
            zz = z0 + i * run
            yy = 0.9 + (zz - z0 + 0.2) / (zt - z0 + 0.2) * n * rise
            k.line([x + 0.005 * nx, yy - 0.06, zz], [xe, yy, zz], 2, 0.6)
    for i in range(n):
        k.box(xl, 0, z0 + i * run, xr, (i + 1) * rise, z0 + n * run + 2, st, "stairs", 1, 0.8)
    k.anchor("steps", "stairs", [sx, 0.0, z0], [W, n * run, n * rise], steps=n)
    top = n * rise
    zl = z0 + n * run + 2
    k.face([[xl, top, zl], [xr, top, zl], [xr, Hc, zl], [xl, Hc, zl]], _mix(k.col("wall"), (0, 0, 0), 0.04),
           "end-wall", 0)
    # the landing window
    wy0, wy1 = top + 0.9, min(Hc - 0.3, top + 2.3)
    # off the middle (a window centred over the stairs frames the head of whoever stands on them)
    wx = sx + float(o.get("window_at") if o.get("window_at") is not None else 0.42 * W - 0.55)
    f = k.face([[wx - 0.45, wy0, zl - 0.01], [wx + 0.45, wy0, zl - 0.01], [wx + 0.45, wy1, zl - 0.01],
                [wx - 0.45, wy1, zl - 0.01]], k.col("window"), "window", 2, emit=True)
    f["sheen"] = True
    k.line([wx, wy0, zl - 0.02], [wx, wy1, zl - 0.02], 3, 0.7)
    k.face([[xl, Hc, 0.3], [xl, Hc, zl], [xr, Hc, zl], [xr, Hc, 0.3]], k.col("ceiling"), "ceiling", 0)
    _hanging_lamp(k, sx, Hc, z0 + n * run * 0.6, 0.6)


def build_kit(kit: str, opts: dict) -> Kit:
    k = _build_kit(kit, opts)
    if str(opts.get("weather") or "") in ("cloudy", "rain") and k.sky:
        k.clouds = list(k.clouds) + [(330, 0.5, 1.4), (900, 0.7, 1.1), (60, 0.75, 1.2)]
    return k


def _build_kit(kit: str, opts: dict) -> Kit:
    k = Kit(opts)
    if kit == "corridor":
        kit_corridor(k)
    elif kit in ("room", "classroom", "bedroom"):
        kit_room(k, classroom=kit == "classroom", bedroom=kit == "bedroom")
    elif kit == "park":
        kit_park(k)
    elif kit == "track":
        kit_track(k)
    elif kit == "studio":
        kit_studio(k)
    elif kit == "underwater":
        k.underwater = True
    elif kit == "kitchen":
        kit_kitchen(k)
    elif kit == "cliff":
        kit_cliff(k)
    elif kit == "sky":
        k.sky = True
        k.clouds = [(150, 0.35, 1.3), (480, 0.6, 1.0), (820, 0.3, 1.5), (650, 0.85, 0.9), (80, 1.02, 1.6),
                    (420, 1.06, 2.0), (900, 1.0, 1.7)]
    elif kit in ("outdoor", "field", "beach"):
        kit_outdoor(k, kit)
    elif kit == "street":
        kit_street(k)
    elif kit == "platform":
        kit_platform(k)
    elif kit == "rooftop":
        kit_rooftop(k)
    elif kit == "stairs":
        kit_stairs(k)
    else:
        raise UsageError(f"unknown scene kit {kit!r}; kits: {', '.join(KITS)}", USAGE["scene"])
    return k


# ============================================================================================ painted surfaces

_GRID = np.random.default_rng(1234).random((256, 256)).astype(np.float32)
# the paint of each kind of surface by region name; a kit can override per region (Kit.tex)
SURFACE_TEX = {
    "floor": ("wood",), "wainscot": ("plaster",), "wall": ("plaster",), "back-wall": ("plaster",),
    "end-wall": ("plaster",), "ceiling": ("plaster",), "door": ("plaster",), "blackboard": ("board",),
    "desk": ("grain",), "lectern": ("grain",), "dais": ("grain",), "chair": ("grain",), "bench": ("grain",),
    "concrete": ("concrete",), "parapet": ("concrete",), "pavement": ("concrete",), "platform": ("concrete",),
    "far-platform": ("concrete",), "stairs": ("concrete",), "road": ("asphalt",), "track-bed": ("asphalt",),
    "building": ("plaster",), "ground": ("mottle",), "path": ("concrete",), "sand": ("mottle",),
    "rock": ("concrete",), "ledge": ("concrete",), "pillar": ("plaster",), "roof": ("plaster",),
}


def _wn(u, v) -> np.ndarray:
    """Value noise 0..1 at world-anchored coordinates (any shape): one bilinear lookup into a wrapped grid."""
    u = np.asarray(u, np.float32).ravel()
    v = np.asarray(v, np.float32).ravel()
    n = len(u)
    if n == 0:
        return np.zeros(0, np.float32)
    cols = 4096
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    mu = np.concatenate([np.mod(u, 256.0), np.zeros(pad, np.float32)]).reshape(rows, cols)
    mv = np.concatenate([np.mod(v, 256.0), np.zeros(pad, np.float32)]).reshape(rows, cols)
    out = cv2.remap(_GRID, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return out.ravel()[:n]


def _fbm(u, v, octaves: int = 3) -> np.ndarray:
    tot, amp, out = 0.0, 1.0, 0.0
    for i in range(octaves):
        out = out + amp * _wn(u * (2 ** i) + 17.3 * i, v * (2 ** i) + 5.1 * i)
        tot += amp
        amp *= 0.5
    return out / tot


def _surface_factor(kind: tuple, P: np.ndarray, nrm: np.ndarray, z: np.ndarray):
    """(multiplier on the colour, how far toward a lighter wash) of the pixels of one surface at world points ``P``:
    wood boards with their own tones and grain, plaster with a soft unevenness and a darker foot, concrete with
    stains and speckle, a chalkboard with erased chalk dust. Subtle: a background is painted, not noisy."""
    x, y, zz = P[:, 0], P[:, 1], P[:, 2]
    t = kind[0]
    fade = np.clip(1.3 - z / 30.0, 0.35, 1.0).astype(np.float32)     # far surfaces even out (no shimmer)
    wash = np.zeros(len(x), np.float32)
    horiz = abs(float(nrm[1])) > 0.7
    a = x if abs(float(nrm[2])) > 0.7 else zz                         # the coordinate along a vertical face
    if t == "wood" and horiz:
        bw = float(kind[1]) if len(kind) > 1 else 0.3
        x0 = float(kind[2]) if len(kind) > 2 else 0.0
        bi = np.floor((x - x0) / bw).astype(np.int64)
        tb = _GRID[bi % 256, 17]
        zo = _GRID[bi % 256, 33] * 1.8
        seg = np.floor((zz + zo) / 1.8).astype(np.int64)
        ts = _GRID[(bi * 31 + seg) % 256, (seg * 7 + 3) % 256]
        grain = _fbm((x - x0) / bw * 9.0, zz * 1.2, 2)
        f = 1 + 0.11 * (tb - 0.5) + 0.07 * (ts - 0.5) + 0.07 * (grain - 0.5) * fade
        f = f + 0.04 * (_fbm(x * 0.35, zz * 0.35, 2) - 0.5)            # wear and light over the whole floor
    elif t == "grain":
        if horiz:
            g = _fbm(x * 3.0, zz * 40.0, 2)
        else:
            g = _fbm(a * 3.0, y * 30.0, 2)
        f = 1 + 0.06 * (g - 0.5) * fade
    elif t == "plaster":
        f = 1 + 0.045 * (_fbm(a * 0.9, y * 0.9 + 3.0, 3) - 0.5)
        if not horiz:
            f = f - 0.07 * np.exp(-np.maximum(y, 0) / 0.22)                # a darker foot where the wall meets the floor
            f = f + 0.035 * np.clip((y - 1.0) / 2.0, 0, 1)                 # lighter higher up, toward the light
    elif t == "concrete":
        if horiz:
            f = 1 + 0.07 * (_fbm(x * 0.6, zz * 0.6, 3) - 0.5) + 0.06 * (_wn(x * 28.0, zz * 28.0) - 0.5) * fade
            stain = np.clip((_fbm(x * 0.25 + 40, zz * 0.25, 2) - 0.6) * 4, 0, 1)
            f = f - 0.06 * stain
        else:
            f = 1 + 0.06 * (_fbm(a * 0.8, y * 0.8, 3) - 0.5) + 0.05 * (_wn(a * 30.0, y * 30.0) - 0.5) * fade
            drip = np.clip((_fbm(a * 9.0, y * 0.3 + 9, 2) - 0.52) * 3.5, 0, 1)   # rain streaks down the face
            f = f - 0.1 * drip
    elif t == "asphalt":
        f = 1 + 0.05 * (_fbm(x * 0.4, zz * 0.4, 3) - 0.5) + 0.07 * (_wn(x * 40.0, zz * 40.0) - 0.5) * fade
    elif t == "board":
        dust = np.clip((_fbm(a * 1.1, y * 2.2, 3) - 0.42) * 2.2, 0, 1)
        swipe = np.clip((_fbm(a * 0.5, y * 9.0, 2) - 0.5) * 3, 0, 1)
        wash = (0.09 * dust + 0.06 * swipe).astype(np.float32)
        f = 1 + 0.04 * (_fbm(a * 3, y * 3, 2) - 0.5)
    elif t == "mottle":
        f = 1 + 0.06 * (_fbm(x * 0.3, zz * 0.3, 3) - 0.5)
    else:
        f = np.ones(len(x), np.float32)
    return np.asarray(f, np.float32), wash


# ============================================================================================ drawing

def _clip_near(P: np.ndarray, cam, near: float = 0.25) -> np.ndarray:
    """A polygon cut by the plane camera-z = near (Sutherland-Hodgman, one plane)."""
    Q = cam.to_cam(P)
    out = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        za, zb = Q[i, 2], Q[(i + 1) % n, 2]
        if za >= near:
            out.append(a)
        if (za >= near) != (zb >= near):
            t = (near - za) / (zb - za)
            out.append(a + t * (b - a))
    return np.asarray(out) if out else np.zeros((0, 3))


def _seg_near(a, b, cam, near: float = 0.25):
    za, zb = cam.to_cam(np.array([a, b]))[:, 2]
    if za < near and zb < near:
        return None
    if za < near:
        a = a + (near - za) / (zb - za) * (b - a)
    elif zb < near:
        b = b + (near - zb) / (za - zb) * (a - b)
    return a, b


def render(kit: Kit, cam, W: int, H: int, light_left: bool = True, split: bool = False):
    """(RGB uint8 [H,W,3], region masks) of the kit seen by ``cam``. With ``split`` (and a time other than day) the
    surfaces keep their day colours and a third array is returned: the light as a multiply map [H,W,3] 0..1 (the
    time's tint, warm pools round the lamps, 1 on the sky and the lamps), laid over figures and scene alike."""
    o = kit.o
    sky_top, sky_hor, mult, haze_w, lamp_k = _opts_time(o)
    night = str(o.get("time") or "day") == "night"
    mult = np.asarray(mult, float)
    split = bool(split) and str(o.get("time") or "day") != "day"
    tint = mult.copy()
    if split:
        mult = np.ones(3)
    ss = SS if max(W, H) <= 2000 else 1          # a large canvas is fine enough as it is
    Ws, Hs = W * ss, H * ss
    cs = cam.resized(Ws, Hs)
    S = float(max(Ws, Hs))
    img = np.zeros((Hs, Ws, 3), np.float32)
    depth = np.full((Hs, Ws), 1e4, np.float32)
    rid = np.full((Hs, Ws), -1, np.int16)
    fidx = np.full((Hs, Ws), -1, np.int32)            # the face that painted each pixel
    drawn: List[tuple] = []
    regions: List[str] = []

    def reg(name: str) -> int:
        if name not in regions:
            regions.append(name)
        return regions.index(name)
    hz = cs.horizon_px()
    ys = np.arange(Hs, dtype=np.float32)[:, None]
    uu, vv = np.meshgrid(np.arange(Ws, dtype=np.float32) + 0.5, np.arange(Hs, dtype=np.float32) + 0.5)
    rays = cs.rays(uu, vv).astype(np.float32)                    # camera-z = 1 scaled
    # the light: from the upper left (or right), a little toward the viewer
    L = np.array([-0.55 if light_left else 0.55, 0.75, -0.35])
    L /= np.linalg.norm(L)
    indoor = not kit.sky
    if indoor:
        haze = _mix(kit.col("wall"), (255, 255, 255), 0.35) * mult
    else:
        haze = np.asarray(sky_hor, float)
        # far grass fades into a ground-tinted air, not into the bare sky colour (no band under the far trees)
        sea = any(f_["kind"] == "sea" for f_ in kit.far)
        if kit.ground is not None and kit.ground["region"] == "ground" and not sea:
            haze = _mix(haze, np.asarray(kit.ground["rgb"], float) * mult, 0.4)
    # the sky: one soft gradient top to horizon
    if kit.sky:
        t = np.clip(ys / max(hz, 1.0), 0, 1) ** 1.4
        sky = (np.asarray(sky_top, float)[None, None, :] * (1 - t[..., None]) +
               np.asarray(sky_hor, float)[None, None, :] * t[..., None])
        img[:] = np.broadcast_to(sky, img.shape)
        # the horizon glow: a brighter band of air just above the horizon, strongest toward the light's side
        xg = (uu / float(Ws)) if light_left else (1.0 - uu / float(Ws))
        d_h = np.clip((hz - vv) / (0.22 * float(Hs)), 0, None)
        glow_k = np.exp(-d_h ** 2) * (0.55 + 0.45 * (1 - xg)) * (0.2 if night else 0.4)
        glow_c = np.asarray(_mix(sky_hor, (90, 96, 130) if night else (255, 238, 200), 0.55), np.float32)
        img[:] = img * (1 - glow_k[..., None]) + glow_c[None, None, :] * glow_k[..., None]
        # painted, not filled: a faint large-scale unevenness in the sky
        img *= (1.0 + 0.016 * (_noise(Hs, Ws, 0.25 * S, np.random.default_rng(3), 2) - 0.5))[..., None]
        rid[:] = reg("sky")
        if night:
            rng = np.random.default_rng(5)
            for _ in range(int(0.00004 * Ws * Hs)):
                x, y = int(rng.uniform(0, Ws)), int(rng.uniform(0, max(1, hz * 0.8)))
                cv2.circle(img, (x, y), max(1, int(S * 0.0009)), (230, 230, 210), -1, cv2.LINE_AA)
        _clouds(kit, img, rid, reg("cloud"), cs, hz, sky_hor, night, sky_top, light_left)
        _far(kit, img, rid, reg, cs, hz, haze, tint)
    if kit.underwater:
        sea = np.asarray(kit.col("sea"), np.float32)
        top = _mix(sea, (220, 250, 250), 0.55)
        deep = _mix(sea, (10, 30, 70), 0.6)
        t = (ys / float(Hs))[..., None]
        img[:] = np.broadcast_to(top[None, None, :] * (1 - t) + deep[None, None, :] * t, img.shape)
        rid[:] = reg("water")
        rng = np.random.default_rng(13)
        shaft = np.zeros((Hs, Ws), np.float32)
        for _ in range(6):                               # light shafts fanning down from the surface
            x0 = rng.uniform(0.1, 0.9) * Ws
            w0 = rng.uniform(0.02, 0.05) * S
            poly = np.array([[x0 - w0, 0], [x0 + w0, 0], [x0 + 3 * w0 + 0.15 * S, Hs], [x0 - w0 + 0.15 * S, Hs]],
                            np.int32)
            cv2.fillPoly(shaft, [poly], float(rng.uniform(0.12, 0.22)))
        shaft = cv2.GaussianBlur(shaft, (0, 0), 0.01 * S) * (1 - t[..., 0] * 0.8)
        img[:] = img * (1 - shaft[..., None]) + 255 * shaft[..., None]
        # the surface: a lighter wavy band at the top
        xs_ = np.arange(Ws)
        yb = (0.05 * Hs + 0.01 * S * np.sin(xs_ / Ws * 25)).astype(np.int32)
        for x_ in range(0, Ws, 1):
            img[: yb[x_], x_] = _mix(top, (255, 255, 255), 0.35)
        for _ in range(int(40 * Ws * Hs / 1e6) + 25):     # bubbles: a ring with a glint
            x, y = rng.uniform(0, Ws), rng.uniform(0.1 * Hs, Hs)
            r = rng.uniform(0.004, 0.014) * S
            col = tuple(float(v) for v in _mix(top, (255, 255, 255), 0.6))
            cv2.circle(img, (int(x), int(y)), int(r), col, max(1, int(0.12 * r)), cv2.LINE_AA)
            cv2.circle(img, (int(x - 0.35 * r), int(y - 0.35 * r)), max(1, int(0.22 * r)), (255, 255, 255), -1,
                       cv2.LINE_AA)
    if kit.ground is not None:
        below = (vv > hz + 0.5)
        dy = rays[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(dy < -1e-6, (0.0 - cam.eye) / dy, 1e4)
        g = below & (t < 1e4)
        sea = None
        if any(f["kind"] == "sea" for f in kit.far):
            shore = 0.0 if kit.o.get("water") else float(kit.o.get("shore") or 14.0)
            sea = g & (t > shore)
            g2 = g & ~sea
        else:
            g2 = g
        if "hill" in regions and any(f_["kind"] == "slope" for f_ in kit.far):
            g2 = g2 & (rid != regions.index("hill"))
        img[g2] = kit.ground["rgb"] * mult
        rid[g2] = reg(kit.ground["region"])
        depth[g] = t[g]
        if sea is not None and sea.any():
            img[sea] = kit.col("sea") * mult
            rid[sea] = reg("sea")
            # the wet sand and a line of foam where the sea meets the beach, a lighter band further out
            if kit.o.get("water"):
                # shallow water to the camera: lighter toward the camera, a few ripple lines
                nearw = np.clip(1 - t / 25.0, 0, 1)[..., None]
                img[g] = (img[g] * (1 - 0.35 * nearw[g]) + np.asarray(_mix(kit.col("sea"), (200, 240, 240), 0.6),
                                                                      np.float32) * 0.35 * nearw[g])
                for zr in (3.0, 5.0, 8.0, 13.0):
                    ring = g & (np.abs(t - zr) < 0.03 * zr)
                    img[ring] = _mix(kit.col("sea"), (255, 255, 255), 0.5)
            wet = g & (t > shore * 0.9) & (t <= shore)
            img[wet] = _mix(kit.col("sand"), kit.col("sea"), 0.25) * mult
            foam = g & (t > shore * 0.97) & (t <= shore * 1.02)
            img[foam] = _mix((255, 255, 255), kit.col("sea"), 0.1) * mult
            band = g & (t > shore * 1.6) & (t <= shore * 1.75)
            img[band] = _mix(kit.col("sea"), (255, 255, 255), 0.25) * mult
            rid[wet] = reg("sand")
    if kit.scatter and kit.ground is not None:
        _scatter(kit, img, depth, cs, hz, haze, mult, haze_w, indoor)
    # faces, painter's order: by order, then far to near
    items = []
    for f in kit.faces:
        P = f["P"]
        Q = cs.to_cam(P)
        if Q[:, 2].max() < 0.25:
            continue
        items.append((f["order"], -float(Q[:, 2].mean()), "f", f))
    for ln in kit.lines:
        Q = cs.to_cam(np.array([ln["a"], ln["b"]]))
        items.append((ln["order"], -float(Q[:, 2].mean()), "l", ln))
    items.sort(key=lambda t: (t[0], t[1]))
    lw0 = 0.0017 * S                                   # thin background lines: the figures keep the weight
    ink = np.asarray(_rgb(o.get("line") or DEFAULTS["line"]), float)
    strokes = []                                       # face outlines: drawn after their face
    glows = []

    def fog(z):
        return np.clip(1.0 - np.exp(-np.asarray(z, float) / float(o.get("haze_m") or (22.0 if indoor else 70.0))),
                       0, 0.85 if indoor else 0.9) * (0.75 if indoor else 1.0) * haze_w

    def draw_seg(a, b, w_scale, rgb):
        seg = _seg_near(a, b, cs)
        if seg is None:
            return
        a, b = seg
        n = 12
        pts = np.linspace(a, b, n + 1)
        q, z = cs.project(pts)
        for i in range(n):
            zm = float((z[i] + z[i + 1]) / 2)
            w = lw0 * w_scale * float(np.clip(2.6 / max(zm, 0.3), 0.3, 1.0) ** 0.6)
            c = _mix(rgb, haze, float(fog(zm)) * 0.9)
            th = max(1, int(round(w)))
            p0 = tuple(int(round(v * 16)) for v in q[i])
            p1 = tuple(int(round(v * 16)) for v in q[i + 1])
            if max(abs(p0[0]), abs(p0[1]), abs(p1[0]), abs(p1[1])) > 2 ** 26:
                continue
            cv2.line(img, p0, p1, tuple(float(v) for v in c), th, cv2.LINE_AA, 4)

    for _, _, typ, it in items:
        if typ == "l":
            rgb = np.asarray(it["rgb"], float) * mult if it.get("rgb") is not None else ink
            draw_seg(it["a"], it["b"], it["lw"], rgb)
            continue
        f = it
        P = f["P"]
        nrm = f.get("normal")
        if nrm is None:
            e1, e2 = P[1] - P[0], P[2] - P[0]
            nrm = np.cross(e1, e2)
            nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
        if f.get("billboard"):
            nrm = np.array([0, 0, -1.0])
        to_cam = cs.C - P.mean(0)
        if f.get("cull") and float(nrm @ to_cam) <= 0:
            continue
        if float(nrm @ to_cam) < 0:
            nrm = -nrm
        Pc = _clip_near(P, cs)
        if len(Pc) < 3:
            continue
        q, _ = cs.project(Pc)
        if not np.isfinite(q).all() or np.abs(q).max() > 1e6:
            continue
        m = np.zeros((Hs, Ws), np.uint8)
        cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        mb = m > 0
        if not mb.any():
            continue
        # the depth of each pixel on the face's plane
        dn = rays[mb] @ nrm.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = float(nrm @ (P[0] - cs.C)) / dn
        t = np.where(np.isfinite(t) & (t > 0), t, 1e4).astype(np.float32)
        base = f["rgb"].astype(float)
        if f["emit"]:
            col = base if night else base
        else:
            lam = float(nrm @ L)
            col = base * mult * (1.0 if lam > -0.05 else 0.84)
            if abs(nrm[1]) > 0.9 and nrm[1] < 0:              # an underside: in shadow
                col = base * mult * 0.8
        if f.get("shadow"):
            a_ = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), max(1.0, float(f.get("soft", 0.004)) * S))
            a_ = a_ * float(f["shadow"]) * (depth < 1e3)
            img[:] = img * (1 - 0.55 * a_[..., None])
            continue
        if f.get("glow"):
            # a soft glint (a lamp mirrored in a polished floor): blurred and laid over later
            glows.append((mb, np.asarray(col, np.float32), float(f["glow"])))
            continue
        c = np.broadcast_to(col, (int(mb.sum()), 3)).astype(np.float32)
        if f.get("sheen"):
            # a glass pane: a lighter diagonal band
            yy, xx = np.nonzero(mb)
            # the sky in the glass: lighter at the top, a soft gradient, and one lighter diagonal band
            ty = ((yy - yy.min()) / max(1.0, float(np.ptp(yy))))[:, None].astype(np.float32)
            c = (np.asarray(_mix(col, (255, 255, 255), 0.4), np.float32)[None, :] * (1 - ty) +
                 np.asarray(_mix(col, (90, 140, 200), 0.15), np.float32)[None, :] * ty)
            ph = ((xx + yy) / (0.09 * S)) % 1.0
            band = (ph > 0.15) & (ph < 0.27)
            c[band] = c[band] * 0.6 + 255 * 0.4
        img[mb] = c
        depth[mb] = t
        rid[mb] = reg(f["region"])
        if not f["emit"] and not f.get("sheen"):
            fidx[mb] = len(drawn)
            drawn.append((f, nrm))
        if f["outline"]:
            strokes.append(None)
            # hue-matched: the line is the surface's own colour darkened, a little toward the ink
            oink = _mix(_mix(np.asarray(col, float), (0, 0, 0), 0.5), ink, 0.3)
            for i in range(len(P)):
                draw_seg(P[i], P[(i + 1) % len(P)], f["lw"] * (0.8 if f["emit"] else 1.0), oink)
    _paint_surfaces(kit, img, fidx, drawn, depth, cs, rays)
    _paint_ambient(img, depth, fidx, drawn, rays, float(cs.C[1]), S, ss,
                   np.isin(rid, [regions.index(r) for r in ("lamp", "window", "glass") if r in regions]))
    for mb, col, k_g in glows:
        a_ = cv2.GaussianBlur(mb.astype(np.float32), (0, 0), 0.006 * S)[..., None] * k_g
        img[:] = img * (1 - a_) + col[None, None, :] * a_
    # the sun on the scene: patches through the windows indoors, the furniture's cast shadows outdoors
    from . import envlight as EL
    Ls = EL.sun_world(o, cs) if not kit.underwater else None
    if Ls is not None and not (indoor and str(o.get("time") or "day") != "day"):
        EL.sun_on_scene(kit, img, depth, rid, regions, cs, Ls, indoor, S)
    # depth haze and the lamps' light pools, per pixel, on every surface (not the sky)
    surf = depth < 1e3
    if surf.any():
        zz = depth[surf]
        k = fog(zz)[:, None].astype(np.float32)
        emit_ids = [regions.index(r) for r in ("lamp", "arch", "window") if r in regions]
        col = img[surf]
        if kit.lamps:
            Pw = cs.C[None, :] + rays[surf] * zz[:, None]
            pool = np.zeros(len(zz), np.float32)
            for Lp, reach in kit.lamps:
                # a pool on the floor under the lamp and on the walls beside it; nothing above the lamp
                d2 = ((Pw - Lp[None, :]) ** 2)
                dist = np.sqrt(d2[:, 0] + 0.25 * d2[:, 1] + d2[:, 2])
                below = np.clip((Lp[1] - Pw[:, 1]) / 0.6, 0, 1).astype(np.float32)
                pool = np.maximum(pool, below * np.exp(-(dist / reach) ** 2))
            lamp_rgb = np.asarray(_rgb(o.get("lamp") or DEFAULTS["lamp"]), float)
            glow = np.asarray(_mix(lamp_rgb, (255, 170, 70), 0.35 if night else 0.1), np.float32)
            add = (pool * lamp_k)[:, None]
            if split:
                pool_img = np.zeros((Hs, Ws), np.float32)
                pool_img[surf] = np.clip(pool * lamp_k, 0, 1)
                add = add * 0.0
            col = col * (1 - 0.55 * add) + glow[None, :] * (0.55 * add) + (glow[None, :] * 0.25 * add if night else 0)
        col = col * (1 - k) + np.asarray(haze, np.float32)[None, :] * k
        isem = np.isin(rid[surf], emit_ids)
        img[surf] = np.where(isem[:, None], img[surf], col)
    if night and kit.lamps:
        # a soft halo round each lamp
        halo = np.zeros((Hs, Ws), np.float32)
        for Lp, _ in kit.lamps:
            q, z = cs.project(Lp[None])
            if z[0] < 0.3:
                continue
            r = float(0.22 * cs.f / z[0])
            cv2.circle(halo, (int(q[0, 0]), int(q[0, 1])), max(2, int(r * 1.6)), 1.0, -1)
        halo = cv2.GaussianBlur(halo, (0, 0), 0.02 * S)
        img = img + halo[..., None] * np.array([255, 200, 120], np.float32)[None, None, :] * 0.35
    else:
        halo = None
    _weather(kit, img, rid, regions, S, hz)
    refl = None
    if night and str(o.get("weather") or "") == "rain" and kit.lamps:
        # the wet ground mirrors the lamps: broken vertical streaks of their light
        refl = EL.wet_reflections(kit, rid, regions, cs, S)
        lamp_rgb_ = np.asarray(_mix(_rgb(o.get("lamp") or DEFAULTS["lamp"]), (255, 160, 70), 0.55), np.float32)
        img[:] = img * (1 - 0.75 * refl[..., None]) + refl[..., None] * lamp_rgb_[None, None, :] * 0.75
    if split:
        # the sky and far things are drawn in the time's own colours: the paper holds them divided by the tint,
        # so the light layer (the tint everywhere) gives them back and darkens a figure in front of them alike
        far_ids = [regions.index(r) for r in ("sky", "cloud", "skyline", "hill", "tree", "sea") if r in regions]
        fm = np.isin(rid, far_ids)
        img[fm] = img[fm] / np.maximum(tint.astype(np.float32), 0.05)[None, :]
    kit.depth_out = cv2.resize(np.minimum(depth, 1e3), (W, H), interpolation=cv2.INTER_NEAREST)
    out = cv2.resize(np.clip(img, 0, 255), (W, H), interpolation=cv2.INTER_AREA).astype(np.uint8)
    rsmall = cv2.resize(rid, (W, H), interpolation=cv2.INTER_NEAREST)
    masks = {name: rsmall == i for i, name in enumerate(regions)}
    if not split:
        return out, masks
    lt = np.broadcast_to(tint.astype(np.float32), (Hs, Ws, 3)).copy()
    if kit.lamps and "pool_img" in locals():
        lamp_rgb = np.asarray(_rgb(o.get("lamp") or DEFAULTS["lamp"]), float) / 255.0
        warm = np.asarray(_mix(lamp_rgb, (1.0, 0.72, 0.4), 0.45), np.float32)
        a = cv2.GaussianBlur(pool_img, (0, 0), 0.01 * S)[..., None]
        lt = lt * (1 - a) + warm[None, None, :] * a
    if halo is not None:
        lt = lt * (1 - np.clip(halo, 0, 1)[..., None]) + np.clip(halo, 0, 1)[..., None]
    if refl is not None:
        r_ = np.clip(refl * 0.85, 0, 1)[..., None]
        lt = lt * (1 - r_) + r_
    keep = np.isin(rid, [regions.index(r) for r in ("lamp",) if r in regions])
    lt[keep] = 1.0
    light = cv2.resize(lt, (W, H), interpolation=cv2.INTER_AREA)
    return out, masks, np.clip(light, 0, 1)


def _paint_surfaces(kit: Kit, img, fidx, drawn, depth, cs, rays) -> None:
    """Paint texture into the flat surfaces, anchored in the world (it stays put in perspective): see
    ``_surface_factor``."""
    if not drawn:
        return
    flat = fidx.ravel()
    idx = np.nonzero(flat >= 0)[0]
    if not len(idx):
        return
    order = np.argsort(flat[idx], kind="stable")
    idx = idx[order]
    fi = flat[idx]
    cuts = np.nonzero(np.diff(fi))[0] + 1
    imgf = img.reshape(-1, 3)
    raysf = rays.reshape(-1, 3)
    depf = depth.ravel()
    groups = {}
    for part in np.split(idx, cuts):
        f, nrm = drawn[int(flat[part[0]])]
        kind = kit.tex.get(f["region"]) or SURFACE_TEX.get(f["region"])
        if kind is None:
            continue
        key = (kind, tuple(np.round(nrm, 3)))
        groups.setdefault(key, (kind, nrm, []))[2].append(part)
    for kind, nrm, parts in groups.values():
        pix = np.concatenate(parts)
        z = depf[pix]
        P = cs.C[None, :].astype(np.float32) + raysf[pix] * z[:, None]
        fac, wash = _surface_factor(kind, P, nrm, z)
        c = imgf[pix] * fac[:, None]
        if wash.any():
            c = c * (1 - wash[:, None]) + 245.0 * wash[:, None]
        imgf[pix] = c


AMBIENT = {"ao": 0.24, "ao_wide": 0.12, "stroke": 0.018, "tooth": 0.025, "foot": 0.06}


def _paint_ambient(img, depth, fidx, drawn, rays, cam_y: float, S: float, ss: int, emit=None) -> None:
    """The painter's pass over the background's surfaces (not the sky):

    - ambient occlusion in the corners: where two planes meet in a concave crease (a wall on the floor, the
      baseboard, the ceiling's corners, a desk on the floor) the paint darkens softly; found as the dip of the
      inverse depth (flat on every plane, a V in every inside corner), at two widths;
    - brush mottling: soft strokes laid along each plane (across a floor, up and down a wall), and a fine paper
      tooth, quieter in the distance;
    - a darker foot on the walls (the light falls off toward the floor)."""
    surf = depth < 1e3
    if surf.sum() < 100:
        return
    Hs, Ws = depth.shape
    solid = surf if emit is None else surf & ~emit       # lamps and window panes cast no occlusion
    q = np.where(solid, 1.0 / np.maximum(depth, 1e-3), 0.0).astype(np.float32)
    w = solid.astype(np.float32)
    f = np.ones((Hs, Ws), np.float32)
    for sig, k in ((0.008 * S, AMBIENT["ao"]), (0.03 * S, AMBIENT["ao_wide"])):
        den = cv2.GaussianBlur(w, (0, 0), sig)
        qb = cv2.GaussianBlur(q, (0, 0), sig) / np.maximum(den, 1e-4)
        r = (qb - q) / np.maximum(q, 1e-6)
        # a crease gives a small dip; a far wall beside a near thing a big one: both darken, the big one capped
        ao = np.clip(r / 0.1, 0, 1)
        ao = ao * ao * (3 - 2 * ao)
        # a crease, not a step: beside a much nearer thing (a lamp before the ceiling) no dark halo
        cut = np.clip((r - 0.2) / 0.3, 0, 1)
        ao = ao * (1 - cut * cut * (3 - 2 * cut))
        f -= k * ao * (den > 0.3) * solid
    # brush strokes along each plane: floors across, walls up and down, at one painted size on the canvas
    horiz = surf.copy()
    if drawn:
        ny = np.array([abs(float(n[1])) for _, n in drawn] + [1.0], np.float32)
        horiz = np.where(fidx >= 0, ny[np.where(fidx >= 0, fidx, len(drawn))] > 0.7, surf)
    rng = np.random.default_rng(77)
    base = cv2.GaussianBlur(rng.standard_normal((Hs, Ws)).astype(np.float32), (0, 0), max(1.0, 0.004 * S))
    L = max(3, int(0.022 * S)) | 1
    kh = np.zeros((L, L), np.float32)
    kh[L // 2, :] = 1.0 / L
    kv = np.zeros((L, L), np.float32)
    for i in range(L):                           # a wall's strokes lean a little, as a hand lays them
        kv[i, int(np.clip(L // 2 + (i - L // 2) * 0.25, 0, L - 1))] = 1.0 / L
    sh = cv2.filter2D(base, -1, kh)
    sv = cv2.filter2D(base, -1, kv)
    strokes = np.where(horiz, sh, sv)
    strokes /= max(float(strokes[surf].std()), 1e-6)
    # laid in patches, not as an even pattern: where the brush went over again
    patch = _noise(Hs, Ws, 0.12 * S, np.random.default_rng(78), 2)
    strokes *= 0.35 + 1.3 * np.clip((patch - 0.35) / 0.4, 0, 1)
    # the tooth at about one delivered pixel (a canvas several times the picture would average it away)
    tooth = cv2.GaussianBlur(rng.standard_normal((Hs, Ws)).astype(np.float32), (0, 0), max(0.6 * ss, 0.0011 * S))
    tooth /= max(float(tooth.std()), 1e-6)
    fade = np.clip(1.4 - depth / 25.0, 0.35, 1.0)
    f += (AMBIENT["stroke"] * np.clip(strokes, -2.5, 2.5) + AMBIENT["tooth"] * np.clip(tooth, -2.5, 2.5)) * fade
    # the walls' darker foot
    if drawn:
        yw = cam_y + rays[..., 1] * depth            # the world height (the floor is y = 0)
        vert = surf & ~horiz & (fidx >= 0)
        f -= AMBIENT["foot"] * np.exp(-np.maximum(yw, 0) / 0.45) * vert
    f = np.where(surf, np.clip(f, 0.55, 1.15), 1.0)
    img *= f[..., None]
    np.clip(img, 0, 255, out=img)


def _scatter(kit: Kit, img, depth, cs, hz: float, haze, mult, haze_w: float, indoor: bool) -> None:
    """Small things strewn on the ground, drawn far to near in the camera's perspective: flower clusters (five
    round petals round a light centre on a stem), grass tufts (three short blades), pebbles. They shrink with
    distance and lose contrast into the air; near ones are larger, more saturated and more detailed."""
    Hs, Ws = img.shape[:2]
    items = []
    for sc in kit.scatter:
        rng = np.random.default_rng(int(sc.get("seed", 3)))
        z0, z1 = sc["z"]
        n = int(sc["n"])
        u = rng.uniform(0, 1, n)
        zz = np.sqrt(z0 * z0 + u * (z1 * z1 - z0 * z0))      # uniform over the ground's area
        xx = cs.C[0] + rng.uniform(-1, 1, n) * (sc.get("half_w", 1.0) * zz + 1.0)
        if sc.get("clump"):                                   # drifted toward a few patch centres
            k_ = max(3, n // 40)
            cxz = np.stack([cs.C[0] + rng.uniform(-1, 1, k_) * 0.6 * z1, np.sqrt(rng.uniform(z0 ** 2, z1 ** 2, k_))],
                           1)
            pick = rng.integers(0, k_, n)
            t = rng.uniform(0.3, 0.75, n)
            xx = xx * (1 - t) + cxz[pick, 0] * t
            zz = zz * (1 - t) + cxz[pick, 1] * t
        cols = sc.get("colors") or [(250, 250, 250)]
        for i in range(n):
            items.append((float(zz[i]), float(xx[i]), sc, cols[int(rng.integers(0, len(cols)))],
                          float(rng.uniform(0.75, 1.25)), float(rng.uniform(0, 6.28))))
    items.sort(key=lambda t: (t[2]["kind"] != "patch", -t[0]))
    for z, x, sc, col, kf, ph in items:
        q, zc = cs.project(np.array([[x, 0.0, z + cs.C[2]]]))
        if zc[0] < 0.4:
            continue
        u, v = float(q[0, 0]), float(q[0, 1])
        if not (-20 <= u < Ws + 20 and hz < v < Hs + 40):
            continue
        if v < Hs and 0 <= u < Ws and depth[int(v), int(u)] < zc[0] - 0.05 and sc["kind"] != "patch":
            continue                                         # behind something standing on the ground
        px = cs.f / zc[0]                                    # pixels per metre here
        kind = sc["kind"]
        c = np.asarray(col, float) * mult          # the air comes later with the ground it stands on
        ct = tuple(float(t) for t in c)
        if kind == "patch":
            # a patch of lighter / darker grass lying on the ground: an irregular blob, flattened by perspective
            R = sc.get("size", 2.0) * kf
            ang = np.linspace(0, 2 * math.pi, 18, endpoint=False)
            rad = R * (1 + 0.25 * np.sin(3 * ang + ph) + 0.12 * np.sin(5 * ang + 2 * ph))
            G = np.stack([x + rad * np.cos(ang), np.zeros_like(ang), z + cs.C[2] + 0.6 * rad * np.sin(ang)], 1)
            qq, zz2 = cs.project(G)
            if (zz2 < 0.3).any():
                continue
            cv2.fillPoly(img, [np.round(qq * 16).astype(np.int32)], ct, cv2.LINE_AA, 4)
            continue
        if kind == "flower":
            r = sc.get("size", 0.035) * kf * px
            if r < 2.2:
                if r >= 0.6:
                    cv2.circle(img, (int(u), int(v - r)), max(1, int(round(r))), ct, -1, cv2.LINE_AA)
                continue
            stem_c = np.asarray((70, 120, 60), float) * mult
            stem = tuple(float(t) for t in stem_c)
            sh = 4                                           # sub-pixel shapes: crisp edges at any size
            F = float(1 << sh)

            def P_(x_, y_):
                return (int(round(x_ * F)), int(round(y_ * F)))
            cv2.line(img, P_(u, v), P_(u + 0.15 * r * math.sin(ph), v - 2.2 * r), stem, max(1, int(0.2 * r)),
                     cv2.LINE_AA, sh)
            cy_ = v - 2.4 * r
            cx_ = u + 0.15 * r * math.sin(ph)
            if r >= 5:
                # a near flower, painted: a leaf on the stem, petals as rounded blades round the centre, lit from
                # the upper left, a thin outline of the petal's own colour darkened
                leaf = tuple(float(t) for t in _mix(stem_c, (40, 90, 40), 0.3))
                sd = 1 if math.sin(ph * 3) > 0 else -1
                cv2.ellipse(img, P_(u + sd * 0.45 * r, v - 1.1 * r), (int(0.5 * r * F), int(0.16 * r * F)),
                            -sd * 35, 0, 360, leaf, -1, cv2.LINE_AA, sh)
                n_p = 5 if (ph % 1.0) < 0.6 else 6
                lc = tuple(float(t) for t in _mix(c, (70, 30, 50), 0.45))
                for j in range(n_p):
                    a = ph + j * 2 * math.pi / n_p
                    ca, sa = math.cos(a), math.sin(a)
                    pcx, pcy = cx_ + 0.62 * r * ca, cy_ + 0.42 * r * sa
                    lit = 1.0 - 0.18 * max(0.0, 0.7 * ca + 0.7 * sa)     # petals away from the light a shade darker
                    pc = tuple(float(t) for t in np.asarray(c, float) * lit)
                    ang_d = math.degrees(math.atan2(0.42 * sa, 0.62 * ca))
                    cv2.ellipse(img, P_(pcx, pcy), (int(0.6 * r * F), int(0.34 * r * F)), ang_d, 0, 360, lc,
                                -1, cv2.LINE_AA, sh)
                    cv2.ellipse(img, P_(pcx, pcy), (int(max(0.5, 0.6 * r - 1.0) * F), int(max(0.5, 0.34 * r - 1.0) * F)),
                                ang_d, 0, 360, pc, -1, cv2.LINE_AA, sh)
                cen = tuple(float(t) for t in np.asarray((250, 214, 90), float) * mult)
                cv2.circle(img, P_(cx_, cy_), int(0.3 * r * F), tuple(float(t) for t in _mix(cen, (120, 70, 20), 0.4)),
                           -1, cv2.LINE_AA, sh)
                cv2.circle(img, P_(cx_ - 0.06 * r, cy_ - 0.06 * r), int(0.22 * r * F), cen, -1, cv2.LINE_AA, sh)
                continue
            for j in range(5):
                a = ph + j * 2 * math.pi / 5
                cv2.circle(img, P_(cx_ + 0.7 * r * math.cos(a), cy_ + 0.45 * r * math.sin(a)),
                           max(1, int(0.62 * r * F)), ct, -1, cv2.LINE_AA, sh)
            shade = tuple(float(t) for t in _mix(c, (60, 40, 90), 0.2))
            cv2.ellipse(img, P_(cx_, cy_ + 0.2 * r), (max(1, int(0.95 * r * F)), max(1, int(0.35 * r * F))), 0, 0,
                        180, shade, -1, cv2.LINE_AA, sh)
            cen = tuple(float(t) for t in np.asarray((250, 214, 90), float) * mult)
            cv2.circle(img, P_(cx_, cy_), max(1, int(0.32 * r * F)), cen, -1, cv2.LINE_AA, sh)
        elif kind == "tuft":
            h = sc.get("size", 0.12) * kf * px
            if h < 1.5:
                continue
            w = max(1, int(round(0.07 * h)))
            if h >= 12:
                # a near tuft: tapered, curving blades (filled, pointed), the back ones darker
                F = 16.0
                for j, dx in enumerate((-0.4, -0.15, 0.05, 0.25, 0.45)):
                    bend = 0.35 * h * math.sin(ph * (j + 1.3))
                    hj = h * (0.65 + 0.35 * abs(math.sin(ph + 2.1 * j)))
                    bx = u + dx * 0.35 * h
                    bw_ = 0.06 * h
                    mid = (bx + 0.45 * bend, v - 0.55 * hj)
                    tip = (bx + bend, v - hj)
                    poly = np.array([[bx - bw_, v], [mid[0] - 0.6 * bw_, mid[1]], tip, [mid[0] + 0.6 * bw_, mid[1]],
                                     [bx + bw_, v]]) * F
                    cj = tuple(float(t) for t in np.asarray(c, float) * (0.85 if j % 2 else 1.0))
                    cv2.fillPoly(img, [np.round(poly).astype(np.int32)], cj, cv2.LINE_AA, 4)
                continue
            for j, dx in enumerate((-0.35, 0.0, 0.3)):
                tip = (int(u + dx * h + 0.25 * h * math.sin(ph + j)), int(v - h * (0.7 + 0.3 * ((j + 1) % 2))))
                cv2.line(img, (int(u + dx * 0.3 * h), int(v)), tip, ct, w, cv2.LINE_AA)
        elif kind == "puddle":
            # an irregular flat pool on the ground: a darker wet rim, the mirrored light inside, broken streaks
            R = sc.get("size", 0.8) * kf
            ang = np.linspace(0, 2 * math.pi, 20, endpoint=False)
            rad = R * (1 + 0.22 * np.sin(3 * ang + ph) + 0.1 * np.sin(7 * ang + 2 * ph))
            G = np.stack([x + rad * np.cos(ang), np.full_like(ang, 0.003), z + cs.C[2] + 0.55 * rad * np.sin(ang)],
                         1)
            qq, zz2 = cs.project(G)
            if (zz2 < 0.3).any():
                continue
            poly = np.round(qq * 16).astype(np.int32)
            wet = tuple(float(t) for t in (np.asarray(img[int(min(v, Hs - 1)), int(np.clip(u, 0, Ws - 1))],
                                                      float) * 0.7))
            cv2.fillPoly(img, [poly], wet, cv2.LINE_AA, 4)
            inner = np.stack([x + 0.78 * rad * np.cos(ang), np.full_like(ang, 0.003),
                              z + cs.C[2] + 0.55 * 0.78 * rad * np.sin(ang)], 1)
            qi, _ = cs.project(inner)
            m_ = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m_, [np.round(qi * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            mb_ = m_ > 0
            img[mb_] = img[mb_] * 0.3 + np.asarray(ct, np.float32) * 0.7
            # streaks of reflected light across the pool
            ys_, xs_ = np.nonzero(mb_)
            if len(ys_) > 20:
                for j in range(2):
                    yy = int(ys_.min() + (j + 1) * (ys_.max() - ys_.min()) / 3)
                    row = xs_[ys_ == yy]
                    if len(row):
                        cv2.line(img, (int(row.min() + 0.15 * np.ptp(row)), yy),
                                 (int(row.min() + (0.4 + 0.2 * j) * np.ptp(row)), yy),
                                 tuple(float(t) for t in _mix(np.asarray(ct), (255, 255, 255), 0.5)),
                                 max(1, int(0.0012 * max(Ws, Hs))), cv2.LINE_AA)
        elif kind == "pebble":
            r = sc.get("size", 0.05) * kf * px
            if r < 1:
                continue
            cv2.ellipse(img, (int(u), int(v)), (max(1, int(r)), max(1, int(0.45 * r))), 0, 0, 360, ct, -1,
                        cv2.LINE_AA)


def _weather(kit: Kit, img, rid, regions, S: float, hz: float) -> None:
    """Cloudy: a grey veil on the sky; rain: thin slanted streaks and a grey veil; snow: round flakes."""
    w = str(kit.o.get("weather") or "clear")
    if w == "clear":
        return
    Hs, Ws = img.shape[:2]
    rng = np.random.default_rng(21)
    if w in ("cloudy", "rain") and "sky" in regions:
        sk = rid == regions.index("sky")
        img[sk] = img[sk] * 0.55 + np.array([170, 176, 186], np.float32) * 0.45
    if w == "rain":
        col = (205, 212, 225)
        for _ in range(int(0.00012 * Ws * Hs / max(1.0, S / 1000))):
            x, y = rng.uniform(-0.1 * Ws, Ws), rng.uniform(0, Hs)
            L = rng.uniform(0.02, 0.05) * S
            cv2.line(img, (int(x), int(y)), (int(x + 0.18 * L), int(y + L)), col, max(1, int(0.0012 * S)),
                     cv2.LINE_AA)
    elif w == "snow":
        for _ in range(int(0.00008 * Ws * Hs / max(1.0, S / 1000))):
            x, y = rng.uniform(0, Ws), rng.uniform(0, Hs)
            r = rng.uniform(0.002, 0.005) * S
            cv2.circle(img, (int(x), int(y)), max(1, int(r)), (250, 250, 255), -1, cv2.LINE_AA)
        if kit.ground is not None:
            gi = [regions.index(n) for n in ("ground", "road", "pavement", "path") if n in regions]
            g = np.isin(rid, gi)
            img[g] = img[g] * 0.25 + np.array([240, 242, 248], np.float32) * 0.75


def _noise(h: int, w: int, cell: float, rng, octaves: int = 3) -> np.ndarray:
    """Smooth value noise in 0..1 (``cell`` px the coarsest feature), a few octaves: the painted unevenness of a
    surface, a cloud's lumpy edge."""
    h, w = max(1, int(h)), max(1, int(w))
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    c = max(2.0, float(cell))
    for _ in range(octaves):
        gh, gw = int(h / c) + 3, int(w / c) + 3
        g = rng.random((gh, gw)).astype(np.float32)
        up = cv2.resize(g, (int(gw * c), int(gh * c)), interpolation=cv2.INTER_CUBIC)
        out += amp * up[:h, :w]
        tot += amp
        amp *= 0.5
        c = max(2.0, c / 2.0)
    return np.clip(out / tot, 0, 1)


def _cloud_tones(sky_top, sky_hor, night: bool, y_frac: float):
    """(lit, mid, shadow, rim) of a cloud: the lit side takes the warm light of the horizon, the shadow side the
    cool sky above it."""
    sky_top, sky_hor = np.asarray(sky_top, float), np.asarray(sky_hor, float)
    if night:
        lit = _mix((96, 106, 146), sky_hor, 0.3)
        shadow = _mix(lit, sky_top, 0.55)
    else:
        warm = float(sky_hor[0] - sky_hor[2]) > 60                      # a sunset: peach light, violet shade
        lit = _mix((255, 252, 246), sky_hor, 0.32 if warm else 0.04)
        shadow = _mix(_mix(lit, sky_top, 0.42), (120, 110, 170) if warm else (150, 172, 214), 0.25)
    mid = _mix(lit, shadow, 0.45)
    rim = _mix(lit, (255, 255, 255), 0.55)
    k = 0.18 * float(np.clip(y_frac, 0, 1)) ** 2                       # lower clouds sit in thicker air
    return tuple(_mix(c, sky_hor, k) for c in (lit, mid, shadow, rim))


def _sky_only(rid) -> np.ndarray:
    return rid == rid[0, 0] if rid[0, 0] >= 0 else np.ones(rid.shape, bool)


def _clouds(kit: Kit, img, rid, rk: int, cs, hz: float, sky_hor, night: bool, sky_top=None,
            light_left: bool = True) -> None:
    """Painted anime clouds: each cumulus its own lumpy mass (puffs of varied size heaped unevenly on two or three
    humps, so no two silhouettes repeat, a broad slightly wavy base), cel shaded in three hard tones from the
    light's side (a lit face, a mid tone, a cool shadow away from the light and in the belly) with a bright rim on
    the lit top; thin cirrus streaks high up, torn wisps and flat strato bands near the horizon are the only soft
    edges."""
    Hs, Ws = img.shape[:2]
    S = float(max(Ws, Hs))
    if not kit.clouds:
        return
    sky_top = np.asarray(sky_top if sky_top is not None else sky_hor, float)
    top_ref = hz if hz > 0.25 * Hs else 0.6 * Hs           # the horizon off the top: clouds in the upper sky
    Lv = np.array([(-1.0 if light_left else 1.0) * 0.62, -0.62, 0.48])   # image space: x right, y down, z to us
    Lv /= np.linalg.norm(Lv)
    skym = _sky_only(rid)
    rng0 = np.random.default_rng(77 + len(kit.clouds))
    if not night:
        # cirrus: a few long thin streaks high in the sky, soft, behind the cumulus
        veil = np.zeros((Hs, Ws), np.float32)
        for _ in range(int(rng0.integers(2, 5))):
            cx, cy = rng0.uniform(0.05, 0.95) * Ws, rng0.uniform(0.06, 0.4) * min(top_ref, Hs)
            ln, th = rng0.uniform(0.12, 0.3) * S, rng0.uniform(0.004, 0.009) * S
            ang = rng0.uniform(-8, 8)
            for j in range(int(rng0.integers(3, 7))):
                ox, oy = rng0.uniform(-0.3, 0.3) * ln, (j - 2) * th * rng0.uniform(1.4, 2.4)
                cv2.ellipse(veil, (int(cx + ox), int(cy + oy)),
                            (int(ln * rng0.uniform(0.25, 0.55)), max(1, int(th * rng0.uniform(0.4, 1.0)))), ang, 0,
                            360, float(rng0.uniform(0.35, 0.8)), -1, cv2.LINE_AA)
        veil = cv2.GaussianBlur(veil, (0, 0), 0.004 * S)
        veil *= 0.3 + 0.7 * _noise(Hs, Ws, 0.05 * S, rng0, 3)
        veil = np.clip(veil, 0, 1) * 0.5 * skym
        vc = np.asarray(_cloud_tones(sky_top, sky_hor, night, 0.2)[0], np.float32)
        img[:] = img * (1 - veil[..., None]) + vc[None, None, :] * veil[..., None]
    for ci, (xu, yk, size) in enumerate(kit.clouds):
        rng = np.random.default_rng(101 + 17 * ci)
        cx = xu * Ws / 1000.0
        cy = min(top_ref, Hs) * yk                         # the cloud's base line
        r = 0.05 * S * size
        lit, mid, shadow, rim = (np.asarray(c, np.float32) for c in _cloud_tones(sky_top, sky_hor, night, yk))
        # an uneven profile: two or three humps of different heights at random places, tapering at the ends
        span = r * rng.uniform(1.5, 2.6)
        humps = [(rng.uniform(-0.55, 0.55) * span, rng.uniform(0.45, 1.0) * r * 1.7, rng.uniform(0.25, 0.6) * span)
                 for _ in range(int(rng.integers(2, 4)))]

        def prof(x):
            tp = max(h * math.exp(-((x - c) / w) ** 2) for c, h, w in humps)
            return max(0.22 * r, tp) * max(0.0, 1 - (abs(x) / span) ** 3) ** 0.5
        puffs = []
        x = -span * 0.92
        while x < span * 0.92:                               # puffs along the top contour, varied in size
            top = prof(x)
            rr = r * rng.uniform(0.26, 0.5) * (0.55 + 0.45 * top / (1.7 * r))
            puffs.append((cx + x, cy - top + rr * rng.uniform(0.7, 1.0), rr))
            x += rr * rng.uniform(0.9, 1.5)
        for _ in range(int(rng.integers(3, 7))):             # puffs inside the mass: tone shapes within the cloud
            x = rng.uniform(-0.7, 0.7) * span
            top = prof(x)
            rr = r * rng.uniform(0.25, 0.45)
            puffs.append((cx + x, cy - top * rng.uniform(0.25, 0.6) + rr * 0.3, rr))
        pad = int(0.25 * r) + 4
        x_lo = int(max(0, cx - span - r - 1.3 * span * 0.5))
        x_hi = int(min(Ws, cx + span + r + 1.3 * span * 0.5))
        y_lo = int(max(0, min(p_[1] - p_[2] for p_ in puffs) - pad))
        y_hi = int(min(Hs, cy + pad))
        if x_hi - x_lo < 4 or y_hi - y_lo < 4:
            continue
        hh, ww = y_hi - y_lo, x_hi - x_lo
        yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
        # the body: the mass under the profile, a low dome facing us; the puffs: spheres standing out of it
        tops = np.array([prof(float(v) - cx) for v in xx[0]], np.float32)
        body = (yy >= cy - 0.8 * tops[None, :]) & (tops[None, :] > 0.05 * r)
        height = np.where(body, 0.25 * r, -1e9).astype(np.float32)
        for x0, y0, r0 in puffs:
            d2 = (xx - x0) ** 2 + (yy - y0) ** 2
            hgt = 0.75 * np.sqrt(np.maximum(r0 * r0 - d2, 0)) + 0.1 * r
            height = np.maximum(height, np.where(d2 < r0 * r0, hgt, -1e9))
        inside = height > -1e8
        # a slightly ragged outline; the base stays broad and only gently wavy
        nz = _noise(hh, ww, 0.12 * r, rng, 2) - 0.5
        soft = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), max(1.0, 0.03 * r))
        m = soft + 0.22 * nz > 0.5
        base_wave = cy - 0.03 * r * (1 + np.sin(xx[0] / max(r, 1) * 2.3 + rng.uniform(0, 6)))
        m &= yy < base_wave[None, :]
        m &= skym[y_lo:y_hi, x_lo:x_hi]
        if not m.any():
            continue
        # normals from the height field, lambert from the light, three hard tones: scalloped shadow under each puff
        hs = cv2.GaussianBlur(np.where(inside, height, 0).astype(np.float32), (0, 0), max(1.0, 0.025 * r))
        gy, gx = np.gradient(hs)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        lam = n @ Lv.astype(np.float32)
        lam += 0.05 * (_noise(hh, ww, 0.2 * r, rng, 2) - 0.5)
        lam -= 0.5 * np.clip((yy - (cy - 0.4 * r)) / (0.4 * r), 0, 1)     # the belly darkens toward the base
        col = np.where((lam > 0.6)[..., None], lit, np.where((lam > 0.34)[..., None], mid, shadow))
        er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, int(0.025 * r)))
        edge = m & (er == 0) & (lam > 0.6)
        col = np.where(edge[..., None], rim, col)
        sub = img[y_lo:y_hi, x_lo:x_hi]
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)[..., None]
        if rng.random() < 0.75:                              # a torn wisp trailing off one end, soft
            wm = np.zeros((hh, ww), np.float32)
            side = 1 if rng.random() < 0.5 else -1
            for _ in range(int(rng.integers(2, 4))):
                cv2.ellipse(wm, (int(cx - x_lo + side * span * rng.uniform(0.85, 1.25)),
                                 int(cy - y_lo - r * rng.uniform(0.05, 0.35))),
                            (int(r * rng.uniform(0.3, 0.7)), max(1, int(r * rng.uniform(0.05, 0.12)))), 0, 0, 360,
                            float(rng.uniform(0.5, 0.9)), -1, cv2.LINE_AA)
            wm = cv2.GaussianBlur(wm, (0, 0), max(1.0, 0.06 * r)) * (_noise(hh, ww, 0.15 * r, rng, 2) * 0.8 + 0.2)
            wm = np.clip(wm, 0, 1) * skym[y_lo:y_hi, x_lo:x_hi]
            sub[:] = sub * (1 - wm[..., None]) + mid * wm[..., None]
        sub[:] = sub * (1 - a) + col * a
        rid[y_lo:y_hi, x_lo:x_hi][m] = rk
    if not night and 0.2 * Hs < hz < Hs * 1.02:
        # strato bands: a few long flat soft clouds lying low over the horizon
        band = np.zeros((Hs, Ws), np.float32)
        for _ in range(int(rng0.integers(2, 4))):
            cv2.ellipse(band, (int(rng0.uniform(0, Ws)), int(hz - rng0.uniform(0.02, 0.09) * S)),
                        (int(rng0.uniform(0.15, 0.35) * S), max(1, int(0.006 * S))), 0, 0, 360,
                        float(rng0.uniform(0.4, 0.7)), -1, cv2.LINE_AA)
        band = cv2.GaussianBlur(band, (0, 0), 0.004 * S) * (0.4 + 0.6 * _noise(Hs, Ws, 0.06 * S, rng0, 2))
        band = np.clip(band, 0, 1) * (rid == rid[0, 0]) if rid[0, 0] >= 0 else np.clip(band, 0, 1)
        bc = np.asarray(_cloud_tones(sky_top, sky_hor, night, 1.0)[1], np.float32)
        img[:] = img * (1 - band[..., None]) + bc[None, None, :] * band[..., None]


def _far(kit: Kit, img, rid, reg, cs, hz: float, haze, mult) -> None:
    """Far silhouettes on the horizon, lighter the farther (atmospheric perspective)."""
    Hs, Ws = img.shape[:2]
    S = float(max(Ws, Hs))
    rng = np.random.default_rng(9)
    xs = np.arange(Ws)
    for fdesc in kit.far:
        kind = fdesc["kind"]
        if kind == "hills":
            for layer, (amp, k_h) in enumerate(((0.07, 0.55), (0.045, 0.3))):
                ph = rng.uniform(0, 6.28)
                y = hz - amp * S * (0.6 + 0.4 * np.sin(xs / Ws * 6.28 * (1.2 + layer) + ph)) * \
                    (0.75 + 0.25 * np.sin(xs / Ws * 17 + ph))
                col = _mix(kit.col("hill") * mult, haze, k_h)
                m = (np.arange(Hs)[:, None] >= y[None, :]) & (np.arange(Hs)[:, None] <= hz + 1)
                img[m] = col
                rid[m] = reg("hill")
        elif kind == "valley":
            # the land far below a cliff: one hazy colour under the horizon
            m = np.arange(Hs)[:, None] > np.full((1, Ws), hz)
            img[m] = _mix(kit.col("hill") * mult, haze, 0.45)
            rid[m] = reg("valley")
        elif kind == "mountains":
            for layer, (amp, k_h) in enumerate(((0.16, 0.6), (0.1, 0.4))):
                pk = np.zeros(Ws, np.float32)
                for _ in range(4):
                    c, wdt, hh = rng.uniform(0, Ws), rng.uniform(0.15, 0.35) * Ws, rng.uniform(0.5, 1.0)
                    pk = np.maximum(pk, hh * np.clip(1 - np.abs(xs - c) / wdt, 0, 1))
                y = hz - amp * S * pk - 0.01 * S
                col = _mix(_rgb("#7c8aa8") * mult, haze, k_h)
                m = (np.arange(Hs)[:, None] >= y[None, :]) & (np.arange(Hs)[:, None] <= hz + 1)
                img[m] = col
                rid[m] = reg("mountain")
                if layer == 0:
                    snow = m & (np.arange(Hs)[:, None] < (y + 0.025 * S)[None, :])
                    img[snow] = _mix((250, 250, 255), haze, 0.4)
        elif kind == "slope":
            # a rolling grassy hill rising from one side of the picture across the horizon
            y = hz + 0.02 * S - 0.2 * S * np.clip(1 - xs / (0.75 * Ws), 0, 1) ** 1.6 * \
                (1 + 0.06 * np.sin(xs / Ws * 9))
            col = kit.col("ground") * mult
            m = np.arange(Hs)[:, None] >= y[None, :]
            img[m] = col
            rid[m] = reg("hill")
            cv2.polylines(img, [np.stack([xs, y], 1).astype(np.int32)], False,
                          tuple(float(v) for v in _mix(col, (0, 0, 0), 0.35)), max(1, int(0.0018 * S)), cv2.LINE_AA)
        elif kind in ("trees", "forest"):
            col = _mix(kit.col("tree") * mult, haze, 0.45)
            m = np.zeros((Hs, Ws), np.uint8)
            x = 0.0
            while x < Ws:
                r = float(rng.uniform(0.012, 0.025)) * S
                cv2.circle(m, (int(x), int(hz - r * 0.6)), int(r), 1, -1, cv2.LINE_AA)
                x += r * 1.1
            m[int(hz) + 1:] = 0
            img[m > 0] = col
            rid[m > 0] = reg("tree")
        elif kind == "city-below":
            # the town seen from above: rows of roofs from the horizon down, nearer rows lower, bigger, darker
            # and more detailed; the far rows fade into the air
            for row in range(7, -1, -1):
                t = row / 7.0                                    # 1 far .. 0 near
                y_top = hz + (0.004 + 0.45 * (1 - t) ** 2.2) * S
                if y_top > Hs:
                    continue
                kk = 0.15 + 0.7 * t
                col = _mix(kit.col("building") * mult * (0.9 - 0.15 * (1 - t)), haze, kk)
                x = -float(rng.uniform(0, 0.05)) * S
                while x < Ws:
                    w = float(rng.uniform(0.03, 0.07)) * S * (1.2 - 0.6 * t) * 1.6
                    hb = float(rng.uniform(0.01, 0.05)) * S * (1.4 - t)
                    c_ = _mix(col, rng.choice([(255, 255, 255), (120, 100, 90), (110, 120, 140)]), 0.15)
                    _building(kit, img, rid, reg("city"), x, x + w, y_top - hb, Hs, c_, haze, kk, rng, S,
                              windows=t < 0.75, props=t < 0.6, base_haze=0.05 * S * (1.4 - t))
                    x += w + float(rng.uniform(0, 0.006)) * S
        elif kind.startswith("skyline"):
            low = kind.endswith("low")
            kk = 0.55 if not low else 0.45
            col = _mix(kit.col("building") * mult * 0.75, haze, kk)
            x = 0
            while x < Ws:
                w = int(rng.uniform(0.03, 0.08) * S)
                h = float(rng.uniform(0.02, 0.09 if not low else 0.12)) * S
                c_ = _mix(col, rng.choice([(255, 255, 255), (90, 90, 110), (150, 120, 110)]), 0.1)
                _building(kit, img, rid, reg("skyline"), x, x + w, hz - h, hz + 1, c_, haze, kk, rng, S,
                          windows=True, props=True, base_haze=0.6 * h)
                x += w + int(rng.uniform(0, 0.01) * S)


def _building(kit: Kit, img, rid, rk: int, x0: float, x1: float, y0: float, y1: float, col, haze, kk: float, rng,
              S: float, windows: bool = True, props: bool = True, base_haze: float = 0.0) -> None:
    """One far building, painted without lines: a front in its colour, a lit edge on the light's side and a shaded
    side on the other, a darker roof band, a few things on the roof (a water tank, an antenna, a stepped top), rows
    of windows (some catching the warm light at sunset, lit at night), hazier toward its foot."""
    Hs, Ws = img.shape[:2]
    xa, xb = int(max(0, x0)), int(min(Ws, x1))
    ya, yb = int(max(0, y0)), int(min(Hs, y1))
    if xb - xa < 2 or yb - ya < 2:
        return
    time = str(kit.o.get("time") or "day")
    light_left = str(kit.o.get("light") or "left").lower().startswith("l")
    col = np.asarray(col, np.float32)
    haze = np.asarray(haze, np.float32)
    w = xb - xa
    if props and rng.random() < 0.35 and w > 8:              # a stepped top: a narrower block above
        sw = w * float(rng.uniform(0.35, 0.6))
        sx0 = xa + float(rng.uniform(0.1, 0.9)) * (w - sw)
        sy0 = y0 - float(rng.uniform(0.15, 0.4)) * (y1 - y0 if y1 - y0 < 0.1 * S else 0.1 * S)
        img[max(0, int(sy0)):ya, int(sx0):int(sx0 + sw)] = col * 0.97
        rid[max(0, int(sy0)):ya, int(sx0):int(sx0 + sw)] = rk
    img[ya:yb, xa:xb] = col
    rid[ya:yb, xa:xb] = rk
    side = max(1, int(0.18 * w))                              # the side wall turned from the light
    if light_left:
        img[ya:yb, xb - side:xb] = col * 0.86
        img[ya:yb, xa:xa + max(1, int(0.004 * S))] = _mix(col, (255, 236, 200), 0.25)
    else:
        img[ya:yb, xa:xa + side] = col * 0.86
        img[ya:yb, xb - max(1, int(0.004 * S)):xb] = _mix(col, (255, 236, 200), 0.25)
    rh = max(1, int(0.005 * S * (1.0 - 0.5 * kk)))
    img[ya:ya + rh, xa:xb] = _mix(col * 0.8, haze, 0.2)
    if windows:
        sy = max(4, int(0.014 * S * (1.15 - kk)))
        sx_ = max(4, int(0.012 * S * (1.15 - kk)))
        wh_, ww_ = max(1, sy // 3), max(1, sx_ // 2)
        dark = _mix(col, (70, 80, 110), 0.28)
        warm = np.array([255.0, 214.0, 140.0]) if time != "night" else np.array([250.0, 206.0, 120.0])
        p_lit = {"night": 0.45, "sunset": 0.12}.get(time, 0.0)
        for wy in range(ya + 2 * rh + 2, yb - 2, sy):
            for wx in range(xa + 3, xb - 3 - ww_, sx_):
                u = rng.random()
                if u < 0.25:
                    continue
                c = warm if u > 1 - p_lit else dark
                img[wy:wy + wh_, wx:wx + ww_] = _mix(c, col, 0.25 if c is warm else 0.0)
    if props and rng.random() < 0.5 and w > 10:               # a water tank or an antenna on the roof
        if rng.random() < 0.55:
            tw = max(3, int(0.18 * w))
            tx = xa + int(rng.uniform(0.1, 0.7) * w)
            th = max(2, int(0.7 * tw))
            img[max(0, ya - th):ya, tx:tx + tw] = col * 0.9
        else:
            ax = xa + int(rng.uniform(0.2, 0.8) * w)
            ah = int(rng.uniform(0.02, 0.05) * S * (1.1 - kk))
            cv2.line(img, (ax, ya), (ax, max(0, ya - ah)), tuple(float(v) for v in col * 0.8),
                     max(1, int(0.0012 * S)), cv2.LINE_AA)
    if base_haze > 0:                                          # the air thickens toward the ground
        ys = np.arange(ya, yb, dtype=np.float32)
        k = np.clip((ys - (y1 - base_haze * 2.5)) / max(base_haze * 2.5, 1.0), 0, 1)[:, None, None] * 0.35
        img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - k) + haze[None, None, :] * k


# ============================================================================================ the command

def scene_rec(p) -> Optional[dict]:
    return dc.dstate(p).get("scene3d")


def cam_sig(cam) -> List[float]:
    return [round(float(v), 3) for v in (cam.horizon, cam.eye, cam.fov, cam.tilt, cam.x, cam.z)]


def is_stale(p) -> bool:
    """The scene was painted from another camera (a framed shot resolved after it, or the camera changed)."""
    rec = scene_rec(p)
    if rec is None:
        return False
    from . import draw_pose as DP
    return rec.get("cam") != cam_sig(DP.camera_of(p))


SCENE_FILES = ["layers/paper.png", "layers/light.png", "layers/weather.png"]


def scene_files(p) -> List[str]:
    """The files a repaint of the scene writes (for an undo step)."""
    return SCENE_FILES + [f"regions/{n}.png" for n in p.state.get("regions", {})] +         [f"regions/{n}.png" for n in ("wall", "floor", "ceiling", "sky", "ground")]


FURNITURE = ("desk", "chair", "lectern", "bench", "vending", "bed", "blanket", "pillow", "shelf", "floor-shadow")


def clear_round_figures(kit: Kit, p) -> None:
    """Furniture standing where a posed figure stands, or between it and the camera, is left out: the scene is
    painted under the figures, so a chair nearer than a figure would read as behind it with its feet in front."""
    try:
        from . import draw_pose as DP
        spots = []
        for el in DP.figures(p):
            J = el.get("j3d") or {}
            pts = [J[k] for k in ("ankle-r", "ankle-l", "pelvis") if k in J]
            if pts:
                c = np.mean(np.asarray(pts, float), 0)
                spots.append((float(c[0]), float(c[2])))
    except Exception:  # noqa: BLE001 - no figures: nothing to clear
        return
    if not spots:
        return
    groups: Dict[int, List[dict]] = {}
    for f in kit.faces:
        if f["region"] in FURNITURE:
            groups.setdefault(f.get("item") or f.get("group", id(f)), []).append(f)
    drop = set()
    for g, fs in groups.items():
        if str(g).startswith("anchor "):
            continue                            # a surface figures sit or lean on stays
        P = np.concatenate([f["P"] for f in fs], 0)
        cx, cz = float(P[:, 0].mean()), float(P[:, 2].mean())
        for fx, fz in spots:
            if abs(cx - fx) < 0.75 and cz < fz + 0.6:
                drop.add(g)
    if drop:
        kit.faces = [f for f in kit.faces
                     if not (f["region"] in FURNITURE and (f.get("item") or f.get("group", id(f))) in drop)]


def kit_blocks(p) -> dict:
    """The scene kit's surfaces to sit, stand or lean on, as blocks by name (``pose girl --on ledge``)."""
    rec = scene_rec(p)
    if rec is None:
        return {}
    from .pose3d import Block
    try:
        kit = build_kit(rec["kit"], rec["opts"])
    except UsageError:
        return {}
    return {a["name"]: Block(a["name"], a["type"], a["pos"], a["size"], a.get("rot", 0.0), a.get("steps", 6))
            for a in kit.anchors}


def _parse(args: List[str], notes: List[str]) -> Tuple[str, dict]:
    from .cli import Spec, parse
    vals = ["time", "depth", "width", "height", "wall", "trim", "floor", "ceiling", "doors", "windows", "lamps",
            "shift", "light", "side", "far", "sky", "ground", "road", "building", "door", "window", "lamp",
            "line", "steps", "at", "platform", "roof", "sea", "sand", "hill", "tree", "fence", "concrete",
            "pavement", "board", "desk", "stairs", "haze", "lamp-every", "shore", "bed", "curtain", "track",
            "weather", "flowers", "level", "counter", "tile", "cupboard", "rock", "fridge", "ledge"]
    spec = {v: "value" for v in vals}
    spec.update({"arch": "flag", "no-arch": "flag", "polish": "flag", "no-polish": "flag", "blossom": "flag", "slope": "flag", "water": "flag"})
    a = parse(args, Spec(USAGE["scene"], ["kit"], spec, alias={"colour": "color", "tod": "time"}, min_pos=0))
    kit = str(a.get("kit") or "").lower()
    o = {}
    for v in vals:
        if a.get(v) is not None:
            o[v] = str(a[v])
    for v in ("depth", "width", "height", "shift", "lamps", "steps", "at", "shore", "level", "ledge"):
        if v in o:
            o[v] = float(coords.parse_float(o[v], v, -100, 1000, notes))
    if "lamps" in o:
        o["lamps"] = int(o["lamps"])
    if "lamp-every" in o:
        o["lamp_every"] = float(coords.parse_float(o.pop("lamp-every"), "lamp-every", 1, 50, notes))
    if "haze" in o:
        o["haze_m"] = float(o.pop("haze"))
    for v in DEFAULTS:
        if v in o and not (v == "fence" and str(o[v]).lower() == "none"):
            coords.parse_colour(o[v], USAGE["scene"])
    if "time" in o and o["time"] not in TIMES:
        raise UsageError(f"--time is one of {', '.join(TIMES)}", USAGE["scene"])
    if a.get("no-arch"):
        o["arch"] = False
    elif a.get("arch"):
        o["arch"] = True
    for fl in ("blossom", "slope", "water"):
        if a.get(fl):
            o[fl] = True
    if "flowers" in o:
        o["flowers_n"] = int(float(o.pop("flowers")))
        o["flowers"] = True
    if "weather" in o and o["weather"] not in ("clear", "cloudy", "rain", "snow"):
        raise UsageError("--weather is clear, cloudy, rain or snow", USAGE["scene"])
    if a.get("no-polish"):
        o["polish"] = False
    elif a.get("polish"):
        o["polish"] = True
    return kit, o


def paint(p, rec: dict) -> Dict[str, np.ndarray]:
    """Draw the kit on the paper layer, save its regions; returns the region masks."""
    from . import draw_pose as DP
    cam = DP.camera_of(p)
    rec["cam"] = cam_sig(cam)
    kit = build_kit(rec["kit"], rec["opts"])
    clear_round_figures(kit, p)
    light_left = str(rec["opts"].get("light") or "left").lower().startswith("l")
    res = render(kit, cam, p.W, p.H, light_left, split=True)
    rgb, masks = res[0], res[1]
    arr = np.ones((p.H, p.W, 4), np.float32)
    arr[..., :3] = rgb.astype(np.float32) / 255.0
    p._write_layer_file("paper", arr)
    _light_layer(p)
    la = np.zeros((p.H, p.W, 4), np.float32)
    if len(res) == 3:
        la[..., :3] = res[2]
        la[..., 3] = 1.0
    if len(res) == 3:
        (p.root / "draw").mkdir(exist_ok=True)
        lamps2d = []
        for Lp, _ in kit.lamps:
            q, z = cam.project(np.asarray(Lp, float)[None])
            if z[0] > 0.3:
                lamps2d.append([float(q[0, 0]), float(q[0, 1])])
        np.savez_compressed(p.root / LIGHT_NPZ, light=(res[2] * 255).astype(np.uint8),
                            tint=np.asarray(_opts_time(rec["opts"])[2], np.float32),
                            lamps=np.asarray(lamps2d, np.float32).reshape(-1, 2),
                            lamps3d=np.asarray([np.asarray(Lp, float) for Lp, _ in kit.lamps], np.float32).reshape(-1, 3),
                            lamp=np.asarray(_rgb(rec["opts"].get("lamp") or DEFAULTS["lamp"]), np.float32))
        la = _figure_light(p, la)
    elif (p.root / LIGHT_NPZ).exists():
        (p.root / LIGHT_NPZ).unlink()
    p._write_layer_file("light", la if len(res) == 3 else None)
    _weather_front(p, rec["opts"])
    d = dc.dstate(p)
    from .regions import clean_name
    for name, m in masks.items():
        if not m.any():
            continue
        rn = clean_name(name)
        p.save_region_mask(rn, m)
        p.state["regions"][rn] = {"focus": 0, "box": list(coords.px_box_to_units(coords.mask_bbox_px(m), p.W, p.H)),
                                  "area": round(float(m.mean()), 4), "how": "scene"}
        ys, xs = np.nonzero(m)
        d["palette"]["swatches"].setdefault(rn, dc.to_hex(tuple(int(v) for v in np.median(rgb[ys, xs], 0))))
    return masks


LIGHT_NPZ = "draw/scene_light.npz"


def _figure_light(p, la: np.ndarray) -> np.ndarray:
    """The scene's light on the drawn figures: half the time's tint (faces stay readable, skin keeps its warmth)
    and, toward each lamp in the picture, one clean warm lit side (a cel shape from the figure's normals)."""
    f = p.root / LIGHT_NPZ
    if not f.exists():
        return la
    from .draw_figure2d import load_maps
    mp = load_maps(p)
    if mp is None:
        return la
    z = np.load(f, allow_pickle=False)
    tint = np.asarray(z["tint"], np.float32)
    lamps = np.asarray(z["lamps"], np.float32).reshape(-1, 2)
    lamp = np.asarray(z["lamp"], np.float32) / 255.0
    lab, tb, nrm = mp["lab"], mp["table"], mp["nrm"]
    fig_ids = [k for k, t in enumerate(tb) if not str(t["subj"]).startswith("@")]
    if not fig_ids:
        return la
    Hl, Wl = lab.shape
    figl = np.isin(lab, fig_ids)
    if not figl.any():
        return la
    soft = 1.0 - (1.0 - tint) * 0.5
    soft = soft * np.array([1.0, 0.97, 0.94], np.float32) + np.array([0.0, 0.0, 0.0], np.float32)
    soft = np.clip(soft / max(float(soft.max()), 1e-3) * min(1.0, float(soft.max()) + 0.05), 0, 1)
    out = np.broadcast_to(soft, (Hl, Wl, 3)).copy()
    warm = np.clip(_mix(lamp, (1.0, 0.78, 0.5), 0.4), 0, 1).astype(np.float32)
    s = mp["s"]
    lit = np.zeros((Hl, Wl), bool)
    ys, xs = np.nonzero(figl)
    S = float(max(Hl, Wl))
    # the figure's normals smoothed over the whole figure: one broad lit side, not a patch per lock or fold
    sig = 0.007 * S
    w = cv2.GaussianBlur(figl.astype(np.float32), (0, 0), sig)
    nrm = np.stack([cv2.GaussianBlur((nrm[..., c] * figl).astype(np.float32), (0, 0), sig) for c in range(3)], -1)
    nrm = nrm / np.maximum(w[..., None], 1e-4)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-4)
    # the lamp-lit side keeps nearly the full warm light (a multiply layer can only darken: the lit side is the
    # lamp's colour at full strength, so it reads as warm light against the night's cool tint)
    warm = warm / max(float(warm.max()), 1e-3)
    warm = np.clip(1.0 - (1.0 - warm) * 0.5, 0, 1).astype(np.float32)   # warm, not orange: blue cloth stays blue
    subjects = sorted({t["subj"] for t in tb if not str(t["subj"]).startswith("@")})
    for subj in subjects:
        fm = np.isin(lab, [k for k, t in enumerate(tb) if t["subj"] == subj])
        if not fm.any():
            continue
        ys, xs = np.nonzero(fm)
        cx, cy = float(xs.mean()), float(ys.mean())
        ext = float(max(np.ptp(xs), np.ptp(ys), 1))
        for lx, ly in lamps:
            lx, ly = lx * s, ly * s
            v = np.array([lx - cx, ly - cy])
            dist = float(np.linalg.norm(v))
            if dist > 1.2 * S or dist < 1:
                continue
            u = v / dist
            # the lit side: the part of the figure toward the lamp, bent a little by the figure's own normals
            # the planes facing the lamp (the top of the head and shoulders under a lamp overhead), fading
            # away from the lamp's side of the figure: never a straight cut across it
            proj = ((xs - cx) * u[0] + (ys - cy) * u[1]) / ext
            lam = nrm[ys, xs, 0] * u[0] + nrm[ys, xs, 1] * u[1]       # screen normals: y down, as u
            on = (lam > 0.22) & (proj > -0.15)
            lit[ys[on], xs[on]] = True
    if lit.any():
        k = max(1, int(0.008 * S))
        lit = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        lit = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        lit &= figl
        a = cv2.GaussianBlur(lit.astype(np.float32), (0, 0), 0.006 * S)[..., None] * figl[..., None]
        out = out * (1 - a) + warm[None, None, :] * a
    big = cv2.resize(out, (p.W, p.H), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(figl.astype(np.uint8), (p.W, p.H), interpolation=cv2.INTER_NEAREST) > 0
    la = la.copy()
    la[mask, :3] = big[mask]
    # the drawn figures' colour areas reach their outlines, a little past the label map's edge: the same figure
    # tint there (else a band of the full scene tint shows down the figure's side)
    try:
        fl = p.layer("flat", create=False)
    except Exception:  # noqa: BLE001
        fl = None
    extra = np.zeros_like(mask)
    if fl is not None:
        r_ = max(1, int(0.012 * max(p.W, p.H)))
        near_fig = cv2.dilate(mask.astype(np.uint8), np.ones((2 * r_ + 1, 2 * r_ + 1), np.uint8)) > 0
        extra = near_fig & ~mask & (fl[..., 3] > 0.5)
    if extra.any():
        la[extra, :3] = soft[None, :]
    ef = p.root / "draw" / "r3d" / "eyes.npz"
    if ef.exists():
        # eye whites and catch-lights stay readable at night (the face agent's eye mask)
        ez = np.load(ef)
        em = np.unpackbits(ez["m"])[:int(np.prod(ez["shape"]))].reshape(tuple(ez["shape"])).astype(bool)
        if em.shape == mask.shape:
            la[em, :3] = np.maximum(la[em, :3], 0.94)
    return la


def relight(p, cast: Optional[np.ndarray] = None) -> None:
    """After ``draw``: the light layer again from the kept scene light, with the figures where they are now (and
    the water line on figures standing in water); ``cast`` (a multiply map of the figures' cast shadows, from
    ``shade``) is laid in too."""
    rec = scene_rec(p)
    if rec is not None and rec["opts"].get("water"):
        _weather_front(p, rec["opts"])
    if rec is None:
        return
    f = p.root / LIGHT_NPZ
    la = None
    if f.exists():
        z = np.load(f, allow_pickle=False)
        L = z["light"].astype(np.float32) / 255.0
        if L.shape[:2] == (p.H, p.W):
            la = np.ones((p.H, p.W, 4), np.float32)
            la[..., :3] = L
            la = _figure_light(p, la)
    if la is None:
        if cast is None:
            if not f.exists():
                p._write_layer_file("light", None)
            return
        la = np.ones((p.H, p.W, 4), np.float32)
    if cast is not None and cast.shape[:2] == (p.H, p.W):
        la = la.copy()
        la[..., :3] = la[..., :3] * cast
    _light_layer(p)
    p._write_layer_file("light", la)


def _weather_front(p, o: dict) -> None:
    """Rain or snow in front of everything: a sparse layer above the line art (a few streaks or flakes)."""
    w = str(o.get("weather") or "clear")
    names = [e["name"] for e in p.state["layers"]]
    if w not in ("rain", "snow") and not o.get("water"):
        if "weather" in names:
            p._write_layer_file("weather", None)
        return
    if "weather" not in names:
        at = names.index("line") + 1 if "line" in names else len(names)
        p.state["layers"].insert(at, {"name": "weather", "mode": "normal", "opacity": 1.0, "visible": True,
                                      "clip": False, "alpha_lock": False, "empty": True})
    W, H = p.W, p.H
    S = float(max(W, H))
    a = np.zeros((H, W, 4), np.float32)
    rng = np.random.default_rng(33)
    if w == "rain":
        for _ in range(int(0.00002 * W * H * (1000.0 / S) ** 2 * 6)):
            x, y = rng.uniform(-0.1 * W, W), rng.uniform(0, H)
            L = rng.uniform(0.04, 0.08) * S
            cv2.line(a, (int(x), int(y)), (int(x + 0.18 * L), int(y + L)), (0.86, 0.9, 0.96, 0.55),
                     max(1, int(0.0015 * S)), cv2.LINE_AA)
    elif w == "snow":
        for _ in range(int(0.00002 * W * H * (1000.0 / S) ** 2 * 5)):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            cv2.circle(a, (int(x), int(y)), max(1, int(rng.uniform(0.004, 0.008) * S)), (1.0, 1.0, 1.0, 0.9), -1,
                       cv2.LINE_AA)
    if o.get("water"):
        _waterline(p, a, o)
    p._write_layer_file("weather", a)


def _waterline(p, a: np.ndarray, o: dict) -> None:
    """Figures standing in shallow water: below the water level (``--level`` m, default 0.3) the figure is covered by
    the water's tint, a light line and a ripple ring round the legs mark the surface."""
    from . import draw_pose as DP
    from .draw_figure2d import load_maps
    mp = load_maps(p)
    if mp is None:
        return
    level = float(o.get("level") or 0.3)
    lab, tb, zl, s = mp["lab"], mp["table"], mp["z"], mp["s"]
    Hl, Wl = lab.shape
    cam = DP.camera_of(p).resized(Wl, Hl)
    vv, uu = np.mgrid[0:Hl, 0:Wl].astype(np.float32)
    Y = cam.C[1] + cam.rays(uu + 0.5, vv + 0.5)[..., 1] * zl
    sea = np.asarray(_rgb(o.get("sea") or DEFAULTS["sea"]), np.float32) / 255.0
    tint = np.clip(sea * 0.8 + 0.2, 0, 1)
    S = float(max(p.W, p.H))
    for el in DP.figures(p):
        ids = [k for k, t in enumerate(tb) if t["subj"] == el["subject"]]
        fm = np.isin(lab, ids) & (zl < 1e3)
        under = fm & (Y < level)
        if not under.any():
            continue
        ub = cv2.resize(under.astype(np.uint8), (p.W, p.H), interpolation=cv2.INTER_NEAREST) > 0
        ub = cv2.GaussianBlur(ub.astype(np.float32), (0, 0), 0.0015 * S)
        a[..., :3] = a[..., :3] * (1 - ub[..., None]) + tint[None, None, :] * ub[..., None]
        a[..., 3] = np.maximum(a[..., 3], ub * 0.75)
        # the ripple ring round the figure at the water level
        J = {k: np.asarray(v, float) for k, v in el["j3d"].items()}
        feet = [J[f"ankle-{q}"] for q in "rl"]
        c = np.mean(feet, 0)
        rr = 0.25 + 0.5 * float(np.linalg.norm((feet[0] - feet[1])[[0, 2]]))
        cam2 = DP.camera_of(p)
        for k_, (rad, wgt) in enumerate(((rr, 1.0), (rr * 1.6, 0.6))):
            ang = np.linspace(math.pi, 2 * math.pi, 40)            # the near half: the far half is behind the legs
            ring = np.stack([c[0] + rad * np.cos(ang), np.full_like(ang, level), c[2] + 0.55 * rad * np.sin(ang)], 1)
            q, zz = cam2.project(ring)
            if (zz <= 0.1).any():
                continue
            pts = np.round(q * 16).astype(np.int32)
            cv2.polylines(a, [pts], False, (1.0, 1.0, 1.0, 0.85 * wgt), max(1, int(0.0025 * S * wgt)), cv2.LINE_AA, 4)


def _light_layer(p) -> None:
    """The scene's light: a multiply layer under the line art, over the scene and the figures (night, sunset)."""
    names = [e["name"] for e in p.state["layers"]]
    if "light" in names:
        return
    at = names.index("line") if "line" in names else len(names)
    p.state["layers"].insert(at, {"name": "light", "mode": "multiply", "opacity": 1.0, "visible": True,
                                  "clip": False, "alpha_lock": False, "empty": True})


def cmd_scene(ctx, args):
    from . import cli_draw
    p = ctx.project
    d = dc.dstate(p)
    if args and args[0].lower() in ("list", "kits"):
        rep = cli_draw.DReport()
        for k_ in KITS:
            rep.add(f"  {k_}: {KIT_LINES.get(k_, '')}")
        rep.add("all kits: --time day|sunset|night --weather clear|cloudy|rain|snow --light left|right --depth m "
                "--shift m and a colour per surface (--wall #hex --floor #hex ...)")
        rep.next = "pixelcanvas scene corridor --time day"
        return rep
    kit, o = _parse(args, ctx.notes)
    old = d.get("scene3d")
    if not kit:
        if old is None:
            raise UsageError(f"say the kit: {', '.join(KITS)}", USAGE["scene"])
        kit, o = old["kit"], {**old["opts"], **o}
    elif old is not None and old.get("kit") == kit:
        o = {**old["opts"], **o}
    if kit not in KITS:
        raise UsageError(f"unknown scene kit {kit!r}; kits: {', '.join(KITS)}", USAGE["scene"])
    rec = {"kit": kit, "opts": o}
    before = dc.composite_u8(p, "view")
    names = [f"regions/{n}.png" for n in p.state.get("regions", {})]
    step = p.begin_step(["layers/paper.png", "layers/light.png", "layers/weather.png"] + names + [f"regions/{n}.png" for n in
                                                        ("wall", "floor", "ceiling", "sky", "ground")])
    try:
        d["scene3d"] = rec
        masks = paint(p, rec)
        p.end_step(step, {"cmd": ctx.cmdline, "layer": "paper", "ops": None, "n_ops": len(masks), "bbox": None})
    except Exception:
        p.abort_step(step)
        raise
    rep = cli_draw.DReport(mutated=True)
    rep.step = step
    rep.add(f"step {step}  scene {kit}: drawn in the camera's perspective on the paper layer (under the figures; "
            f"draw all / flat auto / shade all keep it)")
    rep.add("options: " + (" ".join(f"--{k_} {v}" for k_, v in o.items() if k_ not in ("arch", "polish")) or "defaults") +
            (" --arch" if o.get("arch") else "") + (" --no-polish" if o.get("polish") is False else ""))
    rep.add("regions: " + ", ".join(sorted(m for m, v in masks.items() if v.any())))
    rep.add("change: pixelcanvas scene --wall #hex --time night ...  (only the options you give change); "
            "recolor <region> works on the regions")
    if not ctx.batch:
        cli_draw.show_before_after(ctx, rep, before, dc.composite_u8(p, "view"), (0, 0, p.W, p.H), step,
                                   f"the {kit} scene")
    cli_draw._tail(ctx, rep)
    rep.summary = f"scene {kit}"
    return rep


def flat_filter(p, labels, auto: dict) -> dict:
    """With a scene under the figures, ``flat auto`` fills only the drawn figures' and blocks' areas: an area that
    is mostly outside them keeps the scene showing (it is not painted over with a background colour)."""
    if scene_rec(p) is None:
        return auto
    from .draw_figure2d import load_maps
    mp = load_maps(p)
    if mp is None:
        return {n: v for n, v in auto.items() if v[0] != "background"}
    lab = mp["lab"]
    Hl, Wl = lab.shape
    small = cv2.resize(labels.astype(np.int32), (Wl, Hl), interpolation=cv2.INTER_NEAREST)
    inside = lab >= 0
    nA = int(labels.max()) + 1
    tot = np.bincount(small.ravel(), minlength=nA)
    ins = np.bincount(small.ravel(), weights=inside.ravel().astype(float), minlength=nA)
    out = {}
    for n, v in auto.items():
        if v[0] == "background":
            continue
        if n < nA and tot[n] > 0 and ins[n] < 0.5 * tot[n]:
            continue
        out[n] = v
    return out


FLOORS = ("floor", "ground", "road", "pavement", "platform", "sand", "concrete", "stairs", "edge-line", "road-mark")


def floor_mask(p):
    """(mask of the scene's floor regions [H,W], colour at a pixel (x, y) -> rgb) or None without a scene."""
    if scene_rec(p) is None or scene_rec(p)["opts"].get("water"):
        return None                         # standing in water: the ripple ring stands for the contact shadow
    m = np.zeros((p.H, p.W), bool)
    for n in FLOORS:
        if n in p.state.get("regions", {}) and p.state["regions"][n].get("how") == "scene":
            try:
                m |= p.region_mask(n)
            except Exception:  # noqa: BLE001
                pass
    if not m.any():
        return None
    paper = p.layer("paper")

    def colour(x, y):
        """The floor's colour round (x, y): the median over a box (a lane mark or a board line does not count)."""
        r = max(4, int(0.04 * max(p.W, p.H)))
        x0, x1 = int(np.clip(x - r, 0, p.W - 1)), int(np.clip(x + r + 1, 1, p.W))
        y0, y1 = int(np.clip(y - r, 0, p.H - 1)), int(np.clip(y + r + 1, 1, p.H))
        sub = paper[y0:y1, x0:x1, :3][m[y0:y1, x0:x1]]
        if len(sub) == 0:
            sub = paper[int(np.clip(y, 0, p.H - 1)), int(np.clip(x, 0, p.W - 1)), :3][None]
        return tuple(int(round(v * 255)) for v in np.median(sub, 0))
    return m, colour


_DEPTH_CACHE: Dict[str, np.ndarray] = {}


def depth_map(p, shape, far: float = 60.0) -> Optional[np.ndarray]:
    """Camera distance (m) of every pixel of the scene kit at ``shape`` (H, W): its walls, floor, ceiling, furniture
    and far shapes; the sky and anything beyond ``far`` is ``far``. None without a scene."""
    rec = scene_rec(p)
    if rec is None:
        return None
    import hashlib
    import json
    from . import draw_pose as DP
    H, W = int(shape[0]), int(shape[1])
    cam = DP.camera_of(p)
    key = hashlib.sha1(json.dumps([rec, H, W, cam.horizon, cam.eye, cam.fov, cam.tilt, cam.x, cam.z], sort_keys=True,
                                  default=str).encode()).hexdigest()
    if key not in _DEPTH_CACHE:
        kit = build_kit(rec["kit"], dict(rec["opts"]))
        render(kit, cam.resized(W, H), W, H)
        _DEPTH_CACHE.clear()
        _DEPTH_CACHE[key] = np.minimum(kit.depth_out, far).astype(np.float32)
    return _DEPTH_CACHE[key].copy()
