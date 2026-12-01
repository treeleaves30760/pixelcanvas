"""3D layout for drawing without a reference: a perspective camera over a ground plane, anime-proportioned figures
posed by named presets and joint angles in degrees, scene blocks (boxes, stairs, cylinders, planes, railings) and
props held in a hand. Pure functions: numbers in, numbers out; nothing here touches the disk.

World space is metres: x to the picture's right, y up, z away from the viewer; the ground is y = 0. A figure's own
frame is x to HER right, y up, z forward (where she faces). ``-r`` / ``-l`` in joint names are the figure's own right
and left. Positive turn / side / roll / twist on the torso and head turn or lean toward her LEFT, which is the
picture's right while she faces the viewer, the same sense as ``--yaw`` (90 = facing the picture's right).

Joint angles (degrees; values replace the preset's):
  body: lean (+ forward), roll (+ toward her left), turn          pelvis / spine / chest: bend, side, twist
  neck / head: turn, nod (+ looks down; up = -nod), tilt (+ ear toward her left shoulder)
  arm-r/l: forward (swing to the front; 90 = pointing ahead, 180 = up), raise (out to the side; 90 = level, 180 = up),
           twist (+ turns the elbow's bend outward)
  elbow-r/l: bend 0-150   hand-r/l: bend, side, twist   leg-r/l: forward, raise, twist   knee-r/l: bend 0-160
  foot-r/l: point (+ toes down)
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .coords import UsageError

SET_EXAMPLE = 'pixelcanvas pose girl --set "arm-r: raise 120, forward 30; elbow-r: 90; spine: twist 20; knee-l: 100"'

# ============================================================================================ rotations


def rx(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def ry(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def yaw_frame(yaw: float) -> np.ndarray:
    """Columns: her right, up, forward in world space. yaw 0 faces the viewer, 90 the picture's right."""
    a = math.radians(yaw)
    fwd = np.array([math.sin(a), 0.0, -math.cos(a)])
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, fwd)
    return np.stack([right, up, fwd], 1)


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def rot_between(a, b) -> np.ndarray:
    """The smallest rotation taking direction a to direction b."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = unit(np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0]))
        return 2 * np.outer(p, p) - np.eye(3)
    k = v / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


# ============================================================================================ camera

class Camera:
    """A pinhole camera at eye height over the ground. ``horizon`` is where the horizon crosses the picture (0-1000
    from the top); ``tilt`` turns the camera up (+) or down, so verticals converge; without tilt the horizon is
    placed by shifting the lens and verticals stay vertical. ``fov`` spans the picture's longer side."""

    def __init__(self, W: int, H: int, horizon: float = 450.0, eye: float = 1.5, fov: float = 50.0,
                 tilt: float = 0.0, x: float = 0.0, z: float = 0.0):
        self.W, self.H = int(W), int(H)
        self.horizon, self.eye, self.fov, self.tilt = float(horizon), float(eye), float(fov), float(tilt)
        self.x, self.z = float(x), float(z)            # where the camera stands on the ground (a framed shot)
        self.placer: Optional["Camera"] = None         # a framed camera: the camera --at picture points refer to
        self.f = (max(W, H) / 2.0) / math.tan(math.radians(fov) / 2.0)
        t = math.radians(tilt)
        self.right = np.array([1.0, 0.0, 0.0])
        self.fwd = np.array([0.0, math.sin(t), math.cos(t)])
        self.up = np.array([0.0, math.cos(t), -math.sin(t)])
        self.C = np.array([self.x, self.eye, self.z])
        self.cx = W / 2.0
        self.cy = self.horizon * H / 1000.0 - self.f * math.tan(t)

    def resized(self, W: int, H: int) -> "Camera":
        c = Camera(W, H, self.horizon, self.eye, self.fov, self.tilt, self.x, self.z)
        if self.placer is not None:
            c.placer = self.placer.resized(W, H)
        return c

    def place_cam(self) -> "Camera":
        """The camera picture points given with --at (and x,y targets) are read in: the layout camera of a framed
        shot, else this one."""
        return self.placer if self.placer is not None else self

    def to_cam(self, P) -> np.ndarray:
        Q = np.asarray(P, float).reshape(-1, 3) - self.C
        return np.stack([Q @ self.right, Q @ self.up, Q @ self.fwd], 1)

    def project(self, P) -> Tuple[np.ndarray, np.ndarray]:
        """(N,2) pixels and (N,) depth (camera z, metres) of world points."""
        q = self.to_cam(P)
        z = np.maximum(q[:, 2], 1e-6)
        return np.stack([self.cx + self.f * q[:, 0] / z, self.cy - self.f * q[:, 1] / z], 1), q[:, 2]

    def project_units(self, P) -> np.ndarray:
        px, _ = self.project(P)
        return np.stack([px[:, 0] * 1000.0 / self.W, px[:, 1] * 1000.0 / self.H], 1)

    def rays(self, u, v) -> np.ndarray:
        """World directions through pixels (u, v), scaled so their camera-z component is 1 (t = depth)."""
        u = np.asarray(u, float)
        v = np.asarray(v, float)
        a = (u - self.cx) / self.f
        b = -(v - self.cy) / self.f
        return a[..., None] * self.right + b[..., None] * self.up + self.fwd

    def ground_point(self, x_u: float, y_u: float, height: float = 0.0) -> Optional[np.ndarray]:
        """The world point on the plane y = height seen at (x, y) in 0-1000 units; None above the horizon."""
        d = self.rays(np.array([x_u * self.W / 1000.0]), np.array([y_u * self.H / 1000.0]))[0]
        if abs(d[1]) < 1e-9:
            return None
        t = (height - self.eye) / d[1]
        if t <= 0.05:
            return None
        return self.C + t * d

    def point_at_depth(self, x_u: float, y_u: float, depth: float) -> np.ndarray:
        d = self.rays(np.array([x_u * self.W / 1000.0]), np.array([y_u * self.H / 1000.0]))[0]
        return self.C + max(depth, 0.1) * d

    def horizon_px(self) -> float:
        return self.horizon * self.H / 1000.0

    def person_table(self, height: float = 1.6, ys=None) -> List[Tuple[float, float, float]]:
        """(ground y in units, distance m, height of a ``height`` m person in units) at some ground positions."""
        out = []
        if ys is None:
            lo = self.horizon + 0.12 * (1000 - self.horizon)
            ys = [round(v / 10) * 10 for v in np.linspace(lo, 1000, 4)] if self.horizon < 960 else []
        for y in ys:
            g = self.ground_point(500, y)
            if g is None:
                continue
            top = self.project_units(g + [0, height, 0])[0]
            out.append((float(y), float(self.to_cam(g)[0, 2]), float(y - top[1])))
        return out


# ============================================================================================ joints and limits

LIMITS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "body": {"lean": (-100, 100), "roll": (-100, 100), "turn": (-180, 180)},
    "pelvis": {"bend": (-30, 60), "side": (-25, 25), "twist": (-40, 40)},
    "spine": {"bend": (-35, 70), "side": (-35, 35), "twist": (-50, 50)},
    "chest": {"bend": (-30, 45), "side": (-25, 25), "twist": (-35, 35)},
    "neck": {"turn": (-50, 50), "nod": (-45, 50), "tilt": (-30, 30)},
    "head": {"turn": (-60, 60), "nod": (-45, 50), "tilt": (-35, 35)},
    "arm": {"forward": (-60, 180), "raise": (-30, 180), "twist": (-90, 90)},
    "elbow": {"bend": (0, 150)},
    "hand": {"bend": (-70, 80), "side": (-25, 35), "twist": (-90, 90)},
    "leg": {"forward": (-45, 135), "raise": (-30, 90), "twist": (-45, 60)},
    "knee": {"bend": (0, 160)},
    "foot": {"point": (-30, 85)},
}
SIDED = ("arm", "elbow", "hand", "leg", "knee", "foot")
CENTRAL_SIGNED = {"body": ("roll", "turn"), "pelvis": ("side", "twist"), "spine": ("side", "twist"),
                  "chest": ("side", "twist"), "neck": ("turn", "tilt"), "head": ("turn", "tilt")}
JOINT_ALIAS = {"hips": "pelvis", "hip": "leg", "thigh": "leg", "upperleg": "leg", "shoulder": "arm", "upperarm": "arm",
               "forearm": "elbow", "lowerarm": "elbow", "wrist": "hand", "ankle": "foot", "waist": "spine",
               "torso": "spine", "back": "spine", "belly": "spine", "ribs": "chest", "root": "body", "whole": "body",
               "figure": "body", "shin": "knee", "lowerleg": "knee", "face": "head"}
DOF_ALIAS = {  # name -> (dof, sign) per joint kind; "*" for any kind that has the dof
    "*": {"fwd": ("forward", 1), "front": ("forward", 1), "back": ("forward", -1), "backward": ("forward", -1),
          "out": ("raise", 1), "abduct": ("raise", 1), "lift": ("raise", 1), "rotate": ("twist", 1),
          "bend": ("bend", 1), "flex": ("bend", 1), "lean": ("bend", 1), "pitch": ("bend", 1),
          "twist": ("twist", 1), "turn": ("twist", 1), "yaw": ("twist", 1), "side": ("side", 1),
          "roll": ("side", 1), "tilt": ("side", 1)},
    "head": {"turn": ("turn", 1), "twist": ("turn", 1), "yaw": ("turn", 1), "rotate": ("turn", 1),
             "nod": ("nod", 1), "down": ("nod", 1), "pitch": ("nod", -1), "up": ("nod", -1), "look-up": ("nod", -1),
             "tilt": ("tilt", 1), "roll": ("tilt", 1), "side": ("tilt", 1), "cock": ("tilt", 1),
             "bend": ("nod", 1)},
    "body": {"lean": ("lean", 1), "bend": ("lean", 1), "pitch": ("lean", 1), "forward": ("lean", 1),
             "back": ("lean", -1), "roll": ("roll", 1), "side": ("roll", 1), "tilt": ("roll", 1),
             "turn": ("turn", 1), "twist": ("turn", 1), "yaw": ("turn", 1)},
    "arm": {"up": ("raise", 1), "raise": ("raise", 1), "forward": ("forward", 1), "twist": ("twist", 1)},
    "leg": {"up": ("forward", 1), "raise": ("raise", 1), "forward": ("forward", 1), "kick": ("forward", 1)},
    "foot": {"point": ("point", 1), "flex": ("point", -1), "bend": ("point", 1), "up": ("point", -1),
             "down": ("point", 1)},
    "elbow": {"bend": ("bend", 1), "flex": ("bend", 1)},
    "knee": {"bend": ("bend", 1), "flex": ("bend", 1)},
}
DEFAULT_DOF = {"elbow": "bend", "knee": "bend", "foot": "point", "head": "turn", "neck": "turn", "spine": "bend",
               "chest": "bend", "pelvis": "bend", "body": "lean", "hand": "bend", "leg": "forward"}


def joint_key(name: str) -> str:
    """'arm-r', 'right arm', 'Arm_R', 'r-arm' -> 'arm-r'; 'waist' -> 'spine'."""
    s = re.sub(r"[\s_.]+", "-", str(name).strip().lower()).strip("-")
    toks = [t for t in s.split("-") if t]
    side = None
    rest = []
    for t in toks:
        if t in ("r", "right", "rt"):
            side = "r"
        elif t in ("l", "left", "lt"):
            side = "l"
        else:
            rest.append(t)
    base = "".join(rest)
    if side is None and len(base) > 1 and base[0] in "rl" and JOINT_ALIAS.get(base[1:], base[1:]) in SIDED:
        side, base = base[0], base[1:]
    base = JOINT_ALIAS.get(base, base)
    if base in ("neck",):
        base = "neck"
    if base not in LIMITS:
        names = ", ".join(k + ("-r/-l" if k in SIDED else "") for k in LIMITS)
        raise UsageError(f"unknown joint {name!r}; joints: {names}", SET_EXAMPLE)
    if base in SIDED:
        if side is None:
            raise UsageError(f"say which {base}: {base}-r (her right) or {base}-l (her left)", SET_EXAMPLE)
        return f"{base}-{side}"
    return base


def _base(key: str) -> str:
    return key.split("-")[0]


def dof_key(joint: str, word: str) -> Tuple[str, float]:
    base = _base(joint)
    kind = "head" if base in ("head", "neck") else base
    w = re.sub(r"[\s_]+", "-", word.strip().lower())
    table = dict(DOF_ALIAS["*"])
    table.update(DOF_ALIAS.get(kind, {}))
    dof, sg = table.get(w, (w, 1))
    if dof not in LIMITS[base]:
        raise UsageError(f"{joint} has no {word!r}; it takes: {', '.join(LIMITS[base])}",
                         f'pixelcanvas pose girl --set "{joint}: {next(iter(LIMITS[base]))} 30"')
    return dof, float(sg)


def parse_edits(text: str) -> Dict[str, Dict[str, float]]:
    """'arm-r: raise 120, forward 30; elbow-r: 90; head: turn -30' -> {'arm-r': {'raise': 120, 'forward': 30}, ...}"""
    out: Dict[str, Dict[str, float]] = {}
    num = r"[-+]?\d+(?:\.\d+)?"
    for seg in re.split(r"[;\n]+", str(text or "")):
        seg = seg.strip()
        if not seg:
            continue
        m = re.match(r"^([a-zA-Z][a-zA-Z_\- ]*?)\s*[:=]\s*(.*)$", seg) if re.match(r"^[a-zA-Z_\- ]+[:=]", seg) \
            else re.match(r"^([a-zA-Z][a-zA-Z_\- ]*?)\s+(.*)$", seg)
        if not m:
            raise UsageError(f"cannot read {seg!r}: write 'joint: angle name number, ...'", SET_EXAMPLE)
        jname, rest = m.group(1), m.group(2)
        jt = jname.strip().split()
        # 'arm r raise 30' (no colon): the joint is the leading words that name a joint
        if ":" not in seg and "=" not in seg and len(jt) > 1:
            for k in range(len(jt), 0, -1):
                try:
                    joint_key(" ".join(jt[:k]))
                    rest = " ".join(jt[k:]) + " " + rest
                    jname = " ".join(jt[:k])
                    break
                except UsageError:
                    continue
        key = joint_key(jname)
        base = _base(key)
        items = [x.strip() for x in re.split(r",", rest) if x.strip()]
        if not items:
            raise UsageError(f"no angle for {key}", SET_EXAMPLE)
        for it in items:
            mm = re.fullmatch(rf"({num})\s*(?:deg|°)?", it)
            if mm:
                dof = DEFAULT_DOF.get(base)
                if dof is None:
                    raise UsageError(f"say which way {key} moves: {', '.join(LIMITS[base])} (e.g. '{key}: raise "
                                     f"{mm.group(1)}')", SET_EXAMPLE)
                out.setdefault(key, {})[dof] = float(mm.group(1))
                continue
            mm = re.fullmatch(rf"([a-zA-Z][a-zA-Z\- ]*?)\s*[:=]?\s*({num})\s*(?:deg|°)?", it) or \
                re.fullmatch(rf"({num})\s*(?:deg|°)?\s*([a-zA-Z][a-zA-Z\- ]*)", it)
            if not mm:
                raise UsageError(f"cannot read {it!r} in {key}: write 'name number', e.g. 'raise 90'", SET_EXAMPLE)
            a, b = mm.group(1), mm.group(2)
            word, val = (a, b) if re.match(r"[a-zA-Z]", a) else (b, a)
            dof, sg = dof_key(key, word)
            out.setdefault(key, {})[dof] = sg * float(val)
    return out


def merge_edits(base: dict, more: dict) -> dict:
    out = {k: dict(v) for k, v in (base or {}).items()}
    for k, v in (more or {}).items():
        out.setdefault(k, {}).update(v)
    return out


def mirror_edits(E: dict) -> dict:
    out: Dict[str, Dict[str, float]] = {}
    for k, v in E.items():
        if "-" in k:
            b, s = k.split("-")
            out[f"{b}-{'l' if s == 'r' else 'r'}"] = dict(v)
        else:
            vv = dict(v)
            for dof in CENTRAL_SIGNED.get(k, ()):
                if dof in vv:
                    vv[dof] = -vv[dof]
            out[k] = vv
    return out


def clamp_edits(E: dict) -> Tuple[dict, List[str]]:
    out: Dict[str, Dict[str, float]] = {}
    notes = []
    for k, v in E.items():
        lim = LIMITS[_base(k)]
        for dof, val in v.items():
            lo, hi = lim[dof]
            c = float(min(max(val, lo), hi))
            if abs(c - val) > 1e-6:
                notes.append(f"{k} {dof} {val:g} -> {c:g} (limit {lo:g}..{hi:g})")
            out.setdefault(k, {})[dof] = c
    return out, notes


# ============================================================================================ presets
# Each preset: a few joint angles. rest: feet (the lowest point stands on the support), seat (the pelvis sits on
# the block given with --on), air (lifted off the ground by ``lift`` m). yaw: the facing used when --yaw is not
# given. plant: on a seat, the feet are moved to the floor below.

def _P(desc, edits, rest="feet", lift=0.0, yaw=None, plant=False):
    return {"desc": desc, "edits": edits, "rest": rest, "lift": lift, "yaw": yaw, "plant": plant}


PRESETS: Dict[str, dict] = {
    "stand": _P("standing, arms relaxed", {
        "arm-r": {"raise": 9}, "arm-l": {"raise": 9}, "elbow-r": {"bend": 12}, "elbow-l": {"bend": 12},
        "leg-r": {"raise": 3}, "leg-l": {"raise": 3}}, plant=True),
    "contrapposto": _P("weight on the right leg, hip up on that side, the left knee relaxed", {
        "pelvis": {"side": -9, "twist": 5}, "spine": {"side": 8}, "chest": {"side": 8, "twist": -6}, "head": {"tilt": 6},
        "leg-r": {"raise": 6}, "leg-l": {"raise": -4, "forward": 10}, "knee-l": {"bend": 20}, "foot-l": {"point": 12},
        "arm-r": {"raise": 12}, "arm-l": {"raise": 8, "forward": 8}, "elbow-r": {"bend": 15}, "elbow-l": {"bend": 25}}, plant=True),
    "walk": _P("mid-stride: right leg ahead, left arm ahead", {
        "body": {"lean": 3}, "pelvis": {"twist": 6}, "chest": {"twist": -6},
        "leg-r": {"forward": 28, "raise": 6}, "knee-r": {"bend": 8}, "leg-l": {"forward": -26, "raise": 6},
        "knee-l": {"bend": 45}, "foot-l": {"point": 30}, "arm-r": {"forward": -24, "raise": 26},
        "arm-l": {"forward": 26, "raise": 26}, "elbow-r": {"bend": 18}, "elbow-l": {"bend": 34}}),
    "run": _P("running: leaning forward, right knee up, left leg pushing off on its toes, arms pumping", {
        "body": {"lean": 21}, "pelvis": {"twist": 10}, "chest": {"twist": -12}, "head": {"nod": -18},
        "leg-r": {"forward": 100, "raise": 8}, "knee-r": {"bend": 128}, "foot-r": {"point": 25},
        "leg-l": {"forward": -14, "raise": 6}, "knee-l": {"bend": 8}, "foot-l": {"point": 50},
        "arm-l": {"forward": 45, "raise": 50}, "elbow-l": {"bend": 70},
        "arm-r": {"forward": -50, "raise": 32}, "elbow-r": {"bend": 90}}, yaw=35),
    "sprint": _P("flat-out sprint: deep forward lean, high knee, long push-off", {
        "body": {"lean": 20}, "pelvis": {"twist": 14}, "chest": {"twist": -16}, "head": {"nod": -20},
        "leg-r": {"forward": 95, "raise": 10}, "knee-r": {"bend": 120}, "foot-r": {"point": 30},
        "leg-l": {"forward": -2, "raise": 5}, "knee-l": {"bend": 24}, "foot-l": {"point": 40},
        "arm-l": {"forward": 55, "raise": 52}, "elbow-l": {"bend": 75},
        "arm-r": {"forward": -60, "raise": 34}, "elbow-r": {"bend": 95}}),
    "jump": _P("jumping for joy: in the air, arms up, one knee tucked", {
        "body": {"lean": -4}, "head": {"nod": -18, "tilt": 6}, "spine": {"bend": -14, "side": 6},
        "arm-r": {"raise": 135, "forward": 18}, "arm-l": {"raise": 122, "forward": 28},
        "elbow-r": {"bend": 25}, "elbow-l": {"bend": 38},
        "leg-r": {"forward": 62, "raise": 8}, "knee-r": {"bend": 95}, "foot-r": {"point": 35},
        # the other leg trailing down and back, the foot kicked up behind: its shin shows beside the skirt
        "leg-l": {"forward": -14, "raise": 22}, "knee-l": {"bend": 48}, "foot-l": {"point": 45}},
        rest="air", lift=0.35),
    "leap": _P("a long leap: legs split front and back in the air, arms out", {
        "body": {"lean": 14}, "head": {"nod": -12},
        "leg-r": {"forward": 80}, "knee-r": {"bend": 12}, "foot-r": {"point": 30},
        "leg-l": {"forward": -45}, "knee-l": {"bend": 30}, "foot-l": {"point": 40},
        "arm-r": {"raise": 100, "forward": -15}, "arm-l": {"raise": 95, "forward": 35},
        "elbow-r": {"bend": 15}, "elbow-l": {"bend": 20}}, rest="air", lift=0.5),
    "land": _P("landing from a jump: knees deep, leaning forward, arms out for balance", {
        "body": {"lean": 22}, "head": {"nod": -25, "tilt": 6}, "pelvis": {"side": 4},
        "leg-r": {"forward": 75, "raise": 12}, "leg-l": {"forward": 65, "raise": 12},
        "knee-r": {"bend": 115}, "knee-l": {"bend": 105}, "foot-r": {"point": -20}, "foot-l": {"point": -15},
        "arm-r": {"raise": 60, "forward": 35}, "arm-l": {"raise": 55, "forward": 20},
        "elbow-r": {"bend": 20}, "elbow-l": {"bend": 25}}, plant=True),
    "sit-chair": _P("sitting on a chair or bench, hands on the lap (--on <block>)", {
        "leg-r": {"forward": 90, "raise": 5}, "leg-l": {"forward": 88, "raise": 7}, "knee-r": {"bend": 90},
        "knee-l": {"bend": 85}, "spine": {"bend": 6}, "arm-r": {"forward": 28, "raise": 6},
        "arm-l": {"forward": 28, "raise": 6}, "elbow-r": {"bend": 55}, "elbow-l": {"bend": 55},
        "hand-r": {"bend": 15}, "hand-l": {"bend": 15}}, rest="seat", plant=True),
    "sit-ground": _P("sitting cross-legged on the ground", {
        "leg-r": {"forward": 70, "raise": 38, "twist": 50}, "leg-l": {"forward": 70, "raise": 38, "twist": 50},
        "knee-r": {"bend": 140}, "knee-l": {"bend": 140}, "spine": {"bend": 10, "side": 5}, "head": {"tilt": 7},
        "arm-r": {"forward": 30, "raise": 14}, "arm-l": {"forward": 38, "raise": 10},
        "elbow-r": {"bend": 30}, "elbow-l": {"bend": 44}}),
    "sit-stairs": _P("sitting on a step, feet on a lower step, elbows on the knees (--on <stairs>)", {
        "spine": {"bend": 22, "side": 4}, "head": {"nod": -10, "tilt": 7},
        "leg-r": {"forward": 68, "raise": 10}, "leg-l": {"forward": 64, "raise": 12},
        "knee-r": {"bend": 115}, "knee-l": {"bend": 110},
        "arm-r": {"forward": 45, "raise": 10}, "arm-l": {"forward": 52, "raise": 15},
        "elbow-r": {"bend": 75}, "elbow-l": {"bend": 68}}, rest="seat", plant=True),
    "kneel": _P("kneeling on the left knee, right foot planted ahead", {
        "leg-r": {"forward": 88, "raise": 6}, "knee-r": {"bend": 92},
        "leg-l": {"forward": -4, "raise": 4}, "knee-l": {"bend": 92}, "foot-l": {"point": 50},
        "spine": {"side": 5, "bend": 4}, "head": {"tilt": 7},
        "arm-r": {"forward": 30, "raise": 8}, "elbow-r": {"bend": 60}, "arm-l": {"raise": 10}, "elbow-l": {"bend": 20}}),
    "crouch": _P("crouching low on both feet, leaning forward", {
        "leg-r": {"forward": 105, "raise": 16}, "leg-l": {"forward": 100, "raise": 16},
        "knee-r": {"bend": 140}, "knee-l": {"bend": 140}, "foot-r": {"point": -25}, "foot-l": {"point": -25},
        "spine": {"bend": 35, "side": 4}, "head": {"nod": -25, "tilt": 6},
        "arm-r": {"forward": 45, "raise": 10}, "arm-l": {"forward": 52, "raise": 14},
        "elbow-r": {"bend": 60}, "elbow-l": {"bend": 48}}, plant=True),
    "lie-back": _P("lying on the back, one knee up (head toward the picture's left)", {
        "body": {"lean": -90}, "head": {"nod": -5},
        "arm-r": {"raise": 35}, "arm-l": {"raise": 25, "forward": 10}, "elbow-r": {"bend": 15}, "elbow-l": {"bend": 25},
        "leg-r": {"forward": 40}, "knee-r": {"bend": 80}, "leg-l": {"raise": 4}, "knee-l": {"bend": 5}}, yaw=90),
    "lie-side": _P("lying on the left side facing the viewer, head on the left arm", {
        "body": {"roll": 90}, "head": {"tilt": -20},
        "arm-l": {"raise": 165}, "elbow-l": {"bend": 120},
        "arm-r": {"forward": 15, "raise": 5}, "elbow-r": {"bend": 25},
        "leg-r": {"forward": 30}, "knee-r": {"bend": 50}, "leg-l": {"forward": 15}, "knee-l": {"bend": 35}}),
    "reach-up": _P("reaching up high with the right hand, on tiptoe", {
        "arm-r": {"raise": 168, "forward": 15}, "elbow-r": {"bend": 12}, "chest": {"side": -10}, "head": {"nod": -30},
        "arm-l": {"raise": 15}, "elbow-l": {"bend": 15}, "foot-r": {"point": 28}, "foot-l": {"point": 28}}),
    "reach-viewer": _P("reaching toward the viewer with the right hand, stepping in", {
        "body": {"lean": 10}, "chest": {"twist": 18}, "head": {"nod": -6},
        "arm-r": {"forward": 72, "raise": 36}, "elbow-r": {"bend": 15}, "hand-r": {"bend": -15},
        "arm-l": {"forward": -15, "raise": 22}, "elbow-l": {"bend": 25},
        "leg-r": {"forward": 18, "raise": 8}, "knee-r": {"bend": 25}, "leg-l": {"forward": -18, "raise": 8},
        "knee-l": {"bend": 10}, "foot-l": {"point": 25}}, yaw=25),
    "point": _P("pointing ahead to her right with a straight arm, looking there", {
        "arm-r": {"forward": 70, "raise": 40}, "elbow-r": {"bend": 12}, "chest": {"twist": -10}, "head": {"turn": -25},
        "arm-l": {"raise": 10, "forward": 8}, "elbow-l": {"bend": 22}, "leg-l": {"forward": 8}, "knee-l": {"bend": 14},
        "pelvis": {"side": -5}, "head": {"tilt": 5}}, plant=True),
    "wave": _P("waving with the right hand raised beside the head: elbow out below the shoulder, forearm up, the "
               "other arm loose", {
        "arm-r": {"raise": 50, "forward": 22, "twist": 70}, "elbow-r": {"bend": 122}, "hand-r": {"side": 14, "bend": -16},
        "head": {"tilt": 9}, "arm-l": {"raise": 12, "forward": 10}, "elbow-l": {"bend": 24}, "hand-l": {"bend": 10},
        "pelvis": {"side": 8, "twist": -5}, "spine": {"side": -10}, "chest": {"side": -6, "twist": 6},
        "leg-l": {"raise": 2}, "leg-r": {"forward": 13, "raise": -4}, "knee-r": {"bend": 26}, "foot-r": {"point": 14}},
        plant=True),
    "hold-front": _P("holding something in front of the chest with both hands", {
        "arm-r": {"forward": 38, "raise": 6, "twist": -38}, "arm-l": {"forward": 38, "raise": 6, "twist": -38},
        "elbow-r": {"bend": 72}, "elbow-l": {"bend": 72}, "head": {"nod": 8}}, plant=True),
    "hold-side": _P("holding something at the right side, forearm forward", {
        "arm-r": {"forward": 15, "raise": 14, "twist": 10}, "elbow-r": {"bend": 85},
        "arm-l": {"raise": 9}, "elbow-l": {"bend": 15}}, plant=True),
    "carry-shoulder": _P("carrying something over the right shoulder, hand at the shoulder", {
        "arm-r": {"raise": 35, "forward": 40, "twist": 30}, "elbow-r": {"bend": 140},
        "arm-l": {"raise": 9}, "elbow-l": {"bend": 15}, "chest": {"side": 4}}, plant=True),
    "umbrella": _P("holding an umbrella up by the right shoulder, the shaft beside the head (figure adds the umbrella)", {
        "arm-r": {"forward": 2, "raise": 30}, "elbow-r": {"bend": 118}, "head": {"nod": 4, "tilt": -6},
        "arm-l": {"raise": 9}, "elbow-l": {"bend": 15}}, plant=True),
    "fight-stance": _P("fighting stance: staggered bent legs, fists up guarding the face", {
        "spine": {"bend": 10}, "head": {"nod": 8, "tilt": -5}, "chest": {"twist": 10}, "pelvis": {"side": -4},
        "leg-r": {"forward": 28, "raise": 14}, "knee-r": {"bend": 30},
        "leg-l": {"forward": -20, "raise": 14}, "knee-l": {"bend": 28}, "foot-l": {"point": 15},
        "arm-r": {"forward": 55, "raise": 20, "twist": -30}, "elbow-r": {"bend": 115},
        "arm-l": {"forward": 40, "raise": 25, "twist": -30}, "elbow-l": {"bend": 120}}, yaw=-30, plant=True),
    "kick": _P("a high front kick with the right leg, torso leaning back to counter it, left fist guarding the chest, "
               "right arm thrown back", {
        "body": {"lean": -14}, "spine": {"bend": -8, "side": 12, "twist": 10}, "chest": {"twist": 16},
        "pelvis": {"side": -6, "twist": -10}, "head": {"nod": 6, "tilt": -6},
        "leg-r": {"forward": 100, "raise": 6}, "knee-r": {"bend": 15}, "foot-r": {"point": 20},
        "leg-l": {"raise": 4, "twist": -15}, "knee-l": {"bend": 10},
        "arm-r": {"forward": -35, "raise": 40}, "elbow-r": {"bend": 40},
        "arm-l": {"forward": 50, "raise": 40, "twist": -30}, "elbow-l": {"bend": 85}}, yaw=-35),
    "punch": _P("a straight right punch, left fist guarding the chin, front foot forward", {
        "body": {"lean": 8}, "chest": {"twist": 25},
        "arm-r": {"forward": 88, "raise": 6, "twist": -10}, "elbow-r": {"bend": 8},
        "arm-l": {"forward": 45, "raise": 22, "twist": -30}, "elbow-l": {"bend": 125},
        "leg-l": {"forward": 25, "raise": 20}, "knee-l": {"bend": 28},
        "leg-r": {"forward": -22, "raise": 20}, "knee-r": {"bend": 12}, "foot-r": {"point": 20}}, yaw=-40, plant=True),
    "swing": _P("swinging a sword with both hands in a lunge (prop sword --hand both)", {
        "body": {"lean": 14}, "chest": {"twist": 20}, "spine": {"bend": 6},
        "arm-r": {"forward": 70, "raise": 25, "twist": -25}, "elbow-r": {"bend": 25},
        "arm-l": {"forward": 70, "raise": 36, "twist": -35}, "elbow-l": {"bend": 35},
        "leg-l": {"forward": 60, "raise": 18}, "knee-l": {"bend": 75},
        "leg-r": {"forward": -30, "raise": 22}, "knee-r": {"bend": 8}, "foot-r": {"point": 30}}, yaw=-55, plant=True),
    "dance-twirl": _P("twirling on the right toes, left foot at the right knee, arms open", {
        "foot-r": {"point": 35}, "leg-l": {"forward": 75, "raise": 42, "twist": 30}, "knee-l": {"bend": 120},
        "arm-r": {"raise": 150, "forward": 25}, "elbow-r": {"bend": 35},
        "arm-l": {"raise": 100, "forward": -10}, "elbow-l": {"bend": 40}, "hand-l": {"bend": -20},
        "pelvis": {"twist": 18, "side": -6}, "spine": {"side": 6, "bend": -6}, "chest": {"twist": -24, "side": 8},
        "head": {"tilt": 14, "turn": 20}}),
    "look-back": _P("walking away and looking back over the shoulder at the viewer", {
        "pelvis": {"twist": -6, "side": -5}, "spine": {"twist": -6, "side": 6}, "chest": {"twist": -10, "side": 4},
        "neck": {"turn": -46, "tilt": 6}, "head": {"turn": -44, "tilt": 8, "nod": -4},
        "leg-r": {"forward": 16}, "knee-r": {"bend": 10}, "leg-l": {"forward": -14}, "knee-l": {"bend": 26},
        "foot-l": {"point": 28}, "arm-r": {"raise": 12, "forward": -14}, "arm-l": {"raise": 10, "forward": 18},
        "elbow-r": {"bend": 18}, "elbow-l": {"bend": 30}, "hand-l": {"bend": 10}}, yaw=160),
    "lean-wall": _P("leaning back against a wall, arms crossed, left leg crossed in front", {
        "body": {"lean": -8}, "head": {"turn": 15, "tilt": 6},
        "arm-r": {"forward": 42, "raise": -6, "twist": -55}, "elbow-r": {"bend": 120},
        "arm-l": {"forward": 48, "raise": -6, "twist": -55}, "elbow-l": {"bend": 115},
        "leg-r": {"forward": 6}, "leg-l": {"forward": 10, "raise": -14, "twist": 20}, "knee-l": {"bend": 25},
        "foot-l": {"point": 30}}, plant=True),
    "lean-railing": _P("leaning forward on a railing on both forearms, one foot resting on its toes", {
        "body": {"lean": 22}, "head": {"nod": -12, "tilt": 7}, "pelvis": {"side": -5},
        "arm-r": {"forward": 18, "raise": 10, "twist": -30}, "elbow-r": {"bend": 70},
        "arm-l": {"forward": 18, "raise": 10, "twist": -30}, "elbow-l": {"bend": 70},
        "leg-l": {"forward": -8}, "knee-l": {"bend": 30}, "foot-l": {"point": 40}}),
    "hug-knees": _P("sitting on the ground hugging the knees to the chest", {
        "leg-r": {"forward": 130, "raise": 8}, "leg-l": {"forward": 130, "raise": 8},
        "knee-r": {"bend": 125}, "knee-l": {"bend": 125}, "spine": {"bend": 28}, "head": {"nod": 18},
        "arm-r": {"forward": 70, "raise": 6, "twist": -40}, "arm-l": {"forward": 70, "raise": 6, "twist": -40},
        "elbow-r": {"bend": 75}, "elbow-l": {"bend": 75}}, rest="floor"),
    "stretch": _P("stretching both arms straight up, on tiptoe, arching back", {
        "arm-r": {"raise": 170, "forward": 8}, "arm-l": {"raise": 162, "forward": 14},
        "elbow-r": {"bend": 10}, "elbow-l": {"bend": 18}, "spine": {"bend": -14, "side": 5}, "head": {"nod": -18, "tilt": 6},
        "foot-r": {"point": 25}, "foot-l": {"point": 25}}),
    "peace-sign": _P("a peace sign beside the face with the right hand, head tilted", {
        "arm-r": {"raise": 30, "forward": 55, "twist": 25}, "elbow-r": {"bend": 130}, "head": {"tilt": 12},
        "pelvis": {"side": -5}, "arm-l": {"raise": 10}, "elbow-l": {"bend": 20},
        "leg-l": {"forward": 10, "raise": -5}, "knee-l": {"bend": 18}}, plant=True),
    "walk-together": _P("walking side by side, the left hand reaching out to a partner's hand (partner: --mirror)", {
        "body": {"lean": 3}, "pelvis": {"twist": 6}, "chest": {"twist": -6},
        "leg-r": {"forward": 28, "raise": 6}, "knee-r": {"bend": 8}, "leg-l": {"forward": -26, "raise": 6},
        "knee-l": {"bend": 45}, "foot-l": {"point": 30}, "arm-r": {"forward": -20, "raise": 18}, "elbow-r": {"bend": 18},
        "arm-l": {"raise": 28, "forward": 12}, "elbow-l": {"bend": 12}, "head": {"turn": 12}}),
}


def _X(desc, edits, reach=None, hands=None, dynamic=False, contact=None, prop=None, **kw):
    """A preset with hand anchors (``reach``: side -> anchor word, solved by IK after the figure is placed), default
    hand shapes, ``dynamic`` (moving: the centre of mass may lead the support), a ``contact`` part for --on and the
    ``prop`` (kind, hand) the pose holds (``figure`` adds it)."""
    p = _P(desc, edits, **kw)
    p.update({"reach": reach or {}, "hands": hands or {}, "dynamic": dynamic, "contact": contact, "prop": prop})
    return p


_STAG = {"leg-r": {"forward": 2, "raise": 2}, "knee-r": {"bend": 5}, "leg-l": {"forward": 14, "raise": -4},
         "knee-l": {"bend": 28}, "foot-l": {"point": 14}}          # weight on the right leg, the left one relaxed
_SEIZA = {"leg-r": {"forward": 82, "raise": 5}, "leg-l": {"forward": 82, "raise": 5}, "knee-r": {"bend": 160},
          "knee-l": {"bend": 160}, "foot-r": {"point": 82}, "foot-l": {"point": 82}}
_CROUCH = {"leg-r": {"forward": 105, "raise": 16}, "leg-l": {"forward": 100, "raise": 16}, "knee-r": {"bend": 140},
           "knee-l": {"bend": 140}, "foot-r": {"point": -25}, "foot-l": {"point": -25}}

PRESETS.update({
    "run-toward": _X("running toward the viewer: chest leading, near knee coming at the viewer, arms pumping close "
                     "to the body, one fist forward, one back", {
        "body": {"lean": 14}, "pelvis": {"twist": 14}, "chest": {"twist": -18}, "head": {"nod": -12, "tilt": 5},
        "leg-r": {"forward": 95, "raise": 6}, "knee-r": {"bend": 105}, "foot-r": {"point": 25},
        "leg-l": {"forward": -25, "raise": 4}, "knee-l": {"bend": 45}, "foot-l": {"point": 45},
        "arm-l": {"forward": 62, "raise": 16, "twist": -10}, "elbow-l": {"bend": 92},
        "arm-r": {"forward": -48, "raise": 20}, "elbow-r": {"bend": 88}}, yaw=22, dynamic=True,
        hands={"r": "fist", "l": "fist"}),
    "run-cover": _X("running with both hands held over the head (a bag, a jacket against the rain), leaning "
                    "forward, elbows out (a bag prop comes with it in figure)", {
        "body": {"lean": 24}, "pelvis": {"twist": 12}, "chest": {"twist": -10}, "spine": {"bend": 8},
        "head": {"nod": -8, "tilt": 5},
        "leg-r": {"forward": 68, "raise": 6}, "knee-r": {"bend": 82}, "foot-r": {"point": 15},
        "leg-l": {"forward": -34, "raise": 5}, "knee-l": {"bend": 52}, "foot-l": {"point": 55}},
        reach={"r": "above-head", "l": "above-head"}, yaw=35, dynamic=True, hands={"r": "lift", "l": "lift"},
        prop=("bag", "both")),
    "sprint-side": _X("flat-out sprint seen side-on (the sprint preset in profile)",
                      dict(PRESETS["sprint"]["edits"]), yaw=90, dynamic=True, hands={"r": "fist", "l": "fist"}),
    "float": _X("floating / hovering: hanging relaxed, arms a little away from the body, knees soft, toes down", {
        "body": {"lean": -4}, "spine": {"bend": -5, "side": 4}, "head": {"tilt": 8, "nod": 4},
        "arm-r": {"raise": 26, "forward": 14}, "elbow-r": {"bend": 32}, "hand-r": {"bend": -15},
        "arm-l": {"raise": 20, "forward": 24}, "elbow-l": {"bend": 45}, "hand-l": {"bend": -10},
        "leg-r": {"forward": 10, "raise": 5}, "knee-r": {"bend": 22}, "foot-r": {"point": 65},
        "leg-l": {"forward": -4, "raise": 9}, "knee-l": {"bend": 48}, "foot-l": {"point": 70}},
        rest="air", lift=0.5, dynamic=True, hands={"r": "open", "l": "open"}),
    "jump-toward": _X("leaping toward the viewer: arms flung up and out, back arched, legs kicked back", {
        "body": {"lean": 10}, "spine": {"bend": -16}, "head": {"nod": -16, "tilt": -6},
        "arm-r": {"raise": 128, "forward": 30}, "elbow-r": {"bend": 20},
        "arm-l": {"raise": 112, "forward": 42}, "elbow-l": {"bend": 35},
        "leg-r": {"forward": 30, "raise": 8}, "knee-r": {"bend": 100}, "foot-r": {"point": 40},
        "leg-l": {"forward": -18, "raise": 6}, "knee-l": {"bend": 125}, "foot-l": {"point": 45}},
        rest="air", lift=0.45, yaw=15, dynamic=True, hands={"r": "open", "l": "open"}),
    "jump-strike": _X("leaping with a weapon raised overhead in both hands, about to strike down (prop --hand both)", {
        "body": {"lean": 8}, "spine": {"bend": -16}, "chest": {"twist": 12}, "head": {"nod": 6},
        "leg-r": {"forward": 80, "raise": 6}, "knee-r": {"bend": 95}, "foot-r": {"point": 30},
        "leg-l": {"forward": -28, "raise": 4}, "knee-l": {"bend": 80}, "foot-l": {"point": 45}},
        reach={"r": "overhead", "l": "overhead"}, rest="air", lift=0.5, yaw=-25, dynamic=True,
        hands={"r": "grip", "l": "grip"}),
    "jump-tuck": _X("a tuck jump: both knees pulled high, arms thrown out and up", {
        "body": {"lean": 6}, "head": {"nod": -10}, "spine": {"bend": 8},
        "leg-r": {"forward": 105, "raise": 10}, "knee-r": {"bend": 130}, "foot-r": {"point": 35},
        "leg-l": {"forward": 68, "raise": 14}, "knee-l": {"bend": 95}, "foot-l": {"point": 40},
        "arm-r": {"raise": 120, "forward": 10}, "elbow-r": {"bend": 25},
        "arm-l": {"raise": 100, "forward": 35}, "elbow-l": {"bend": 40}}, rest="air", lift=0.55, dynamic=True),
    "fall": _X("falling backward: body tipped back, arms flung up, legs trailing above", {
        "body": {"lean": -38}, "spine": {"bend": -10}, "head": {"nod": 22, "tilt": 8},
        "arm-r": {"raise": 140, "forward": -10}, "elbow-r": {"bend": 30},
        "arm-l": {"raise": 105, "forward": 35}, "elbow-l": {"bend": 55},
        "leg-r": {"forward": 55, "raise": 6}, "knee-r": {"bend": 65}, "foot-r": {"point": 20},
        "leg-l": {"forward": 22, "raise": 10}, "knee-l": {"bend": 25}, "foot-l": {"point": 40}},
        rest="air", lift=0.6, dynamic=True, hands={"r": "open", "l": "open"}),
    "sit-ledge": _X("sitting on a ledge or wall, legs hanging over the edge, one swinging forward, leaning in a "
                    "little; the right hand on the ledge beside the hip, the left in the lap (--on <block>)", {
        "spine": {"bend": 8, "side": 6}, "chest": {"side": 3}, "pelvis": {"side": -3}, "head": {"tilt": 10, "nod": -4},
        "leg-r": {"forward": 92, "raise": 1}, "knee-r": {"bend": 58}, "foot-r": {"point": 34},
        "leg-l": {"forward": 84, "raise": 3}, "knee-l": {"bend": 102}, "foot-l": {"point": 40}},
        reach={"r": "seat", "l": "thigh"}, rest="seat", hands={"r": "ledge", "l": "drape"}),
    "sit-bench": _X("sitting on a bench leaning back a little, hands on the seat beside her, one foot forward "
                    "(--on <block>)", {
        "spine": {"bend": 2, "side": 4}, "head": {"tilt": 7, "nod": -4},
        "leg-r": {"forward": 94, "raise": 6}, "knee-r": {"bend": 86}, "foot-r": {"point": 10},
        "leg-l": {"forward": 96, "raise": 4}, "knee-l": {"bend": 105}}, reach={"r": "seat", "l": "seat"},
        rest="seat", plant=True),
    "sit-floor": _X("sitting on the floor, legs folded to one side, leaning her weight on the right hand", {
        "body": {"roll": -14}, "spine": {"side": 12, "bend": 4}, "chest": {"side": 6}, "head": {"tilt": 10, "turn": -8},
        "leg-r": {"forward": 95, "raise": 14, "twist": -45}, "knee-r": {"bend": 130}, "foot-r": {"point": 50},
        "leg-l": {"forward": 92, "raise": -6, "twist": -45}, "knee-l": {"bend": 140}, "foot-l": {"point": 50},
        "arm-l": {"forward": 35, "raise": 8}, "elbow-l": {"bend": 45}}, reach={"r": "floor"}, rest="floor"),
    "seiza": _X("kneeling sitting back on the heels (seiza), hands on the thighs, back straight",
                dict(_SEIZA, **{"spine": {"bend": -3, "side": 4}, "head": {"nod": 6, "tilt": 7}}),
                reach={"r": "thigh", "l": "thigh"}),
    "sit-look-back": _X("sitting sideways, the upper body twisted back over her right shoulder to look at the viewer "
                        "(--on <block>)", {
        "spine": {"twist": -26, "side": -6}, "chest": {"twist": -16}, "neck": {"turn": -12}, "head": {"turn": -16, "tilt": -8},
        "leg-r": {"forward": 94, "raise": 6}, "knee-r": {"bend": 95},
        "leg-l": {"forward": 92, "raise": 4}, "knee-l": {"bend": 88}, "foot-l": {"point": 15},
        "arm-l": {"forward": 40, "raise": 6}, "elbow-l": {"bend": 70}}, reach={"r": "seat-behind"},
        rest="seat", plant=True, yaw=70),
    "sit-desk": _X("sitting at a desk leaning forward, cheek in the left hand, right forearm on the desk "
                   "(--on <chair>)", {
        "spine": {"bend": 22, "side": -6}, "head": {"tilt": -14, "nod": 4},
        "leg-r": {"forward": 88, "raise": 6}, "knee-r": {"bend": 90}, "leg-l": {"forward": 90, "raise": 4},
        "knee-l": {"bend": 100}, "arm-r": {"forward": 55, "raise": 12, "twist": -30}, "elbow-r": {"bend": 100}},
        reach={"l": "cheek"}, rest="seat", plant=True),
    "sit-stretch": _X("sitting up with legs out (on a bed or the floor), both arms stretched overhead, yawning", {
        "spine": {"bend": -8, "side": 6}, "head": {"nod": -22, "tilt": 8},
        "arm-r": {"raise": 165, "forward": 12}, "elbow-r": {"bend": 15},
        "arm-l": {"raise": 150, "forward": 22}, "elbow-l": {"bend": 35},
        "leg-r": {"forward": 92, "raise": 6}, "knee-r": {"bend": 8}, "foot-r": {"point": 25},
        "leg-l": {"forward": 125, "raise": 14}, "knee-l": {"bend": 125}}, rest="floor"),
    "kneel-up": _X("kneeling upright on both knees, thighs apart, hands resting on the thighs", {
        "leg-r": {"forward": 12, "raise": 10}, "leg-l": {"forward": 14, "raise": 10},
        "knee-r": {"bend": 102}, "knee-l": {"bend": 100}, "foot-r": {"point": 80}, "foot-l": {"point": 80},
        "pelvis": {"side": -4}, "spine": {"side": 5, "bend": -4}, "head": {"tilt": 6}},
        reach={"r": "thigh", "l": "thigh"}),
    "kneel-slump": _X("kneeling sitting back on the heels, slumped forward, head bowed, hands on the ground ahead",
                      dict(_SEIZA, **{"spine": {"bend": 40, "side": 4}, "chest": {"bend": 12}, "head": {"nod": 30, "tilt": 6}}),
                      reach={"r": "floor-front", "l": "floor-front"}),
    "squat": _X("squatting low, knees drawn up, chin resting on both hands",
                dict(_CROUCH, **{"spine": {"bend": 24, "side": 5}, "head": {"tilt": 8, "nod": -6},
                                 "leg-l": {"forward": 96, "raise": 22}, "knee-l": {"bend": 132}}),
                reach={"r": "chin", "l": "chin"}, plant=True),
    "crouch-ready": _X("crouching low on one hand, the other leg back, ready to spring", {
        "body": {"lean": 30}, "spine": {"bend": 28}, "head": {"nod": -40},
        "leg-r": {"forward": 110, "raise": 14}, "knee-r": {"bend": 135}, "foot-r": {"point": -20},
        "leg-l": {"forward": 20, "raise": 14}, "knee-l": {"bend": 110}, "foot-l": {"point": 50},
        "arm-r": {"forward": -20, "raise": 35}, "elbow-r": {"bend": 40}}, reach={"l": "floor-front"},
        yaw=-30, dynamic=True, hands={"l": "open", "r": "fist"}),
    "lie-front": _X("lying on the front propped on the elbows, chin on the hands, feet kicked up", {
        "body": {"lean": 88}, "spine": {"bend": -28}, "chest": {"bend": -12}, "head": {"nod": -25, "tilt": 8},
        "arm-r": {"forward": 75, "raise": 14}, "elbow-r": {"bend": 120},
        "arm-l": {"forward": 70, "raise": 18}, "elbow-l": {"bend": 125},
        "leg-r": {"forward": -4}, "knee-r": {"bend": 70}, "foot-r": {"point": 30},
        "leg-l": {"forward": -2, "raise": 6}, "knee-l": {"bend": 25}, "foot-l": {"point": 40}}, yaw=-90),
    "swim": _X("swimming on the front, arms reaching forward, legs kicking", {
        "body": {"lean": 85}, "spine": {"bend": -10}, "head": {"nod": -30},
        "arm-r": {"forward": 165, "raise": 10}, "elbow-r": {"bend": 15},
        "arm-l": {"forward": 140, "raise": 15}, "elbow-l": {"bend": 35},
        "leg-r": {"forward": -8}, "knee-r": {"bend": 20}, "foot-r": {"point": 50},
        "leg-l": {"forward": 8, "raise": 4}, "knee-l": {"bend": 10}, "foot-l": {"point": 50}},
        rest="air", lift=0.3, yaw=-90, dynamic=True),
    "lean-forward": _X("leaning forward from the waist toward the viewer, hands clasped behind the back, looking up", {
        "pelvis": {"bend": 12}, "spine": {"bend": 30, "side": 5}, "head": {"nod": -32, "tilt": 10},
        "leg-r": {"forward": -4, "raise": 4}, "leg-l": {"forward": -14, "raise": 2}, "knee-l": {"bend": 14},
        "foot-l": {"point": 18}}, reach={"r": "behind", "l": "behind"}, plant=True),
    "lean-elbow": _X("leaning sideways on the left elbow (on a fridge, a shelf, a wall), right hand on the hip, "
                     "legs crossed (--on <block>)", {
        "body": {"roll": 8}, "pelvis": {"side": 8}, "spine": {"side": -6}, "head": {"tilt": -8, "turn": 6},
        "arm-l": {"raise": 70, "forward": 15, "twist": 40}, "elbow-l": {"bend": 105},
        "leg-r": {"forward": 8, "raise": -12, "twist": 10}, "knee-r": {"bend": 12}, "foot-r": {"point": 25},
        "leg-l": {"raise": 6}}, reach={"r": "hip"}, dynamic=True, contact="elbow-l"),
    "hands-on-hips": _X("hands on the hips, elbows out, chest proud, weight on one leg", dict(_STAG, **{
        "pelvis": {"side": -7}, "spine": {"bend": -6, "side": 6}, "head": {"tilt": -6, "nod": -6}}),
        reach={"r": "hip", "l": "hip"}, plant=True, hands={"r": "fist", "l": "fist"}),
    "arms-crossed": _X("arms crossed over the chest, weight on one leg, head tilted", dict(_STAG, **{
        "pelvis": {"side": -6}, "spine": {"side": 5, "bend": -3}, "head": {"tilt": 7, "turn": 10}}),
        reach={"r": "cross", "l": "cross"}, plant=True, hands={"r": "wrap", "l": "fist"}),
    "hands-behind": _X("hands clasped behind the back, leaning in a little, head tilted", dict(_STAG, **{
        "body": {"lean": 4}, "pelvis": {"side": -5}, "spine": {"side": 5, "bend": 4}, "head": {"tilt": 12}}),
        reach={"r": "behind", "l": "behind"}, plant=True),
    "hand-to-face": _X("right hand to the cheek, the left arm across the waist, head tilted into the hand",
                       dict(_STAG, **{"pelvis": {"side": -5}, "spine": {"side": 4}, "head": {"tilt": -12, "nod": 6}}),
                       reach={"r": "cheek", "l": "waist"}, plant=True, hands={"r": "open"}),
    "hand-to-hair": _X("tucking her hair behind the ear with the right hand, elbow up, head tilted", dict(_STAG, **{
        "pelvis": {"side": -6}, "spine": {"side": 6}, "head": {"tilt": -10, "turn": 8}}),
        reach={"r": "ear"}, plant=True),
    "think": _X("thinking: right hand at the chin, left arm across the waist holding the right elbow", dict(_STAG, **{
        "spine": {"bend": 4, "side": 4}, "head": {"tilt": 8, "nod": 6, "turn": -10}}),
        reach={"r": "chin", "l": "elbow"}, plant=True),
    "cheer": _X("cheering: right fist punched high, left arm bent tight, one heel kicked up, head back", {
        "body": {"lean": -3}, "spine": {"bend": -10, "side": -6}, "head": {"nod": -16, "tilt": -6},
        "arm-r": {"raise": 158, "forward": 25}, "elbow-r": {"bend": 15},
        "arm-l": {"raise": 25, "forward": 15, "twist": -20}, "elbow-l": {"bend": 115},
        "leg-r": {"raise": 6}, "leg-l": {"forward": -10, "raise": 2}, "knee-l": {"bend": 70}, "foot-l": {"point": 40}},
        hands={"r": "fist", "l": "fist"}, dynamic=True),
    "dance-step": _X("a dance step: arms swept to one side, hips swung the other way, one foot crossing over", {
        "pelvis": {"side": -10, "twist": 12}, "spine": {"side": 12, "twist": -14}, "chest": {"twist": -10},
        "head": {"tilt": 10, "turn": 18},
        "arm-r": {"raise": 110, "forward": 30}, "elbow-r": {"bend": 30},
        "arm-l": {"raise": 60, "forward": 55}, "elbow-l": {"bend": 70},
        "leg-r": {"raise": 8}, "knee-r": {"bend": 10},
        "leg-l": {"forward": 26, "raise": -6}, "knee-l": {"bend": 34}, "foot-l": {"point": 40}},
        dynamic=True, hands={"r": "open", "l": "open"}),
    "sword-high": _X("high guard: a sword held overhead in both hands, front foot forward, glaring", {
        "chest": {"twist": 14}, "spine": {"bend": -6}, "head": {"nod": 6, "turn": -12}, "pelvis": {"side": -4},
        "leg-l": {"forward": 30, "raise": 12}, "knee-l": {"bend": 30},
        "leg-r": {"forward": -22, "raise": 10}, "knee-r": {"bend": 15}, "foot-r": {"point": 20}},
        reach={"r": "overhead", "l": "overhead"}, yaw=-35, plant=True, hands={"r": "grip", "l": "grip"}),
    "sword-ready": _X("middle guard: a sword held forward at the waist in both hands, knees bent, weight low", {
        "spine": {"bend": 8, "side": -4}, "head": {"nod": 4, "tilt": -5}, "chest": {"twist": 8},
        "leg-l": {"forward": 32, "raise": 12}, "knee-l": {"bend": 38},
        "leg-r": {"forward": -24, "raise": 10}, "knee-r": {"bend": 22}, "foot-r": {"point": 22}},
        reach={"r": "front", "l": "front"}, yaw=-35, plant=True, hands={"r": "grip", "l": "grip"}),
    "aim": _X("aiming a rifle or bow: left arm forward along the barrel, right hand at the cheek, head down on it", {
        "chest": {"twist": 20}, "spine": {"bend": 6}, "head": {"tilt": -10, "nod": 8, "turn": 15}, "pelvis": {"side": -4},
        "arm-l": {"forward": 85, "raise": 10, "twist": -10}, "elbow-l": {"bend": 25},
        "leg-l": {"forward": 18, "raise": 12}, "knee-l": {"bend": 25},
        "leg-r": {"forward": -10, "raise": 12}, "knee-r": {"bend": 10}}, reach={"r": "cheek"},
        yaw=-60, plant=True, hands={"r": "grip", "l": "grip"}),
    "bow": _X("a polite bow from the waist, hands together in front of the thighs", {
        "pelvis": {"bend": 18}, "spine": {"bend": 30}, "head": {"nod": 12},
        "leg-r": {"forward": -6}, "leg-l": {"forward": -6}}, reach={"r": "front-low", "l": "front-low"},
        plant=True, hands={"r": "open", "l": "open"}),
    "carry": _X("carrying something in both arms in front (a box, a plush), leaning back to take the weight",
                {"body": {"lean": -4}, "spine": {"bend": -8}, "head": {"nod": 6, "tilt": 6}},
        reach={"r": "chest", "l": "chest"}, plant=True),
    "offer": _X("holding out an open palm toward the viewer, leaning in, the other hand at the chest", {
        "body": {"lean": 8}, "chest": {"twist": 16}, "head": {"tilt": 10, "nod": -4},
        "arm-r": {"forward": 66, "raise": 42}, "elbow-r": {"bend": 18}, "hand-r": {"bend": -40, "twist": 60},
        "leg-r": {"forward": 16, "raise": 8}, "knee-r": {"bend": 18}, "leg-l": {"forward": -14, "raise": 8},
        "knee-l": {"bend": 12}, "foot-l": {"point": 22}}, reach={"l": "chest"}, hands={"r": "open"}, dynamic=True, yaw=30),
    "stance-wide": _X("a wide confident stance, a long weapon across the shoulders, wrists hooked over it", {
        "body": {"lean": 6}, "pelvis": {"side": -4}, "spine": {"side": 4}, "head": {"tilt": 8, "nod": -10},
        "leg-r": {"raise": 18, "forward": 6}, "knee-r": {"bend": 12}, "leg-l": {"raise": 16, "forward": -4},
        "knee-l": {"bend": 6}, "arm-r": {"raise": 100, "forward": -15, "twist": 70}, "elbow-r": {"bend": 110},
        "arm-l": {"raise": 95, "forward": -10, "twist": 70}, "elbow-l": {"bend": 120}}, plant=True),
    "ride": _X("riding a bicycle: seated, leaning forward, hands forward on the handlebars, one pedal down "
               "(--on <seat block>)", {
        "body": {"lean": 22}, "head": {"nod": -22},
        "arm-r": {"forward": 62, "raise": 10}, "elbow-r": {"bend": 25},
        "arm-l": {"forward": 60, "raise": 12}, "elbow-l": {"bend": 28},
        "leg-r": {"forward": 85, "raise": 6}, "knee-r": {"bend": 110}, "foot-r": {"point": 10},
        "leg-l": {"forward": 40, "raise": 6}, "knee-l": {"bend": 45}, "foot-l": {"point": 20}},
        rest="seat", hands={"r": "grip", "l": "grip"}),
})
for _k in ("run", "sprint", "walk", "walk-together", "jump", "leap", "kick", "punch", "swing", "dance-twirl",
           "look-back", "lean-wall", "lean-railing", "reach-viewer", "reach-up", "land"):
    PRESETS[_k]["dynamic"] = True
PRESETS["lean-wall"]["contact"] = "back"
PRESETS["lean-railing"]["contact"] = "forearms"
PRESETS["umbrella"]["prop"] = ("umbrella", "r")
# hand shapes chosen for a clear silhouette at full-shot size (hand2d turns each toward the viewer)
for _k, _h in (("wave", {"r": "spread", "l": "relaxed"}), ("jump", {"r": "open", "l": "open"}),
               ("kick", {"r": "fist", "l": "fist"}), ("umbrella", {"r": "grip", "l": "relaxed"})):
    PRESETS[_k]["hands"] = _h
PRESETS["read"] = _X("reading a book held open in both hands at the chest, head bowed over it", {
    "arm-r": {"forward": 28, "raise": 12, "twist": -40}, "arm-l": {"forward": 28, "raise": 12, "twist": -40},
    "elbow-r": {"bend": 80}, "elbow-l": {"bend": 80}, "head": {"nod": 24, "tilt": 6}, "neck": {"nod": 6},
    "pelvis": {"side": -4}, "leg-l": {"forward": 8, "raise": -3}, "knee-l": {"bend": 14}}, plant=True)
# the things a pose holds by default (prop <who>-<kind> --kind <kind> --hand <hand>); --prop none drops them
PRESET_PROPS = {"sword-ready": ("sword", "both"), "sword-high": ("sword", "both"), "swing": ("sword", "both"),
                "jump-strike": ("sword", "both"), "stance-wide": ("stick", "both"), "aim": ("bow", "l"),
                "carry": ("box", "both"), "carry-shoulder": ("bag", "r"), "hold-side": ("bag", "r"),
                "hold-front": ("book", "both"), "read": ("book", "both")}
for _k, _pr in PRESET_PROPS.items():
    if not PRESETS[_k].get("prop"):
        PRESETS[_k]["prop"] = _pr
# what a pose needs under or against it when no --on is given: (block kind, size w,d,h, kit anchor kinds that do)
PRESET_SUPPORT = {"lean-railing": ("railing", (2.6, 0.06, 1.0), ("railing",)),
                  "lean-wall": ("box", (3.0, 0.3, 2.2), ("wall", "box")),
                  "lean-elbow": ("box", (0.7, 0.6, 1.25), ("box",)),
                  "sit-chair": ("chair", (0.45, 0.45, 0.45), ("chair", "bench")),
                  "sit-bench": ("bench", (1.5, 0.45, 0.45), ("bench", "chair")),
                  "sit-look-back": ("bench", (1.5, 0.45, 0.45), ("bench", "chair")),
                  "sit-desk": ("chair", (0.45, 0.45, 0.45), ("chair",)),
                  "sit-ledge": ("box", (2.6, 0.5, 0.8), ("box",)),
                  "sit-stairs": ("stairs", (1.6, 1.8, 1.02), ("stairs",))}
# coverage fixes: hands wrap the shins (hug-knees), the peace sign beside the face (not on it)
PRESETS["hug-knees"]["reach"] = {"r": "shin", "l": "shin"}
PRESETS["peace-sign"]["reach"] = {"r": "face-side"}
for _v in PRESETS.values():
    for _f, _d in (("reach", {}), ("hands", {}), ("dynamic", False), ("contact", None), ("prop", None)):
        _v.setdefault(_f, _d)

PRESET_ALIAS = {"sit": "sit-chair", "hold": "hold-front", "lie": "lie-back", "standing": "stand", "running": "run",
                "walking": "walk", "jumping": "jump", "sitting": "sit-chair", "fight": "fight-stance",
                "peace": "peace-sign", "twirl": "dance-twirl", "dance": "dance-twirl", "lean": "lean-wall",
                "hover": "float", "floating": "float", "falling": "fall", "chair": "sit-chair", "bench": "sit-bench",
                "ledge": "sit-ledge", "sit-ground-hand": "sit-floor", "floor": "sit-floor", "kneel-both": "kneel-up",
                "squatting": "squat", "lie-prone": "lie-front", "prone": "lie-front", "lie-down": "lie-back",
                "hips": "hands-on-hips", "hand-on-hips": "hands-on-hips", "akimbo": "hands-on-hips",
                "crossed-arms": "arms-crossed", "fold-arms": "arms-crossed", "behind-back": "hands-behind",
                "cheek": "hand-to-face", "hand-face": "hand-to-face", "hair": "hand-to-hair", "chin": "think",
                "reach": "reach-viewer", "reach-forward": "reach-viewer", "pointing": "point", "waving": "wave",
                "look-over-shoulder": "look-back", "glance-back": "look-back", "katana": "sword-high",
                "guard": "sword-ready", "rifle": "aim", "shoot": "aim", "bicycle": "ride", "bike": "ride",
                "run-to-viewer": "run-toward", "run-rain": "run-cover", "hands-over-head": "run-cover",
                "run-hands-over-head": "run-cover", "hands-over-head-run": "run-cover", "run-at-viewer": "run-toward", "jump-attack": "jump-strike",
                "bowing": "bow", "carry-front": "carry", "hug-knee": "hug-knees", "sit-knees": "hug-knees",
                "lean-desk": "sit-desk", "yawn": "sit-stretch", "kneeling": "kneel", "crouching": "crouch",
                "cheering": "cheer", "stretching": "stretch", "hold-both": "hold-front", "dance-pose": "dance-step"}


def preset_key(name: str) -> str:
    k = re.sub(r"[\s_]+", "-", str(name).strip().lower())
    k = PRESET_ALIAS.get(k, k)
    if k not in PRESETS:
        import difflib
        close = difflib.get_close_matches(k, list(PRESETS), n=1, cutoff=0.5)
        raise UsageError(f"unknown preset {name!r}" + (f" (did you mean {close[0]}?)" if close else "") +
                         f"; presets: {', '.join(PRESETS)}", "pixelcanvas pose girl --preset run")
    return k


# ============================================================================================ gesture and modifiers

def _has(E, j, dof=None) -> bool:
    return j in E and (dof is None or dof in E[j])


def _add(E, j, dof, v) -> None:
    E.setdefault(j, {})[dof] = float(E.get(j, {}).get(dof, 0.0)) + float(v)


def gesture(E: dict, pre: dict) -> dict:
    """Life on top of a preset: what the preset leaves at zero gets a line of action, shoulders against hips, a
    head tilt, weight on one leg and arms that differ. Values the preset sets are kept."""
    E = {k: dict(v) for k, v in E.items()}
    standing = pre["rest"] == "feet" and not pre.get("lift") and not pre.get("dynamic")
    if standing and not _has(E, "pelvis", "side") and not _has(E, "body", "roll") and not pre.get("contact"):
        legs_even = E.get("leg-r", {}).get("forward", 0) == E.get("leg-l", {}).get("forward", 0) and \
            E.get("knee-r", {}).get("bend", 0) == E.get("knee-l", {}).get("bend", 0)
        if legs_even and E.get("knee-r", {}).get("bend", 0) < 60:
            # weight on the right leg: that hip up, the left knee relaxed and forward, the shoulders tilt back
            _add(E, "pelvis", "side", -9)
            _add(E, "pelvis", "twist", 5)
            _add(E, "leg-r", "raise", 4)
            _add(E, "leg-l", "forward", 9)
            _add(E, "leg-l", "raise", -3)
            _add(E, "knee-l", "bend", 18)
            _add(E, "foot-l", "point", 10)
            if not _has(E, "spine", "side"):
                _add(E, "spine", "side", 8)
            if not _has(E, "chest", "side"):
                _add(E, "chest", "side", 7)
            if not _has(E, "chest", "twist"):
                _add(E, "chest", "twist", -7)
    upright = pre["rest"] == "feet" and not pre.get("lift") and abs(E.get("body", {}).get("lean", 0)) < 60 and \
        abs(E.get("body", {}).get("roll", 0)) < 60
    if upright and pre.get("dynamic") and not _has(E, "pelvis", "side"):
        # moving on the feet: the hip over the swinging leg drops a little
        def swing(s):
            return E.get(f"leg-{s}", {}).get("forward", 0) + 0.5 * E.get(f"knee-{s}", {}).get("bend", 0)
        if abs(swing("r") - swing("l")) > 15:
            _add(E, "pelvis", "side", 5 if swing("r") > swing("l") else -5)
    if upright:
        # contrapposto: the shoulder line tilts against the hip line
        hip = E.get("pelvis", {}).get("side", 0)
        sh = hip + E.get("spine", {}).get("side", 0) + E.get("chest", {}).get("side", 0)
        if abs(hip) >= 3 and not (sh * hip < 0 and abs(sh) >= 3):
            _add(E, "chest", "side", -math.copysign(max(3.5, 0.7 * abs(hip)), hip) - sh)
    if not _has(E, "spine", "bend") and not _has(E, "chest", "bend") and abs(E.get("body", {}).get("lean", 0)) < 60 \
            and not pre.get("dynamic"):
        _add(E, "spine", "bend", -4)                 # the small of the back arches, the chest comes over: an S
        _add(E, "chest", "bend", 5)
    if _has(E, "pelvis", "twist") and not _has(E, "chest", "twist"):
        _add(E, "chest", "twist", -0.9 * E["pelvis"]["twist"])
    if not _has(E, "head", "tilt"):
        _add(E, "head", "tilt", 5)
    if not _has(E, "head", "turn") and not _has(E, "neck", "turn"):
        _add(E, "head", "turn", 6)
    for s in "rl":                              # an arm hanging straight gets a soft elbow and a little swing
        if s in (pre.get("reach") or {}):
            continue
        a, e = E.get(f"arm-{s}", {}), E.get(f"elbow-{s}", {})
        if abs(a.get("forward", 0)) < 12 and a.get("raise", 0) < 25 and e.get("bend", 0) < 22:
            _add(E, f"elbow-{s}", "bend", 10 if s == "r" else 16)
            _add(E, f"arm-{s}", "forward", 5 if s == "r" else 8)
            _add(E, f"arm-{s}", "raise", 3)
    if E.get("arm-r") == E.get("arm-l") and E.get("elbow-r") == E.get("elbow-l") and not pre.get("reach"):
        _add(E, "arm-l", "forward", 9)
        _add(E, "elbow-l", "bend", 14)
        _add(E, "arm-r", "forward", -5)
        _add(E, "arm-r", "raise", 3)
    return E


def energize(E: dict, energy: float) -> dict:
    """--energy 0..1: 0.5 is the preset; 1 pushes every angle ~45% further, 0 calms it ~45%. The whole body's
    lying angles (|lean| or |roll| >= 60) stay."""
    s = 0.55 + 0.9 * float(np.clip(energy, 0, 1))
    out = {}
    for k, v in E.items():
        out[k] = {d: (x if k == "body" and d in ("lean", "roll") and abs(x) >= 60 else x * s) for d, x in v.items()}
    return out


ARM_WORDS = {
    "raised": {"arm": {"raise": 160, "forward": 15}, "elbow": {"bend": 15}},
    "up": {"arm": {"raise": 165, "forward": 10}, "elbow": {"bend": 8}},
    "forward": {"arm": {"forward": 85, "raise": 8}, "elbow": {"bend": 12}},
    "back": {"arm": {"forward": -38, "raise": 12}, "elbow": {"bend": 18}},
    "down": {"arm": {"raise": 9, "forward": 0}, "elbow": {"bend": 12}},
    "bent": {"arm": {"forward": 20, "raise": 12}, "elbow": {"bend": 95}},
    "out": {"arm": {"raise": 88, "forward": 10}, "elbow": {"bend": 15}},
    "wave": {"arm": {"raise": 95, "twist": 80}, "elbow": {"bend": 80}},
}
LEG_WORDS = {
    "forward": {"leg": {"forward": 35}, "knee": {"bend": 15}},
    "back": {"leg": {"forward": -25}, "knee": {"bend": 20}, "foot": {"point": 25}},
    "bent": {"leg": {"forward": 45}, "knee": {"bend": 80}},
    "raised": {"leg": {"forward": 90}, "knee": {"bend": 95}, "foot": {"point": 25}},
    "kick": {"leg": {"forward": 95}, "knee": {"bend": 10}, "foot": {"point": 20}},
    "out": {"leg": {"raise": 30}, "knee": {"bend": 8}},
    "straight": {"leg": {"forward": 0}, "knee": {"bend": 0}},
    "down": {"leg": {"forward": 0}, "knee": {"bend": 5}},
    "relaxed": {"leg": {"forward": 8}, "knee": {"bend": 18}, "foot": {"point": 10}},
    "tucked": {"leg": {"forward": 70}, "knee": {"bend": 140}, "foot": {"point": 40}},
}
# hand anchors (IK targets on the figure's own body or the support): word -> (point, elbow pole); both are built in
# the figure's frames by _anchor
ANCHORS = ("hip", "waist", "behind", "chest", "cross", "cheek", "cheek-l", "cheek-r", "chin", "ear", "hair", "head",
           "overhead", "above-head", "thigh", "knee", "shin", "face-side", "floor", "floor-front", "seat", "seat-behind", "front", "front-low", "elbow", "mouth")
ANCHOR_ALIAS = {"hips": "hip", "face": "cheek", "back": "behind", "crossed": "cross", "across": "cross",
                "belly": "waist", "lap": "thigh", "ground": "floor", "top": "overhead", "high": "overhead",
                "heart": "chest", "lips": "mouth", "over-head": "above-head", "shelter": "above-head"}
ARM_ANCHOR_WORDS = {"hip": "hip", "hips": "hip", "behind": "behind", "crossed": "cross", "cross": "cross",
                    "face": "cheek", "cheek": "cheek", "chin": "chin", "hair": "ear", "ear": "ear", "head": "head",
                    "chest": "chest", "overhead": "overhead", "waist": "waist", "thigh": "thigh", "knee": "knee",
                    "floor": "floor", "lap": "thigh", "mouth": "mouth"}
LOOK_WORDS = ("left", "right", "up", "down", "camera", "viewer", "ahead", "back")


def preset_groups() -> List[Tuple[str, List[str]]]:
    """Preset names in groups for a short listing."""
    def grp(k, v):
        if v["rest"] in ("seat", "floor") or k.startswith(("sit", "hug", "seiza")):
            return "sit"
        if k.startswith(("kneel", "crouch", "squat", "lie", "swim")):
            return "low / lying"
        if v["rest"] == "air":
            return "air"
        if k.startswith(("run", "sprint", "walk", "land", "look-back", "dance")):
            return "move"
        if k in ("kick", "punch", "swing", "fight-stance", "sword-high", "sword-ready", "aim", "stance-wide"):
            return "fight"
        if k.startswith("lean"):
            return "lean"
        return "stand / arms"
    order = ["stand / arms", "move", "air", "sit", "low / lying", "lean", "fight"]
    out: Dict[str, List[str]] = {g: [] for g in order}
    for k, v in PRESETS.items():
        out[grp(k, v)].append(k)
    return [(g, out[g]) for g in order if out[g]]


def anchor_key(word: str) -> Optional[str]:
    w = re.sub(r"[\s_]+", "-", str(word or "").strip().lower())
    w = ANCHOR_ALIAS.get(w, w)
    return w if w in ANCHORS else None


def apply_mods(E: dict, mods: dict) -> Tuple[dict, Dict[str, str]]:
    """Modifiers (--lean --twist --bend --arm-r ... --energy) onto preset edits; returns the edits and arm anchors
    asked by an arm descriptor ({side: anchor})."""
    E = {k: dict(v) for k, v in E.items()}
    reach: Dict[str, str] = {}
    if not mods:
        return E, reach
    if mods.get("energy") is not None:
        E = energize(E, float(mods["energy"]))
    if mods.get("lean"):
        v = float(mods["lean"])            # most of a lean bends at the waist, the rest tips the whole body
        _add(E, "spine", "bend", 0.6 * v)
        _add(E, "body", "lean", 0.4 * v)
    if mods.get("twist"):
        v = float(mods["twist"])            # chest against hips, the counter-rotation split between them
        _add(E, "spine", "twist", 0.55 * v)
        _add(E, "chest", "twist", 0.25 * v)
        _add(E, "pelvis", "twist", -0.2 * v)
    if mods.get("bend"):
        v = float(mods["bend"])             # side bend: the line of action curves (+ toward her left)
        _add(E, "spine", "side", 0.6 * v)
        _add(E, "chest", "side", 0.4 * v)
        _add(E, "pelvis", "side", -0.25 * v)
    for s in "rl":
        w = mods.get(f"arm-{s}")
        if w:
            w = str(w).lower()
            if w in ARM_WORDS:
                for part, dofs in ARM_WORDS[w].items():
                    E[f"{part}-{s}"] = dict(dofs)
            elif w in ARM_ANCHOR_WORDS:
                reach[s] = ARM_ANCHOR_WORDS[w]
        w = mods.get(f"leg-{s}")
        if w:
            for part, dofs in LEG_WORDS[str(w).lower()].items():
                E[f"{part}-{s}"] = dict(dofs)
    if mods.get("look") in ("up", "down"):
        v = -28 if mods["look"] == "up" else 25
        _add(E, "neck", "nod", 0.4 * v)
        E.setdefault("head", {})["nod"] = 0.6 * v
    return E, reach


def parse_look(v: str):
    """--look left|right|up|down|camera|at:x,y -> a word or [x, y] in units."""
    s = str(v or "").strip().lower()
    if s.startswith("at:") or s.startswith("at "):
        s = s[3:]
    if re.fullmatch(r"\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*", s):
        return [float(t) for t in s.split(",")]
    s = {"viewer": "camera", "us": "camera", "front": "camera", "over-shoulder": "back"}.get(s, s)
    if s not in LOOK_WORDS:
        raise UsageError(f"--look is one of {', '.join(LOOK_WORDS)} or at:x,y", "pixelcanvas pose girl --look camera")
    return s


def arm_word(v: str) -> str:
    w = str(v or "").strip().lower()
    if w not in ARM_WORDS and w not in ARM_ANCHOR_WORDS:
        raise UsageError(f"--arm-r / --arm-l is one of {', '.join(list(ARM_WORDS) + list(ARM_ANCHOR_WORDS))}",
                         "pixelcanvas pose girl --preset stand --arm-r raised --arm-l hip")
    return w


def leg_word(v: str) -> str:
    w = str(v or "").strip().lower()
    if w not in LEG_WORDS:
        raise UsageError(f"--leg-r / --leg-l is one of {', '.join(LEG_WORDS)}",
                         "pixelcanvas pose girl --preset stand --leg-l bent")
    return w


# ============================================================================================ proportions

# joint positions (x from the centre line, y from the top of the head) in figure heights, chibi and adult
_CHIBI = {"head": (0, 0.20), "chin": (0, 0.40), "shoulder": (0.105, 0.45), "elbow": (0.15, 0.565),
          "wrist": (0.165, 0.665), "hip": (0.065, 0.69), "knee": (0.065, 0.83), "ankle": (0.065, 0.965)}
_ADULT = {"head": (0, 0.0667), "chin": (0, 0.1333), "shoulder": (0.125, 0.178), "elbow": (0.147, 0.38),
          "wrist": (0.153, 0.52), "hip": (0.08, 0.533), "knee": (0.073, 0.747), "ankle": (0.067, 0.96)}


class Body:
    """Bone lengths and part sizes (metres) for a figure ``height`` m tall and ``heads`` heads tall."""

    def __init__(self, height: float = 1.6, heads: float = 6.5):
        self.Ht = float(height)
        self.heads = float(heads)
        h = self.Ht / self.heads
        self.h = h
        t = float(np.clip((0.4 - 1.0 / self.heads) / (0.4 - 0.1333), -0.2, 1.15))
        self.t = t
        fr = {k: (_CHIBI[k][0] + t * (_ADULT[k][0] - _CHIBI[k][0]), _CHIBI[k][1] + t * (_ADULT[k][1] - _CHIBI[k][1]))
              for k in _CHIBI}
        Ht = self.Ht

        def yv(n):
            return Ht * (1 - fr[n][1])

        def d2(a, b):
            return Ht * math.hypot(fr[a][0] - fr[b][0], fr[a][1] - fr[b][1])
        self.y_hip = yv("hip")
        self.y_sh = yv("shoulder")
        self.shw = fr["shoulder"][0] * Ht
        self.hipw = fr["hip"][0] * Ht
        self.Lu, self.Lf = d2("shoulder", "elbow"), d2("elbow", "wrist")
        self.Lt, self.Ls = d2("hip", "knee"), d2("knee", "ankle")
        self.ah = max(0.035 * Ht, Ht * (1 - fr["ankle"][1]))
        torso = self.y_sh - self.y_hip
        self.Lw = 0.32 * torso
        self.Lc = torso - self.Lw + 0.1 * h
        chin = Ht - h
        self.Ln = max(0.02 * Ht, (chin + 0.12 * h) - (self.y_sh + 0.1 * h))
        self.k = 1.0 + 0.45 * (1.0 - float(np.clip(t, 0, 1)))          # chibi limbs are thicker
        self.Lh = max(0.1 * Ht, 0.32 * h)
        self.fl = Ht * (0.15 + 0.04 * (1 - float(np.clip(t, 0, 1))))
        k = self.k
        self.r = {"neck": 0.03 * Ht * k, "upperarm": 0.028 * Ht * k, "forearm": 0.022 * Ht * k,
                  "thigh": 0.05 * Ht * k, "shin": 0.034 * Ht * k, "shoulder": 0.031 * Ht * k,
                  "elbow": 0.021 * Ht * k, "knee": 0.031 * Ht * k, "ankle": 0.02 * Ht * k}


# ============================================================================================ forward kinematics

MASS = {"head": 0.08, "torso": 0.5, "upperarm": 0.028, "forearm": 0.018, "hand": 0.007, "thigh": 0.1,
        "shin": 0.045, "foot": 0.015}


def fk(body: Body, E: dict, yaw: float) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Joint positions (world directions, the pelvis at (0, hip height, 0)) and part frames (3x3, columns = the
    part's right, up, forward) for edits E."""
    def g(j, k):
        return float(E.get(j, {}).get(k, 0.0))
    b = body
    h = b.h
    root = np.array([0.0, b.y_hip, 0.0])
    R0 = yaw_frame(yaw) @ ry(-g("body", "turn")) @ rx(g("body", "lean")) @ rz(g("body", "roll"))
    P = R0 @ ry(-g("pelvis", "twist")) @ rx(g("pelvis", "bend")) @ rz(g("pelvis", "side"))
    S1 = P @ ry(-g("spine", "twist") / 2) @ rx(g("spine", "bend") / 2) @ rz(g("spine", "side") / 2)
    S2 = S1 @ ry(-(g("spine", "twist") / 2 + g("chest", "twist"))) @ rx(g("spine", "bend") / 2 + g("chest", "bend")) \
        @ rz(g("spine", "side") / 2 + g("chest", "side"))
    N = S2 @ ry(-g("neck", "turn")) @ rx(g("neck", "nod")) @ rz(g("neck", "tilt"))
    Hd = N @ ry(-g("head", "turn")) @ rx(g("head", "nod")) @ rz(g("head", "tilt"))
    J: Dict[str, np.ndarray] = {}
    F: Dict[str, np.ndarray] = {"root": R0, "pelvis": P, "spine": S1, "chest": S2, "neck": N, "head": Hd}
    J["pelvis"] = root
    J["spine"] = root + S1 @ [0, b.Lw, 0]
    J["neck"] = J["spine"] + S2 @ [0, b.Lc, 0]
    J["chest"] = J["spine"] + S2 @ [0, 0.55 * b.Lc, 0]
    J["neck-top"] = J["neck"] + N @ [0, b.Ln, 0]
    J["head"] = J["neck-top"] + Hd @ [0, 0.38 * h, 0.04 * h]
    J["chin"] = J["head"] + Hd @ [0, -0.5 * h, 0.08 * h]
    J["head-top"] = J["head"] + Hd @ [0, 0.5 * h, 0]
    for s, sg in (("r", 1.0), ("l", -1.0)):
        J[f"shoulder-{s}"] = J["neck"] + S2 @ [sg * b.shw, -0.1 * h, 0]
        A = S2 @ rz(sg * g(f"arm-{s}", "raise")) @ rx(-g(f"arm-{s}", "forward")) @ ry(sg * g(f"arm-{s}", "twist"))
        J[f"elbow-{s}"] = J[f"shoulder-{s}"] + A @ [0, -b.Lu, 0]
        Ef = A @ rx(-g(f"elbow-{s}", "bend"))
        J[f"wrist-{s}"] = J[f"elbow-{s}"] + Ef @ [0, -b.Lf, 0]
        Hn = Ef @ rx(-g(f"hand-{s}", "bend")) @ rz(sg * g(f"hand-{s}", "side")) @ ry(sg * g(f"hand-{s}", "twist"))
        J[f"hand-{s}"] = J[f"wrist-{s}"] + Hn @ [0, -b.Lh, 0]
        F[f"arm-{s}"], F[f"elbow-{s}"], F[f"hand-{s}"] = A, Ef, Hn
        J[f"hip-{s}"] = root + P @ [sg * b.hipw, 0, 0]
        Lg = P @ rz(sg * g(f"leg-{s}", "raise")) @ rx(-g(f"leg-{s}", "forward")) @ ry(sg * g(f"leg-{s}", "twist"))
        J[f"knee-{s}"] = J[f"hip-{s}"] + Lg @ [0, -b.Lt, 0]
        K = Lg @ rx(g(f"knee-{s}", "bend"))
        J[f"ankle-{s}"] = J[f"knee-{s}"] + K @ [0, -b.Ls, 0]
        Ft = K @ rx(g(f"foot-{s}", "point"))
        F[f"leg-{s}"], F[f"knee-{s}"], F[f"foot-{s}"] = Lg, K, Ft
        _feet(body, J, F, s)
    return J, F


def _feet(body: Body, J, F, s) -> None:
    Ft = F[f"foot-{s}"]
    J[f"heel-{s}"] = J[f"ankle-{s}"] + Ft @ [0, -body.ah, -0.22 * body.fl]
    J[f"foot-{s}"] = J[f"ankle-{s}"] + Ft @ [0, -body.ah, 0.78 * body.fl]


def com(body: Body, J) -> np.ndarray:
    pts, w = [J["head"], (J["pelvis"] + J["neck"]) / 2], [MASS["head"], MASS["torso"]]
    for s in "rl":
        for a, b_, m in ((f"shoulder-{s}", f"elbow-{s}", "upperarm"), (f"elbow-{s}", f"wrist-{s}", "forearm"),
                         (f"wrist-{s}", f"hand-{s}", "hand"), (f"hip-{s}", f"knee-{s}", "thigh"),
                         (f"knee-{s}", f"ankle-{s}", "shin"), (f"heel-{s}", f"foot-{s}", "foot")):
            pts.append((J[a] + J[b_]) / 2)
            w.append(MASS[m])
    w = np.asarray(w)
    return (np.asarray(pts) * w[:, None]).sum(0) / w.sum()


# ============================================================================================ primitives

def ell(c, R, semi, part, group, **kw) -> dict:
    A = np.asarray(R, float) @ np.diag(semi)
    return {"t": "ell", "c": np.asarray(c, float), "A": A, "part": part, "group": group, **kw}


def limb(a, b, r, frame, part, group, rb=None, **kw) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = b - a
    L = float(np.linalg.norm(ax))
    u = ax / L if L > 1e-9 else np.asarray(frame)[:, 1]
    x = np.asarray(frame)[:, 0] - np.dot(np.asarray(frame)[:, 0], u) * u
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(u, [0, 0, 1.0])
    x = unit(x)
    z = np.cross(x, u)
    rr = r if rb is None else 0.5 * (r + rb)
    R = np.stack([x, u, z], 1)
    return ell((a + b) / 2, R, (rr, L / 2 + 0.35 * rr, rr), part, group, **kw)


def body_prims(body: Body, J, F) -> List[dict]:
    """Mannequin parts as ellipsoids: head, neck, rib cage, waist, pelvis, limbs, joint balls, hands, feet."""
    b, h, k = body, body.h, body.k
    Ht = b.Ht
    out = [ell(J["head"], F["head"], (0.42 * h, 0.5 * h, 0.46 * h), "head", "head"),
           limb(J["neck"], J["neck-top"] + F["neck"] @ [0, 0.1 * h, 0], b.r["neck"], F["neck"], "neck", "head"),
           ell(J["spine"] + F["chest"] @ [0, 0.56 * b.Lc, 0], F["chest"], (0.9 * b.shw, 0.58 * b.Lc, 0.56 * b.shw),
               "chest", "torso"),
           ell(J["spine"], F["spine"], (0.62 * b.shw, 0.5 * b.Lw + 0.02 * Ht, 0.47 * b.shw), "waist", "torso"),
           ell(J["pelvis"] + F["pelvis"] @ [0, -0.01 * Ht, 0], F["pelvis"],
               (1.45 * b.hipw, 0.075 * Ht, 0.9 * b.hipw), "pelvis", "torso")]
    for s in "rl":
        arm, leg = f"arm-{s}", f"leg-{s}"
        out += [ell(J[f"shoulder-{s}"], F["chest"], (b.r["shoulder"],) * 3, f"shoulder-{s}", arm),
                limb(J[f"shoulder-{s}"], J[f"elbow-{s}"], b.r["upperarm"], F[f"arm-{s}"], f"upperarm-{s}", arm),
                ell(J[f"elbow-{s}"], F[f"elbow-{s}"], (b.r["elbow"],) * 3, f"elbow-{s}", arm),
                limb(J[f"elbow-{s}"], J[f"wrist-{s}"], b.r["forearm"], F[f"elbow-{s}"], f"forearm-{s}", arm),
                ell((J[f"wrist-{s}"] + J[f"hand-{s}"]) / 2, F[f"hand-{s}"], (0.013 * Ht * k, 0.5 * b.Lh,
                                                                              0.03 * Ht * k), f"hand-{s}", arm),
                limb(J[f"hip-{s}"], J[f"knee-{s}"], b.r["thigh"], F[f"leg-{s}"], f"thigh-{s}", leg,
                     rb=0.8 * b.r["thigh"]),
                ell(J[f"knee-{s}"], F[f"knee-{s}"], (b.r["knee"],) * 3, f"knee-{s}", leg),
                limb(J[f"knee-{s}"], J[f"ankle-{s}"], b.r["shin"], F[f"knee-{s}"], f"shin-{s}", leg,
                     rb=0.7 * b.r["shin"]),
                ell((J[f"heel-{s}"] + J[f"foot-{s}"]) / 2 + F[f"foot-{s}"] @ [0, 0.5 * b.ah, 0], F[f"foot-{s}"],
                    (0.028 * Ht * k, 0.5 * b.ah, 0.55 * b.fl), f"foot-{s}", leg)]
    return out


def lowest(prim) -> Tuple[float, np.ndarray]:
    """(min y, the lowest surface point) of a primitive."""
    A, c = prim["A"], prim["c"]
    if prim["t"] == "ell":
        r = A[1, :]
        n = float(np.linalg.norm(r))
        u = -r / n if n > 1e-12 else np.zeros(3)
        p = c + A @ u
        return float(p[1]), p
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    if prim["t"] == "cyl":
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        corners = np.array([[math.cos(a), y, math.sin(a)] for a in ang for y in (-1, 1)])
    P = c + corners @ A.T
    i = int(np.argmin(P[:, 1]))
    return float(P[i, 1]), P[i]


# ============================================================================================ blocks

BLOCK_KINDS = ("box", "stairs", "cylinder", "plane", "railing", "bench", "chair", "desk", "door", "window",
               "lamppost", "tree", "wainscot")
# furniture and fittings: drawn from several boxes; a figure sits on the seat (bench, chair) or the top (desk)
POST_KINDS = ("lamppost", "tree")                  # stand on one point like a cylinder
BLOCK_WORDS = {"wall": ("box", (4.0, 0.3, 1.0)), "bench": ("bench", (1.5, 0.45, 0.45)),
               "building": ("box", (8.0, 6.0, 10.0)), "house": ("box", (7.0, 6.0, 6.0)),
               "step": ("box", (1.2, 0.3, 0.17)), "table": ("desk", (1.2, 0.7, 0.75)),
               "chair": ("chair", (0.45, 0.45, 0.45)), "desk": ("desk", (1.2, 0.6, 0.75)),
               "door": ("door", (1.0, 0.1, 2.1)), "window": ("window", (1.2, 0.1, 1.3)),
               "wainscot": ("wainscot", (4.0, 0.2, 2.8)), "wall-panel": ("wainscot", (4.0, 0.2, 2.8)), "bed": ("box", (1.0, 2.0, 0.5)),
               "crate": ("box", (0.6, 0.6, 0.6)), "ledge": ("box", (3.0, 0.4, 0.9)), "box": ("box", (1.0, 1.0, 1.0)),
               "stairs": ("stairs", (1.4, 2.4, 1.2)), "stair": ("stairs", (1.4, 2.4, 1.2)),
               "steps": ("stairs", (1.4, 1.2, 0.6)),
               "cylinder": ("cylinder", (0.3, 0.3, 1.0)), "pole": ("cylinder", (0.1, 0.1, 3.0)),
               "post": ("cylinder", (0.12, 0.12, 1.2)), "lamp": ("lamppost", (0.14, 0.14, 4.0)),
               "lamppost": ("lamppost", (0.14, 0.14, 4.0)), "streetlight": ("lamppost", (0.14, 0.14, 4.0)),
               "tree": ("tree", (0.24, 0.24, 5.0)),
               "trunk": ("cylinder", (0.4, 0.4, 4.0)), "column": ("cylinder", (0.6, 0.6, 4.0)),
               "pillar": ("cylinder", (0.6, 0.6, 4.0)),
               "plane": ("plane", (4.0, 4.0, 0.0)), "floor": ("plane", (6.0, 6.0, 0.0)),
               "water": ("plane", (10.0, 8.0, 0.0)), "rug": ("plane", (2.0, 1.4, 0.0)), "mat": ("plane", (1.0, 1.8, 0.0)),
               "railing": ("railing", (3.0, 0.06, 1.0)), "rail": ("railing", (3.0, 0.06, 1.0)),
               "fence": ("railing", (4.0, 0.06, 1.1)), "balustrade": ("railing", (3.0, 0.08, 1.0))}


def block_kind(word: str) -> Optional[str]:
    w = str(word or "").strip().lower()
    if w in BLOCK_KINDS:
        return w
    if w in BLOCK_WORDS:
        return BLOCK_WORDS[w][0]
    return None


class Block:
    """A block standing on the ground (or lifted): ``pos`` = world point of the middle of its front bottom edge
    (a cylinder: its bottom centre), ``size`` = width, depth, height in metres, ``rot`` degrees about the vertical
    (+ turns the front toward the picture's left), ``steps`` for stairs (rising away from the front)."""

    def __init__(self, name: str, kind: str, pos, size, rot: float = 0.0, steps: int = 6):
        self.name, self.kind = name, kind
        self.pos = np.asarray(pos, float)
        self.size = [float(v) for v in size]
        self.rot = float(rot)
        self.steps = max(1, int(steps))
        self.R = ry(self.rot)

    def local(self, P) -> np.ndarray:
        return (np.asarray(P, float) - self.pos) @ self.R          # R^T (P - pos)

    def world(self, q) -> np.ndarray:
        return self.pos + self.R @ np.asarray(q, float)

    def prims(self, owner: str) -> List[dict]:
        w, d, h = self.size
        R = self.R
        out = []

        def box(c_local, half, part):
            out.append({"t": "box", "c": self.world(c_local), "A": R @ np.diag(half), "part": part,
                        "group": self.name})
        if self.kind == "box":
            box([0, h / 2, d / 2], [w / 2, max(h, 0.005) / 2, d / 2], self.name)
        elif self.kind == "plane":
            box([0, 0.004, d / 2], [w / 2, 0.004, d / 2], self.name)
        elif self.kind == "stairs":
            n = self.steps
            for i in range(n):
                z0 = i * d / n
                hh = (i + 1) * h / n
                box([0, hh / 2, (z0 + d) / 2], [w / 2, hh / 2, (d - z0) / 2], f"{self.name} step {i + 1}")
        elif self.kind == "cylinder":
            r = w / 2
            out.append({"t": "cyl", "c": self.world([0, h / 2, 0]), "A": R @ np.diag([r, h / 2, r]),
                        "part": self.name, "group": self.name})
        elif self.kind in ("bench", "chair"):
            # a seat slab of height h on four legs, a back of boards behind it
            t = 0.05
            box([0, h - t / 2, d / 2], [w / 2, t / 2, d / 2], f"{self.name} seat")
            lg = 0.035
            for x in (-w / 2 + 2 * lg, w / 2 - 2 * lg):
                for z in (2 * lg, d - 2 * lg):
                    box([x, (h - t) / 2, z], [lg, (h - t) / 2, lg], f"{self.name} leg")
            bh = (0.42 if self.kind == "bench" else 0.45)
            box([0, h + 0.06 + bh / 2, d - 0.03], [w / 2, bh / 2, 0.025], f"{self.name} back")
            for x in (-w / 2 + 2 * lg, w / 2 - 2 * lg):
                box([x, h + bh / 2 + 0.03, d - 0.03], [lg, bh / 2 + 0.03, lg], f"{self.name} back post")
        elif self.kind == "desk":
            t = 0.045
            box([0, h - t / 2, d / 2], [w / 2, t / 2, d / 2], f"{self.name} top")
            lg = 0.03
            for x in (-w / 2 + 2 * lg, w / 2 - 2 * lg):
                for z in (2 * lg, d - 2 * lg):
                    box([x, (h - t) / 2, z], [lg, (h - t) / 2, lg], f"{self.name} leg")
            box([0, h - t - 0.09, d / 2], [w / 2 - 3 * lg, 0.09, d / 2 - 3 * lg], f"{self.name} apron")
        elif self.kind in ("door", "window"):
            # a frame of four bars round a recessed panel (a door from the ground, a window lifted with --lift)
            fr = 0.07
            dd = max(d, 0.06)
            box([0, h / 2, dd / 2 + 0.02], [w / 2 - fr, h / 2 - (0 if self.kind == "door" else fr), 0.02],
                f"{self.name} {'panel' if self.kind == 'door' else 'glass'}")
            for x in (-w / 2 + fr / 2, w / 2 - fr / 2):
                box([x, h / 2, dd / 2], [fr / 2, h / 2, dd / 2], f"{self.name} frame")
            box([0, h - fr / 2, dd / 2], [w / 2, fr / 2, dd / 2], f"{self.name} frame")
            if self.kind == "window":
                box([0, fr / 2, dd / 2], [w / 2, fr / 2, dd / 2], f"{self.name} frame")
                box([0, h / 2, dd / 2], [fr / 3, h / 2 - fr, dd / 3], f"{self.name} mullion")
        elif self.kind == "wainscot":
            # a wall: the lower third panelled and standing out a little, a rail on top of it
            wh = min(0.95, 0.4 * h)
            box([0, wh + (h - wh) / 2, d / 2], [w / 2, (h - wh) / 2, d / 2], f"{self.name} wall")
            box([0, wh / 2, d / 2 - 0.015], [w / 2, wh / 2, d / 2 + 0.015], f"{self.name} panel")
            box([0, wh + 0.025, d / 2 - 0.03], [w / 2, 0.025, d / 2 + 0.03], f"{self.name} rail")
        elif self.kind == "lamppost":
            r = w / 2
            out.append({"t": "cyl", "c": self.world([0, h / 2, 0]), "A": R @ np.diag([r, h / 2, r]),
                        "part": f"{self.name} pole", "group": self.name})
            out.append({"t": "cyl", "c": self.world([0, 0.15, 0]), "A": R @ np.diag([1.6 * r, 0.15, 1.6 * r]),
                        "part": f"{self.name} foot", "group": self.name})
            box([0, h + 0.17, 0], [2.0 * r, 0.17, 2.0 * r], f"{self.name} lamp")
            box([0, h + 0.37, 0], [2.6 * r, 0.03, 2.6 * r], f"{self.name} cap")
        elif self.kind == "tree":
            r = w / 2
            th = 0.45 * h
            out.append({"t": "cyl", "c": self.world([0, th / 2, 0]), "A": R @ np.diag([r, th / 2, r]),
                        "part": f"{self.name} trunk", "group": self.name})
            cr = max(0.26 * h, 3.0 * r)
            out.append({"t": "ell", "c": self.world([0, h - 0.55 * cr, 0]), "A": R @ np.diag([cr, 0.62 * cr, cr]),
                        "part": f"{self.name} crown", "group": self.name})
        elif self.kind == "railing":
            t = max(0.035, min(0.07, d if d > 0 else 0.05))
            box([0, h - t / 2, 0], [w / 2, t / 2, t / 2], f"{self.name} rail")
            box([0, 0.55 * h, 0], [w / 2, t / 3, t / 3], f"{self.name} mid rail")
            n = max(2, int(round(w / 1.2)) + 1)
            for x in np.linspace(-w / 2 + t / 2, w / 2 - t / 2, n):
                box([x, h / 2, 0], [t / 2, h / 2, t / 2], f"{self.name} post")
        for p in out:
            p["owner"] = owner
        return out

    def top_at(self, X: float, Z: float) -> float:
        w, d, h = self.size
        q = self.local([X, 0, Z])
        base = float(self.pos[1])
        if self.kind == "stairs":
            n = self.steps
            i = int(np.clip(math.floor(q[2] / max(d / n, 1e-6)), 0, n - 1))
            return base + (i + 1) * h / n
        if self.kind == "plane":
            return base + 0.008
        if self.kind in ("door", "window", "wainscot"):
            return base + h
        return base + h

    def contains(self, X: float, Z: float, margin: float = 0.0) -> bool:
        w, d, h = self.size
        q = self.local([X, 0, Z])
        if self.kind == "cylinder" or self.kind in POST_KINDS:
            return math.hypot(q[0], q[2]) <= w / 2 + margin
        if self.kind == "railing":
            return abs(q[0]) <= w / 2 + margin and abs(q[2]) <= max(d, 0.05) / 2 + margin
        return abs(q[0]) <= w / 2 + margin and -margin <= q[2] <= d + margin

    def top_centre(self) -> np.ndarray:
        w, d, h = self.size
        if self.kind in ("cylinder", "railing") or self.kind in POST_KINDS:
            c = self.world([0, 0, 0])
        elif self.kind == "stairs":
            c = self.world([0, 0, d * (self.steps - 0.5) / self.steps])
        else:
            c = self.world([0, 0, d / 2])
        return np.array([c[0], self.top_at(c[0], c[2]), c[2]])

    def closest(self, P) -> np.ndarray:
        """The point of the block nearest P (for a hand or foot reaching to it)."""
        w, d, h = self.size
        q = self.local(P)
        if self.kind == "cylinder" or self.kind in POST_KINDS:
            r = w / 2
            v = np.array([q[0], 0, q[2]])
            n = float(np.linalg.norm(v))
            v = v / n * min(n, r) if n > 1e-9 else v
            v[1] = np.clip(q[1], 0, h)
            return self.world(v)
        if self.kind == "railing":
            return self.world([np.clip(q[0], -w / 2, w / 2), h, 0.0])
        if self.kind == "stairs":
            z = float(np.clip(q[2], 0, d))
            top = self.top_at(*self.world([0, 0, z])[[0, 2]]) - float(self.pos[1])
            return self.world([np.clip(q[0], -w / 2, w / 2), np.clip(q[1], 0, top), z])
        hh = 0.008 if self.kind == "plane" else h
        return self.world([np.clip(q[0], -w / 2, w / 2), np.clip(q[1], 0, hh), np.clip(q[2], 0, d)])


# ============================================================================================ props

PROP_KINDS = {"stick": 1.2, "sword": 0.95, "umbrella": 0.85, "bag": 0.3, "ball": 0.22, "book": 0.27, "cup": 0.1,
              "bow": 1.0, "box": 0.32, "phone": 0.14}
PROP_ALIAS = {"katana": "sword", "blade": "sword", "staff": "stick", "spear": "stick", "pole": "stick",
              "rifle": "stick", "gun": "stick", "bat": "stick", "parasol": "umbrella", "schoolbag": "bag",
              "satchel": "bag", "handbag": "bag", "purse": "bag", "notebook": "book", "letter": "book",
              "mug": "cup", "drink": "cup", "can": "cup", "smartphone": "phone", "mobile": "phone",
              "gift": "box", "present": "box", "package": "box", "parcel": "box", "crate": "box", "arrow": "bow",
              "archery": "bow"}


def hand_grip(body: Body, J, F, s: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(grip point, finger direction, thumb direction) of hand s."""
    Hn = F[f"hand-{s}"]
    fing = unit(J[f"hand-{s}"] - J[f"wrist-{s}"])
    thumb = unit(Hn[:, 2] - np.dot(Hn[:, 2], fing) * fing)
    grip = J[f"wrist-{s}"] + fing * 0.45 * body.Lh
    return grip, fing, thumb


def prop_prims(kind: str, hand: str, length: Optional[float], body: Body, J, F, owner: str) -> List[dict]:
    L = float(length or PROP_KINDS[kind])
    if hand == "both":
        gr, fr_, tr = hand_grip(body, J, F, "r")
        gl, fl_, tl = hand_grip(body, J, F, "l")
        grip = (gr + gl) / 2
        axis = unit(tr + tl) if np.linalg.norm(tr + tl) > 0.2 else tr
        side = unit(gr - gl) if np.linalg.norm(gr - gl) > 1e-3 else fr_
    else:
        grip, fing, axis = hand_grip(body, J, F, hand)
        side = fing
    up = np.array([0, 1.0, 0])
    out: List[dict] = []

    def cyl(a, b, r, part):
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = unit(b - a)
        x = unit(np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0]))
        z = np.cross(x, u)
        out.append({"t": "cyl", "c": (a + b) / 2, "A": np.stack([x * r, u * float(np.linalg.norm(b - a)) / 2, z * r], 1),
                    "part": part, "group": owner})

    def box(c, ax_y, ax_x, half, part):
        uy = unit(ax_y)
        ux = unit(np.asarray(ax_x, float) - np.dot(ax_x, uy) * uy)
        if np.linalg.norm(ux) < 1e-6:
            ux = unit(np.cross(uy, [0, 0, 1.0]))
        uz = np.cross(ux, uy)
        out.append({"t": "box", "c": np.asarray(c, float), "A": np.stack([ux * half[0], uy * half[1], uz * half[2]], 1),
                    "part": part, "group": owner})
    if kind == "stick":
        if hand == "both" and np.linalg.norm(gr - gl) > 0.35:
            # held in two hands far apart (across the shoulders, a staff in guard): it runs through both hands
            mid = (gr + gl) / 2
            cyl(mid - side * L / 2, mid + side * L / 2, 0.016, owner)
        else:
            cyl(grip - axis * 0.25 * L, grip + axis * 0.75 * L, 0.016, owner)
    elif kind == "sword":
        if hand == "both":
            # two hands on the hilt: the blade carries on from the body through the hands and up (a middle guard
            # points it ahead and up at the opponent, a high guard straight up)
            d = unit(grip - (J["neck"] + J["pelvis"]) / 2)
            axis = unit(d + up * 0.9)
            side = unit(np.cross(axis, F["pelvis"][:, 2])) if abs(float(axis @ F["pelvis"][:, 2])) < 0.95 else side
        cyl(grip - axis * 0.12, grip + axis * 0.06, 0.018, f"{owner} hilt")
        box(grip + axis * 0.08, side, axis, [0.11, 0.015, 0.02], f"{owner} guard")
        box(grip + axis * (0.1 + L / 2), axis, side, [0.026, L / 2, 0.005], f"{owner} blade")
    elif kind == "umbrella":
        a2 = unit(axis + 1.5 * up)
        lean = J["head"] - grip
        if hand != "both" and lean[1] > -0.1:
            # held at the shoulder: the shaft leans in so the canopy covers her head
            a2 = unit(np.array([lean[0], L, lean[2]]))
        top = grip + a2 * L
        cyl(grip - a2 * 0.05, top, 0.01, f"{owner} shaft")
        # the crook handle under the hand: the shaft runs on a little, then hooks round (a J)
        hd = side - a2 * float(side @ a2)
        hd = unit(hd) if np.linalg.norm(hd) > 1e-6 else unit(np.cross(a2, [0, 0, 1.0]))
        rr = 0.032
        s0 = grip - a2 * 0.05
        cen = s0 - a2 * 0.05 + hd * rr
        hook = [s0, s0 - a2 * 0.05] + [cen + hd * rr * math.cos(t) + a2 * rr * math.sin(t)
                                        for t in np.linspace(math.pi * 1.15, math.pi * 2.0, 6)[1:]]
        from .render3d import rcone as _rcone
        for a_, b_ in zip(hook, hook[1:]):
            out.append(dict(_rcone(a_, b_, 0.012, 0.012), part=f"{owner} handle", group=owner))
        x = unit(np.cross(a2, [0, 0, 1.0]) if abs(a2[2]) < 0.9 else np.cross(a2, [1.0, 0, 0]))
        z = np.cross(x, a2)
        out.append({"t": "ell", "c": top - a2 * 0.12, "A": np.stack([x * 0.55, a2 * 0.2, z * 0.55], 1),
                    "part": f"{owner} canopy", "group": owner})
    elif kind == "bag":
        if hand == "both" and grip[1] > J["head-top"][1] - 0.05:
            # held up over the head with both hands: lying flat, a roof against the rain
            box(grip + up * 0.05, up, side, [0.22, 0.05, 0.15], owner)
        else:
            box(grip - up * 0.2, up, side, [0.16, 0.13, 0.06], owner)
    elif kind == "ball":
        r = L / 2
        # in one hand the ball sits against the palm (the palm faces her body's middle when the arm hangs)
        c = grip if hand == "both" else grip + F[f"hand-{hand}"][:, 0] * (-1 if hand == "r" else 1) * r * 0.9
        out.append({"t": "ell", "c": c, "A": np.eye(3) * r, "part": owner, "group": owner})
    elif kind == "book":
        if hand == "both":
            # held open in both hands: two leaves meeting at the spine, opened toward her face
            gr, _, _ = hand_grip(body, J, F, "r")
            gl, _, _ = hand_grip(body, J, F, "l")
            c = (gr + gl) / 2
            face = unit(J["head"] - c)
            sd = unit(gr - gl) if np.linalg.norm(gr - gl) > 1e-3 else F["chest"][:, 0]
            sd = unit(sd - face * float(sd @ face))
            vt = unit(np.cross(face, sd))
            if float(vt @ up) < 0:
                vt = -vt
            for sg in (1.0, -1.0):
                n_ = unit(face + sd * sg * 0.35)
                ax_ = unit(sd * sg - n_ * float((sd * sg) @ n_))
                box(c + ax_ * 0.1 + face * 0.01, vt, ax_, [0.1, L / 2, 0.006], f"{owner} cover")
                box(c + ax_ * 0.095 + face * 0.022, vt, ax_, [0.092, L / 2 - 0.008, 0.008], f"{owner} leaf")
        else:
            box(grip + axis * 0.05, axis, side, [0.1, L / 2, 0.018], owner)
    elif kind == "cup":
        cyl(grip - up * L * 0.5, grip + up * L * 0.5, 0.04, owner)
    elif kind == "phone":
        # held up in front of her face, the screen toward her eyes
        face = unit(J["head"] - grip)
        vt = unit(up - face * float(up @ face))
        box(grip + vt * 0.03, vt, np.cross(vt, face), [0.035, L / 2, 0.006], owner)
    elif kind == "box":
        if hand == "both":
            gr, _, _ = hand_grip(body, J, F, "r")
            gl, _, _ = hand_grip(body, J, F, "l")
            w = max(0.18, float(np.linalg.norm(gr - gl)) / 2 - 0.02)
            sd = unit(gr - gl) if np.linalg.norm(gr - gl) > 1e-3 else side
            sd = unit(sd - up * float(sd @ up))
            box((gr + gl) / 2 + up * 0.04, up, sd, [w, min(w, L / 2), min(w, L / 2)], owner)
        else:
            box(grip + up * 0.06, up, side, [L / 3, L / 3, L / 3], owner)
    elif kind == "bow":
        # the bow in the hand that holds it out, the string drawn back to the other hand, an arrow nocked
        o = "r" if hand == "l" else "l"
        go, _, _ = hand_grip(body, J, F, o)
        d = unit(grip - go) if np.linalg.norm(grip - go) > 0.05 else unit(F["chest"][:, 2])
        a2 = unit(up - d * float(up @ d))
        a2 = unit(a2 + 0.25 * unit(np.cross(d, up) if np.linalg.norm(np.cross(d, up)) > 1e-3 else side))
        from .render3d import rcone as _rcone
        ts = np.linspace(-1.0, 1.0, 11)
        arc = [grip + a2 * (t * L / 2) - d * (0.13 * t * t) + d * 0.02 for t in ts]
        for i, (a_, b_) in enumerate(zip(arc, arc[1:])):
            r_ = 0.016 if abs(ts[i]) < 0.25 else 0.011
            out.append(dict(_rcone(a_, b_, r_, r_), part=f"{owner} limb", group=owner))
        nock = go + d * 0.02
        for tip in (arc[0], arc[-1]):
            out.append(dict(_rcone(tip, nock, 0.0035, 0.0035), part=f"{owner} string", group=owner))
        out.append(dict(_rcone(nock - d * 0.04, grip + d * 0.16, 0.006, 0.006), part=f"{owner} arrow",
                        group=owner))
    for p in out:
        p["owner"] = owner
    return out


# ============================================================================================ IK

def two_bone(S, T, L1: float, L2: float, pole, min_bend: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """(middle joint, end joint, gap): a two-bone chain from S toward T bending toward ``pole``; gap > 0 is how far
    the target is out of reach (the chain then points straight at it). ``min_bend`` (deg) keeps the middle joint
    that far from straight (a soft elbow at full reach)."""
    S, T = np.asarray(S, float), np.asarray(T, float)
    d = T - S
    D0 = float(np.linalg.norm(d))
    u = d / D0 if D0 > 1e-9 else np.array([0, -1.0, 0])
    far = L1 + L2 - 1e-4
    if min_bend > 0:
        far = min(far, math.sqrt(L1 * L1 + L2 * L2 + 2 * L1 * L2 * math.cos(math.radians(min_bend))))
    D = float(np.clip(D0, abs(L1 - L2) + 1e-4, far))
    a = (L1 * L1 - L2 * L2 + D * D) / (2 * D)
    hh = math.sqrt(max(L1 * L1 - a * a, 0.0))
    pole = np.asarray(pole, float)
    pv = pole - np.dot(pole, u) * u
    if np.linalg.norm(pv) < 1e-6:
        pv = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 0, 1.0])
    pv = unit(pv)
    return S + u * a + pv * hh, S + u * D, D0 - (L1 + L2)


ARM_MIN_BEND = 16.0      # an arm reaching its full length keeps a soft elbow (never locked straight)


def ik_limb(body: Body, J, F, limb_name: str, target, pole=None) -> float:
    """Move arm-r / arm-l / leg-r / leg-l so its hand's grip or its foot's sole reaches ``target``; frames follow.
    Returns the gap (m, > 0 = out of reach)."""
    kind, s = limb_name.split("-")
    if kind == "arm":
        T = np.asarray(target, float)
        off = unit(T - J[f"shoulder-{s}"]) * 0.45 * body.Lh
        gap = 0.0
        for _ in range(3):                  # the grip (not the wrist) goes to the target: the hand turns with the arm
            gap = _ik_once(body, J, F, kind, s, T - off, pole)
            grip = J[f"wrist-{s}"] + unit(J[f"hand-{s}"] - J[f"wrist-{s}"]) * 0.45 * body.Lh
            off = grip - J[f"wrist-{s}"]
        return gap
    return _ik_once(body, J, F, kind, s, target, pole)


def _ik_once(body: Body, J, F, kind: str, s: str, target, pole_in=None) -> float:
    if kind == "arm":
        a, m, e, L1, L2 = f"shoulder-{s}", f"elbow-{s}", f"wrist-{s}", body.Lu, body.Lf
        fa, fm, fe = f"arm-{s}", f"elbow-{s}", f"hand-{s}"
        sg = 1.0 if s == "r" else -1.0
        C = F["chest"]
        pole = -C[:, 2] * 0.8 - C[:, 1] * 0.5 + C[:, 0] * sg * 0.6
        T = np.asarray(target, float)
    else:
        a, m, e, L1, L2 = f"hip-{s}", f"knee-{s}", f"ankle-{s}", body.Lt, body.Ls
        fa, fm, fe = f"leg-{s}", f"knee-{s}", f"foot-{s}"
        P = F["pelvis"]
        pole = P[:, 2] + P[:, 1] * 0.1
        T = np.asarray(target, float) + np.array([0, body.ah, 0])
    if pole_in is not None:
        pole = np.asarray(pole_in, float)
    M, E, gap = two_bone(J[a], T, L1, L2, pole, ARM_MIN_BEND if kind == "arm" else 0.0)
    old_u, old_f = unit(J[m] - J[a]), unit(J[e] - J[m])
    Ra = rot_between(old_u, unit(M - J[a]))
    F[fa] = Ra @ F[fa]
    Fm_old = F[fm]
    F[fm] = rot_between(Ra @ old_f, unit(E - M)) @ Ra @ Fm_old
    F[fe] = F[fm] @ Fm_old.T @ F[fe]
    J[m], J[e] = M, E
    if kind == "arm":
        J[f"hand-{s}"] = E + F[fe] @ [0, -body.Lh, 0]
    else:
        _feet(body, J, F, s)
    return gap


# ============================================================================================ solving a figure

def _support_at(blocks: Dict[str, Block], X: float, Z: float, below: float = 1e9) -> Tuple[float, str]:
    """Height and name of the surface under (X, Z) that is not above ``below``: the highest block top or the
    ground."""
    best, name = 0.0, "ground"
    for b in blocks.values():
        if b.contains(X, Z, 0.02):
            t = b.top_at(X, Z)
            if best < t <= below + 0.05:
                best, name = t, b.name
    return best, name


GROUP_WORDS = {"foot": "foot", "heel": "foot", "shin": "shin", "knee": "knee", "thigh": "thigh", "pelvis": "seat",
               "waist": "back", "chest": "back", "hand": "hand", "forearm": "forearm", "elbow": "elbow",
               "upperarm": "arm", "shoulder": "shoulder", "head": "head", "neck": "head"}


def contacts(prims: List[dict], blocks: Dict[str, Block], tol: float = 0.03) -> List[Tuple[str, str, np.ndarray]]:
    """(part, surface, contact point) for parts resting on the ground or a block top."""
    out = []
    seen = set()
    for pr in prims:
        y, pt = lowest(pr)
        sup, name = _support_at(blocks, pt[0], pt[2], y + tol)
        if y - sup <= tol and y - sup >= -0.25:
            base = pr["part"].split("-")[0]
            word = GROUP_WORDS.get(base, base)
            side = pr["part"].split("-")[1] if "-" in pr["part"] else ""
            nm = f"{word}-{side}" if side and word not in ("seat", "back", "head") else word
            if nm not in seen:
                seen.add(nm)
                out.append((nm, name, pt))
    return out


def _hull(pts: np.ndarray) -> np.ndarray:
    pts = np.unique(np.round(pts, 4), axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _dist_to_hull(q: np.ndarray, hull: np.ndarray) -> Tuple[float, np.ndarray]:
    if len(hull) == 1:
        return float(np.linalg.norm(q - hull[0])), hull[0]
    best, bp = 1e9, hull[0]
    inside = len(hull) >= 3
    n = len(hull)
    for i in range(n if len(hull) >= 3 else 1):
        a, b = hull[i], hull[(i + 1) % n]
        ab = b - a
        t = float(np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
        p = a + t * ab
        dd = float(np.linalg.norm(q - p))
        if dd < best:
            best, bp = dd, p
        if (ab[0] * (q[1] - a[1]) - ab[1] * (q[0] - a[0])) < 0:
            inside = False
    return (0.0, q) if inside else (best, bp)


def balance(body: Body, J, F, cts) -> str:
    c = com(body, J)
    if not cts:
        return "airborne"
    pts = []
    for nm, _, pt in cts:
        pts.append([pt[0], pt[2]])
        if nm.startswith("foot-"):          # a flat foot supports from heel to toe
            s = nm[-1]
            for j in (f"heel-{s}", f"foot-{s}"):
                if J[j][1] <= pt[1] + 0.04:
                    pts.append([J[j][0], J[j][2]])
    pts = np.array(pts)
    hull = _hull(pts)
    dist, near = _dist_to_hull(np.array([c[0], c[2]]), hull)
    if dist <= 0.05:
        return "balanced: the centre of mass is over the support"
    off = np.array([c[0] - near[0], 0, c[2] - near[1]])
    R = F["pelvis"]
    fwd = float(np.dot(off, unit([R[0, 2], 0, R[2, 2]])))
    rgt = float(np.dot(off, unit([R[0, 0], 0, R[2, 0]])))
    words = []
    if abs(fwd) > 0.03:
        words.append("ahead of" if fwd > 0 else "behind")
    if abs(rgt) > 0.03:
        words.append("to her right of" if rgt > 0 else "to her left of")
    return f"the centre of mass is {dist:.2f} m {' and '.join(words) or 'off'} the support (she would tip over " \
           f"unless moving: right for run, walk, lunge)"


def facing_words(yaw_view: float) -> str:
    a = (yaw_view + 180) % 360 - 180
    if abs(a) <= 15:
        return "faces the viewer"
    if abs(a) >= 165:
        return "back to the viewer"
    side = "right" if a > 0 else "left"
    if abs(a) <= 60:
        return f"three-quarter view, facing the picture's {side}"
    if abs(a) <= 120:
        return f"profile, facing the picture's {side}"
    return f"three-quarter back view, facing away to the picture's {side}"


def view_angles(cam: Camera, R: np.ndarray, at) -> Tuple[float, float]:
    """(yaw, pitch) of a part frame as the viewer sees it: yaw 0 faces the camera, + toward the picture's right;
    pitch + looks up."""
    fwd = unit(R[:, 2])
    toward = unit(cam.C - np.asarray(at, float))          # from the part to the camera
    upv = unit(cam.up - np.dot(cam.up, toward) * toward)
    right = np.cross(toward, upv)                          # the picture's right, seen from the part
    x, y, z = float(np.dot(fwd, right)), float(np.dot(fwd, upv)), float(np.dot(fwd, toward))
    return math.degrees(math.atan2(x, z)), math.degrees(math.asin(max(-1.0, min(1.0, y))))


def _anchor(word: str, s: str, body: Body, J, F, blocks: Dict[str, Block], sup_y: float):
    """(point, elbow pole) of a hand anchor on the figure's own body or her support."""
    sg = 1.0 if s == "r" else -1.0
    o = "l" if s == "r" else "r"
    m = body.Ht / 1.6
    h = body.h
    Pf, C, Hd = F["pelvis"], F["chest"], F["head"]
    pr, pu, pf = Pf[:, 0], Pf[:, 1], Pf[:, 2]
    cr, cu, cf = C[:, 0], C[:, 1], C[:, 2]
    hr, hu, hf = Hd[:, 0], Hd[:, 1], Hd[:, 2]
    up = np.array([0.0, 1.0, 0.0])
    lo = -0.03 * m if s == "l" else 0.0          # the left hand a little lower: hands never mirror exactly
    if word == "hip":
        return J[f"hip-{s}"] + pr * sg * 0.075 * m + pu * 0.09 * m, cr * sg - cf * 0.5
    if word == "waist":
        return J["pelvis"] + pu * 0.13 * m + pf * 0.13 * m - pr * sg * 0.03 * m, cr * sg * 0.6 - cu
    if word == "behind":
        return J["pelvis"] + pu * (0.08 * m + lo) - pf * 0.14 * m + pr * sg * 0.025 * m, cr * sg - cf * 0.6 - cu * 0.3
    if word == "chest":
        return J["chest"] + cf * 0.17 * m + cr * sg * 0.06 * m - cu * (0.05 * m - lo), cr * sg * 0.7 - cu
    if word == "cross":
        # the right forearm lies over the left one: its hand rests on the left upper arm; the left hand tucks in
        # under the right upper arm (hidden behind it)
        if s == "r":
            return J["chest"] + cf * 0.15 * m - cr * sg * 0.42 * body.shw - cu * 0.1 * m, cr * sg * 0.7 - cu + cf * 0.2
        return J["chest"] + cf * 0.06 * m - cr * sg * 0.45 * body.shw - cu * 0.15 * m, cr * sg * 0.7 - cu + cf * 0.1
    if word in ("cheek", "cheek-r", "cheek-l"):
        ss = sg if word == "cheek" else (1.0 if word == "cheek-r" else -1.0)
        return J["head"] + hr * ss * 0.33 * h + hf * 0.38 * h - hu * 0.28 * h, cr * sg * 0.3 - cu + cf * 0.4
    if word == "chin":
        return J["chin"] + hf * 0.25 * h - hu * 0.06 * h + hr * sg * 0.05 * h, cr * sg * 0.25 - cu + cf * 0.6
    if word == "mouth":
        return J["chin"] + hf * 0.3 * h + hu * 0.18 * h, cr * sg * 0.25 - cu + cf * 0.5
    if word in ("ear", "hair"):
        return J["head"] + hr * sg * 0.5 * h + hu * 0.05 * h - hf * 0.02 * h, cr * sg + cu * 0.6 + cf * 0.2
    if word == "head":
        return J["head"] + hu * 0.45 * h + hr * sg * 0.3 * h + hf * 0.1 * h, cr * sg + cu * 0.5
    if word == "above-head":
        return J["head-top"] + up * (0.28 * h + 0.03 * m * (s == "r")) + hf * 0.12 * h + hr * sg * 0.5 * h, \
            cr * sg - cf * 0.5 + cu * 0.3
    if word == "overhead":
        return J["neck"] + up * (0.42 * m + 0.07 * m * (s == "r")) + cf * 0.14 * m + cr * 0.01 * m, \
            cr * sg + cf * 0.4
    if word == "front":
        return J["pelvis"] + pu * (0.16 * m + 0.05 * m * (s == "r")) + pf * 0.32 * m, cr * sg * 0.7 - cu
    if word == "front-low":
        return J["pelvis"] - pu * (0.06 * m - lo) + pf * 0.14 * m + pr * sg * 0.03 * m, cr * sg * 0.6 - cu - cf * 0.3
    if word == "thigh":
        q = J[f"hip-{s}"] + (0.35 if s == "r" else 0.45) * (J[f"knee-{s}"] - J[f"hip-{s}"]) + up * 0.05 * m + \
            pf * 0.04 * m
        return q, cr * sg - cf * 0.5
    if word == "knee":
        return J[f"knee-{s}"] + up * 0.06 * m, cr * sg * 0.6 - cf * 0.4 + cu * 0.3
    if word == "shin":
        # wrapped round the front of the shins below the knees (hugging the knees): the hands meet in front
        mid = (J["knee-r"] + J["knee-l"]) / 2 + 0.3 * ((J["ankle-r"] + J["ankle-l"]) / 2 - (J["knee-r"] + J["knee-l"]) / 2)
        sh = J[f"knee-{s}"] + 0.3 * (J[f"ankle-{s}"] - J[f"knee-{s}"])
        q = 0.5 * (mid + sh) + pf * 0.07 * m + pr * sg * 0.015 * m
        return q, cr * sg * 0.9 - cu * 0.3
    if word == "face-side":
        # beside the face, out from the cheek at eye level (a peace sign, a wave close by): never on the face
        return J["head"] + hr * sg * 0.95 * h + hf * 0.3 * h + hu * 0.05 * h, cr * sg - cu * 0.6 - cf * 0.2
    if word == "elbow":
        return J[f"elbow-{o}"] + cf * 0.04 * m, cr * sg * 0.4 - cu
    if word in ("floor", "floor-front", "seat", "seat-behind"):
        if word == "floor-front":
            q = J[f"shoulder-{s}"] + cf * 0.12 * m + pr * sg * 0.03 * m
        elif word == "seat":
            q = J[f"hip-{s}"] + pr * sg * 0.12 * m - pf * 0.03 * m
        elif word == "seat-behind":
            q = J[f"hip-{s}"] + pr * sg * 0.05 * m - pf * 0.2 * m
        else:
            q = J[f"hip-{s}"] + pr * sg * 0.2 * m - pf * 0.14 * m
        y, _ = _support_at(blocks, q[0], q[2], J["pelvis"][1] + 0.02)
        if word.startswith("seat") and y < J["pelvis"][1] - 0.25 * m:
            y = J["pelvis"][1] - 0.1 * m            # off the block's edge: at seat height all the same
        return np.array([q[0], y + 0.06 * m, q[2]]), -cf + cr * sg * 0.4
    raise UsageError(f"unknown hand anchor {word!r}; anchors: {', '.join(ANCHORS)}",
                     "pixelcanvas pose girl --hand-r-to hip")


def _shift_upper(body: Body, J, F, d) -> None:
    """Move the hips and everything above by d (m) while the feet stay put (the legs follow by IK)."""
    keep = {s: J[f"ankle-{s}"].copy() for s in "rl"}
    legs = {f"{j}-{s}" for j in ("knee", "ankle", "heel", "foot") for s in "rl"}
    for k in J:
        if k not in legs:
            J[k] = J[k] + d
    gaps = [ik_limb(body, J, F, f"leg-{s}", keep[s] - [0, body.ah, 0]) for s in "rl"]
    drop = min(max(gaps), 0.05)
    if drop > 0.002:                       # a leg cannot reach its foot: the hips sink, the knees stay soft
        for k in J:
            if k not in legs:
                J[k] = J[k] - [0, drop + 0.01, 0]
        for s in "rl":
            ik_limb(body, J, F, f"leg-{s}", keep[s] - [0, body.ah, 0])


def rebalance(body: Body, J, F, blocks) -> float:
    """Move the hips over the feet when the centre of mass hangs off the support; returns the shift (m)."""
    total = 0.0
    for _ in range(3):
        cts = contacts(body_prims(body, J, F), blocks)
        if not cts or any(not c[0].startswith("foot") for c in cts) or float(F["pelvis"][1, 1]) < 0.7:
            return total                    # only a figure up on her feet is moved
        c = com(body, J)
        pts = []
        for nm, _, pt in cts:
            s = nm[-1]
            pts += [[J[j][0], J[j][2]] for j in (f"heel-{s}", f"foot-{s}") if J[j][1] <= pt[1] + 0.04]
            pts.append([pt[0], pt[2]])
        dist, near = _dist_to_hull(np.array([c[0], c[2]]), _hull(np.array(pts)))
        if dist <= 0.03:
            return total
        step = (np.array([near[0], near[1]]) - [c[0], c[2]]) * (1 + 0.02 / max(dist, 1e-6))
        step *= min(1.0, 0.2 / max(dist, 1e-6))
        _shift_upper(body, J, F, np.array([step[0], 0, step[1]]) * 1.25)
        total += float(np.linalg.norm(step))
    return total


def _look_angles(J, F, T) -> Tuple[float, float]:
    d = np.asarray(T, float) - J["neck-top"]
    l = F["chest"].T @ d
    turn = -math.degrees(math.atan2(l[0], l[2]))
    nod = -math.degrees(math.atan2(l[1], math.hypot(l[0], l[2])))
    return turn, nod


def _look_edits(E: dict, look, J, F, cam: Camera) -> dict:
    E = {k: dict(v) for k, v in E.items()}
    if look in ("up", "down", "ahead", None):
        if look == "ahead":
            for j in ("neck", "head"):
                E.setdefault(j, {})["turn"] = 0.0
        return E
    keep_nod = None
    if look in ("left", "right"):              # the picture's left / right, a little toward the viewer
        side = -1.0 if look == "left" else 1.0
        T = J["head"] + cam.right * 4.0 * side - cam.fwd * 1.5
        keep_nod = float(E.get("head", {}).get("nod", 0.0))
    elif isinstance(look, (list, tuple)):
        T = cam.point_at_depth(look[0], look[1], float(cam.to_cam(J["head"])[0, 2]))
    else:                                           # camera / back: at the viewer
        T = cam.C
    turn, nod = _look_angles(J, F, T)
    if keep_nod is not None:
        nod = keep_nod / 0.6
    if look == "back" or abs(turn) > 140:          # far round: the chest turns too (over the shoulder)
        # only as far as the face needs to come within FACE_AWAY of the viewer: the back stays three-quarters to
        # the viewer and the head turns over the shoulder (not the chest swung round into profile)
        extra = float(np.clip(abs(turn) - 140, 0, 45)) * (1 if turn > 0 else -1)
        if look == "back":
            extra = 35.0 * (1 if turn > 0 else -1) if abs(extra) < 35 else extra
        _add(E, "spine", "twist", 0.6 * extra)
        _add(E, "chest", "twist", 0.4 * extra)
        turn -= extra
    if look != "back":
        turn, nod = _cheat_to_viewer(turn, nod, J, F, cam)
    turn = float(np.clip(turn, -105, 105))
    nod = float(np.clip(nod, -60, 60))
    E.setdefault("neck", {}).update({"turn": 0.42 * turn, "nod": 0.4 * nod})
    E.setdefault("head", {}).update({"turn": 0.58 * turn, "nod": 0.6 * nod})
    return E


# how far a looking face may turn away from the viewer: artists cheat the head toward the camera and let the eyes
# do the rest of the looking (a three-quarter view at most; up and down a little)
FACE_AWAY = {"turn": 50.0, "up": 20.0, "down": 16.0}


def _cheat_to_viewer(turn: float, nod: float, J, F, cam: Camera) -> Tuple[float, float]:
    """(turn, nod) of the head on the chest, kept within FACE_AWAY of the head's angles toward the camera."""
    turn_c, nod_c = _look_angles(J, F, cam.C)
    if abs(turn_c) <= 105:
        turn = float(np.clip(turn, turn_c - FACE_AWAY["turn"], turn_c + FACE_AWAY["turn"]))
    nod = float(np.clip(nod, nod_c - FACE_AWAY["up"], nod_c + FACE_AWAY["down"]))
    return turn, nod


def _cheat_nod(E: dict, J, F, cam: Camera) -> dict:
    """--look up / down: the head's nod (neck + head) kept within FACE_AWAY of the nod toward the camera."""
    E = {k: dict(v) for k, v in E.items()}
    nod = float(E.get("neck", {}).get("nod", 0.0)) + float(E.get("head", {}).get("nod", 0.0))
    _, nod_c = _look_angles(J, F, cam.C)
    want = float(np.clip(nod, nod_c - FACE_AWAY["up"], nod_c + FACE_AWAY["down"]))
    if abs(want - nod) > 0.5:
        _add(E, "neck", "nod", 0.4 * (want - nod))
        _add(E, "head", "nod", 0.6 * (want - nod))
    return E


def solve_figure(spec: dict, cam: Camera, blocks: Dict[str, Block], others: Dict[str, dict]) -> dict:
    """``spec['fit'] = [x0, y0, x1, y1]`` (0-1000): the figure is placed and scaled so its drawn extent fills that
    box (feet on its bottom edge, centred); otherwise as _solve_figure."""
    fit = spec.get("fit")
    if not fit:
        return _solve_figure(spec, cam, blocks, others)
    x0, y0, x1, y1 = [float(v) for v in fit]
    pc = cam.place_cam()
    s2 = {k: v for k, v in spec.items() if k != "fit"}
    s2["at"] = [(x0 + x1) / 2, y1]
    s2["on"] = None
    s2["height"] = float(spec.get("height") or 1.6)
    res = None
    for _ in range(6):
        res = _solve_figure(s2, cam, blocks, others)
        bx = figure_extent(res, pc)
        h, w = max(bx[3] - bx[1], 1.0), max(bx[2] - bx[0], 1.0)
        s2["height"] = float(np.clip(s2["height"] * min((y1 - y0) / h, (x1 - x0) / w), 0.3, 4.0))
        s2["at"] = [s2["at"][0] + (x0 + x1) / 2 - (bx[0] + bx[2]) / 2, s2["at"][1] + y1 - bx[3]]
        if pc.ground_point(s2["at"][0], s2["at"][1]) is None:
            s2["at"][1] = pc.horizon + 5
    res = _solve_figure(s2, cam, blocks, others)
    res["fit"] = {"height": s2["height"], "at": [round(v, 1) for v in s2["at"]]}
    return res


def figure_extent(res: dict, cam: Camera) -> Tuple[float, float, float, float]:
    """The figure's drawn box in 0-1000 units (joints, head top, hands, feet, with a margin for the flesh)."""
    J = res["J"]
    keys = [k for k in J if not k.startswith(("hip-", "spine"))]
    U = cam.project_units(np.array([J[k] for k in keys]))
    r = res["body"].r["thigh"]
    z = float(cam.to_cam(J["pelvis"])[0, 2])
    m = cam.f * r / max(z, 0.1) * 1000.0 / max(cam.W, cam.H)
    ht = cam.project_units(np.array([J["head-top"]]))[0]
    return (float(U[:, 0].min() - m), float(min(U[:, 1].min(), ht[1]) - m), float(U[:, 0].max() + m),
            float(U[:, 1].max() + m * 0.5))


def frame_lines(res: dict, cam: Camera) -> List[str]:
    """Parts the picture's frame cuts, one line, with an --at that brings the figure in (none in a framed shot: the
    frame cuts what the shot leaves out on purpose)."""
    if cam.placer is not None:
        return []
    J = res["J"]
    names = ["head-top", "hand-r", "hand-l", "foot-r", "foot-l", "heel-r", "heel-l", "elbow-r", "elbow-l", "knee-r",
             "knee-l"]
    U = {k: cam.project_units(np.array([J[k]]))[0] for k in names}
    cut = [k for k, u in U.items() if not (0 <= u[0] <= 1000 and 0 <= u[1] <= 1000)]
    if not cut:
        return []
    x0, y0, x1, y1 = figure_extent(res, cam)
    dx = (-x0 + 20 if x0 < 0 else 0) + (1000 - x1 - 20 if x1 > 1000 else 0)
    dy = (-y0 + 20 if y0 < 0 else 0) + (1000 - y1 - 10 if y1 > 1000 else 0)
    at = res.get("at_units")
    sug = f"--at {at[0] + dx:.0f},{at[1] + dy:.0f}" if at else "--at x,y further in"
    if y1 - y0 > 980 or x1 - x0 > 980:
        sug = f"--fit 50,30,950,980 (or a smaller --height)"
    side = []
    if x0 < 0:
        side.append("left")
    if x1 > 1000:
        side.append("right")
    if y0 < 0:
        side.append("top")
    if y1 > 1000:
        side.append("bottom")
    return [f"the frame cuts {', '.join(sorted(set(k.split('-')[0] for k in cut)))} at the {'/'.join(side)}: "
            f"{sug}, or --fit x0,y0,x1,y1"]


# ============================================================================================ framing

# shot -> (where the frame's bottom edge cuts the body, head room, bottom margin, nearest camera distance in metres)
# the cut is a point on the body: (joint a, joint b, t) = a + t (b - a); None = the whole figure (feet in the frame)
SHOTS = {
    "full": (None, 0.05, 0.04, 2.6),
    "knee": (("hip", "knee", 1.05), 0.06, 0.0, 2.2),
    "cowboy": (("hip", "knee", 0.55), 0.06, 0.0, 2.0),
    "medium": (("pelvis", "spine", 0.0), 0.07, 0.0, 1.7),
    "bust": (("chest", "spine", 0.45), 0.08, 0.0, 1.5),
    "closeup": (("neck", "chest", 0.55), 0.07, 0.0, 1.3),
}
SHOT_ALIAS = {"long": "full", "full-body": "full", "fullbody": "full", "wide": "full", "american": "cowboy",
              "thigh": "cowboy", "thighs": "cowboy", "three-quarter": "knee", "knees": "knee", "mid": "medium",
              "waist": "medium", "half": "medium", "upper-body": "medium", "upperbody": "medium", "chest": "bust",
              "portrait": "bust", "medium-closeup": "bust", "close-up": "closeup", "close": "closeup",
              "face": "closeup", "head": "closeup"}


def shot_key(word: str) -> Optional[str]:
    w = str(word or "").strip().lower()
    w = SHOT_ALIAS.get(w, w)
    return w if w in SHOTS else None


def _cut_points(J, shot: str) -> List[np.ndarray]:
    cut = SHOTS[shot][0]
    if cut is None:
        return []
    a, b, t = cut
    out = []
    for s in ("r", "l") if a in ("hip", "knee") else ("",):
        ka = f"{a}-{s}" if s else a
        kb = f"{b}-{s}" if s and b in ("hip", "knee") else b
        out.append(J[ka] + t * (J[kb] - J[ka]))
    return out


def _frame_points(res: dict, shot: str) -> Tuple[np.ndarray, List[np.ndarray]]:
    """The points a shot keeps in the picture (joints above the cut, the head with its hair, the hands) and the cut
    points (the frame's bottom edge)."""
    J = res["J"]
    cuts = _cut_points(J, shot)
    ylim = min(float(c[1]) for c in cuts) - 0.02 if cuts else -1e9
    up = np.array([0.0, 1.0, 0.0])
    hd = J["head"]
    r = 0.6 * float(np.linalg.norm(J["head-top"] - J["chin"]))       # the head's half width with its hair
    pts = [J["head-top"] + up * 0.05, hd + np.array([r, 0, 0]), hd - np.array([r, 0, 0])]
    for k, v in J.items():
        if k.startswith("spine") or k in ("head-top",):
            continue
        if shot in ("bust", "closeup") and k.startswith(("elbow", "wrist", "hand")):
            continue                               # a near shot frames the face: a raised hand may leave it
        if float(v[1]) >= ylim:
            pts.append(v)
            if k.startswith("hand-") and float(v[1]) > float(J["head-top"][1]) - 0.05 and \
                    shot not in ("bust", "closeup"):
                pts.append(v + up * 0.16)          # a hand over the head holds something up there (a bag, a sword)
    prop = (PRESETS.get(res.get("preset") or "", {}) or {}).get("prop")
    if prop and prop[0] in ("sword", "stick", "bow") and shot not in ("bust", "closeup"):
        # a held blade or bow stays in the picture (its tip over the head, its end out to the side)
        try:
            for pr in prop_prims(prop[0], prop[1], None, res["body"], J, res["F"], "frame"):
                c = np.asarray(pr["c"], float)
                A = np.asarray(pr["A"], float)
                for q in (c, c + A[:, 1], c - A[:, 1]):
                    if float(q[1]) >= ylim:
                        pts.append(q)
        except Exception:  # noqa: BLE001 - framing never fails on a prop
            pass
    if prop and prop[0] == "umbrella" and shot not in ("bust", "closeup"):
        g = J[f"hand-{prop[1] if prop[1] in ('r', 'l') else 'r'}"]
        top = g + up * (PROP_KINDS["umbrella"] + 0.05)  # the canopy over her head
        pts += [top, top + np.array([0.5, 0, 0]), top - np.array([0.5, 0, 0])]
    sh = [J["shoulder-r"], J["shoulder-l"]]
    for v in sh:                                   # the shoulders' flesh
        if float(v[1]) >= ylim:
            d = v - J["neck"]
            d[1] = 0
            n = float(np.linalg.norm(d))
            if n > 1e-6:
                pts.append(v + d / n * 0.07)
    return np.array(pts), cuts


def frame_camera(base: Camera, solved: List[dict], shot: str) -> Tuple[Camera, List[str]]:
    """The camera of a framed shot: it keeps the base camera's eye height and tilt, walks over the ground to the
    figures (x, z), shifts the lens (the horizon) and, nearer than the shot's nearest distance, narrows the lens, so
    the figures fill the picture from the head to the shot's cut (feet, knees, thighs, waist, chest, shoulders)."""
    if not solved:
        return base, []
    _, mt, mb, dmin = SHOTS[shot]
    W, H = base.W, base.H
    ms = 0.05
    tw, ty0, ty1 = 1000.0 * (1 - 2 * ms), 1000.0 * mt, 1000.0 * (1 - mb)
    th = ty1 - ty0
    x, z, hz, fov = base.x, base.z, base.horizon, base.fov
    pts_all, cuts_all = [], []
    for res in solved:
        P, c = _frame_points(res, shot)
        pts_all.append(P)
        cuts_all += c
    P = np.concatenate(pts_all, 0)
    Cp = np.array(cuts_all) if cuts_all else None
    cam = base
    for _ in range(40):
        cam = Camera(W, H, hz, base.eye, fov, base.tilt, x, z)
        U = cam.project_units(P)
        q = cam.to_cam(P)[:, 2]
        top, left, right = float(U[:, 1].min()), float(U[:, 0].min()), float(U[:, 0].max())
        bottom = float(cam.project_units(Cp)[:, 1].max()) if Cp is not None else float(U[:, 1].max())
        h, w = max(bottom - top, 1.0), max(right - left, 1.0)
        sc = max(h / th, w / tw)
        zc = float(np.median(q))
        # nearer or farther along the view; nearer than the shot's nearest distance (or back past where the
        # camera stood) the lens narrows (widens) instead
        sc = sc ** 0.8
        want = zc * sc
        d_new = float(np.clip(want, dmin, zc + (z - min(base.z, 0.0))))
        z += zc - d_new
        k = want / max(d_new, 1e-6)
        fov = float(np.clip(2 * math.degrees(math.atan(math.tan(math.radians(fov) / 2) * k)), 6.0, 110.0))
        # across: centre the figures
        x += ((left + right) / 2 - 500.0) / 1000.0 * W / cam.f * zc
        # up and down: the lens shift (horizon); the whole figure keeps its feet on the bottom margin, a cut shot
        # its head room
        if Cp is None:
            hz += 0.8 * (ty1 - bottom)
        elif w / tw > h / th * 1.02:
            hz += 0.8 * (ty0 - top)
        else:
            hz += 0.8 * ((ty0 - top) + (ty1 - bottom)) / 2
    cam = Camera(W, H, hz, base.eye, fov, base.tilt, x, z)
    cam.placer = base
    U = cam.project_units(P)
    cut = f", cut at {cam.project_units(Cp)[:, 1].max():.0f}" if Cp is not None else ""
    lines = [f"framed {shot}: the camera walks to x {x:.2f} m, z {z:.2f} m (eye {base.eye:g} m), fov {fov:.0f}, "
             f"horizon {hz:.0f}; the figures from {U[:, 1].min():.0f}{cut}"]
    return cam, lines


def _solve_figure(spec: dict, cam: Camera, blocks: Dict[str, Block], others: Dict[str, dict]) -> dict:
    """Pose a figure from its spec: {preset, edits, mods, at [x,y units], height, heads, yaw, mirror, on, targets
    {limb: target}, lift}. ``mods`` = {lean, twist, bend, look, energy, arm-r/l, leg-r/l}. ``others`` = solved
    figures by subject (targets may name one). Returns J, F, prims, body, notes, clamps, ik lines, contacts,
    balance, support, check (problems, one line each)."""
    pk = preset_key(spec.get("preset") or "stand")
    pre = PRESETS[pk]
    mods = dict(spec.get("mods") or {})
    E = gesture(pre["edits"], pre) if spec.get("gesture", True) else dict(pre["edits"])
    reach = dict(pre.get("reach") or {})
    if spec.get("mirror"):
        E = mirror_edits(E)
        reach = {("l" if s == "r" else "r"): w for s, w in reach.items()}
    E, arm_reach = apply_mods(E, mods)
    for s in "rl":
        if mods.get(f"arm-{s}"):                    # an arm descriptor replaces the preset's anchor for that hand
            reach.pop(s, None)
    reach.update(arm_reach)
    E = merge_edits(E, spec.get("edits") or {})
    look = mods.get("look")
    E0, clamps = clamp_edits(E)
    res = _place(spec, pk, pre, E0, reach, cam, blocks, others)
    contact = pre.get("contact")
    if contact in ("forearms", "elbow-l", "elbow-r") and spec.get("on") in blocks:
        # lean onto the block: bend at the hips (forearms) or to the side (an elbow) until the arm meets its top
        body = res["body"]
        for _ in range(5):
            gap = res.get("contact_gap", 0.0)
            if abs(gap) < 0.03:
                break
            d = math.degrees(math.atan2(gap, 0.45 * body.Ht))
            if contact == "forearms":
                _add(E, "spine", "bend", 0.7 * d)
                _add(E, "pelvis", "bend", 0.3 * d)
            else:
                _add(E, "spine", "side", d * (1 if contact == "elbow-l" else -1))
            E0, clamps = clamp_edits(E)
            res = _place(spec, pk, pre, E0, reach, cam, blocks, others)
        res["ik"] = [ln for ln in res["ik"] if "the top of" not in ln] + \
            ([f"the {contact} stay {abs(res['contact_gap']):.2f} m {'above' if res['contact_gap'] > 0 else 'below'} "
              f"the top of {spec['on']} at the body's limits"] if abs(res.get("contact_gap", 0)) > 0.06 else [])
    if look is not None:
        E1, clamps = clamp_edits(_look_edits(E, look, res["J"], res["F"], cam) if look not in ("up", "down") else
                                 _cheat_nod(E, res["J"], res["F"], cam))
        gap = res.get("contact_gap")
        res = _place(spec, pk, pre, E1, reach, cam, blocks, others)
        res["contact_gap"] = res.get("contact_gap", gap)
    # a hand that cannot reach its target: the chest leans toward it (bend and side bend at the waist)
    for _ in range(3):
        short = [(s, T, g) for s, (T, g) in (res.get("arm_gaps") or {}).items() if g > 0.015]
        if not short:
            break
        body = res["body"]
        L = float(np.linalg.norm(res["J"]["neck"] - res["J"]["pelvis"]))
        for s, T, g in short:
            d = np.asarray(T) - res["J"][f"shoulder-{s}"]
            loc = res["F"]["pelvis"].T @ d
            hz = math.hypot(loc[0], loc[2]) or 1.0
            step = min(g * 1.3, 0.25)
            _add(E, "spine", "bend", math.degrees(math.asin(min(1.0, step * loc[2] / hz / L))))
            _add(E, "spine", "side", -math.degrees(math.asin(max(-1.0, min(1.0, step * loc[0] / hz / L)))))
        E0, clamps = clamp_edits(E)
        res = _place(spec, pk, pre, E0, reach, cam, blocks, others)
        del body
    # an arm lost behind the torso (a three-quarter back view, an arm swung across): it swings out until it shows
    user_arms = {k.split("-")[1] for k in (spec.get("edits") or {}) if k.startswith(("arm-", "elbow-"))}
    anchored = set(reach) | {k.split("-")[1] for k in (spec.get("targets") or {})}
    opened = []
    together = float(np.linalg.norm(res["J"]["hand-r"] - res["J"]["hand-l"])) < 0.3 * res["body"].Ht / 1.6
    for _ in range(4):
        cov = silhouette(res, cam)
        lost = [s for s in "rl" if cov.get(f"arm-{s}", 0) > SIL_LIMIT["arm"] and s not in user_arms and
                s not in anchored and not together and not str(pre["desc"]).startswith(("holding", "carrying"))]
        if not lost:
            break
        for s in lost:
            _add(E, f"arm-{s}", "raise", 16)
            fw = E.get(f"arm-{s}", {}).get("forward", 0.0)
            _add(E, f"arm-{s}", "forward", 8 if fw >= 0 else -8)
            opened.append(s)
        E0, clamps = clamp_edits(E)
        res = _place(spec, pk, pre, E0, reach, cam, blocks, others)
    if opened:
        res["ik"].append("swung out to show past the torso: " + ", ".join(f"arm-{s}" for s in sorted(set(opened))))
    res["clamps"] = clamps
    at = spec.get("at")
    res["at_units"] = list(at) if at else None
    res["check"] = check_pose(res, blocks) + view_check(res, cam) + silhouette_lines(res, cam) + \
        frame_lines(res, cam)
    return res


def view_check(res: dict, cam: Camera) -> List[str]:
    """Limbs pointing at the camera lose their shape: one line per limb shortened under a third."""
    out = []
    J = res["J"]
    for limb, (a, m, b) in (("arm", ("shoulder", "elbow", "wrist")), ("leg", ("hip", "knee", "ankle"))):
        for s in "rl":
            pts = np.array([J[f"{a}-{s}"], J[f"{m}-{s}"], J[f"{b}-{s}"]])
            P, z = cam.project(pts)
            seen = full = 0.0
            for i in range(2):              # each bone's drawn length against its length across the view
                L = float(np.linalg.norm(pts[i + 1] - pts[i]))
                full += cam.f * L / max(float(z[i:i + 2].mean()), 0.1)
                seen += float(np.linalg.norm(P[i + 1] - P[i]))
            r = seen / max(full, 1e-6)
            if r < 0.25:
                out.append(f"{limb}-{s} points at the camera (seen at {r:.0%} of its length): turn --yaw 20 or "
                           f"swing it aside for a readable shape")
    return out


def silhouette(res: dict, cam: Camera, size: int = 160) -> Dict[str, float]:
    """How much of each limb's drawn shape is covered by the other limb of the pair or by the torso: {'leg-r':
    0.4, ...} (0 = clear, 1 = hidden in the other shape). Measured on a small raster of the projected bones drawn
    at their thickness."""
    import cv2
    J, body = res["J"], res["body"]
    names = list(J)
    P, _ = cam.project(np.array([J[k] for k in names]))
    U = {k: P[i] for i, k in enumerate(names)}
    lo, hi = P.min(0), P.max(0)
    sc = (size - 8) / max(float((hi - lo).max()), 1e-6)

    def px(k):
        return tuple(int(round(v)) for v in (U[k] - lo) * sc + 4)
    z = float(cam.to_cam(J["pelvis"])[0, 2])
    w = lambda r: max(1, int(round(2 * r * cam.f / max(z, 0.1) * sc)))      # noqa: E731
    H = W = size

    def chain(js, rads):
        m = np.zeros((H, W), np.uint8)
        for (a, b), r in zip(zip(js[:-1], js[1:]), rads):
            cv2.line(m, px(a), px(b), 1, w(r))
        return m > 0
    R = body.r
    torso = np.zeros((H, W), np.uint8)
    hw = body.shw * 0.85
    ch = J["neck"] - J["pelvis"]
    pts = [J["shoulder-r"], J["shoulder-l"], J["hip-l"] + (J["hip-l"] - J["pelvis"]) * 0.6,
           J["hip-r"] + (J["hip-r"] - J["pelvis"]) * 0.6]
    pp, _ = cam.project(np.array(pts))
    cv2.fillConvexPoly(torso, np.round((pp - lo) * sc + 4).astype(np.int32), 1)
    torso = torso > 0
    del hw, ch
    limbs = {}
    for s in "rl":
        limbs[f"arm-{s}"] = chain([f"shoulder-{s}", f"elbow-{s}", f"wrist-{s}"], [R["upperarm"], R["forearm"]])
        limbs[f"leg-{s}"] = chain([f"hip-{s}", f"knee-{s}", f"ankle-{s}"], [R["thigh"] * 0.8, R["shin"]])
    out = {}
    for k, m in limbs.items():
        n = int(m.sum())
        if n == 0:
            continue
        kind, s = k.split("-")
        o = "l" if s == "r" else "r"
        other = limbs[f"{kind}-{o}"]
        if kind == "arm":
            near = J[f"shoulder-{s}"]                         # the part of the arm beside the shoulder is always in
            m = m.copy()
            cv2.circle(m.view(np.uint8), px(f"shoulder-{s}"), w(R["upperarm"]) * 2, 0, -1)
            m = m > 0
            n = max(int(m.sum()), 1)
            cover = (m & torso).sum() / n
            del near
        else:
            m2 = m.copy().view(np.uint8)
            cv2.circle(m2, px(f"hip-{s}"), w(R["thigh"]) * 2, 0, -1)    # the legs always meet at the crotch
            m = m2 > 0
            n = max(int(m.sum()), 1)
            cover = (m & other).sum() / n
        out[k] = float(cover)
    return out


SIL_LIMIT = {"leg": 0.5, "arm": 0.8}


def silhouette_lines(res: dict, cam: Camera) -> List[str]:
    """Limbs lost in the silhouette: a leg over the other leg (moving and airborne figures; legs standing together
    are meant to touch), an arm inside the torso's outline (not one placed on the body on purpose)."""
    cov = silhouette(res, cam)
    pre = PRESETS[res["preset"]]
    anchored = set((res.get("reach") or {}).keys()) | {k.split("-")[1] for k in (res.get("targets") or {})}
    out = []
    for k, v in cov.items():
        kind, s = k.split("-")
        if kind == "leg" and not (pre.get("dynamic") or pre["rest"] == "air"):
            continue
        if kind == "arm" and s in anchored:
            continue
        if v > SIL_LIMIT[kind]:
            what = "the other leg" if kind == "leg" else "the torso"
            out.append(f"{k} merges with {what} ({v:.0%} overlapped): turn --yaw 35 / -35, or --{k} "
                       f"{'forward' if kind == 'leg' else 'out'}")
    return out


def _place(spec, pk, pre, E, reach, cam, blocks, others) -> dict:
    body = Body(float(spec.get("height") or 1.6), float(spec.get("heads") or 6.5))
    yaw = spec.get("yaw")
    if yaw is None:
        yaw = pre.get("yaw") or 0.0
        if spec.get("mirror") and pre.get("yaw"):
            yaw = -yaw
    yaw = float(yaw)
    J, F = fk(body, E, yaw)
    notes: List[str] = []
    on = spec.get("on")
    blk = blocks.get(on) if on else None
    if on and blk is None:
        notes.append(f"there is no block {on!r} (blocks: {', '.join(blocks) or 'none'}): standing on the ground")
    contact = pre.get("contact") if blk is not None else None
    contact_gap = 0.0
    stand_blk = None if contact else blk            # a lean contact stands on the ground beside the block
    at = spec.get("at")
    # where the figure stands: --at seen on the support's top plane, or the block's top centre
    sup_y = 0.0
    if stand_blk is not None:
        tc = stand_blk.top_centre()
        if at is not None:
            g = cam.place_cam().ground_point(at[0], at[1], tc[1])
            if g is None:
                raise UsageError(f"--at {at[0]:g},{at[1]:g} is above the top of {on} as seen from the camera; give "
                                 f"a point lower in the picture", f"pixelcanvas pose girl --on {on}")
            if not stand_blk.contains(g[0], g[2]) and stand_blk.kind not in ("cylinder", "railing") and                     stand_blk.kind not in POST_KINDS:
                # the point seen beside the block: the nearest point of its top (you said --on it)
                w_, d_, _ = stand_blk.size
                q = stand_blk.local([g[0], 0.0, g[2]])
                q = [float(np.clip(q[0], -w_ / 2 + 0.25, w_ / 2 - 0.25)), 0.0, float(np.clip(q[2], 0.15, d_ - 0.1))]
                c = stand_blk.world(q)
                g = np.array([c[0], stand_blk.top_at(c[0], c[2]), c[2]])
            target = g
            sup_y = stand_blk.top_at(g[0], g[2])
        else:
            target, sup_y = tc, tc[1]
    else:
        if at is None:
            at = [500.0, 950.0]
        pc = cam.place_cam()
        g = pc.ground_point(at[0], at[1], 0.0)
        if g is None:
            raise UsageError(f"--at {at[0]:g},{at[1]:g} is not on the ground: it must be below the horizon "
                             f"(y > {pc.horizon:.0f})", f"pixelcanvas pose girl --at 500,{min(990, pc.horizon + 300):.0f}")
        target = g
    rest = pre["rest"]
    lift = float(spec.get("lift") if spec.get("lift") is not None else pre.get("lift", 0.0))
    prims = body_prims(body, J, F)
    if rest == "seat" and stand_blk is not None or rest == "floor":
        ys = [lowest(p)[0] for p in prims if p["part"] in ("pelvis",)]
        ys += [lowest(p)[0] + 0.01 for p in prims if p["part"].startswith("thigh")]   # nor the thighs into the seat
        dy = sup_y - min(ys)
    else:
        dy = sup_y + (lift if rest == "air" or lift else 0.0) - min(lowest(p)[0] for p in prims)
    for k in J:
        J[k] = J[k] + [0, dy, 0]
    prims = body_prims(body, J, F)
    # the anchor in the ground plane: the middle of what rests on the support (the pelvis when seated or flying)
    if rest == "seat" and stand_blk is not None or rest in ("air", "floor") or lift > 0:
        anc = J["pelvis"]
    else:
        lows = [lowest(p) for p in prims]
        m = min(v for v, _ in lows)
        pts = np.array([pt for v, pt in lows if v <= m + 0.03])
        anc = pts.mean(0)
    dx, dz = target[0] - anc[0], target[2] - anc[2]
    for k in J:
        J[k] = J[k] + [dx, 0, dz]
    ik_lines: List[str] = []
    arm_gaps: Dict[str, Tuple[np.ndarray, float]] = {}
    # seated on a block: slide forward until the knees clear its front edge (the thighs rest on the seat)
    if rest == "seat" and stand_blk is not None:
        fw = np.array([F["pelvis"][0, 2], 0.0, F["pelvis"][2, 2]])
        fw = unit(fw) if np.linalg.norm(fw) > 1e-6 else fw
        for _ in range(8):
            kn = [J[f"knee-{s}"] for s in "rl" if float(np.dot(J[f"knee-{s}"] - J["pelvis"], fw)) > 0.05]
            if not kn or not any(stand_blk.contains(k[0], k[2], 0.03) for k in kn):
                break
            nxt = J["pelvis"] + fw * 0.04
            if not stand_blk.contains(nxt[0], nxt[2], -0.04):
                break                       # the seat would leave the block
            for k in J:
                J[k] = J[k] + fw * 0.04
    # seated with feet on a floor: the feet go down to what is below them
    if rest == "seat" and stand_blk is not None and pre.get("plant"):
        for s in "rl":
            ank = J[f"ankle-{s}"]
            fy, fname = _support_at(blocks, ank[0], ank[2], J["pelvis"][1] - 0.15)
            floor = fy
            if abs((J[f"heel-{s}"][1]) - floor) > 0.02:
                tgt = np.array([ank[0], floor, ank[2]])
                gap = ik_limb(body, J, F, f"leg-{s}", tgt)
                if gap > 0.01:
                    ik_lines.append(f"foot-{s} does not reach the {fname} ({gap:.2f} m short): the legs hang")
    # sitting on the floor: a leg that would go into the ground is lifted onto it
    if rest == "floor":
        for s in "rl":
            low = min(lowest(p)[0] for p in body_prims(body, J, F) if p["part"].endswith(f"-{s}") and
                      p["part"].startswith(("shin", "foot", "knee", "heel", "toe", "ankle")))
            if low < sup_y - 0.005:
                ik_limb(body, J, F, f"leg-{s}", J[f"ankle-{s}"] - [0, body.ah - (sup_y - low), 0])
    # standing with both feet down: a foot a little above the support is pulled down onto it
    if rest == "feet" and not lift and pre.get("plant"):
        for s in "rl":
            low = min(J[f"heel-{s}"][1], J[f"foot-{s}"][1])
            fy, _ = _support_at(blocks, J[f"ankle-{s}"][0], J[f"ankle-{s}"][2], low)
            if 0.01 < low - fy < 0.25:
                ik_limb(body, J, F, f"leg-{s}", J[f"ankle-{s}"] - [0, low - fy + body.ah, 0])
        under = sup_y - min(lowest(p)[0] for p in body_prims(body, J, F))
        if under > 0:                       # a planted foot's sole never goes into the ground
            for k in J:
                J[k] = J[k] + [0, under, 0]
    # balance: a figure standing still keeps her centre of mass over her feet (the hips move, the feet stay)
    shifted = 0.0
    if rest == "feet" and not lift and not pre.get("dynamic") and spec.get("balance", True) and \
            J["pelvis"][1] - sup_y > 0.6 * body.y_hip:
        shifted = rebalance(body, J, F, blocks)
    # a lean contact: the named part goes against the block
    if contact:
        if contact == "back":
            P = J["chest"] - F["chest"][:, 2] * 0.12 * body.Ht / 1.6
        elif contact == "forearms":
            P = (J["wrist-r"] + J["wrist-l"] + J["elbow-r"] + J["elbow-l"]) / 4
        else:
            P = J[contact.replace("elbow", "elbow")]
        Q = blk.closest(P)
        d = Q - P
        d[1] = 0.0
        for k in J:
            J[k] = J[k] + d
        if contact in ("forearms", "elbow-l", "elbow-r"):
            top = float(blk.top_centre()[1])
            gap = float(P[1] - top) if contact != "forearms" else float(P[1] - top - 0.04)
            contact_gap = gap
            if abs(gap) > 0.06:
                ik_lines.append(f"the {contact} are {abs(gap):.2f} m {'above' if gap > 0 else 'below'} the top of "
                                f"{on} (block {on} --size w,d,h changes its height)")
    for s, word in reach.items():
        T, pole = _anchor(word, s, body, J, F, blocks, sup_y)
        gap = ik_limb(body, J, F, f"arm-{s}", T, pole)
        if gap > 0.03:
            ik_lines.append(f"hand-{s} is {gap:.2f} m short of the {word}")
    for limb_name, tgt in (spec.get("targets") or {}).items():
        aw = anchor_key(tgt) if isinstance(tgt, str) and limb_name.startswith(("hand", "arm")) else None
        if aw and aw not in blocks and aw not in others:
            s = limb_name.split("-")[1]
            T, pole = _anchor(aw, s, body, J, F, blocks, sup_y)
            gap = ik_limb(body, J, F, f"arm-{s}", T, pole)
            ik_lines.append(f"hand-{s} to the {aw}" + (f": {gap:.2f} m short" if gap > 0.03 else ""))
            continue
        T, what = _target_point(limb_name, tgt, J, cam, blocks, others)
        if T is None:
            ik_lines.append(f"{limb_name}: {what}")
            continue
        gap = ik_limb(body, J, F, limb_name.replace("hand", "arm").replace("foot", "leg"), T)
        if limb_name.startswith(("hand", "arm")):
            arm_gaps[limb_name.split("-")[1]] = (np.asarray(T, float), gap)
        ik_lines.append(f"{limb_name.replace('arm', 'hand').replace('leg', 'foot')} reaches {what}" +
                        (f": {gap:.2f} m out of reach, the arm points straight at it" if gap > 0.01 else ""))
    prims = body_prims(body, J, F)
    if rest in ("feet", "floor") and not lift and stand_blk is None:
        # after IK and the balance shift: the lowest part rests exactly on the support again
        under = sup_y - min(lowest(p)[0] for p in prims)
        if -0.06 < under:
            for k in J:
                J[k] = J[k] + [0, under, 0]
            prims = body_prims(body, J, F)
    cts = contacts(prims, blocks)
    lowy = min(lowest(p)[0] for p in prims)
    bal = balance(body, J, F, cts)
    if bal == "airborne":
        bal = f"airborne: {lowy:.2f} m above the ground"
    elif shifted > 0.01 and bal.startswith("balanced"):
        bal += f" (hips moved {shifted:.2f} m over the feet)"
    return {"J": J, "F": F, "body": body, "prims": prims, "preset": pk, "edits": E, "clamps": [], "notes": notes,
            "ik": ik_lines, "contacts": cts, "balance": bal, "yaw": yaw, "support": on if blk is not None else "ground",
            "sup_y": sup_y, "lift": lift, "targets": dict(spec.get("targets") or {}), "reach": dict(reach),
            "contact_gap": contact_gap, "arm_gaps": arm_gaps}


def check_pose(res: dict, blocks: Dict[str, Block]) -> List[str]:
    """Problems with a solved pose, one short line each (empty: plausible)."""
    out: List[str] = []
    J, F, body, pre = res["J"], res["F"], res["body"], PRESETS[res["preset"]]
    prims = res["prims"]
    m = body.Ht / 1.6
    for s in "rl":
        th, sh = J[f"knee-{s}"] - J[f"hip-{s}"], J[f"ankle-{s}"] - J[f"knee-{s}"]
        bend = math.degrees(math.acos(float(np.clip(np.dot(unit(th), unit(sh)), -1, 1))))
        if bend > 8 and float(np.dot(np.cross(th, sh), F[f"leg-{s}"][:, 0])) < 0:
            out.append(f"knee-{s} bends backward ({bend:.0f} deg)")
        ua, fa = J[f"elbow-{s}"] - J[f"shoulder-{s}"], J[f"wrist-{s}"] - J[f"elbow-{s}"]
        eb = math.degrees(math.acos(float(np.clip(np.dot(unit(ua), unit(fa)), -1, 1))))
        if eb > 8 and float(np.dot(np.cross(ua, fa), F[f"arm-{s}"][:, 0])) > 0 and \
                not (pre.get("reach") or {}).get(s) and s not in {k[-1] for k in (res.get("targets") or {})}:
            out.append(f"elbow-{s} bends backward ({eb:.0f} deg)")
    for pr in prims:
        if not pr["part"].startswith(("foot", "shin", "knee", "hand", "pelvis")):
            continue
        y, pt = lowest(pr)
        sup, name = _support_at(blocks, pt[0], pt[2], y + 0.3)
        if name != "ground" and not blocks[name].contains(pt[0], pt[2], -0.04):
            continue                        # at the block's edge, hanging over it: not inside
        if y < sup - 0.03 and y > sup - 0.6:
            out.append(f"{pr['part']} is {sup - y:.2f} m into the {name}")
            break
    lowy = min(lowest(p)[0] for p in prims)
    if pre["rest"] == "feet" and not res.get("lift") and lowy - res.get("sup_y", 0.0) > 0.04:
        out.append(f"floats {lowy - res.get('sup_y', 0.0):.2f} m above the support (rest feet)")
    if pre["rest"] == "seat" and res["support"] == "ground":
        out.append("seated with nothing under her: block <name> box --at x,y, then --on <name>")
    if not res["balance"].startswith(("balanced", "airborne")) and not pre.get("dynamic") and \
            pre["rest"] == "feet" and float(F["pelvis"][1, 1]) > 0.7 and \
            all(c[0].startswith("foot") for c in res["contacts"]):
        out.append("off balance: " + res["balance"].split(" (")[0])
    if float(np.linalg.norm(J["knee-r"] - J["knee-l"])) < 1.2 * body.r["knee"]:
        out.append("the knees run into each other (spread the legs: --set \"leg-l: raise 10\")")
    sp_a, sp_b = J["pelvis"], J["neck"]
    for s in "rl":
        q = J[f"hand-{s}"]
        ab = sp_b - sp_a
        t = float(np.clip(np.dot(q - sp_a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0, 1))
        if float(np.linalg.norm(q - (sp_a + t * ab))) < 0.06 * m:
            out.append(f"hand-{s} goes into the torso")
    E = res["edits"]
    turn = E.get("neck", {}).get("turn", 0) + E.get("head", {}).get("turn", 0) + \
        E.get("chest", {}).get("twist", 0) + E.get("spine", {}).get("twist", 0)
    if abs(turn) > 160:
        out.append(f"the head turns {abs(turn):.0f} deg from the hips: too far round")
    return out


def _target_point(limb_name, tgt, J, cam: Camera, blocks, others):
    s = limb_name.split("-")[1]
    root = J[f"shoulder-{s}"] if limb_name.startswith(("hand", "arm")) else J[f"hip-{s}"]
    if isinstance(tgt, (list, tuple)) and len(tgt) == 2:
        pc = cam.place_cam()
        depth = float(pc.to_cam(root)[0, 2])
        return pc.point_at_depth(tgt[0], tgt[1], depth), f"{tgt[0]:g},{tgt[1]:g}"
    name = str(tgt)
    if name in blocks:
        b = blocks[name]
        if limb_name.startswith(("foot", "leg")):
            q = b.closest(root - [0, 2.0, 0])
            q = b.closest(np.array([J[f"ankle-{s}"][0], q[1], J[f"ankle-{s}"][2]]))
        else:
            q = b.closest(root)
        return q, f"the {name}"
    if ":" in name and name.split(":")[0] in others:
        who, part = name.split(":", 1)
        oJ, oF = others[who]["J"], others[who]["F"]
        part = {"hand": "hand-r", "shoulder": "shoulder-r", "waist": "pelvis", "hip": "pelvis"}.get(part, part)
        if part in ("back", "chest-back"):
            q = oJ["chest"] - oF["chest"][:, 2] * 0.13
        elif part in ("front", "chest"):
            q = oJ["chest"] + oF["chest"][:, 2] * 0.13
        elif part == "pelvis":
            q = oJ["pelvis"] + oF["pelvis"][:, 1] * 0.05
        elif part == "knees":
            q = (oJ["knee-r"] + oJ["knee-l"]) / 2
        elif part in oJ:
            q = oJ[part]
        else:
            return None, f"{who} has no {part!r} (hand-r, hand-l, shoulder-r, shoulder-l, elbow-r, knee-l, head, " \
                         f"back, chest, waist, knees)"
        return q, f"{who}'s {part}"
    if name in others:
        o = others[name]["J"]
        cands = [o["hand-r"], o["hand-l"]]
        q = min(cands, key=lambda c: float(np.linalg.norm(c - root)))
        return q, f"{name}'s hand"
    return None, f"no block or figure {name!r}"


def compat_joints(cam: Camera, J) -> Tuple[Dict[str, List[float]], bool]:
    """The 14 joints of a ``sketch figure`` record (0-1000 units, l = picture left) and whether picture-left is her
    right side."""
    U = {k: cam.project_units([v])[0] for k, v in J.items()}
    dsh = U["shoulder-l"][0] - U["shoulder-r"][0]
    dhp = U["hip-l"][0] - U["hip-r"][0]
    left_is_r = (dsh if abs(dsh) > 1.0 else dhp) >= 0
    a, b = ("r", "l") if left_is_r else ("l", "r")
    out = {"head": U["head"], "chin": U["chin"]}
    names = [("shoulder", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist"), ("hip", "hip"), ("knee", "knee"),
             ("ankle", "ankle")]
    for rec, j in names:
        out["l" + rec] = U[f"{j}-{a}"]
        out["r" + rec] = U[f"{j}-{b}"]
    order = ["head", "chin", "lshoulder", "rshoulder", "lelbow", "relbow", "lwrist", "rwrist", "lhip", "rhip",
             "lknee", "rknee", "lankle", "rankle"]
    return {k: [round(float(out[k][0]), 1), round(float(out[k][1]), 1)] for k in order}, left_is_r
