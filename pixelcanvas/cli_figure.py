"""`pixelcanvas figure <who> ...`: one command line that poses, dresses, gives hair and a face to a 3D figure.

It expands into ``pose``, ``dress`` (one per piece), ``hair3d`` and ``face`` and runs them as one ``do`` batch, so
the report and the undo steps are those of the batch.

    pixelcanvas figure girl --pose run --yaw 30 --at 500,900 --heads 6.5 --set "head: turn 20"
        --wear "blouse:white,skirt:#2c3460:pleated,thigh-highs:black,shoes:brown"
        --hair "twintails,blunt,#f09ac0,bows:black" --face "smile,#3a78c8"
"""
import shlex
from typing import Dict, List

import numpy as np

from .coords import UsageError

EXAMPLE = ('pixelcanvas figure girl --pose run --at 500,900 --yaw 30 --wear "blouse:white,skirt:#2c3460:pleated,'
           'shoes:brown" --hair "twintails,blunt,#f09ac0" --face "smile,#3a78c8"')

POSE_OPTS = {"preset": "value", "pose": "value", "at": "value", "height": "value", "heads": "value",
             "chibi": "flag", "yaw": "value", "set": "value", "mirror": "value", "on": "value", "hand-r": "value",
             "hand-l": "value", "foot-r": "value", "foot-l": "value", "lift": "value", "hand-shape-r": "value",
             "hand-shape-l": "value"}
DRESS_VALUES = {"length": ("short", "knee", "long"), "fit": ("tight", "loose"), "sleeve": ("none", "short", "long"),
                "style": ("pleated", "flared", "pencil", "open", "closed")}
HAIR_STYLES = ("long", "medium", "bob", "short", "spiky", "ponytail", "twintails", "braid", "braids", "bun", "buns")
ACCESSORIES = ("hairband", "hairpin", "bow", "ribbon")
GAZES = ("center", "centre", "viewer", "front", "left", "right", "up", "down", "up-left", "up-right", "down-left",
         "down-right")
BANGS = {"blunt": "blunt", "side": "side", "parted": "parted", "none": "none", "swept": "side",
         "side-swept": "side", "straight": "blunt", "hime": "blunt", "center": "parted", "middle": "parted"}
EXPRESSIONS = ("neutral", "calm", "smile", "open", "grin", "laugh", "shout", "angry", "sad", "crying", "teary",
               "surprised", "panicked", "smug", "embarrassed", "sleepy", "closed", "shut", "wink", "happy", "shy")


def _q(v: str) -> str:
    return shlex.quote(str(v))


# outfit words that are several pieces, and loose garments named for what they are
SETS = {"pajamas": ("shirt:fit=loose", "pants:fit=loose"), "pyjamas": ("shirt:fit=loose", "pants:fit=loose"),
        "pajama": ("shirt:fit=loose", "pants:fit=loose"), "sleepwear": ("shirt:fit=loose", "pants:fit=loose"),
        "tracksuit": ("jacket:fit=loose", "pants:fit=loose"), "sweatpants": ("pants:fit=loose",),
        "joggers": ("pants:fit=loose",), "sweatshirt": ("shirt:fit=loose",), "pajama-top": ("shirt:fit=loose",),
        "pajama-pants": ("pants:fit=loose",)}


def wear_cmds(who: str, spec: str, default_color: str = "") -> List[str]:
    """"blouse:white,skirt:#2c3460:pleated:knee,shoes" -> dress commands (one per piece)."""
    out = []
    items = []
    for item in [s.strip() for s in str(spec).split(",") if s.strip()]:
        head, _, rest = item.partition(":")
        sets = SETS.get(head.strip().lower())
        if sets:
            # a two-piece outfit (pajamas): each piece with the outfit's colour and options
            items += [p + (":" + rest if rest else "") for p in sets]
        else:
            items.append(item)
    for item in items:
        parts = [x.strip() for x in item.split(":") if x.strip()]
        piece, opts, color = parts[0], {}, default_color
        for x in parts[1:]:
            xl = x.lower()
            key = next((k for k, vals in DRESS_VALUES.items() if xl in vals), None)
            if xl in ("short", "long") and piece in ("shirt", "blouse", "sailor", "hoodie") and "sleeve" not in opts:
                key = "sleeve"
            if "=" in x:
                k, v = x.split("=", 1)
                opts[k.strip().lower()] = v.strip()
            elif key and key not in opts:
                opts[key] = xl
            else:
                color = x
        cmd = f"dress {who} {piece}" + (f" --color {_q(color)}" if color else "")
        cmd += "".join(f" --{k} {_q(v)}" for k, v in opts.items())
        out.append(cmd)
    return out


def hair_cmd(who: str, spec: str) -> str:
    """"twintails,blunt,#f09ac0,bows:black,wind:left" -> one hair3d command."""
    opts: Dict[str, str] = {}
    for x in [s.strip() for s in str(spec).split(",") if s.strip()]:
        xl = x.lower()
        if ":" in x and xl.split(":", 1)[0] in ("bows", "bow", "wind", "ahoge", "color", "bangs", "style"):
            k, v = x.split(":", 1)
            k = {"bow": "bows"}.get(k.lower(), k.lower())
            opts[k] = v.strip()
        elif xl in HAIR_STYLES and "style" not in opts:
            opts["style"] = xl
        elif xl in BANGS and "bangs" not in opts:
            opts["bangs"] = BANGS[xl]
        elif xl == "ahoge":
            opts["ahoge"] = "yes"
        elif xl in ACCESSORIES:
            opts["accessory"] = (opts["accessory"] + "," + xl) if opts.get("accessory") else xl
        else:
            opts["color"] = x
    return f"hair3d {who}" + "".join(f" --{k} {_q(v)}" for k, v in opts.items())


def face_cmd(who: str, spec: str) -> str:
    """"smile,#3a78c8" -> one face command."""
    opts: Dict[str, str] = {}
    for x in [s.strip() for s in str(spec).split(",") if s.strip()]:
        xl = x.lower()
        if xl in EXPRESSIONS and "expression" not in opts:
            opts["expression"] = xl
        elif xl in GAZES or xl.startswith("gaze:"):
            opts["gaze"] = xl.split(":", 1)[-1]
        elif ":" in x and not x.startswith("#"):
            k, v = x.split(":", 1)
            opts[{"eye": "eyes"}.get(k.lower(), k.lower())] = v.strip()
        else:
            opts["eyes"] = x
    return f"face {who}" + "".join(f" --{k} {_q(v)}" for k, v in opts.items())


FIGURE_OPTS = ("wear", "dress", "clothes", "outfit", "color", "colour", "hair", "hair3d", "face", "expression",
               "eyes", "gaze", "prop")


def prop_cmds(who: str, preset: str, spec) -> List[str]:
    """The thing the pose holds: --prop kind[:r|l|both] (or none); without it, the preset's own prop (an umbrella
    for umbrella, a bag over the head for run-cover)."""
    from . import pose3d as P3
    try:
        pk = P3.preset_key(preset) if preset else None
    except UsageError:
        pk = None
    pr = P3.PRESETS[pk].get("prop") if pk else None
    if spec is not None:
        s = str(spec).strip().lower()
        if s in ("", "none", "no", "off"):
            return []
        kind, _, hand = s.partition(":")
        kind = P3.PROP_ALIAS.get(kind, kind)
        if not hand:
            # the pose's own grip when it holds this kind of thing (a sword in both hands for sword-ready)
            hand = pr[1] if pr and pr[0] == kind else ("both" if kind in ("box", "ball") else "r")
        return [f"prop {_q(who + '-' + kind)} --kind {_q(kind)} --hand {_q(hand)} --of {_q(who)}"]
    if not pr:
        return []
    kind, hand = pr
    return [f"prop {_q(who + '-' + kind)} --kind {kind} --hand {hand} --of {_q(who)}"]


def _opt(args: List[str], name: str):
    for i, t in enumerate(args):
        if t == f"--{name}" and i + 1 < len(args):
            return args[i + 1]
        if t.startswith(f"--{name}="):
            return t.split("=", 1)[1]
    return None


def support_cmds(p, who: str, preset: str, pose: List[str]) -> List[str]:
    """What the pose leans on or sits on when no --on is given (lean-railing, lean-wall, sit-*): the scene kit's
    own railing, wall, bench or steps when one is near the figure, else a block of the right kind set at --at and
    turned to the figure's facing. Returns block commands and appends --on <name> to the pose arguments."""
    from . import pose3d as P3
    if p is None or _opt(pose, "on") is not None or _opt(pose, "fit") is not None:
        return []
    try:
        pk = P3.preset_key(preset) if preset else None
    except UsageError:
        return []
    sup = P3.PRESET_SUPPORT.get(pk or "")
    if not sup:
        return []
    kind, size, kit_kinds = sup
    pre = P3.PRESETS[pk]
    yaw = _opt(pose, "yaw")
    try:
        yaw = float(yaw) if yaw is not None else float(pre.get("yaw") or 0.0)
    except ValueError:
        yaw = 0.0
    at = _opt(pose, "at")
    try:
        ax, ay = [float(v) for v in str(at).replace(" ", "").split(",")[:2]] if at else (500.0, 900.0)
    except ValueError:
        ax, ay = 500.0, 900.0
    # the scene kit's own surfaces first: the nearest one of the right kind within 2.5 m of where she stands
    try:
        from . import draw_pose as DP
        from .scene3d import kit_blocks
        g = DP.camera_of(p).place_cam().ground_point(ax, ay, 0.0)
        best, bd = None, 2.5
        for nm, b in kit_blocks(p).items():
            if b.kind not in kit_kinds and nm not in kit_kinds:
                continue
            if g is None:
                continue
            q = b.closest([g[0], 0.0, g[2]])
            dd = float(np.hypot(q[0] - g[0], q[2] - g[2]))
            if dd < bd:
                best, bd = nm, dd
        if best:
            pose += ["--on", best]
            return []
    except Exception:  # noqa: BLE001 - no camera or scene yet: a block of its own
        pass
    word = {"lean-wall": "wall", "sit-ledge": "ledge", "lean-elbow": "counter", "sit-stairs": "steps"}.get(pk, kind)
    name = f"{who}-{word}"
    pose += ["--on", name]
    return [f"block {_q(name)} {kind} --at {ax:g},{ay:g} --size {','.join(f'{v:g}' for v in size)} "
            f"--rot {-yaw:g}"]


def figure_cmds(args: List[str], p=None) -> List[str]:
    """Split the figure's own options (--wear --color --hair --face --expression --eyes --gaze) from the rest; every
    other option goes to ``pose`` as given (--pose is --preset), so new pose options work without a change here."""
    args = list(args)
    if not args or args[0].startswith("-"):
        raise UsageError("figure needs a name first: figure <who> --pose <preset> --at x,y ...", EXAMPLE)
    who, rest = args[0], args[1:]
    own: Dict[str, str] = {}
    pose: List[str] = []
    i = 0
    while i < len(rest):
        t = rest[i]
        key, val = (t.lstrip("-").split("=", 1) + [None])[:2] if t.startswith("--") else (None, None)
        key = key.lower() if key else key
        if key in FIGURE_OPTS:
            if val is None:
                if i + 1 >= len(rest):
                    raise UsageError(f"--{key} needs a value", EXAMPLE)
                i += 1
                val = rest[i]
            own[{"dress": "wear", "clothes": "wear", "outfit": "wear", "colour": "color",
                 "hair3d": "hair"}.get(key, key)] = val
        elif key in ("pose", "preset"):
            if val is None and i + 1 < len(rest):
                i += 1
                val = rest[i]
            own["preset"] = val or ""
            pose += ["--preset", val or ""]
        else:
            pose.append(t)
        i += 1
    cmds = support_cmds(p, who, own.get("preset", ""), pose)
    cmds += [" ".join(["pose", _q(who)] + [_q(x) if not x.startswith("--") else x for x in pose])]
    cmds += prop_cmds(who, own.get("preset", ""), own.get("prop"))
    if own.get("wear"):
        cmds += wear_cmds(who, own["wear"], own.get("color", ""))
    if own.get("hair"):
        cmds.append(hair_cmd(who, own["hair"]))
    face = own.get("face", "")
    if own.get("expression"):
        face += "," + own["expression"]
    if own.get("eyes"):
        face += ",eyes:" + own["eyes"]
    if own.get("gaze"):
        face += ",gaze:" + own["gaze"]
    if face.strip(","):
        cmds.append(face_cmd(who, face))
    return cmds


def cmd_figure(ctx, args: List[str]):
    from . import cli
    if not args:
        raise UsageError("figure needs a name: figure <who> --pose <preset> --at x,y ...", EXAMPLE)
    cmds = figure_cmds(args, getattr(ctx, "project", None))
    rep = cli.COMMANDS["do"](ctx, ["; ".join(cmds)])
    rep.lines.insert(0, f"figure {args[0]}: {len(cmds)} commands ({', '.join(c.split()[0] for c in cmds)})")
    if not getattr(ctx, "exit_code", 0):
        try:
            if not ctx.project.state.get("draw", {}).get("render"):
                rep.next = "pixelcanvas render   (the guide, once every figure is set)"
        except Exception:  # noqa: BLE001
            pass
    return rep
