"""Over mode: retouch a finished picture (a generated image, a scan, a painting) region by region.

``pixelcanvas new pic --ref gen.png --mode over`` makes a project whose canvas starts AS the picture:

- ``paper`` (the bottom layer) holds the picture at its delivered size and is never changed by a command;
- the layers above start empty: ``paint`` takes the structural repairs (paintout, clone, nudge, straighten, as
  opaque patches), ``flat`` / ``shade`` / ``line`` / ``detail`` / ``fx`` / ``text`` take drawing in the usual way
  (stroke, fill, shape, line, eye, highlight, rim, shadow, locks ...; ``detail`` by default);
- the reference (``ref.png``) is the untouched picture: ``look <box> --show both|canvas|ref|diff`` compares with it,
  ``pick@x,y`` takes colours from it; ``export`` writes the retouched picture; ``undo`` / ``redo`` work as anywhere.

A tool that edits the picture's pixels reads ``under(p, layer)`` (everything up to and including its layer) and puts
its result back with ``put(layer_arr, rgb, alpha)``: new pixels over the layer, nothing below it changes.

Repair commands (pure operations in ``over_ops``):
  paintout <box|region|"x,y x,y x,y ...">  [--method patch|smooth] [--from x0,y0,x1,y1] [--feather px]
  clone <src box> --to <x,y | dst box | "4 corners"> [--flip h|v|hv] [--scale s] [--keep all|dark|light|detail]
  nudge <box|region> --by dx,dy [--rotate deg] [--scale s] [--falloff units]
  straighten "x0,y0 x1,y1" [--width units]
"""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

import numpy as np

from . import coords, regions
from .cli import Ctx, Region, Report, Spec, parse
from .coords import UsageError
from . import over_ops

REPAIR_LAYER = "paint"
DRAW_LAYER = "detail"


def is_over(obj) -> bool:
    st = obj if isinstance(obj, dict) else getattr(obj, "state", {}) or {}
    return st.get("mode") == "over"


def setup(p) -> None:
    """Make a fresh reference project an over-mode project: the picture on the paper layer, 1x canvas."""
    from . import draw_core
    if p.scale > 1:
        p.set_work_scale(1)
    ref = p.ref
    arr = np.zeros((p.H, p.W, 4), np.float32)
    arr[..., :3] = ref.astype(np.float32) / 255.0
    arr[..., 3] = 1.0
    p._write_layer_file("paper", arr)
    st = p.state
    st["mode"] = "over"
    st["stage"] = "finish"
    st["stages_done"] = ["plan"]
    st["fine"] = "plan"
    st["todo"] = []
    for k in ("stipple", "stipple_edges", "finish_sharpen", "contours", "smooth_tol"):
        st.pop(k, None)
    draw_core.dstate(p)
    p.save_state()


def under(p, layer: str) -> np.ndarray:
    """uint8 RGB: the picture with every layer up to and including ``layer`` (the canvas a repair on it sees)."""
    from . import compose
    names = [e["name"] for e in p.state["layers"]]
    k = names.index(layer)
    rgb = compose.composite(p.state["layers"], p.layers_dict(), p.H, p.W, background=p.background(),
                            skip=names[k + 1:])
    return compose.to_uint8(rgb)


def put(arr: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``rgb`` (0..255) with coverage ``alpha`` over a straight-alpha float layer ``arr``; returns the new layer."""
    a = np.clip(alpha, 0, 1).astype(np.float32)[..., None]
    if not (a > 0).any():
        return arr
    src = np.clip(np.asarray(rgb, np.float32) / 255.0, 0, 1)
    da = arr[..., 3:4]
    out_a = a + da * (1 - a)
    out_rgb = (src * a + arr[..., :3] * da * (1 - a)) / np.maximum(out_a, 1e-6)
    out = arr.copy()
    m = (a[..., 0] > 0)
    out[..., :3][m] = out_rgb[m]
    out[..., 3:4][m] = out_a[m]
    return out


# ---------------------------------------------------------------------------------------------- arguments

def _area(ctx: Ctx, spec: str, usage: str) -> Region:
    """A box, a polygon ("x,y x,y x,y ..."), a region name or a mark -> Region."""
    from .cli import resolve_region
    p = ctx.project
    s = str(spec).strip()
    nums = coords._numbers(s)
    if len(nums) >= 6 and len(nums) % 2 == 0 and not re.search(r"[a-zA-Z]{2,}", s):
        pts = coords.parse_points(s, ctx.notes, 3, usage)
        px = np.asarray(coords.points_to_px(pts, p.W, p.H), np.float32)
        import cv2
        m = np.zeros((p.H, p.W), np.uint8)
        cv2.fillPoly(m, [np.round(px).astype(np.int32)], 1)
        mask = m > 0
        if not mask.any():
            raise UsageError("the polygon has no area", usage)
        return Region("poly", mask, coords.mask_bbox_px(mask), f"polygon of {len(pts)} points", False)
    if s.lower() in ("all", "canvas", "*"):
        raise UsageError("name the part to change: a box x0,y0,x1,y1, a polygon or a region", usage)
    return resolve_region(p, s, ctx.notes, usage)


def _signed_pair(text, what: str, usage: str) -> Tuple[float, float]:
    nums = re.findall(r"[-+]?\d*\.?\d+", str(text))
    if len(nums) != 2:
        raise UsageError(f"{what} needs two numbers dx,dy in 0-1000 canvas units (negative = left / up)", usage)
    return float(nums[0]), float(nums[1])


def _num(a, key, default, lo, hi, ctx, usage):
    if a.get(key) is None:
        return default
    return coords.parse_float(a[key], key, lo, hi, ctx.notes, usage)


def _units_to_px(p, u: float) -> float:
    return float(u) * max(p.W, p.H) / 1000.0


def _require_canvas(ctx: Ctx, usage: str):
    p = ctx.project
    if p.ref is None:
        raise UsageError("this command edits a picture: start the project from one with --mode over",
                         "pixelcanvas new pic --ref picture.png --mode over")
    return p


def _repair_step(ctx: Ctx, label: str, layer: str, region: Region, make, extra: List[str] = ()) -> Report:
    """One undoable step: ``make(canvas_u8) -> (rgb, alpha)`` computed on the canvas under ``layer`` and put on it."""
    from .cli import paint_step
    p = ctx.project
    base = under(p, layer)
    rgb, alpha = make(base)
    box = coords.mask_bbox_px(alpha > 1e-3) or region.box_px
    box = coords.pad_box_px(box, p.W, p.H, 0.02, min_side=8)
    reg = Region(region.name, region.mask, box, region.label, region.named)
    return paint_step(ctx, label=label, layer=layer, build=lambda: [], clip=None, area_px=box, region=reg,
                      pixel_fn=lambda arr: put(arr, rgb, alpha), key_metric=None, extra_lines=list(extra))


# ---------------------------------------------------------------------------------------------- commands

USAGE = {
    "paintout": "pixelcanvas paintout 428,546,458,566",
    "clone": "pixelcanvas clone 300,230,500,560 --to 500,230,650,560",
    "nudge": "pixelcanvas nudge 360,90,410,130 --by 0,-6",
    "straighten": 'pixelcanvas straighten "0,585 650,570" --width 6',
}


def cmd_paintout(ctx: Ctx, args: List[str]) -> Report:
    sp = Spec(USAGE["paintout"], ["area*"], {"method": "value", "from": "value", "feather": "value", "layer": "value",
                                            "grow": "value"},
              alias={"donor": "from", "source": "from", "src": "from"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, USAGE["paintout"])
    region = _area(ctx, a["area"], USAGE["paintout"])
    method = str(a.get("method") or "patch").lower()
    if method not in ("patch", "smooth"):
        raise UsageError(f"unknown --method {method!r}: patch (a copy of the nearby area whose surroundings match "
                         "best, colour-matched at the seam) or smooth (spreads the surrounding colours in)", "pixelcanvas paintout 400,500,460,560 "
                         "--method smooth")
    donor = None
    if a.get("from"):
        donor = coords.box_to_px(coords.parse_box(a["from"], ctx.notes, USAGE["paintout"]), p.W, p.H)
    feather = _num(a, "feather", 3.0, 0, 40, ctx, USAGE["paintout"])
    grow = int(_num(a, "grow", 2, 0, 30, ctx, USAGE["paintout"]))
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else REPAIR_LAYER
    info: dict = {}

    def make(base):
        rgb, al, inf = over_ops.paintout(base, region.mask, method, feather, donor, grow)
        info.update(inf)
        return rgb, al
    rep = _repair_step(ctx, f"paintout {region.label} ({method})", layer, region, make)
    if info.get("donor"):
        dx, dy = info["donor"]
        rep.lines.insert(1, f"filled from the area {1000 * dx / p.W:+.0f},{1000 * dy / p.H:+.0f} units away "
                            "(the best match of the pixels around it); another source: --from x0,y0,x1,y1")
    elif method == "patch":
        rep.lines.insert(1, "no donor area found around it; filled smooth")
    rep.next = ("pixelcanvas look " + coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(
        region.box_px, p.W, p.H, 0.5, 48), p.W, p.H)) + " --show both   (compare with the original; undo if it "
                "reads worse)")
    return rep


def cmd_clone(ctx: Ctx, args: List[str]) -> Report:
    sp = Spec(USAGE["clone"], ["src*"], {"to": "value", "flip": "value", "scale": "value", "keep": "value",
                                        "feather": "value", "layer": "value", "no-match": "flag"},
              alias={"dst": "to", "target": "to", "mirror": "flip"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, USAGE["clone"])
    if not a.get("to"):
        raise UsageError("say where the copy goes: --to x0,y0,x1,y1 (resized to that box), --to x,y (its top-left "
                         "corner) or --to \"x,y x,y x,y x,y\" (four corners)", USAGE["clone"])
    src_reg = _area(ctx, a["src"], USAGE["clone"])
    sx0, sy0, sx1, sy1 = src_reg.box_px
    scale = _num(a, "scale", 1.0, 0.1, 10, ctx, USAGE["clone"])
    t = str(a["to"])
    nt = len(coords._numbers(t))
    if nt == 8:
        q = coords.parse_points(t, ctx.notes, 4, USAGE["clone"])
        dst = [tuple(v) for v in coords.points_to_px(q, p.W, p.H)]
        xs, ys = [v[0] for v in dst], [v[1] for v in dst]
        dbox = (int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys))))
        if a.get("scale") is not None:
            ctx.notes.append("--scale is ignored with four target corners")
    elif coords.looks_like_box(t):
        dst = coords.box_to_px(coords.parse_box(t, ctx.notes, USAGE["clone"]), p.W, p.H)
        dbox = dst
        if a.get("scale") is not None:
            ctx.notes.append("--scale is ignored with a target box (the copy fills the box)")
    elif nt == 2:
        x, y = coords.point_to_px(coords.parse_point(t, ctx.notes, USAGE["clone"]), p.W, p.H)
        w, h = int(round((sx1 - sx0) * scale)), int(round((sy1 - sy0) * scale))
        dst = (int(round(x)), int(round(y)), int(round(x)) + w, int(round(y)) + h)
        dbox = dst
    else:
        raise UsageError('--to takes x,y (top-left corner), a box x0,y0,x1,y1 or four corners "x,y x,y x,y x,y" '
                         "(top-left, top-right, bottom-right, bottom-left: perspective, shear)", USAGE["clone"])
    flip = str(a.get("flip") or "").lower().replace("x", "h").replace("y", "v")
    flip = {"horizontal": "h", "vertical": "v", "none": "", "both": "hv"}.get(flip, flip)
    if flip and not set(flip) <= set("hv"):
        raise UsageError(f"unknown --flip {a['flip']!r}: h, v or hv", "pixelcanvas clone 100,100,200,200 --to 300,100 "
                         "--flip h")
    keep = str(a.get("keep") or "all").lower()
    keep = {"lines": "dark", "strokes": "dark", "wire": "dark", "highlights": "light", "texture": "detail"}.get(keep, keep)
    if keep not in ("all", "dark", "light", "detail"):
        raise UsageError(f"unknown --keep {keep!r}: all (the whole box, colour-matched at the seam), dark (only the "
                         "strokes darker than their surroundings: wire, lines), light, or detail (the fine structure "
                         "over the target's own colours)", USAGE["clone"])
    feather = _num(a, "feather", 4.0, 0, 60, ctx, USAGE["clone"])
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else REPAIR_LAYER
    src_mask = None if not src_reg.named and src_reg.name != "poly" else src_reg.mask
    dbox = (max(0, int(dbox[0])), max(0, int(dbox[1])), min(p.W, int(dbox[2])), min(p.H, int(dbox[3])))
    if dbox[2] <= dbox[0] or dbox[3] <= dbox[1]:
        raise UsageError("the target is outside the canvas", USAGE["clone"])
    dmask = regions.box_mask(p.H, p.W, dbox)
    reg = Region("clone", dmask, dbox, "the copy", False)

    def make(base):
        return over_ops.clone(base, (sx0, sy0, sx1, sy1), dst, flip, feather, not a.get("no-match"), keep, src_mask)
    lbl = (f"clone {src_reg.label} -> {coords.fmt_box(coords.px_box_to_units(dbox, p.W, p.H))}"
           + (f" flip {flip}" if flip else "") + (f" keep {keep}" if keep != "all" else ""))
    rep = _repair_step(ctx, lbl, layer, reg, make)
    rep.next = (f"pixelcanvas look {coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(dbox, p.W, p.H, 0.3, 48), p.W, p.H))}"
                " --show both   (the seam; paintout or stroke over what does not continue)")
    return rep


def cmd_nudge(ctx: Ctx, args: List[str]) -> Report:
    sp = Spec(USAGE["nudge"], ["area*"], {"by": "value", "rotate": "value", "scale": "value", "falloff": "value",
                                         "layer": "value"},
              alias={"move": "by", "offset": "by", "rot": "rotate", "angle": "rotate", "radius": "falloff"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, USAGE["nudge"])
    region = _area(ctx, a["area"], USAGE["nudge"])
    dx_u, dy_u = _signed_pair(a["by"], "--by", USAGE["nudge"]) if a.get("by") else (0.0, 0.0)
    rot = _num(a, "rotate", 0.0, -90, 90, ctx, USAGE["nudge"])
    scale = _num(a, "scale", 1.0, 0.5, 2.0, ctx, USAGE["nudge"])
    if not (dx_u or dy_u or rot or scale != 1.0):
        raise UsageError("say how to move it: --by dx,dy (0-1000 units, negative = left / up), --rotate deg "
                         "(clockwise), --scale s", USAGE["nudge"])
    dx, dy = dx_u * p.W / 1000.0, dy_u * p.H / 1000.0
    fall = _units_to_px(p, float(a["falloff"])) if a.get("falloff") is not None else None
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else REPAIR_LAYER

    def make(base):
        return over_ops.nudge(base, region.mask, dx, dy, rot, scale, fall)
    desc = " ".join(x for x in (f"by {dx_u:+g},{dy_u:+g}" if (dx_u or dy_u) else "", f"rotate {rot:+g}" if rot else "",
                                f"scale {scale:g}" if scale != 1 else "") if x)
    rep = _repair_step(ctx, f"nudge {region.label} {desc}", layer, region, make)
    rep.next = (f"pixelcanvas look {coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(region.box_px, p.W, p.H, 0.6, 48), p.W, p.H))}"
                " --show both   (check the move against the original)")
    return rep


def cmd_straighten(ctx: Ctx, args: List[str]) -> Report:
    sp = Spec(USAGE["straighten"], ["line*"], {"width": "value", "layer": "value"},
              alias={"reach": "width", "band": "width"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, USAGE["straighten"])
    pts = coords.parse_points(a["line"], ctx.notes, 2, USAGE["straighten"])
    px = coords.points_to_px(pts, p.W, p.H)
    width_u = _num(a, "width", 8.0, 1, 100, ctx, USAGE["straighten"])
    width = max(2.0, _units_to_px(p, width_u))
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else REPAIR_LAYER
    infos = []

    def make(base):
        rgb = np.asarray(base, np.float32)
        al = np.zeros(base.shape[:2], np.float32)
        cur = base
        for i in range(len(px) - 1):
            r, aa, inf = over_ops.straighten(cur, px[i], px[i + 1], width)
            infos.append(inf)
            cur = np.clip(r, 0, 255).astype(np.uint8)
            rgb, al = r, np.maximum(al, aa)
        return rgb, al
    xs, ys = [q[0] for q in px], [q[1] for q in px]
    pad = width * 3
    box = (int(max(0, min(xs) - pad)), int(max(0, min(ys) - pad)), int(min(p.W, max(xs) + pad)),
           int(min(p.H, max(ys) + pad)))
    reg = Region("line", regions.box_mask(p.H, p.W, box), box, "along the line", False)
    rep = _repair_step(ctx, f"straighten {len(px) - 1} segment(s) width {width_u:g}", layer, reg, make)
    if infos:
        mx = max(i["max_shift"] for i in infos)
        rep.lines.insert(1, f"the edge moved up to {mx:.1f} px onto the line (mean {np.mean([i['mean_shift'] for i in infos]):.1f} px)"
                         + ("; nothing to move: is the line on the edge? (--width reaches further)" if mx < 0.5 else ""))
    rep.next = (f"pixelcanvas look {coords.fmt_box(coords.px_box_to_units(box, p.W, p.H))} --show both   "
                "(the edge should run straight; undo if it bent something else)")
    return rep


COMMANDS = {"paintout": cmd_paintout, "clone": cmd_clone, "nudge": cmd_nudge, "straighten": cmd_straighten}


# ---------------------------------------------------------------------------------------------- workflow

def next_action(p) -> Tuple[str, str]:
    st = p.state
    if not st.get("exported"):
        n = len([1 for e in st["layers"] if e["name"] != "paper" and not e.get("empty", True)])
        if n == 0:
            return ("over mode: the canvas is the picture; find what reads wrong (look <box> --show canvas), then "
                    "paintout / clone / nudge / straighten the structure and draw over it (stroke, fill, line, eye, "
                    "highlight ...)", "pixelcanvas look --show canvas")
        return ("repair or redraw the next spot, compare with the original (look <box> --show both), then export",
                "pixelcanvas export final.png")
    return (f"exported to {st['exported']}; more fixes go on top, then export again", "pixelcanvas look --show both")
