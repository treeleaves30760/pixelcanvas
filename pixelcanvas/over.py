"""Over mode: retouch a finished picture (a generated image, a scan, a painting) region by region.

``pixelcanvas new pic --ref gen.png --mode over`` makes a project whose canvas starts AS the picture:

- ``paper`` (the bottom layer) holds the picture at its delivered size and is never changed by a command;
- ``paint`` is THE edit layer: every command that reads the picture's pixels and changes them (the repairs paintout,
  clone, nudge, straighten; the style ops grade, simplify, cel, matte, reink, deai; smooth, adjust) reads the whole
  visible picture and writes the result to ``paint`` as the set of pixels that differ from the original. Drawing in
  the layers above it (stroke, line, eye, ... on ``detail`` / ``line`` ...) is merged into ``paint`` by the next such
  command, so the picture stays one coherent result whatever the order of the commands (no stale patches);
- the reference (``ref.png``) is the untouched picture: ``look <box> --show both|canvas|ref|diff`` compares with it,
  ``pick@x,y`` takes colours from it; ``export`` writes the retouched picture; ``undo`` / ``redo`` work as anywhere.

A tool that edits the picture's pixels goes through ``bake_step(ctx, label, region, compute)``: ``compute`` gets the
visible picture (float RGB 0..1) and returns the new one; the change is faded in over ``--feather`` px at the edge of
the region, and the colour step it leaves across that edge is reported (``seam_lines``: a WARNING naming the worst
box above ``over_ops.SEAM_SHOWS``; the default fade widens until the seam no longer shows).

Repair commands (pure operations in ``over_ops``):
  paintout <box|region|"x,y x,y x,y ...">  [--method patch|smooth|texture|telea|ns] [--from x0,y0,x1,y1] [--feather px]
  clone <src box> --to <x,y | dst box | "4 corners"> [--flip h|v|hv] [--scale s] [--keep all|dark|light|detail]
  nudge <box|region> --by dx,dy [--rotate deg] [--scale s] [--falloff units]
  straighten "x0,y0 x1,y1" [--width units]
  restore <box|region|"x,y x,y x,y ..."> [--feather px] [--amount 0..1] [--step N]
"""
from __future__ import annotations

import re
import shlex
from typing import Callable, List, Optional, Tuple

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


EDIT_LAYER = REPAIR_LAYER
KEEP_LAYERS = ("paper", "sketch", "guide")
DEFAULT_FEATHER = None     # auto: 8% of the region's short side, 3..24 px


def auto_feather(mask: np.ndarray) -> float:
    """The default soft edge of a region op: 8% of the region's short side, 3..24 px."""
    bb = coords.mask_bbox_px(np.asarray(mask, bool))
    if not bb:
        return 3.0
    return float(np.clip(0.08 * min(bb[2] - bb[0], bb[3] - bb[1]), 3.0, 24.0))


def soft_mask(mask: np.ndarray, feather_px: float) -> np.ndarray:
    """1 inside the mask, fading to 0 over ``feather_px`` px towards its edge (float32)."""
    return over_ops.feather_alpha(np.asarray(mask, bool), float(feather_px))


def merged_layers(p) -> List[str]:
    """The visible, non-empty layers a bake merges into the edit layer (everything drawn above the original)."""
    return [e["name"] for e in p.state["layers"] if e["name"] not in KEEP_LAYERS + (EDIT_LAYER,)
            and not e.get("empty", True) and e.get("visible", True)]


def picture(p) -> np.ndarray:
    """The visible picture, float32 RGB 0..1 (what every over-mode pixel command reads)."""
    return np.clip(p.composite("export"), 0, 1).astype(np.float32)


def applied_steps(p) -> List[int]:
    """The steps in the undo history that are applied now (undone ones left out), oldest first."""
    return [int(s) for s in p._stack().get("applied", [])]


def picture_after(p, n: int, check: bool = True, example: Optional[str] = None) -> np.ndarray:
    """The visible picture (float32 RGB 0..1, like ``picture``) as it was right after step ``n`` (0 = before the
    first step: the original in over mode), rebuilt from the undo history: each layer file comes from the
    ``history/<s>/before/`` of the first applied step s > n that snapshotted it (a file absent then is an empty layer),
    else it is the current file; the layer list, order, visibility and empty flags come from the state.json of the
    first applied step after n (or the current state when n is the last step).

    ``check``: a step that was undone or never existed raises UsageError (with ``example``, default a restore)."""
    import json
    from PIL import Image
    from . import compose
    n = int(n)
    applied = applied_steps(p)
    if check and n != 0 and n not in applied:
        last = applied[-1] if applied else 0
        why = "was undone" if (p.root / "history" / str(n)).exists() else "does not exist"
        raise UsageError(f"step {n} {why}; the applied steps are "
                         + (", ".join(str(s) for s in applied[-12:]) if applied else "none yet") + " (0 = the original)",
                         example or f"pixelcanvas restore 100,100,300,300 --step {max(0, last - 1)}")
    later = [s for s in applied if s > n]
    if not later:
        return picture(p)
    first = later[0]
    hroot = p.root / "history"
    st = json.loads((hroot / str(first) / "before" / "state.json").read_text(encoding="utf-8"))
    metas = {}
    for s in later:
        try:
            metas[s] = json.loads((hroot / str(s) / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            metas[s] = {"files": [], "absent_before": []}
    H, W = p.H, p.W
    layers = {}
    for e in st["layers"]:
        rel = f"layers/{e['name']}.png"
        src = None
        gone = False
        for s in later:
            if rel in metas[s].get("files", []):
                if rel in metas[s].get("absent_before", []):
                    gone = True
                else:
                    src = hroot / str(s) / "before" / rel
                break
        else:
            src = p.root / rel
        if gone or e.get("empty") or src is None or not src.exists():
            layers[e["name"]] = None
            continue
        arr = np.asarray(Image.open(src).convert("RGBA"), np.float32) / 255.0
        layers[e["name"]] = arr if arr.shape[:2] == (H, W) else None
    bg = tuple(v / 255.0 for v in st.get("paper", (255, 255, 255)))
    rgb = compose.composite(st["layers"], layers, H, W, background=bg, skip=["sketch"])
    return np.clip(rgb, 0, 1).astype(np.float32)


SPOT_WIN_MIN = 48          # change_spots: the window is max(48 px, 6% of the canvas's short side)
SPOT_WIN_SHARE = 0.06
SPOT_VIEW_PX = 640         # a close-up is drawn about this many screen px wide (integer zoom 1..4)


def change_spots(ctx: Ctx, rep: Report, before_u8: np.ndarray, after_u8: np.ndarray, step: int, n: int = 2) -> int:
    """The 1..n spots where a step changed the picture most, each saved full-size as ``VIEW-SPOT:`` (the picture
    after the step, zoom >= 1, the standard 0-1000 rulers) with the original at the same box as ``VIEW-SPOT-REF:``.

    ``before_u8`` / ``after_u8``: the visible picture before and after the step (uint8 RGB, H x W x 3). The change
    energy |after - before|^2 is box-filtered over a window of max(48 px, 6% of the short side); the top spot and
    the next one that does not overlap it (and holds at least a quarter of its energy) are shown, each over a box of
    twice the window around its centre. The first spot fills ``rep.view_spot`` (when free), the others go to
    ``rep.spots_extra``; each note names its 0-1000 box. Nothing is added when no pixel changed by more than 6/255.
    Returns the number of spots added. Callers: ``cli.paint_step`` in over mode (every over-mode pixel command),
    ``cel``."""
    import cv2
    from .cli import _area_note, _ref_view
    from .project import save_png
    from . import view
    p = ctx.project
    b = np.asarray(before_u8, np.float32)
    a = np.asarray(after_u8, np.float32)
    if b.shape != a.shape or b.ndim != 3:
        return 0
    H, W = a.shape[:2]
    dmax = np.abs(a - b).max(-1)
    if not (dmax > 6).any():
        return 0
    win = int(max(SPOT_WIN_MIN, round(SPOT_WIN_SHARE * min(H, W))))
    win = max(4, min(win, H, W))
    energy = cv2.blur(((a - b) ** 2).sum(-1), (win, win), borderType=cv2.BORDER_CONSTANT)
    found = []
    e = energy.copy()
    top = float(e.max())
    for _ in range(max(1, int(n))):
        k = int(np.argmax(e))
        cy, cx = divmod(k, W)
        val = float(e[cy, cx])
        if val <= 0 or (found and val < 0.25 * top):
            break
        x0 = int(np.clip(cx - win, 0, max(0, W - 2 * win)))
        y0 = int(np.clip(cy - win, 0, max(0, H - 2 * win)))
        box = (x0, y0, min(W, x0 + 2 * win), min(H, y0 + 2 * win))
        if found and not (dmax[box[1]:box[3], box[0]:box[2]] > 6).any():
            break
        found.append(box)
        # non-overlapping: no later centre within one box side of this one
        e[max(0, cy - 2 * win):cy + 2 * win + 1, max(0, cx - 2 * win):cx + 2 * win + 1] = 0
    if not hasattr(rep, "spots_extra"):
        rep.spots_extra = []
    for i, box in enumerate(found, 1):
        side = max(box[2] - box[0], box[3] - box[1])
        zoom = float(int(np.clip(SPOT_VIEW_PX // max(1, side), 1, 4)))
        x0, y0, x1, y1 = box
        d = dmax[y0:y1, x0:x1]
        moved = d > 6
        mean = float(d[moved].mean()) if moved.any() else 0.0
        pan = view.Panel(np.asarray(after_u8, np.uint8), f"STEP {step}: CHANGE {i} UP CLOSE")
        path = p.view_path(f"step-{int(step):04d}-spot{i}")
        save_png(path, view.render([pan], box, max_side=view.MAX_SIDE, zoom=zoom))
        note = (f"largest change {i}: {_area_note(p, box)}, scale {zoom:g}:1, {100.0 * moved.mean():.0f}% of it "
                f"changed, mean {mean:.0f}/255")
        ref = _ref_view(ctx, box, zoom) if p.ref is not None else None
        if i == 1 and not rep.view_spot:
            rep.view_spot, rep.view_spot_note, rep.view_spot_ref = p.rel(path), note, ref
        else:
            rep.spots_extra.append((p.rel(path), note, ref))
    return len(found)


def bake_step(ctx: Ctx, label: str, region: Optional[Region], compute, extra: List[str] = (),
              feather: Optional[float] = DEFAULT_FEATHER, area_px=None, snapshot: Tuple[str, ...] = (),
              on_write: Optional[Callable[[np.ndarray, np.ndarray], None]] = None, pin: bool = True,
              seam_mask: Optional[np.ndarray] = None, seam_feather: float = 0.0, widen: bool = True):
    """One undoable over-mode step: ``compute(picture float 0..1) -> new picture`` (only inside ``region``; the edge
    of a region that is not the whole picture is feathered over ``feather`` px). The result goes to the edit layer as
    every pixel that differs from the original; the drawing layers above it are merged into it.

    ``snapshot``: more project files the step changes (undo restores them); ``on_write(out, changed)`` runs inside the
    step before the layer is written. With a stroke decomposition (``cli_decompose``) and ``pin`` the changed pixels
    are pinned, so a later re-render keeps them.

    Every area edit reports its edge seam (``seam_lines``: the colour step the edit adds across the area's edge
    where the original has no edge there) with a WARNING naming the worst box above ``over_ops.SEAM_SHOWS``; with
    the default feather (None) and ``widen`` the fade widens (2x, 4x the auto feather, at most 40% of the area's short side and
    60 px) until the seam no longer shows. ``seam_mask`` / ``seam_feather``: the area of an op that fades itself in
    (``_repair_step``), measured the same way. ``rep.seam`` holds the measure (px box) for the caller's NEXT."""
    from .cli import paint_step
    p = ctx.project
    pic = picture(p)
    out = np.clip(np.asarray(compute(pic), np.float32), 0, 1)
    mask = None if region is None or region.name == "all" else region.mask
    w = None
    seam = None
    win = int(max(SPOT_WIN_MIN, round(SPOT_WIN_SHARE * min(p.H, p.W))))
    if mask is not None:
        widen = widen and feather is None
        f0 = auto_feather(mask) if feather is None else float(feather)
        tries = [f0]
        if widen:
            bb = coords.mask_bbox_px(mask) or (0, 0, p.W, p.H)
            cap = min(60.0, 0.4 * min(bb[2] - bb[0], bb[3] - bb[1]))
            tries += [min(cap, k * f0) for k in (2, 4) if min(cap, k * f0) > tries[-1] + 1]
        best = None
        for f in tries:
            wf = soft_mask(mask, f) if f > 0.5 else mask.astype(np.float32)
            cand = pic + (out - pic) * wf[..., None]
            s_ = over_ops.edge_seam(pic, cand, mask, f, win)
            s_["feather"], s_["feather0"] = f, f0
            if best is None or s_["worst"] < best[0]["worst"] - 0.5:
                best = (s_, wf, cand)
            if s_["worst"] <= over_ops.SEAM_SHOWS:
                break
        seam, w, out = best
        feather = seam["feather"]
    elif seam_mask is not None and np.asarray(seam_mask, bool).any():
        seam = over_ops.edge_seam(pic, out, seam_mask, seam_feather, win)
        seam["feather"] = seam["feather0"] = float(seam_feather)
    pin_fn = None
    if pin:
        from . import cli_decompose
        if cli_decompose.has_decomp(p):
            snapshot = tuple(snapshot) + (cli_decompose.PINS,)
            pw = (np.abs(out - pic).max(-1) > 1e-6).astype(np.float32) if w is None else w
            pin_fn = (lambda: cli_decompose.pin_after_bake(p, out, pw))
    paper = p.layer("paper")[..., :3]
    clear = merged_layers(p)
    changed = np.abs(out - pic).max(-1) > 0.5 / 255
    if not changed.any():
        seam = None
    box = coords.mask_bbox_px(changed) or (region.box_px if region is not None else (0, 0, p.W, p.H))
    box = area_px or coords.pad_box_px(box, p.W, p.H, 0.02, min_side=8)
    if region is not None:
        reg = region
    elif box[2] - box[0] >= 0.9 * p.W and box[3] - box[1] >= 0.9 * p.H:
        reg = Region("all", np.ones((p.H, p.W), bool), (0, 0, p.W, p.H), "the picture", False)
    else:       # a local change of a whole-picture compute (paintout, clone ...): the VIEW shows where it changed
        reg = Region("changed", np.ones((p.H, p.W), bool), box, "the picture", False)
    reg = Region(reg.name, reg.mask, box, reg.label, reg.named)

    def pixel_fn(arr):
        if pin_fn is not None:
            pin_fn()
        if on_write is not None:
            on_write(out, changed)
        for n in clear:
            p._write_layer_file(n, None)
        new = np.zeros((p.H, p.W, 4), np.float32)
        d = np.abs(out - paper).max(-1) > 0.5 / 255
        new[d, :3] = out[d]
        new[d, 3] = 1.0
        return new
    lines = list(extra)
    if seam is not None:
        lines.extend(seam_lines(p, seam))
    if clear:
        lines.append(f"merged the drawing on {', '.join(clear)} into the edit layer {EDIT_LAYER} "
                     "(one picture, the original stays on paper)")
    rep = paint_step(ctx, label=label, layer=EDIT_LAYER, build=lambda: [], clip=None, area_px=box, region=reg,
                     pixel_fn=pixel_fn, key_metric=None, extra_lines=lines,
                     extra_files=tuple(f"layers/{n}.png" for n in clear) + tuple(snapshot))
    rep.seam = seam
    return rep


def seam_shows(seam: Optional[dict]) -> bool:
    return bool(seam) and float(seam.get("worst") or 0) > over_ops.SEAM_SHOWS and seam.get("box") is not None


def seam_lines(p, seam: dict) -> List[str]:
    """The report lines of an area edit's edge seam (``over_ops.edge_seam``), in 0-1000 boxes."""
    if not seam or not seam.get("n"):
        return []
    f, f0 = float(seam.get("feather") or 0), float(seam.get("feather0") or 0)
    where = (f" at {coords.fmt_box(coords.px_box_to_units(seam['box'], p.W, p.H))}" if seam.get("box") else "")
    fade = f"faded in over {f:.0f} px" + (f" (widened from {f0:.0f} px to hide the seam)" if f > f0 + 0.5 else "")
    out = [f"edge seam (colour step the edit adds across the area's edge, Lab): median {seam['step']:.0f}, worst "
           f"{seam['worst']:.0f}{where}; {fade}; above {over_ops.SEAM_SHOWS:.0f} it shows"]
    if seam_shows(seam):
        b = coords.fmt_box(coords.px_box_to_units(seam["box"], p.W, p.H))
        out.append(f"WARNING: the edit shows as a seam at {b} (step {seam['worst']:.0f} > "
                   f"{over_ops.SEAM_SHOWS:.0f}): undo, then give an area whose edge runs along object edges (a "
                   "polygon or region following the skyline, a wall, a figure) or a wider --feather")
    return out


def seam_next(p, rep: Report, default: str) -> str:
    """NEXT after an area edit: the worst seam's box when the seam shows, else ``default``."""
    seam = getattr(rep, "seam", None)
    if not seam_shows(seam):
        return default
    b = coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(seam["box"], p.W, p.H, 0.5, 48), p.W, p.H))
    return f"pixelcanvas look {b} --show both   (the seam the WARNING names: undo if it reads as an edge)"


# ---------------------------------------------------------------------------------------------- arguments

def area_specs(spec, tokens: Optional[List[str]] = None) -> List[str]:
    """The areas named in one positional argument: several when the shell gave several tokens that are each an area
    (a box x0,y0,x1,y1, a quoted polygon "x,y x,y x,y ...", a region name), and boxes written one after another in one
    string ("100,100,200,200 300,300,400,400": 4 numbers per chunk = boxes, never a polygon); otherwise one area (the
    shell's split of "100, 200, 300, 400" or of unquoted points is joined back). ``tokens``: the raw tokens (default:
    those ``cli.parse`` recorded for this joined string)."""
    from . import cli as _cli
    s = str(spec).strip()
    if tokens is None:
        tokens = _cli.STAR_PARTS.get(s)
    specs = _area_specs(list(tokens), s) if tokens and len(tokens) >= 2 else [s]
    out: List[str] = []
    for t in specs:
        chunks = t.split()
        if len(chunks) >= 2 and not re.search(r"[a-zA-Z]{2,}", t) and \
                all(len(coords._numbers(c)) == 4 and coords.looks_like_box(c) for c in chunks):
            out.extend(chunks)
        else:
            out.append(t)
    return out


def areas(ctx: Ctx, spec, usage: str, tokens: Optional[List[str]] = None) -> List[Region]:
    """Every area in ``spec`` (``area_specs``), each its own Region (a box, a polygon, a region name, a mark)."""
    return [_area_one(ctx, t, usage) for t in area_specs(spec, tokens)]


def union_region(regs: List[Region]) -> Region:
    """Several areas as one Region labelled "N areas" (the mask: the union of the separate shapes); ``.parts`` holds
    them for an op that applies them one after another."""
    if len(regs) == 1:
        return regs[0]
    m = np.zeros_like(regs[0].mask, dtype=bool)
    for r in regs:
        m |= r.mask
    reg = Region("areas", m, coords.mask_bbox_px(m), f"{len(regs)} areas", False)
    reg.parts = list(regs)
    return reg


def _area(ctx: Ctx, spec: str, usage: str) -> Region:
    """A box, a polygon ("x,y x,y x,y ..."), a region name or a mark -> Region; several of them in one argument
    (``area_specs``) -> one Region labelled "N areas" whose mask is the union of the separate shapes
    (``union_region``; ``.parts`` lists them). The shared area parser of every over-mode command."""
    return union_region(areas(ctx, spec, usage))


def _area_one(ctx: Ctx, spec: str, usage: str) -> Region:
    """One box, polygon ("x,y x,y x,y ..."), region name or mark -> Region."""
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


def _repair_step(ctx: Ctx, label: str, layer: str, region: Region, make, extra: List[str] = (),
                 seam_feather: Optional[float] = None) -> Report:
    """One undoable step: ``make(canvas_u8) -> (rgb, alpha)``. On the edit layer (the default) it is computed on the
    whole visible picture and baked (``bake_step``); on another layer named with --layer, on the canvas under it.
    ``seam_feather`` (px, the op's own fade): the edge seam of ``region`` is measured and reported (``seam_lines``)."""
    from .cli import paint_step
    p = ctx.project
    if layer == EDIT_LAYER:
        def compute(pic):
            rgb, alpha = make(np.clip(pic * 255.0 + 0.5, 0, 255).astype(np.uint8))
            a = np.clip(alpha, 0, 1)[..., None]
            return pic * (1 - a) + (np.asarray(rgb, np.float32) / 255.0) * a
        return bake_step(ctx, label, None, compute, list(extra),
                         seam_mask=None if seam_feather is None else region.mask,
                         seam_feather=float(seam_feather or 0))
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
    "restore": "pixelcanvas restore 100,40,240,120 --feather 6",
}


def _positional(args: List[str], sp: Spec) -> List[str]:
    """The positional tokens of ``args`` as the shell gave them (options and their values left out)."""
    out, i = [], 0
    while i < len(args):
        t = str(args[i])
        if t.startswith("-") and len(t) > 1 and not re.match(r"^-\d", t):
            key = t.lstrip("-").split("=", 1)[0].lower().replace("_", "-")
            key = sp.alias.get(key, key)
            if "=" not in t and sp.opts.get(key) == "value":
                i += 1
        else:
            out.append(t)
        i += 1
    return out


def _area_specs(tokens: List[str], joined: str) -> List[str]:
    """Several areas when every token is one on its own (a box x0,y0,x1,y1, a quoted polygon "x,y x,y x,y ...", a
    region name); otherwise the tokens are one area the shell split ("100, 200, 300, 400", unquoted points)."""
    def whole(t: str) -> bool:
        if re.search(r"[a-zA-Z]{2,}", t):
            return " " not in t.strip()
        n = len(coords._numbers(t))
        return n == 4 and coords.looks_like_box(t) or (n >= 6 and n % 2 == 0 and " " in t.strip())
    if len(tokens) >= 2 and all(whole(t) for t in tokens):
        return list(tokens)
    return [joined]


def _fill_shows(info: dict) -> bool:
    return float(info.get("seam") or 0) > over_ops.SEAM_SHOWS


def cmd_paintout(ctx: Ctx, args: List[str]) -> Report:
    sp = Spec(USAGE["paintout"], ["area*"], {"method": "value", "from": "value", "feather": "value", "layer": "value",
                                            "grow": "value"},
              alias={"donor": "from", "source": "from", "src": "from"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, USAGE["paintout"])
    areas_ = areas(ctx, a["area"], USAGE["paintout"], _positional(args, sp))
    chosen = a.get("method") is None
    method = str(a.get("method") or "patch").lower()
    method = {"inpaint": "telea", "membrane": "smooth", "grain": "texture", "synth": "texture"}.get(method, method)
    if method not in over_ops.METHODS:
        raise UsageError(f"unknown --method {method!r}: patch (a copy of the nearby window whose surroundings match "
                         "best, colour-matched at the seam), smooth (a smooth fill through the border colours), "
                         "texture (smooth + the grain of the surroundings or of --from: large areas), telea / ns "
                         "(OpenCV inpainting)", "pixelcanvas paintout 400,500,460,560 --method texture")
    donor = None
    if a.get("from"):
        donor = coords.box_to_px(coords.parse_box(a["from"], ctx.notes, USAGE["paintout"]), p.W, p.H)
    feather = _num(a, "feather", 3.0, 0, 40, ctx, USAGE["paintout"])
    grow = int(_num(a, "grow", 2, 0, 30, ctx, USAGE["paintout"]))
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else REPAIR_LAYER
    infos: List[dict] = []
    # with no --method each area gets the method its shape calls for: a thin mark (a highlight inside a closed-eye
    # bar, a stray line) the smooth fill, else the patch copy
    methods = [over_ops.pick_method(r.mask, grow, donor is not None) if chosen else method for r in areas_]
    if len(set(methods)) == 1:
        method = methods[0]

    def make(base):
        cur = np.asarray(base, np.float32)
        changed = np.zeros(base.shape[:2], bool)
        infos.clear()
        for reg, meth in zip(areas_, methods):      # each area its own repair, each seeing the ones before it
            rgb, al, inf = over_ops.paintout(np.clip(cur + 0.5, 0, 255).astype(np.uint8), reg.mask, meth,
                                             feather, donor, grow)
            infos.append(inf)
            cur = cur * (1 - al[..., None]) + np.asarray(rgb, np.float32) * al[..., None]
            changed |= al > 1e-4
        return cur, changed.astype(np.float32)
    if len(areas_) == 1:
        region = areas_[0]
        label = f"paintout {region.label} ({method})"
    else:
        m = np.zeros((p.H, p.W), bool)
        for r in areas_:
            m |= r.mask
        region = Region("areas", m, coords.mask_bbox_px(m), f"{len(areas_)} areas", False)
        label = f"paintout {len(areas_)} areas ({method if len(set(methods)) == 1 else 'by area'})"
    rep = _repair_step(ctx, label, layer, region, make)
    lines = []
    for k, (reg, info) in enumerate(zip(areas_, infos), 1):
        tag = f"area {k} ({reg.label}): " if len(areas_) > 1 else ""
        if chosen and methods[k - 1] == "smooth":
            lines.append(f"{tag}method smooth: a thin mark (at most {over_ops.THIN_MARK_PX} px across): the smooth "
                         "fill closes it without ragged edges; --method patch copies a window instead")
        if info.get("from_why"):
            lines.append(f"{tag}--from not used: {info['from_why']}; searched around the hole instead")
        if info.get("donor"):
            dx, dy = info["donor"]
            src = coords.fmt_box(coords.px_box_to_units(
                (reg.box_px[0] + dx, reg.box_px[1] + dy, reg.box_px[2] + dx, reg.box_px[3] + dy), p.W, p.H))
            lines.append(f"{tag}copied from {src} ({1000 * dx / p.W:+.0f},{1000 * dy / p.H:+.0f} units away"
                         + (", inside --from" if donor and not info.get("from_why") else
                            ", the best match of the pixels around it")
                         + f"; seam colour error {info.get('err', 0):.0f})"
                         + ("" if donor else "; another source: --from x0,y0,x1,y1"))
        elif method == "patch":
            lines.append(f"{tag}no window copied: {info.get('why', 'no donor')}; filled with --method texture "
                         "instead (smooth colours + grain" + (" from the --from box)" if donor else
                                                             " of the surroundings)"))
        if info.get("method") == "texture" and info.get("grain") is False:
            lines.append(f"{tag}no clean area for grain was found (lines or edges everywhere): the fill is smooth")
        if info.get("left_out"):
            lines.append(f"{tag}{info['left_out']}% of the border is another colour (a frame, a trim, an edge): "
                         "not used as a source, the fill takes the surface's own colour"
                         + (f"; {info['kept_edge_px']} px of that edge inside the area kept"
                            if info.get("kept_edge_px") else ""))
        if info.get("seam") is not None:
            sv = float(info["seam"])
            other = "smooth" if info.get("method") != "smooth" else "texture"
            lines.append(f"{tag}fill vs surroundings: colour step {sv:.0f} at the seam "
                         + (f"(<= {over_ops.SEAM_SHOWS:.0f}: it blends)" if not _fill_shows(info) else
                            f"(> {over_ops.SEAM_SHOWS:.0f}: it shows; undo, or try --method {other}, or a box that "
                            "stays off the frame / edge)"))
    for k, ln in enumerate(lines):
        rep.lines.insert(1 + k, ln)
    bad = [i for i in infos if _fill_shows(i)]
    rep.next = ("pixelcanvas look " + coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(
        region.box_px, p.W, p.H, 0.5, 48), p.W, p.H)) + " --show both   ("
                + ("the fill shows at its seam: undo if it reads worse than the original" if bad else
                   "compare with the original; undo if it reads worse") + ")")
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


# The ground clean a restore applies inside its area after a cel step cleaned the plain ground:
# fn(picture float RGB 0..1 H x W x 3, area bool H x W) -> picture. None: restore brings the original's ground back
# as it was. The cel ground clean is swapped in here (one line, e.g. ``GROUND_CLEAN = rebuild.clean_ground``).
def _clean_ground(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``rebuild.clean_ground`` inside ``mask``: what ``cel --ground`` writes there (the plain ground and its fringe
    exactly one colour, soft ground effects kept); the picture unchanged with no such function."""
    from . import rebuild
    fn = getattr(rebuild, "clean_ground", None)
    if fn is None:
        return rgb
    cleaned, _changed, _info = fn(rgb, mask)
    return cleaned


GROUND_CLEAN: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = _clean_ground


def ground_cleaned(p) -> Optional[int]:
    """The last applied step that ran cel (``cel --ground`` or a cel that cleans the plain ground), else None."""
    applied = set(applied_steps(p))
    for e in reversed(p.journal_lines(100000)):
        st = e.get("step")
        cmd = str(e.get("cmd") or "")
        if st in applied and re.match(r"^(pixelcanvas\s+)?cel(\s|$)", cmd):
            return int(st)
    return None


def _ground_clean_hook(p, restored: np.ndarray, mask: np.ndarray, info: Optional[dict] = None) -> np.ndarray:
    """``restore`` after a ground clean: the restored area's plain ground is cleaned again (``GROUND_CLEAN``), so the
    original's off-white ground does not come back as a greyer patch. A no-op with no ground clean in the history or
    no ``GROUND_CLEAN`` function."""
    if GROUND_CLEAN is None:
        return restored
    step = ground_cleaned(p)
    if step is None:
        return restored
    out = np.asarray(GROUND_CLEAN(np.asarray(restored, np.float32), np.asarray(mask, bool)), np.float32)
    if info is not None:
        info["ground_step"] = step
    return out


def cmd_restore(ctx: Ctx, args: List[str]) -> Report:
    """``restore <area> [--feather px] [--amount 0..1] [--step N]``: the original's pixels (or the picture as it was
    after step N) come back inside the area, faded in over --feather px at its edge; one undoable step."""
    usage = USAGE["restore"]
    sp = Spec(usage, ["area*"], {"feather": "value", "amount": "value", "step": "value"},
              alias={"soft": "feather", "strength": "amount", "opacity": "amount", "from-step": "step",
                     "at": "step"}, min_pos=1)
    a = parse(args, sp)
    p = _require_canvas(ctx, usage)
    if not is_over(p):
        raise UsageError("restore puts the original back in over mode (the original lives on the paper layer)",
                         "pixelcanvas new pic --ref picture.png --mode over")
    region = _area(ctx, a["area"], usage)
    amount = _num(a, "amount", 1.0, 0, 1, ctx, usage)
    feather = _num(a, "feather", DEFAULT_FEATHER, 0, 60, ctx, usage)
    n = 0
    if a.get("step") is not None:
        n = int(round(coords.parse_float(a["step"], "step", 0, 10 ** 7, ctx.notes, usage)))
    src = picture_after(p, n, check=True)
    what = "the original" if n == 0 else f"the picture after step {n}"
    stats: dict = {}

    def compute(pic):
        out = pic + (src - pic) * float(amount)
        out = _ground_clean_hook(p, out, region.mask, stats)
        m = region.mask
        d = np.abs(src - pic).max(-1)[m] * 255.0
        stats["differ"] = float((d > 6).mean()) if d.size else 0.0
        stats["mean"] = float(d[d > 6].mean()) if (d > 6).any() else 0.0
        return out
    lbl = f"restore {region.label} to {what}" + (f" amount {amount:g}" if amount < 1 else "")
    rep = bake_step(ctx, lbl, region, compute, feather=feather, widen=False)
    f_px = float((getattr(rep, "seam", None) or {}).get("feather", feather if feather is not None
                                                          else auto_feather(region.mask)))
    rep.lines.insert(1, f"{what} back in {region.label}: {100 * stats.get('differ', 0):.0f}% of the area differed "
                        f"(mean {stats.get('mean', 0):.0f}/255 there) and {100 * amount:.0f}% of that difference "
                        f"was returned; seam faded over {f_px:.0f} px"
                        + (f"; the plain ground kept clean as step {stats['ground_step']} (cel) left it"
                           if stats.get("ground_step") else ""))
    rep.next = seam_next(p, rep, "pixelcanvas look " + coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(
        region.box_px, p.W, p.H, 0.3, 48), p.W, p.H)) + " --show both   (the original is back inside; the seam "
                "should not show)")
    return rep


def smooth(ctx: Ctx, a: dict, region: Region) -> Report:
    """``smooth`` in over mode: an edge-preserving smoothing of the visible picture inside the region (grain,
    speckle and photographic noise melt, outlines and object edges stay)."""
    p = ctx.project
    amount = _num(a, "amount", 0.5, 0, 1, ctx, "pixelcanvas smooth 100,600,600,1000 --amount 0.5")
    feather = _num(a, "feather", DEFAULT_FEATHER, 0, 60, ctx, "pixelcanvas smooth 100,600,600,1000 --feather 6")
    import cv2

    def compute(pic):
        x0, y0, x1, y1 = coords.pad_box_px(region.box_px, p.W, p.H, 0.0, min_side=8)
        pad = 12
        x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(p.W, x1 + pad), min(p.H, y1 + pad)
        crop = np.ascontiguousarray(pic[y0:y1, x0:x1])
        d = int(round(5 + 8 * amount))
        sc = 0.06 + 0.16 * amount
        ss = 2.0 + 6.0 * amount
        f = crop
        for _ in range(1 + int(amount > 0.5)):
            f = cv2.bilateralFilter(f, d, sc, ss)
        # keep the line art: pixels much darker than their neighbourhood stay
        lines = over_ops.line_pixels(np.clip(crop * 255 + 0.5, 0, 255).astype(np.uint8), 22.0)
        f = np.where(lines[..., None], crop, f)
        out = pic.copy()
        out[y0:y1, x0:x1] = f
        return out
    rep = bake_step(ctx, f"smooth {region.label} amount {amount:g}", None if region.name == "all" else region,
                    compute, feather=feather)
    rep.next = seam_next(p, rep, f"pixelcanvas look {coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(region.box_px, p.W, p.H, 0.2, 48), p.W, p.H))}"
                         " --show both   (grain gone, edges kept? --amount up to 1 for more)")
    return rep


def adjust(ctx: Ctx, a: dict, region: Region, vals: dict) -> Report:
    """``adjust`` in over mode: brightness / contrast / saturation / hue of the visible picture inside the region,
    faded in over --feather px at the region edge."""
    from . import manual
    p = ctx.project
    feather = _num(a, "feather", DEFAULT_FEATHER, 0, 60, ctx, "pixelcanvas adjust 100,600,600,1000 --brightness -0.1")

    piv = {}

    def compute(pic):
        lay = np.concatenate([pic, np.ones(pic.shape[:2] + (1,), np.float32)], -1)
        # contrast pivots on the area's own median value: a dark sky in the area stays dark (around 0.5 it would
        # turn grey and the area would show as a light patch)
        piv["v"] = float(np.median(pic[region.mask].mean(-1))) if region.mask.any() else 0.5
        return manual.adjust_layer(lay, region.mask, pivot=piv["v"], **vals)[..., :3]
    desc = " ".join(f"{k} {v:+g}" for k, v in vals.items() if v)
    rep = bake_step(ctx, f"adjust {region.label} {desc}", None if region.name == "all" else region, compute,
                    feather=feather)
    if vals.get("contrast"):
        rep.lines.insert(1, f"contrast around the area's median value {piv.get('v', 0.5):.2f} (0 black, 1 white)")
    rep.next = seam_next(p, rep, f"pixelcanvas look {coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(region.box_px, p.W, p.H, 0.2, 48), p.W, p.H))}"
                         " --show both   (compare with the original; undo if it reads worse)")
    return rep


HELP_NOTES = {
    "paintout": ["--method patch (default: the best matching nearby window, colour-matched at the seam; windows "
                 "holding edges the surroundings lack are skipped; a poor match falls back to texture and says why) | "
                 "smooth (a smooth fill through the border colours; outlines next to the hole are not smeared in) | "
                 "texture (smooth + the grain of the surroundings: large areas, floors, walls, cast shadows) | telea | "
                 "ns (OpenCV inpainting)",
                 "--from x0,y0,x1,y1: the source box (patch: the moved hole must fit in it; texture: the grain comes "
                 "from it); --feather px (default 3); --grow px around the area (default 2, 0 for tight polygons)",
                 "several areas in one call (several boxes, several quoted polygons): each is repaired on its own, "
                 "one undoable step"],
    "restore": ["restore <box|\"x,y x,y x,y ...\" (filled)|region>: the original's pixels come back inside the area "
                "(over mode; one undoable step)",
                "--feather px: the seam fades in over px inside the area (default 8% of its short side, 3-24 px; "
                "the report gives the edge seam and a WARNING with its box above 12); "
                "--amount 0..1 returns part of the way (default 1); --step N: the picture as it was after step N "
                "(0 = the original)"],
}
for _k, _v in HELP_NOTES.items():
    from . import cli as _cli
    _cli.HELP_NOTES.setdefault(_k, _v)

COMMANDS = {"paintout": cmd_paintout, "clone": cmd_clone, "nudge": cmd_nudge, "straighten": cmd_straighten,
            "restore": cmd_restore, "revert": cmd_restore}


# ---------------------------------------------------------------------------------------------- workflow

def next_action(p) -> Tuple[str, str]:
    st = p.state
    if not st.get("exported"):
        n = len([1 for e in st["layers"] if e["name"] != "paper" and not e.get("empty", True)])
        if n == 0:
            return ("over mode: tells measures the picture and names the route; look at the whole picture, then "
                    "closer boxes (look <box> --show canvas); write each tell down with its 0-1000 box before "
                    "changing anything, then fix one at a time with the command retouch.md gives for it",
                    "pixelcanvas tells")
        return ("repair or redraw the next spot, compare with the original (look <box> --show both), then export",
                "pixelcanvas export final.png")
    out = _short_path(st["exported"])
    from .workflow_draw import _export_stale
    if _export_stale(p):
        return (f"changed since the export to {out}: export again", "pixelcanvas export " + shlex.quote(out))
    if not st.get("finished"):
        return (f"exported to {out}; compare the whole picture with the original (look --show both), then close "
                "the session", "pixelcanvas stage done")
    return (f"finished and exported to {out}; a further fix goes on top, then export again",
            "pixelcanvas look --show both")


def _short_path(path: str) -> str:
    """The exported file as the user would type it: relative to the working folder when it is inside it."""
    import os
    try:
        rel = os.path.relpath(str(path))
    except ValueError:
        return str(path)
    return rel if not rel.startswith("..") else str(path)
