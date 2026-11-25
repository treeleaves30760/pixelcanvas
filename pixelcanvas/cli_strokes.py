"""Stroke decomposition of an over-mode picture (strokes.py, strokes_fit.py): decompose, focus, show.

``decompose`` describes the visible picture as coarse-to-fine brush strokes, line art and a residual; rendered
with focus 1 everywhere it gives the picture back exactly. ``focus <area|all> --level 0..1`` lowers or raises the
detail per area: where focus drops, the fine stroke levels drop out (the coarse strokes under them show), the residual
fades and lines thin. Every re-render is baked into the edit layer ``paint`` as one undoable step.

Project files (``<proj>/strokes/``): ``strokes.npz`` + ``residual.npy`` (the decomposition), ``focus.npy`` (float16
[H,W], absent = 1) and ``pins.npz`` (rgb, a float16; absent = none). A pin holds a retouch made after decompose
(paintout, clone, adjust ...: every ``over.bake_step``) and drawing merged into the picture, so a re-render keeps
them."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import coords, over, strokes
from .coords import UsageError

DIR = "strokes"
DECOMP = (f"{DIR}/strokes.npz", f"{DIR}/residual.npy")
FOCUS = f"{DIR}/focus.npy"
PINS = f"{DIR}/pins.npz"
FILES: Tuple[str, ...] = DECOMP + (FOCUS, PINS)

USAGE = {
    "decompose": "pixelcanvas decompose --levels 5",
    "focus": "pixelcanvas focus all --level 0.4",
    "show": "pixelcanvas show level 2 200,100,600,500",
}

OPTS = {
    "decompose": {"levels": "value", "seed": "value"},
    "focus": {"level": "value", "feather": "value"},
    "show": {},
}

NOTES = {
    "decompose": ["describes the visible picture as brush strokes in --levels coarse-to-fine levels (default 5), "
                  "line art and a residual; with focus 1 the picture stays exactly as it is. Run it again after "
                  "big repairs: it replaces the earlier strokes, focus and pins"],
    "focus": ["focus <box|region|polygon|all> --level 0..1 [--feather px]: inside the area the focus moves to "
              "--level (faded in over --feather px, default 8% of the area's short side); 1 = every stroke and the "
              "residual (the picture as it is), 0.5 = mid strokes, 0 = only the coarsest strokes and thin lines; "
              "focus clear resets it to 1. Typical: focus all --level 0.4, then the subject at --level 1",
              "retouches after decompose (paintout, clone, adjust, cel ... and drawing) are pinned: they stay "
              "through every focus change"],
    "show": ["show strokes | level <k> (levels 0..k) | residual (x4 around grey) | lines | focus (white = 1) | "
             "pins [area]: a picture of one part of the decomposition; changes nothing"],
}

HELP_LINE = ("strokes (over mode): decompose [--levels 5]   focus <area|all> --level 0..1 [--feather px] | focus clear   "
             "show strokes|level <k>|residual|lines|focus|pins [area]")


def _cli():
    from . import cli as C
    return C


# ---------------------------------------------------------------------------------------------- state

def has_decomp(p) -> bool:
    return all((p.root / f).exists() for f in DECOMP)


def load_state(p):
    """(Decomp, focus float32 [H,W] (1 where no focus was set), pins (rgb, a) float32 or None)."""
    d = strokes.load(p.root / DIR)
    ff = p.root / FOCUS
    focus = np.load(ff).astype(np.float32) if ff.exists() else np.ones((d.H, d.W), np.float32)
    return d, focus, _load_pins(p)


def _load_pins(p):
    pf = p.root / PINS
    if not pf.exists():
        return None
    with np.load(pf) as z:
        return z["rgb"].astype(np.float32), z["a"].astype(np.float32)


def _save_focus(p, focus) -> None:
    ff = p.root / FOCUS
    if focus is None or float(np.min(focus)) >= 1.0:
        if ff.exists():
            ff.unlink()
        return
    ff.parent.mkdir(parents=True, exist_ok=True)
    np.save(ff, np.clip(focus, 0, 1).astype(np.float16))


def _save_pins(p, pins) -> None:
    pf = p.root / PINS
    if pins is None or not (pins[1] > 0).any():
        if pf.exists():
            pf.unlink()
        return
    pf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pf, rgb=pins[0].astype(np.float16), a=np.clip(pins[1], 0, 1).astype(np.float16))


def _absorb_drawing(p, pins):
    """Pin what the drawing layers above ``paint`` add to the picture (they are merged by the next bake)."""
    if not over.merged_layers(p):
        return pins
    pic = over.picture(p)
    below = over.under(p, over.EDIT_LAYER).astype(np.float32) / 255.0
    m = np.abs(pic - below).max(-1) > 0.5 / 255
    if not m.any():
        return pins
    rgb, a = pins if pins is not None else (np.zeros_like(pic), np.zeros(pic.shape[:2], np.float32))
    rgb, a = rgb.copy(), a.copy()
    rgb[m] = pic[m]
    a[m] = 1.0
    return rgb, a


def pin_after_bake(p, out: np.ndarray, w: np.ndarray) -> None:
    """Called by ``over.bake_step`` inside its step: the baked pixels (weight ``w`` > 0) become pins."""
    pins = _absorb_drawing(p, _load_pins(p))
    rgb, a = pins if pins is not None else (np.zeros((p.H, p.W, 3), np.float32), np.zeros((p.H, p.W), np.float32))
    m = w > 0
    rgb = rgb.copy()
    rgb[m] = out[m]
    _save_pins(p, (rgb, np.maximum(a, w.astype(np.float32))))


def rerender(ctx, label: str, region, mutate: Callable, extra_lines: List[str] = ()):
    """One undoable step: ``mutate(d, focus, pins) -> (d, focus, pins)``, render, bake the whole picture into the edit
    layer and save the new state (the strokes files are in the step's snapshot)."""
    p = ctx.project
    d0, focus, pins = load_state(p)
    pins = _absorb_drawing(p, pins)
    d, focus, pins = mutate(d0, focus, pins)
    new = strokes.render(d, focus, pins)

    def on_write(out, changed):
        if d is not d0:
            strokes.save(d, p.root / DIR)
        _save_focus(p, focus)
        _save_pins(p, pins)
    rep = over.bake_step(ctx, label, None, lambda pic: new, feather=0, snapshot=FILES, on_write=on_write, pin=False)
    rep.lines[1:1] = list(extra_lines)
    return rep


# ---------------------------------------------------------------------------------------------- commands

def _need(ctx, usage: str):
    p = over._require_canvas(ctx, usage)
    if not over.is_over(p):
        raise UsageError("the stroke commands work on an over-mode project", "pixelcanvas new pic --ref gen.png "
                         "--mode over")
    if not has_decomp(p):
        raise UsageError("no strokes yet: run  pixelcanvas decompose  first", "pixelcanvas decompose")
    return p


def _u8(rgb: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(rgb, np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def cmd_decompose(ctx, args: List[str]):
    from . import strokes_fit, view
    C = _cli()
    a = C.parse(args, C.Spec(USAGE["decompose"], [], OPTS["decompose"], alias={"level": "levels", "n": "levels"}))
    p = over._require_canvas(ctx, USAGE["decompose"])
    if not over.is_over(p):
        raise UsageError("decompose works on an over-mode project", "pixelcanvas new pic --ref gen.png --mode over")
    n_levels = int(over._num(a, "levels", 5, 2, 8, ctx, USAGE["decompose"]))
    seed = int(over._num(a, "seed", 0, 0, 1e9, ctx, USAGE["decompose"]))
    replaced = []
    if has_decomp(p):
        replaced.append("the earlier strokes")
        if (p.root / FOCUS).exists():
            replaced.append("their focus")
        old = _load_pins(p)
        if old is not None:
            replaced.append(f"their pins ({int((old[1] > 0).sum())} px)")
    img = _u8(over.picture(p))
    d, stats = strokes_fit.decompose(img, n_levels=n_levels, seed=seed)

    def on_write(out, changed):
        strokes.save(d, p.root / DIR)
        _save_focus(p, None)
        _save_pins(p, None)
    per = stats["n_strokes_per_level"]
    lines = [f"strokes per level (coarse to fine): {' / '.join(str(int(v)) for v in per)} = {int(sum(per))}; "
             f"lines {int(stats['n_lines'])}; strokes+lines PSNR {stats['psnr_strokes_lines']:.1f} dB "
             f"(the residual holds the rest: the picture is unchanged); {stats['seconds']:.1f} s"]
    if replaced:
        lines.append("replaced " + ", ".join(replaced) + " (retouches since then are part of the new strokes)")
    rep = over.bake_step(ctx, f"decompose {n_levels} levels", None, lambda pic: pic, feather=0, snapshot=FILES,
                         on_write=on_write, pin=False)
    rep.lines[1:1] = lines
    if not ctx.batch:
        base = strokes.render_strokes(d.strokes, d.W, d.H)
        lrgb, la = strokes.render_lines(d.lines, d.W, d.H)
        C._show(ctx, rep, view.Panel(_u8(strokes.compose(base, lrgb, la)), "STROKES + LINES (NO RESIDUAL)"),
                (0, 0, p.W, p.H), f"strokes-{C._view_counter(p):04d}", "the strokes and lines without the residual",
                with_ref=False)
    rep.next = "pixelcanvas focus all --level 0.4   (then the subject back to 1: focus <box> --level 1)"
    return rep


def cmd_focus(ctx, args: List[str]):
    C = _cli()
    usage = USAGE["focus"]
    a = C.parse(args, C.Spec(usage, ["area*"], OPTS["focus"], alias={"amount": "level", "detail": "level"},
                             min_pos=1))
    p = _need(ctx, usage)
    spec = str(a["area"]).strip()
    low = spec.lower()
    if low in ("clear", "reset", "none"):
        level, w, what = 1.0, None, "cleared (1 everywhere)"
    else:
        if a.get("level") is None:
            raise UsageError("say the detail level: --level 0..1 (1 = as it is, 0 = only the coarsest strokes)",
                             usage)
        level = coords.parse_float(a["level"], "level", 0, 1, ctx.notes, usage)
        if low in ("all", "canvas", "*", "everything", "whole"):
            w, what = np.ones((p.H, p.W), np.float32), "the whole picture"
        else:
            region = over._area(ctx, spec, usage)
            feather = over._num(a, "feather", None, 0, 200, ctx, usage)
            if feather is None:
                feather = over.auto_feather(region.mask)
            w = over.soft_mask(region.mask, feather) if feather > 0.5 else region.mask.astype(np.float32)
            what = f"{region.label} (feather {feather:.0f} px)"
    info = {}

    def mutate(d, focus, pins):
        f = np.ones_like(focus) if w is None else focus * (1.0 - w) + level * w
        info["below"] = float((f < 0.5).mean())
        info["mean"] = float(f.mean())
        return d, f, pins
    label = "focus " + (what if w is None else f"{what} -> {level:g}")
    rep = rerender(ctx, label, None, mutate)
    rep.lines.insert(1, f"focus {what}" + ("" if w is None else f" set to {level:g}") + f"; "
                     f"{100 * info['below']:.0f}% of the picture below 0.5 (mean focus {info['mean']:.2f})")
    rep.next = "pixelcanvas show focus   (the focus map; raise the subject with  focus <box> --level 1)"
    return rep


SHOW_WHAT = ("strokes", "level", "residual", "lines", "focus", "pins")


def cmd_show(ctx, args: List[str]):
    from . import view
    C = _cli()
    usage = USAGE["show"]
    a = C.parse(args, C.Spec(usage, ["what*"], OPTS["show"], min_pos=1))
    p = _need(ctx, usage)
    toks = str(a["what"]).split()
    what = toks[0].lower()
    if what not in SHOW_WHAT:
        raise UsageError(f"unknown part {what!r}: {' | '.join(SHOW_WHAT)}", usage)
    d, focus, pins = load_state(p)
    rest = toks[1:]
    k = None
    if what == "level":
        if not rest:
            raise UsageError(f"say the level: show level <0..{d.n_levels - 1}>", usage)
        k = int(coords.parse_float(rest[0], "level", 0, d.n_levels - 1, ctx.notes, usage))
        rest = rest[1:]
    area = (0, 0, p.W, p.H)
    if rest:
        area = coords.box_to_px(coords.parse_box(" ".join(rest), ctx.notes, usage), p.W, p.H)
    W, H = d.W, d.H
    if what == "strokes":
        img, title = strokes.render_strokes(d.strokes, W, H), "STROKES (ALL LEVELS, NO LINES, NO RESIDUAL)"
        n = len(d.strokes)
    elif what == "level":
        lw = np.zeros((d.n_levels, H, W), np.float32)
        lw[:k + 1] = 1.0
        img, title = strokes.render_strokes(d.strokes, W, H, level_w=lw), f"STROKES OF LEVELS 0..{k}"
        n = int((d.strokes.level <= k).sum())
    elif what == "residual":
        img, title = 0.5 + 4.0 * d.residual.astype(np.float32), "RESIDUAL x4 AROUND GREY"
        n = None
    elif what == "lines":
        lrgb, la = strokes.render_lines(d.lines, W, H)
        img, title, n = strokes.compose(np.ones((H, W, 3), np.float32), lrgb, la), "LINES OVER WHITE", len(d.lines)
    elif what == "focus":
        img, title, n = np.repeat(focus[..., None], 3, -1), "FOCUS (WHITE = 1, BLACK = 0)", None
    else:
        if pins is None:
            img, n = np.full((H, W, 3), 0.5, np.float32), 0
        else:
            img = 0.5 * (1 - pins[1][..., None]) + pins[0] * pins[1][..., None]
            n = int((pins[1] > 0).sum())
        title = "PINS OVER GREY"
    rep = C.Report()
    x0, y0, x1, y1 = area
    rep.add(f"show {what}" + (f" {k}" if k is not None else "") + f"  area {coords.fmt_box(coords.px_box_to_units(area, p.W, p.H))}"
            + (f"  ({n} {'px' if what == 'pins' else 'items'})" if n is not None else ""))
    if what == "residual":
        r = np.abs(d.residual[y0:y1, x0:x1].astype(np.float32)).max(-1) * 255
        rep.add(f"residual: mean {float(r.mean()):.1f}/255, {100 * float((r > 8).mean()):.0f}% of the area above 8/255")
    if what == "focus":
        f = focus[y0:y1, x0:x1]
        rep.add(f"focus: mean {float(f.mean()):.2f}, {100 * float((f < 0.5).mean()):.0f}% of the area below 0.5")
    C._show(ctx, rep, view.Panel(_u8(img), title), C._panel_box(p, area) if rest else area,
            f"strokes-{C._view_counter(p):04d}", title.lower(), with_ref=False)
    rep.next = "pixelcanvas focus <box> --level 1   (bring detail back where it matters)"
    return rep


COMMANDS = {"decompose": cmd_decompose, "focus": cmd_focus, "show": cmd_show}


def install(commands: Dict) -> None:
    C = _cli()
    if getattr(commands.get("decompose"), "_strokes", False):
        return
    helper = commands.get("help")

    def help_cmd(ctx, args, _orig=helper):
        rep = _orig(ctx, args)
        if not args:
            at = next((i for i, ln in enumerate(rep.lines) if ln.startswith("finish:")), len(rep.lines))
            rep.lines.insert(at, HELP_LINE)
        return rep
    commands["help"] = help_cmd
    for name, fn in COMMANDS.items():
        g = (lambda f: (lambda ctx, args: f(ctx, args)))(fn)
        g._strokes = True
        commands[name] = g
        C.USAGE[name] = USAGE[name]
        C.HELP_NOTES[name] = NOTES[name]
