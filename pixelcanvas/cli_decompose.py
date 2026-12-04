"""Stroke decomposition of an over-mode picture (strokes.py, strokes_fit.py): decompose, focus, show.

``decompose`` describes the visible picture as coarse-to-fine brush strokes, line art and a residual; rendered
with focus 1 everywhere it gives the picture back exactly. ``focus <area|all> --level 0..1`` lowers or raises the
detail per area: from 0.82 up the area is the original's own pixels; below it is repainted as fewer, bigger flat
shapes with smooth anti-aliased borders (``refocus.render``, ``lowdetail.shapes``), cross-faded in between 0.82 and
0.72, its smooth gradients, structure lines (only where they agree with the original), glints, light sources and
lettering kept. Every re-render is baked into the edit layer ``paint`` as one undoable step; the report gives the
class shares and border roughness of the lowered area before and after, and a WARNING when it turned soft or
stair-stepped.

Project files (``<proj>/strokes/``): ``strokes.npz`` + ``residual.npy`` (the decomposition), ``focus.npy`` (float16
[H,W], absent = 1) and ``pins.npz`` (rgb, a float16; fx, the effect layers as a difference; absent = none). A pin
holds a retouch made after decompose (paintout, clone, adjust ...: every ``over.bake_step``) and drawing merged into
the picture, so a re-render keeps them; effect layers (``fx`` grain, paper) are added on top of every re-render, so a
spot raised to 1 shows the original under the grain."""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from . import coords, lowdetail, over, refocus, strokes
from .coords import UsageError

DIR = "strokes"
DECOMP = (f"{DIR}/strokes.npz", f"{DIR}/residual.npy")
FOCUS = f"{DIR}/focus.npy"
PINS = f"{DIR}/pins.npz"
REFOCUS = f"{DIR}/refocus.json"      # the refocus config in use (absent = plain focus rendering)
PERSON = f"{DIR}/person.png"         # the person mask refocus reads (kept through undo: an input, like config.json)
SOURCE = f"{DIR}/source.png"         # the picture as decomposed (the flat shapes and the exact core read it)
EDITS = f"{DIR}/focus_edits.json"    # the focus <area> --level edits in order: a refocus run applies them again
# the files a step snapshots (undo restores them); the person mask is not one of them: the last mask given with
# --mask / --figure (a render or a --show) stays the figure for every later refocus, through undo and redo
FILES: Tuple[str, ...] = DECOMP + (FOCUS, PINS, REFOCUS, SOURCE, EDITS)

USAGE = {
    "decompose": "pixelcanvas decompose --levels 5",
    "focus": "pixelcanvas focus all --level 0.4",
    "show": "pixelcanvas show level 2 200,100,600,500",
    "refocus": "pixelcanvas refocus config.json --mask person.png",
}

OPTS = {
    "decompose": {"levels": "value", "seed": "value"},
    "focus": {"level": "value", "feather": "value"},
    "show": {},
    "refocus": {"mask": "value", "figure": "value", "cut": "value", "tone": "value", "show": "flag"},
}

NOTES = {
    "decompose": ["describes the visible picture as brush strokes in --levels coarse-to-fine levels (default 5), "
                  "line art and a residual; with focus 1 the picture stays exactly as it is. Run it again after "
                  "big repairs: it replaces the earlier strokes, focus and pins"],
    "focus": ["focus <box|region|polygon|all> --level 0..1 [--feather px]: inside the area the focus moves to "
              "--level (faded in over --feather px, default 8% of the area's short side); 1 = every stroke and the "
              "residual: from 0.82 up the picture as it is; 0.75 mild flat shapes, 0.65 moderate, 0.55 strong blocks, "
              "0.45 silhouettes (0 = the biggest shapes); smooth gradients, lines that agree with the original, light "
              "sources and lettering stay; a WARNING names a soft or stair-stepped result. focus clear resets it to 1. "
              "Typical: focus all --level 0.7, then the subject at --level 1",
              "retouches after decompose (paintout, clone, adjust, cel ... and drawing) are pinned: they stay "
              "through every focus change (restore <area> puts the original back); fx grain / paper stay on top"],
    "show": ["show strokes | level <k> (levels 0..k) | residual (x4 around grey) | lines | focus (white = 1) | "
             "pins [area]: a picture of one part of the decomposition; changes nothing"],
    "refocus": ["refocus <config.json> [--mask person.png | --figure x0,y0,x1,y1 | --figure \"x,y x,y x,y ...\"] "
                "[--cut on|off] [--tone 0..50] "
                "[--show]: a detail hierarchy from a config {faces, hot, props, quiet, params} of 0-1000 boxes and a person mask: the "
                "face core keeps the original pixels, the figure keeps its strokes, the background is repainted as "
                "fewer, flatter shapes with its structure lines kept",
                "the mask is stored in the project (later runs, a --show run and undo included, reuse it); "
                "--figure x0,y0,x1,y1 cuts the figure out of its box instead; --figure \"x,y x,y x,y ...\" (a polygon "
                "around the figure, like paintout's) is the mask itself with a soft edge; hot and prop boxes lift only "
                "the object inside them (--cut off: the whole box)",
                "--tone N (default 12, 0 = off): where the original is a smooth gradient (a clear sky, glow, bloom) its "
                "own pixels stay instead of banded shapes, faded in at the edge over N/4 per mille; 0 paints them as "
                "flat shapes too. Only on/off shows: a classroom's clear sky, 0 vs 12: 4.5% of the pixels differ; "
                "textured skies (a painted dragon scene, neon, a print-grain poster): under 0.05%",
                "lettering (rows of glyphs: signs, timetables) keeps full detail unless params {\"text\": false}",
                "--show: the focus map over the picture (low detail tinted in the colour the report names, picked "
                "against the picture's own colours; lines at the level borders) with the config's boxes; the picture "
                "is unchanged. show focus: the same map in grey (white = full detail). focus <box> --level ... after "
                "refocus edits the same map, and a later refocus run applies those edits again on its new map (the report "
                "lists them: kept 2 earlier focus edits ...); focus clear ends it and drops them"],
}

HELP_LINE = ("strokes (over mode): decompose [--levels 5]   focus <area|all> --level 0..1 [--feather px] | focus clear   "
             "refocus <config.json> [--mask m.png | --figure box|polygon] [--show]   show strokes|level <k>|residual|lines|focus|pins [area]")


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


_KEEP_FX = object()
EFFECT_LAYERS = ("fx",)      # layers whose change is an effect over the picture (grain, paper): kept as a difference


def _load_fx(p) -> Optional[np.ndarray]:
    """The finishing effects (``fx`` grain, paper ...) merged since decompose, as a difference over the rendered
    picture (float32 [H,W,3]), or None."""
    pf = p.root / PINS
    if not pf.exists():
        return None
    with np.load(pf) as z:
        return z["fx"].astype(np.float32) if "fx" in z.files else None


def _save_pins(p, pins, fx=_KEEP_FX) -> None:
    pf = p.root / PINS
    if fx is _KEEP_FX:
        fx = _load_fx(p)
    has_pins = pins is not None and bool((pins[1] > 0).any())
    has_fx = fx is not None and bool(np.any(np.abs(fx) > 0.5 / 255))
    if not has_pins and not has_fx:
        if pf.exists():
            pf.unlink()
        return
    pf.parent.mkdir(parents=True, exist_ok=True)
    H, W = (pins[1].shape if has_pins else fx.shape[:2])
    rgb = pins[0] if has_pins else np.zeros((H, W, 3), np.float32)
    a = pins[1] if has_pins else np.zeros((H, W), np.float32)
    extra = {"fx": fx.astype(np.float16)} if has_fx else {}
    np.savez_compressed(pf, rgb=rgb.astype(np.float16), a=np.clip(a, 0, 1).astype(np.float16), **extra)


def _absorb_drawing(p, pins, fx=None):
    """What the layers above ``paint`` add to the picture (the next bake merges them): drawing is pinned (its
    pixels stay through every re-render); an effect layer (``EFFECT_LAYERS``: grain, paper) is kept as a
    difference added over every re-render, so a later focus or refocus still changes the picture under it.
    -> (pins, fx)."""
    layers = over.merged_layers(p)
    if not layers:
        return pins, fx
    from . import compose
    pic = over.picture(p)
    effects = [n for n in layers if n in EFFECT_LAYERS]
    if effects:
        without = np.clip(compose.composite(p.state["layers"], p.layers_dict(), p.H, p.W, background=p.background(),
                                            skip=["sketch", *effects]), 0, 1).astype(np.float32)
        delta = pic - without
        fx = delta if fx is None else fx + delta
        pic = without
    below = over.under(p, over.EDIT_LAYER).astype(np.float32) / 255.0
    m = np.abs(pic - below).max(-1) > 0.5 / 255
    if not m.any():
        return pins, fx
    rgb, a = pins if pins is not None else (np.zeros_like(pic), np.zeros(pic.shape[:2], np.float32))
    rgb, a = rgb.copy(), a.copy()
    rgb[m] = pic[m]
    a[m] = 1.0
    return (rgb, a), fx


def pin_after_bake(p, out: np.ndarray, w: np.ndarray) -> None:
    """Called by ``over.bake_step`` inside its step: the baked pixels (weight ``w`` > 0) become pins (they hold
    the effects there already, so the effect difference is cleared under them)."""
    pins, fx = _absorb_drawing(p, _load_pins(p), _load_fx(p))
    rgb, a = pins if pins is not None else (np.zeros((p.H, p.W, 3), np.float32), np.zeros((p.H, p.W), np.float32))
    m = w > 0
    rgb = rgb.copy()
    rgb[m] = out[m]
    if fx is not None:
        fx = fx * (1 - w.astype(np.float32))[..., None]
    _save_pins(p, (rgb, np.maximum(a, w.astype(np.float32))), fx)


def load_refocus(p) -> Optional[dict]:
    f = p.root / REFOCUS
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _load_edits(p) -> list:
    f = p.root / EDITS
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def _save_edits(p, edits: list) -> None:
    f = p.root / EDITS
    if edits:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(edits, indent=1), encoding="utf-8")
    elif f.exists():
        f.unlink()


def _edit_weight(ctx, p, spec: str, feather, usage: str):
    """The weight [H,W] of a focus edit on ``spec`` (all, a box, a polygon or a region name), its description and
    the feather used (None for the whole picture)."""
    if spec.strip().lower() in ("all", "canvas", "*", "everything", "whole"):
        return np.ones((p.H, p.W), np.float32), "the whole picture", None
    region = over._area(ctx, spec, usage)
    if feather is None:
        feather = over.auto_feather(region.mask)
    w = over.soft_mask(region.mask, feather) if feather > 0.5 else region.mask.astype(np.float32)
    return w, f"{region.label} (feather {feather:.0f} px)", float(feather)


def apply_edits(ctx, p, f: np.ndarray, edits: list, usage: str):
    """``f`` with the stored focus edits applied again in order; the report line (None with no edits)."""
    done, skipped = [], []
    for e in edits:
        try:
            w, _, _ = _edit_weight(ctx, p, str(e["area"]), e.get("feather"), usage)
        except UsageError:
            skipped.append(str(e["area"]))
            continue
        f = f * (1.0 - w) + float(e["level"]) * w
        done.append(f"{e['area']} -> {float(e['level']):g}")
    if not done and not skipped:
        return f, None
    line = (f"kept {len(done)} earlier focus edit{'s' if len(done) != 1 else ''} (" + "; ".join(done) + ")"
            if done else "no earlier focus edit kept")
    if skipped:
        line += f"; skipped (area unknown now): {', '.join(skipped)}"
    return f, line + "; focus clear drops them"


def load_source(p, d) -> np.ndarray:
    """The picture as decomposed, uint8 [H,W,3] (rebuilt from the strokes for a decomposition made before
    source.png was kept)."""
    f = p.root / SOURCE
    if f.exists():
        return np.asarray(Image.open(f).convert("RGB"))
    return strokes.reconstruct(d)


def render_state(p, d, focus, pins, cfg: Optional[dict], info: Optional[dict] = None,
                 fx: Optional[np.ndarray] = None) -> np.ndarray:
    """The picture for a state: refocus rendering when a refocus config is in use, else plain focus rendering;
    pins over it, then the effect difference ``fx`` (grain, paper) added."""
    if cfg is None and float(np.min(focus)) >= 1.0:
        out = strokes.render(d, None, pins).astype(np.float32)
    else:
        params = None if cfg is None else dict(cfg.get("params") or {}, quiet_boxes=list(cfg.get("quiet") or []))
        out = refocus.render(d, load_source(p, d), focus, params, info=info)
        if pins is not None:
            pa = pins[1][..., None]
            out = out * (1.0 - pa) + pins[0] * pa
    if fx is not None:
        out = out + fx
    return np.clip(out, 0, 1).astype(np.float32)


KEEP = object()


def rerender(ctx, label: str, region, mutate: Callable, extra_lines: List[str] = (), cfg=KEEP,
             also_write: Optional[Callable] = None):
    """One undoable step: ``mutate(d, focus, pins) -> (d, focus, pins)``, render, bake the whole picture into the edit
    layer and save the new state (the strokes files are in the step's snapshot). ``cfg``: the refocus config to use
    from now on (KEEP = the one in use, None = plain focus rendering)."""
    p = ctx.project
    d0, focus, pins = load_state(p)
    pins, fx = _absorb_drawing(p, pins, _load_fx(p))
    d, focus, pins = mutate(d0, focus, pins)
    if cfg is KEEP:
        cfg = load_refocus(p)
    new = render_state(p, d, focus, pins, cfg, fx=fx)
    # measured without the effect layers (grain, paper): their noise is not a lowering result
    mush = _mush(p, d, focus, new if fx is None else np.clip(new - fx, 0, 1))

    def on_write(out, changed):
        if d is not d0:
            strokes.save(d, p.root / DIR)
        _save_focus(p, focus)
        _save_pins(p, pins, fx)
        rf = p.root / REFOCUS
        if cfg is None:
            if rf.exists():
                rf.unlink()
        else:
            rf.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        if also_write is not None:
            also_write()
    rep = over.bake_step(ctx, label, None, lambda pic: new, feather=0, snapshot=FILES, on_write=on_write, pin=False)
    rep.lines[1:1] = list(extra_lines) + lowdetail.mush_lines(
        mush, "raise the level there (focus <box> --level 0.8, or bg_near / bg_far in the config) or undo",
        "inside the lowered area (focus < 0.82)")
    rep.soft = bool(mush.get("soft") or mush.get("blocky"))
    return rep


def _mush(p, d, focus, new) -> dict:
    """The class shares of the lowered area (focus < 0.82: where flat shapes are painted) in the picture as
    decomposed and in ``new``."""
    area = np.asarray(focus) < 0.82
    if not area.any():
        return {}
    src = load_source(p, d).astype(np.float32) / 255.0
    if src.shape[:2] != new.shape[:2]:
        return {}
    return lowdetail.mush(src, new, area)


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
        if (p.root / REFOCUS).exists():
            replaced.append("the refocus config")
        old = _load_pins(p)
        if old is not None:
            replaced.append(f"their pins ({int((old[1] > 0).sum())} px)")
    img = _u8(over.picture(p))
    d, stats = strokes_fit.decompose(img, n_levels=n_levels, seed=seed)

    def on_write(out, changed):
        strokes.save(d, p.root / DIR)
        Image.fromarray(img).save(p.root / SOURCE)
        _save_focus(p, None)
        _save_pins(p, None, None)
        _save_edits(p, [])
        if (p.root / REFOCUS).exists():
            (p.root / REFOCUS).unlink()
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
    rep.next = ('pixelcanvas refocus config.json --figure "x,y x,y x,y ..." --show   (preview a detail hierarchy from '
                "face / hot / props / quiet boxes, the figure a polygon round it or --mask person.png; or by hand: "
                "focus all --level 0.4, then focus <box> --level 1)")
    return rep


def cmd_focus(ctx, args: List[str]):
    C = _cli()
    usage = USAGE["focus"]
    a = C.parse(args, C.Spec(usage, ["area*"], OPTS["focus"], alias={"amount": "level", "detail": "level"},
                             min_pos=1))
    p = _need(ctx, usage)
    spec = str(a["area"]).strip()
    low = spec.lower()
    edits = _load_edits(p)
    if low in ("clear", "reset", "none"):
        level, w, what = 1.0, None, "cleared (1 everywhere)"
        edits = []
    else:
        if a.get("level") is None:
            raise UsageError("say the detail level: --level 0..1 (1 = as it is, 0 = only the coarsest strokes)",
                             usage)
        level = coords.parse_float(a["level"], "level", 0, 1, ctx.notes, usage)
        w, what, used = _edit_weight(ctx, p, spec, over._num(a, "feather", None, 0, 200, ctx, usage), usage)
        if used is None:            # the whole picture: earlier edits are overwritten
            edits = []
        edits = [e for e in edits if e["area"] != spec] + [{"area": spec, "level": level, "feather": used}]
    info = {}

    def mutate(d, focus, pins):
        f = np.ones_like(focus) if w is None else focus * (1.0 - w) + level * w
        info["below"] = float((f < 0.5).mean())
        info["mean"] = float(f.mean())
        if w is not None and pins is not None:
            info["pinned"] = int(((w > 0.5) & (pins[1] > 0.5)).sum())
        return d, f, pins
    label = "focus " + (what if w is None else f"{what} -> {level:g}")
    rep = rerender(ctx, label, None, mutate, cfg=None if w is None else KEEP,
                   also_write=lambda: _save_edits(p, edits))
    rep.lines.insert(1, f"focus {what}" + ("" if w is None else f" set to {level:g}") + f"; "
                     f"{100 * info['below']:.0f}% of the picture below 0.5 (mean focus {info['mean']:.2f})")
    if info.get("pinned"):
        rep.lines.insert(2, f"{info['pinned']} px inside the area hold retouches made after decompose (paintout, grade, "
                            f"... are pinned and stay): restore <area> puts the original back there")
    if getattr(rep, "soft", False):
        rep.next = "pixelcanvas undo   (then focus <area> with a higher --level: 0.75 lowers detail without the soft look)"
    elif info.get("pinned") and level >= 0.95:
        rep.next = f"pixelcanvas restore {spec}   (the original there, retouches included)"
    else:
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

# ---------------------------------------------------------------------------------------------- refocus

def _rembg_mask(src_u8: np.ndarray) -> Optional[np.ndarray]:
    """A person mask from rembg (isnet-anime) when rembg is installed; None otherwise."""
    try:
        from rembg import new_session, remove
    except Exception:  # noqa: BLE001
        return None
    try:
        m = remove(Image.fromarray(src_u8), session=new_session("isnet-anime"), only_mask=True)
    except Exception:  # noqa: BLE001
        return None
    return np.asarray(m.convert("L"))


def figure_polygon_mask(text: str, W: int, H: int, notes: Optional[list], usage: str) -> np.ndarray:
    """A figure polygon ``"x,y x,y x,y ..."`` (0-1000) as a float32 [H,W] mask with a soft edge: 1 inside, 0
    outside, a Gaussian ramp across the outline (sigma 0.3% of the short side, at least 1.5 px)."""
    import cv2
    pts = coords.parse_points(text, notes, 3, 'pixelcanvas refocus config.json --figure "300,80 520,60 600,400 '
                                             '560,980 280,980"')
    px = np.asarray(coords.points_to_px(pts, W, H), np.float32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(px).astype(np.int32)], 255)
    if not m.any():
        raise UsageError("the figure polygon has no area", usage)
    sigma = max(1.5, 0.003 * min(H, W))
    return np.clip(cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), sigma), 0, 1).astype(np.float32)


def _person_mask(ctx, p, a, src_u8: np.ndarray, usage: str):
    """(mask float32 [H,W], where it came from, uint8 mask to store or None)."""
    H, W = src_u8.shape[:2]
    if a.get("mask") and a.get("figure"):
        raise UsageError("give the person mask one way: --mask person.png or --figure x0,y0,x1,y1", usage)
    if a.get("mask"):
        path = str(a["mask"])
        if not os.path.exists(path):
            raise UsageError(f"no mask file {path!r}", usage)
        m = refocus.fit_mask(np.asarray(Image.open(path)), W, H)
        return m, f"mask {path}", np.round(m * 255).astype(np.uint8)
    if a.get("figure") and len(coords._numbers(str(a["figure"]))) != 4:
        m = figure_polygon_mask(str(a["figure"]), W, H, ctx.notes, usage)
        n = len(coords._numbers(str(a["figure"]))) // 2
        return m, f"figure polygon of {n} points", np.round(m * 255).astype(np.uint8)
    if a.get("figure"):
        box = coords.box_to_px(coords.parse_box(str(a["figure"]), ctx.notes, usage), W, H)
        info: dict = {}
        m = refocus.box_object_mask(src_u8, box, feather=1.0, lo=0.1, hi=0.95, info=info)
        how = (f"figure cut out of box {coords.fmt_box(coords.px_box_to_units(box, W, H))}" if info["cut"]
               else "figure box (the cut found no clear figure: the whole box)")
        return m, how, np.round(m * 255).astype(np.uint8)
    f = p.root / PERSON
    if f.exists():
        return np.asarray(Image.open(f).convert("L"), np.float32) / 255, "the stored person mask", None
    m = _rembg_mask(src_u8)
    if m is not None:
        m = refocus.fit_mask(m, W, H)
        return m, "person mask from rembg (isnet-anime)", np.round(m * 255).astype(np.uint8)
    raise UsageError("refocus needs the figure: --mask person.png (white = figure incl. all hair, black = the rest; "
                     "any matting tool makes one, e.g. rembg -m isnet-anime), --figure \"x,y x,y x,y ...\" (a polygon "
                     "around the figure) or --figure x0,y0,x1,y1 to cut the figure out of its box; the mask is stored "
                     "in the project for later runs", usage)


def _read_config(path: str, usage: str) -> dict:
    if not os.path.exists(path):
        raise UsageError(f"no config file {path!r}; it holds {{\"faces\": [[x0,y0,x1,y1]], \"hot\": [...], "
                         "\"props\": [...], \"quiet\": [...], \"params\": {\"body\": 0.85, \"bg_near\": 0.75, "
                         "\"bg_far\": 0.65}} in 0-1000 boxes", usage)
    try:
        with open(path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except ValueError as e:
        raise UsageError(f"{path} is not valid JSON: {e}", usage)
    probs = refocus.check_config(cfg)
    if probs:
        raise UsageError(f"{path}: " + "; ".join(probs[:4]), usage)
    return cfg


def _pct(m: np.ndarray) -> str:
    v = 100 * float(np.mean(m))
    return f"{v:.1f}%" if 0 < v < 1 else f"{v:.0f}%"


def _focus_lines(f: np.ndarray) -> List[str]:
    return [f"focus: {_pct(f >= 0.95)} exact (>= 0.95), {_pct((f >= 0.8) & (f < 0.95))} figure (0.8-0.95), "
            f"{_pct((f >= 0.55) & (f < 0.8))} near background (0.55-0.8), {_pct(f < 0.55)} far background "
            f"(< 0.55); mean {float(f.mean()):.2f}"]


def _cut_lines(log: list) -> List[str]:
    if not log:
        return []
    n_cut = sum(1 for k in log if k[2])
    whole = [f"{k[0]} {coords.fmt_box(k[1])}" for k in log if not k[2]]
    line = f"box cut: {n_cut} of {len(log)} hot/prop boxes lift only their object"
    if whole:
        line += (f"; whole box (large, or no clear object): {', '.join(whole[:4])}"
                 + (" ..." if len(whole) > 4 else ""))
    return [line]


def _text_lines(t: dict) -> List[str]:
    if not t or not t.get("rows"):
        return []
    out = []
    if t.get("kept"):
        out.append(f"lettering: {t['kept']} row(s) of text kept at full detail")
    if t.get("lowered"):
        out.append(f"WARNING: {t['lowered']} row(s) of text-like structure lowered (params text false): lowered "
                   "lettering turns into smudges; set \"text\": true or add a hot box over it")
    return out


def _show_focus(ctx, rep, p, f: np.ndarray, cfg: Optional[dict]):
    from . import view
    C = _cli()
    pic = over.picture(p)
    spots = []
    for k in refocus.BOX_KEYS:
        for b in (cfg or {}).get(k, []) or []:
            spots.append((coords.box_to_px(b, p.W, p.H), k))
    rgb, tint = refocus.focus_overlay(pic, f)
    panel = view.Panel(_u8(rgb), f"FOCUS: {tint.upper()} = LESS DETAIL",
                       spots=spots)
    rep.add(f"focus view: {tint} tint = less detail (stronger = lower), black-and-white lines = the borders at "
            f"{', '.join(f'{v:g}' for v in refocus.LEVEL_BORDERS)}; the grey map: pixelcanvas show focus")
    C._show(ctx, rep, panel, (0, 0, p.W, p.H), f"strokes-{C._view_counter(p):04d}",
            "the focus map tinted over the picture", with_ref=False)


def cmd_refocus(ctx, args: List[str]):
    C = _cli()
    usage = USAGE["refocus"]
    a = C.parse(args, C.Spec(usage, ["config*"], OPTS["refocus"], alias={"person": "mask", "box-cut": "cut"}))
    p = _need(ctx, usage)
    d, focus, pins = load_state(p)
    if not a.get("config"):
        if not a.get("show"):
            raise UsageError("name the config: refocus config.json (faces, hot, props, quiet boxes); "
                             "refocus --show views the focus map in use", usage)
        rep = C.Report()
        cur = load_refocus(p)
        rep.add("refocus --show: the focus map in use (" + ("refocus config" if cur else "plain focus") + ")")
        rep.lines += _focus_lines(focus)
        _show_focus(ctx, rep, p, focus, cur)
        rep.next = "pixelcanvas refocus config.json   (edit the boxes or params, then render again)"
        return rep
    cfg = _read_config(str(a["config"]), usage)
    v = refocus.merged_params(cfg.get("params"))
    if a.get("cut") is not None:
        v["box_cut"] = str(a["cut"]).strip().lower() not in ("0", "off", "false", "no", "none")
    if a.get("tone") is not None:
        t = str(a["tone"]).strip().lower()
        v["tone"] = 0.0 if t in ("off", "no", "none", "false") else coords.parse_float(t, "tone", 0, 50, ctx.notes,
                                                                                         usage)
    src_u8 = load_source(p, d)
    person, how, store = _person_mask(ctx, p, a, src_u8, usage)
    src = refocus.fit_source(src_u8, d.W, d.H)
    log: list = []
    f = refocus.focus_map(person, cfg, v, src if v["box_cut"] else None, log=log).astype(np.float32)
    tinfo: dict = {}
    f = refocus.text_protect(src, f, v, tinfo)
    f, kept_line = apply_edits(ctx, p, f, _load_edits(p), usage)
    n_boxes = {k: len(cfg.get(k, []) or []) for k in refocus.BOX_KEYS}
    head = (f"refocus {a['config']}: {n_boxes['faces']} face, {n_boxes['hot']} hot, {n_boxes['props']} prop, "
            f"{n_boxes['quiet']} quiet boxes; {how}; body {v['body']:g}, bg_near {v['bg_near']:g}, "
            f"bg_far {v['bg_far']:g}, hot {v['hot']:g}, prop {v['prop']:g}, tone {v['tone']:g}")
    info = _focus_lines(f) + _cut_lines(log) + _text_lines(tinfo) + ([kept_line] if kept_line else [])
    if a.get("show"):
        rep = C.Report()
        if store is not None:           # the figure given here is the one the NEXT render reuses
            (p.root / DIR).mkdir(parents=True, exist_ok=True)
            Image.fromarray(store).save(p.root / PERSON)
        rep.add(head + " (preview: the picture is unchanged" + ("; the mask is stored for the next runs)"
                                                              if store is not None else ")"))
        rep.lines += info
        _show_focus(ctx, rep, p, f, cfg)
        rep.next = f"pixelcanvas refocus {a['config']}   (render it with this figure mask)"
        return rep
    stored = {k: cfg.get(k, []) or [] for k in refocus.BOX_KEYS}
    stored["params"] = {k: v[k] for k in refocus.DEFAULTS}

    def mutate(d_, focus_, pins_):
        return d_, f, pins_

    def also_write():
        if store is not None:
            Image.fromarray(store).save(p.root / PERSON)
        if not (p.root / SOURCE).exists():
            Image.fromarray(src_u8).save(p.root / SOURCE)
    rep = rerender(ctx, f"refocus {os.path.basename(str(a['config']))}", None, mutate, [head] + info,
                   cfg=stored, also_write=also_write)
    if getattr(rep, "soft", False):
        rep.next = ("pixelcanvas undo   (then raise bg_near / bg_far in the config, or focus <soft area> --level 0.8 "
                    "after rendering again)")
    else:
        rep.next = ("pixelcanvas refocus --show   (the focus map over the picture; adjust the boxes or params and "
                    "refocus again, or undo)")
    return rep


COMMANDS = {"decompose": cmd_decompose, "focus": cmd_focus, "show": cmd_show, "refocus": cmd_refocus}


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
