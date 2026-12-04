"""Commands that retouch the rendering style of a finished picture (deai.py): cel, simplify, reink, grade, matte
and the recipe command deai.  Each takes a region or box (0-1000), default the whole picture, works on the visible
picture and paints its result onto the canvas layer as one undoable step (in over mode: the edit layer, see
``over.bake_step``; ``--feather px`` fades the change in at the region edge, default 8% of the region's short
side, 3-24 px)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import deai, lowdetail

# the ops whose report measures the changed area (lowdetail.mush) and the fix its WARNING names
MEASURED = {"simplify": "lower --amount (0.25) or undo", "deai": "lower --amount (0.6) or undo"}

USAGE = {
    "cel": "pixelcanvas cel 150,300,600,1000 --tiers 2",
    "simplify": "pixelcanvas simplify --keep 150,0,600,1000 --amount 0.4 --focus 380,180",
    "reink": "pixelcanvas reink 150,0,600,1000 --weight 1.2",
    "grade": "pixelcanvas grade --amount 0.6",
    "matte": "pixelcanvas matte 150,300,600,1000",
    "deai": 'pixelcanvas deai --figure 150,0,600,1000 --focus 380,180',
}

OPTS = {
    "cel": {"tiers": "value", "amount": "value", "hue-shift": "value", "force": "flag"},
    "simplify": {"amount": "value", "focus": "value", "keep": "value"},
    "reink": {"weight": "value", "amount": "value", "contrast": "value"},
    "grade": {"amount": "value", "knee": "value"},
    "matte": {"amount": "value"},
    "deai": {"figure": "value", "focus": "value", "amount": "value", "recipe": "value"},
}

NOTES = {
    "cel": ["airbrushed colour areas (smooth but shaded: plastic skin, glossy cloth) become flat cel tiers: --tiers 2 "
            "(base + hue-shifted shadow) or 3 (+ a soft occlusion band) with anti-aliased edges; soft faces get one "
            "soft-edged shadow and keep their blush as a soft tint; fold lines and line art stay whole; textured, "
            "dark and tiny areas and areas over 6% of the picture (a sky) keep their pixels unless --force; "
            "--amount 0-1"],
    "simplify": ["removes uniform hyper-detail (grime, speckle, cloudlets, window clutter) by edge-preserving "
                 "abstraction; --amount 0-1; --focus x,y keeps detail near the focal point; --keep <box> leaves the figures "
                 "(their hair strands and faces) as they are"],
    "reink": ["clean tapered lines in the darker side's own colour over object edges and existing line art (not "
              "highlight or shadow shapes inside one material, not textures); the old light fringe beside a line is "
              "absorbed; --weight line width factor; --contrast the edge step to ink (default 20)"],
    "grade": ["calmer palette: big saturated fields lose chroma most, small accents and the key light keep theirs; "
              "darks share one coloured dark; --amount 0-1"],
    "matte": ["glossy highlights (specular streaks on skin, lacquered shoes) flattened to a matte sheen"],
    "deai": ["the recipe: grade, simplify (focus), matte + cel + reink inside --figure; --recipe \"op [box] "
             "--opt v; ...\" runs your own ops (cel simplify reink grade matte)"],
}


def _cli():
    from . import cli as C
    return C


def _target_layer(p) -> str:
    """The layer that holds the picture: the most opaque visible layer (the canvas of a picture started from an
    image), else the stage's layer."""
    C = _cli()
    best, cov = None, 0.0
    for e in p.state["layers"]:
        if e.get("empty") or not e.get("visible", True) or e["name"] == "sketch":
            continue
        arr = p.layer(e["name"], create=False)
        if arr is None:
            continue
        c = float((arr[..., 3] > 0.99).mean())
        if c >= cov - 1e-6:          # the upper of two equally covering layers
            best, cov = e["name"], c
    return best if best and cov > 0.5 else C.default_layer(p, "fill")


def _point(C, val, notes, usage):
    if val is None:
        return None
    xy = C.coords.parse_point(str(val), notes, usage) if hasattr(C.coords, "parse_point") else \
        tuple(float(v) for v in str(val).replace(" ", "").split(","))
    return float(xy[0]) / 1000.0, float(xy[1]) / 1000.0


def _run(ctx, name: str, args: List[str]):
    C = _cli()
    a = C.parse(args, C.Spec(USAGE[name], ["region*"], dict(OPTS[name], layer="value", feather="value")))
    p = ctx.project
    region = C.resolve_region(p, a.get("region"), ctx.notes, USAGE[name])
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else _target_layer(p)
    mask = None if region.name == "all" else region.mask
    if name == "simplify" and a.get("keep"):
        kb = C.coords.box_to_px(C.coords.parse_box(str(a["keep"]), ctx.notes, USAGE[name]), p.W, p.H)
        keep = np.zeros((p.H, p.W), bool)
        keep[kb[1]:kb[3], kb[0]:kb[2]] = True
        mask = (np.ones((p.H, p.W), bool) if mask is None else mask) & ~keep
    kw: Dict[str, object] = {}
    num = lambda k, d, lo, hi: C._num(a, k, d, lo, hi, ctx.notes, USAGE[name])  # noqa: E731
    if name == "cel":
        kw = dict(tiers=int(num("tiers", 2, 2, 3)), amount=num("amount", 1.0, 0, 1),
                  hue_shift=num("hue-shift", 8.0, 0, 40), force=bool(a.get("force")))
    elif name == "simplify":
        kw = dict(amount=num("amount", 0.4, 0, 1), focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]))
    elif name == "reink":
        kw = dict(weight=num("weight", 1.0, 0.2, 4), amount=num("amount", 0.85, 0, 1),
                  min_contrast=num("contrast", 20.0, 4, 80))
    elif name == "grade":
        kw = dict(amount=num("amount", 0.6, 0, 1), knee=num("knee", 22.0, 5, 80))
    elif name == "matte":
        kw = dict(amount=num("amount", 0.7, 0, 1))
    notes: List[str] = []
    soft = {"soft": False}

    def _measure(op: str, before: np.ndarray, after: np.ndarray) -> None:
        """simplify and deai: the class shares inside the changed area, and a WARNING when it turned soft."""
        if op not in MEASURED:
            return
        m = lowdetail.mush(before, after)
        soft["soft"] = bool(m.get("soft"))
        notes.extend(reversed(lowdetail.mush_lines(m, MEASURED[op])))

    def pixel_fn(arr: np.ndarray) -> np.ndarray:
        pic = p.composite("export")
        if name == "deai":
            fig = a.get("figure")
            recipe = a.get("recipe") or deai.recipe_for(
                figure=None if fig is None else C.coords.parse_box(str(fig), ctx.notes, USAGE[name]),
                focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]), amount=num("amount", 1.0, 0, 1.5))
            out, n = deai.run_recipe(pic, recipe, mask)
        else:
            out, n = deai.OPS[name](pic, mask, **kw)
        notes.extend(n)
        _measure(name, pic, out)
        changed = np.abs(out - pic).max(-1) > 0.5 / 255
        res = arr.copy()
        res[changed, :3] = out[changed]
        res[changed, 3] = 1.0
        return res

    desc = " ".join(f"{k} {v}" for k, v in kw.items() if v is not None and k != "force")
    label = f"{name} {region.label}{' ' + desc if desc else ''}"
    from . import over
    if over.is_over(p) and not a.get("layer"):
        # over mode: read the whole visible picture, write the one edit layer, fade in at the region edge
        feather = num("feather", over.DEFAULT_FEATHER, 0, 60)

        def compute(pic):
            if name == "deai":
                fig = a.get("figure")
                recipe = a.get("recipe") or deai.recipe_for(
                    figure=None if fig is None else C.coords.parse_box(str(fig), ctx.notes, USAGE[name]),
                    focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]), amount=num("amount", 1.0, 0, 1.5))
                out, n = deai.run_recipe(pic, recipe, mask)
            else:
                out, n = deai.OPS[name](pic, mask, **kw)
            notes.extend(n)
            _measure(name, pic, out)
            return out
        reg = region if mask is None or mask is region.mask else C.Region(region.name, mask, region.box_px,
                                                                         region.label, region.named)
        rep = over.bake_step(ctx, label, None if mask is None else reg, compute, feather=feather)
    else:
        rep = C.paint_step(ctx, label=label, layer=layer, build=lambda: [], clip=None, area_px=region.box_px,
                           region=region, pixel_fn=pixel_fn)
    for n in notes:
        rep.lines.insert(1, n)
    nxt = {"grade": "pixelcanvas simplify --focus <face x,y>   (then cel / reink on the figure)",
           "simplify": "pixelcanvas cel <figure box> --tiers 2",
           "cel": "pixelcanvas reink <figure box>",
           "matte": "pixelcanvas cel <figure box> --tiers 2",
           "reink": "pixelcanvas look   (compare with the picture; undo an op that hurt)",
           "deai": "pixelcanvas look   (compare; undo and run single ops with other amounts if one hurt)"}[name]
    if soft["soft"]:
        rep.next = {"simplify": "pixelcanvas undo   (then simplify again with --amount 0.25)",
                    "deai": "pixelcanvas undo   (then deai again with --amount 0.6)"}[name]
    elif not getattr(rep, "worse", None):
        rep.next = nxt
    return rep


HELP_LINE = ("retouch: (a finished picture, e.g. an image model's) grade [--amount]   simplify [region] [--amount] "
             "[--focus x,y]   matte <region>   cel <region> [--tiers 2|3]   reink <region> [--weight]   "
             "deai --figure <box> --focus <x,y> (all of them); each: --feather px (soft region edge, default 8% of its short side)")


def install(commands: Dict) -> None:
    C = _cli()
    if getattr(commands.get("cel"), "_deai", False):
        return
    helper = commands.get("help")

    def help_cmd(ctx, args, _orig=helper):
        rep = _orig(ctx, args)
        if not args:
            at = next((i for i, ln in enumerate(rep.lines) if ln.startswith("finish:")), len(rep.lines))
            rep.lines.insert(at, HELP_LINE)
        return rep
    commands["help"] = help_cmd
    for name in USAGE:
        fn = (lambda n: (lambda ctx, args: _run(ctx, n, args)))(name)
        fn._deai = True
        commands[name] = fn
        C.USAGE[name] = USAGE[name]
        C.HELP_NOTES[name] = NOTES[name]
