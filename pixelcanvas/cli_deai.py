"""Commands that retouch the rendering style of a finished picture (deai.py, rebuild.py): cel, simplify, reink,
grade, matte, the recipe command deai, and the read-only report tells.  Each takes a region or box (0-1000), default the whole picture, works on the visible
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
    "cel": "pixelcanvas cel --strength 0.35 --focus 520,150",
    "simplify": "pixelcanvas simplify --keep 150,0,600,1000 --amount 0.4 --focus 380,180",
    "reink": "pixelcanvas reink 150,0,600,1000 --weight 1.2",
    "grade": "pixelcanvas grade --amount 0.6",
    "matte": "pixelcanvas matte 150,300,600,1000",
    "deai": 'pixelcanvas deai --figure 150,0,600,1000 --focus 380,180',
}

OPTS = {
    "cel": {"strength": "value", "amount": "value", "focus": "value", "keep": "value"},
    "simplify": {"amount": "value", "focus": "value", "keep": "value"},
    "reink": {"weight": "value", "amount": "value", "contrast": "value"},
    "grade": {"amount": "value", "knee": "value"},
    "matte": {"amount": "value"},
    "deai": {"figure": "value", "focus": "value", "amount": "value", "recipe": "value"},
}

NOTES = {
    "cel": ["rebuilds the airbrushed gradients of a line-art figure as flat colour shapes under its own lines: a "
            "plain ground (one colour touching the frame) becomes exactly one colour (pure white when near white) "
            "without the fringe at the outline; between the lines, each shape takes the colour of its own pixels; a "
            "border the original does not draw (a soft gradient) is merged away or drawn as a soft blend; strong "
            "lines stay crisp. Kept as they are: lettering and marks on the ground (their own pixels), pattern "
            "(plaid, lace, embroidery, an emblem: dense fine structure), glow round a small bright core, small marks "
            "on the face, thin details (laces, chains, trims); the report gives each share. "
            "No region: the whole picture (a character on a plain ground); a box, polygon or region for a figure "
            "in a scene. --strength 0-1 (default 0.35 on a plain ground, 0.1 with no plain ground; higher: bigger "
            "shapes, less kept as pattern); --focus x,y the finest point (default: the face, guessed as the largest "
            "skin area in the figure's upper half); --keep <box> drawn at the finest level too; --amount 0-1. "
            "Reports inside the figure: flat area, edge pixels, edge width (median transition across edges, px: the "
            "same or lower means nothing got blurred), distinct colours per pixel, before -> after"],
    "tells": ["read-only: measures the picture and names the route: plain ground (share, colour, exactly flat or "
              "not), inside the figure (or the region): flat area, edge pixels, tiles with no fine detail, edge "
              "width, distinct colours per pixel, next to the quartiles of the professional anime-cel pictures "
              "(detail_profiles.json); NEXT names the command for the largest tell"],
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
        keep = None
        if a.get("keep"):
            kb = C.coords.box_to_px(C.coords.parse_box(str(a["keep"]), ctx.notes, USAGE[name]), p.W, p.H)
            keep = np.zeros((p.H, p.W), bool)
            keep[kb[1]:kb[3], kb[0]:kb[2]] = True
        kw = dict(strength=num("strength", None, 0, 1), amount=num("amount", 1.0, 0, 1),
                  focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]), keep=keep)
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

    desc = " ".join(f"{k} {v}" for k, v in kw.items() if v is not None and k not in ("force", "keep", "focus"))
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
    for i, n in enumerate(notes):
        rep.lines.insert(1 + i, n)
    nxt = {"grade": "pixelcanvas look --show both   (compare; the next tell from the retouch.md table)",
           "simplify": "pixelcanvas look --show both   (compare; the next tell from the retouch.md table)",
           "cel": "pixelcanvas look <face box> --show both   (face, hands, trims kept? undo, then cel --strength 0.1 "
                  "for finer shapes or 0.7 for calmer ones)",
           "matte": "pixelcanvas cel <figure box>",
           "reink": "pixelcanvas look   (compare with the picture; undo an op that hurt)",
           "deai": "pixelcanvas look   (compare; undo and run single ops with other amounts if one hurt)"}[name]
    if soft["soft"]:
        rep.next = {"simplify": "pixelcanvas undo   (then simplify again with --amount 0.25)",
                    "deai": "pixelcanvas undo   (then deai again with --amount 0.6)"}[name]
    elif not getattr(rep, "worse", None):
        rep.next = nxt
    return rep


PROFILE_GROUP = "anime-cel"
TELLS_USAGE = "pixelcanvas tells"


def _tells(ctx, args: List[str]):
    """Measure the picture (inside the figure on a plain ground, or inside the region) and name the route."""
    C = _cli()
    from . import detail_measure as dm
    from . import over, rebuild
    a = C.parse(args, C.Spec(TELLS_USAGE, ["region*"], {}))
    p = ctx.project
    if p.ref is None:
        raise C.UsageError("tells measures a picture: start the project from one with --mode over",
                           "pixelcanvas new pic --ref gen.png --mode over")
    pic = over.picture(p) if over.is_over(p) else np.asarray(p.ref, np.float32)[..., :3] / 255.0
    region = C.resolve_region(p, a.get("region"), ctx.notes, TELLS_USAGE) if a.get("region") else None
    rep = C.Report()
    g = rebuild.ground(pic)
    u8 = np.clip(pic * 255 + 0.5, 0, 255).astype(np.uint8)
    if g["found"]:
        exact = "exactly flat" if g["flat"] else f"not exactly flat (95% of it within {g['spread']:.1f} Lab)"
        rep.add(f"plain ground: yes, {100 * g['share']:.0f}% of the picture, colour {rebuild._hex(g['colour'])}, "
                f"{exact}")
        area = ~g["mask"]
        what = "the figure"
    else:
        rep.add(f"plain ground: no (the frame's most common colour holds {100 * g['border_share']:.0f}% of the "
                "frame): a scene")
        area = np.ones((p.H, p.W), bool)
        what = "the picture"
    if region is not None and region.name != "all":
        area = area & region.mask
        what = f"{what} in {region.label}"
    mes = rebuild.area_measures(u8, area)
    prof = dm.load_profiles()["groups"][PROFILE_GROUP]["measures"]

    def q(key):
        st = prof[key]
        return f"{100 * st['q1']:.0f}-{100 * st['q3']:.0f}%"
    if not mes:
        rep.add(f"{what}: too small to measure")
        rep.next = "pixelcanvas look --show canvas"
        return rep
    rep.add(f"{what} ({100 * area.mean():.0f}% of the picture): flat area {100 * mes['flat']:.1f}% "
            f"({PROFILE_GROUP} pictures {q('flat_share')}), edge pixels {100 * mes['edges']:.1f}% "
            f"({q('edge_density')}), tiles with no fine detail {100 * mes['empty']:.1f}% ({q('det_empty')}), "
            f"edge width {mes['edge_w']:.1f} px, distinct colours {mes['colours_px']:.2f} per px")
    low_flat = mes["flat"] < prof["flat_share"]["q1"]
    busy = mes["edges"] > prof["edge_density"]["q3"]
    if g["found"] and g["flat"] and (low_flat or busy):
        # an exactly flat ground: the picture is clean already (or cel ran); a second rebuild only coarsens it
        rep.add("tell: " + ", ".join(t for t, on in (("few flat fills", low_flat), ("many edges", busy)) if on)
                + " (busy design: frills, plaid, trims)")
        rep.next = ("pixelcanvas look --show both   (compare; calmer shapes: undo, then cel --strength 0.7; finer: "
                    "cel --strength 0.1)")
    elif g["found"] and (low_flat or busy or not g["flat"]):
        rep.add("tell: " + ", ".join(t for t, on in (("no flat fills", low_flat), ("too many edges", busy),
                                                      ("an off-white ground", not g["flat"])) if on))
        rep.next = ("pixelcanvas cel" + (f" {coords_box(p, region)}" if region is not None else "")
                    + "   (rebuilds the figure as flat shapes under its own lines; refocus does not apply on a "
                    "plain ground)")
    elif not g["found"]:
        rep.add("tell: a scene (no plain ground): a place, or a figure in a place; retouch.md section 3 gives the "
                "route for each (a figure: refocus.md, the detail hierarchy; a place: single tells, refocus with "
                "the landmark as the figure)")
        rep.next = ("pixelcanvas look --show canvas   (a figure or a place? then retouch.md section 3: a figure -> "
                    "decompose and refocus (refocus.md); a place -> the tells table)")
    else:
        rep.add("the figure already has flat fills and calm edges: look for single tells (retouch.md table)")
        rep.next = "pixelcanvas look --show canvas"
    return rep


def coords_box(p, region) -> str:
    from . import coords
    return coords.fmt_box(coords.px_box_to_units(region.box_px, p.W, p.H))


HELP_LINE = ("retouch: (a finished picture, e.g. an image model's) tells [region]   cel [region] [--strength] "
             "[--focus x,y]   grade [--amount]   simplify [region] [--amount] "
             "[--focus x,y]   matte <region>   reink <region> [--weight]   "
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
    commands["tells"] = _tells
    C.USAGE["tells"] = TELLS_USAGE
    C.HELP_NOTES["tells"] = NOTES["tells"]
