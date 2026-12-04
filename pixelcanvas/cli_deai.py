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
    "cel": "pixelcanvas cel --keep 380,40,640,260",
    "simplify": "pixelcanvas simplify --keep 150,0,600,1000 --amount 0.4 --focus 380,180",
    "reink": "pixelcanvas reink 150,0,600,1000 --keep 380,40,640,260",
    "grade": "pixelcanvas grade --amount 0.6",
    "matte": "pixelcanvas matte 150,300,600,1000 --keep 420,60,470,110",
    "deai": 'pixelcanvas deai --figure 150,0,600,1000 --focus 380,180',
}

OPTS = {
    "cel": {"strength": "value", "amount": "value", "focus": "value", "keep": "value", "fine": "value",
            "ground": "flag", "flat": "flag"},
    "simplify": {"amount": "value", "focus": "value", "keep": "value"},
    "reink": {"weight": "value", "amount": "value", "contrast": "value", "keep": "value"},
    "grade": {"amount": "value", "knee": "value"},
    "matte": {"amount": "value", "keep": "value", "size": "value", "objects": "flag"},
    "deai": {"figure": "value", "focus": "value", "amount": "value", "recipe": "value"},
}

NOTES = {
    "cel": ["cleans a line-art figure under its own lines: inside each shape the original's lines and drawn steps "
            "bound, its own pixels smoothed (noise, micro texture and scratchy hair-thin strokes go; blush, soft form "
            "shading and hair shading stay gradients; tonal steps the original draws stay steps where they were); a "
            "plain ground (open space of one colour touching the frame) becomes exactly one colour (pure white when "
            "near white) where it is plain, and the light fringe at a dark outline goes; soft effects on the ground "
            "(a glow ring, a drop shadow, haze) keep their own graded pixels and fade into it; white that belongs to "
            "the drawing (a letter's outline, a sticker border) is not ground. Kept as they are: lettering and marks "
            "on the ground, pattern (plaid, lace, embroidery, an emblem), glow round a small bright core (penlights, "
            "lamps), dark material (black or near-black cloth and hair, with its folds and trims; from --strength "
            "0.7 it is smoothed too: mottling goes, fold steps stay), small marks on the face, thin details (laces, "
            "chains, trims), fine marks (blush hatching, lace, seams, stitches), soft transitions (a hair tip fading "
            "into skin), the ground seen between strands; the report gives each share. --flat: the flat TV-cel style "
            "instead (one colour per shape, a soft border the original does not draw merged away). "
            "No region: the whole picture (a character on a plain ground); a box, polygon (\"x,y x,y x,y ...\") or "
            "region name for a figure in a scene: the ground is then cleaned only inside the region. "
            "--keep <area> keeps the original pixels there exactly (a 3 px soft seam round it); --ground cleans "
            "only the plain ground and its fringe and leaves the figure as it is; --strength 0-1 (default 0.35 on "
            "a plain ground, 0.1 with no plain ground; higher: bigger shapes, less kept); --focus x,y the finest "
            "point (default: the face, guessed as skin with hair right above it and a pair of eyes in it; the report "
            "says when it is unsure); --fine <area> drawn at the finest level too, and the face is looked for there; "
            "--amount 0-1. "
            "Reports inside the figure: flat area, edge pixels, edge width (median transition across edges, px: the "
            "same or lower means nothing got blurred), distinct colours per pixel, before -> after; thin detail "
            "lost (fine marks included), new hard edges (where the original had a gradient), dark steps flattened, "
            "with a WARNING per measure past its threshold naming its box (restore <box> brings the original back "
            "there)"],
    "tells": ["read-only: measures the picture and names the route: plain ground (share, colour, exactly flat or "
              "not), inside the figure (or the region): flat area, edge pixels, tiles with no fine detail, edge "
              "width, distinct colours per pixel, next to the quartiles of the professional anime-cel pictures "
              "(detail_profiles.json); NEXT names the command for the largest tell"],
    "simplify": ["removes uniform hyper-detail (grime, speckle, cloudlets, window clutter) by edge-preserving "
                 "abstraction; --amount 0-1; --focus x,y keeps detail near the focal point; --keep <box> leaves the figures "
                 "(their hair strands and faces) as they are"],
    "reink": ["clean tapered lines in the darker side's own colour over object edges and existing line art (not "
              "highlight or shadow shapes inside one material, not textures); the old light fringe beside a line is "
              "absorbed; never on a light plain ground or the fringe beside it; --weight line width factor; --contrast the "
              "smallest edge step to ink (default 20; 45 inks only the strongest outlines, below 15 the mouth and "
              "grey marks get inked too); never inside an open mouth (a pink or dark hollow in the face holding "
              "light teeth: teeth and lips keep their drawing) and never a second line beside an existing one running "
              "the same way (a contour 1-2 px off the face's outline re-inks that outline on its centre, one 2-4 px "
              "off is skipped: no doubled jaw); --keep <area> (box, polygon or region; several areas in one argument) "
              "keeps the original exactly there"],
    "grade": ["calmer palette: big saturated fields lose chroma most, small accents and the key light keep theirs; "
              "darks share one coloured dark; --amount 0-1"],
    "matte": ["lowers glossy highlights toward their own material's level and colour, inside that material only: the "
              "figure is cut into parts by its dark lines and colour edges; in each part a pixel lighter (or more "
              "bleached) than the mean of its part round it (over --size, default 25 in 0-1000 units, leaving out "
              "tones far darker) is pulled 65% of the way down (--amount 1), a per-pixel tone change (edges stay "
              "crisp). For specular streaks on skin, cloth, lacquered shoes and chrome armour (polished plate, "
              "--amount 1: the lowered streaks' peak L* 98-100 -> 80-86, metal brighter than L* 90 4.8% -> 2.9%, "
              "the metal's darkest 5% kept: painted metal; pure-white rims along the outline stay). Never written: "
              "the plain ground and its fringe (0 px), the lines, a light shape ringed by an outline or by a much "
              "darker material (a white clip, a glowing logo, a print), a part that is mostly light (a blade); kept "
              "unless --objects: the shine of glossy objects (a highlight on a saturated material: glass, gems, "
              "gold, sauce glaze, fruit, coloured hair; or on a white material: rice, porcelain); --keep <area> "
              "keeps the original exactly there. Reports the highlights' L* mean and peak before -> after and the "
              "dark end (darkest 5% L*)"],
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


def _keep_area(ctx, a, name: str):
    """reink / matte --keep <area>: the shared over-mode area parser (box, polygon, region; several areas in one
    argument), a box outside over mode."""
    if not a.get("keep"):
        return None
    C = _cli()
    p = ctx.project
    from . import over as _over
    if _over.is_over(p):
        return _over._area(ctx, str(a["keep"]), USAGE[name]).mask
    kb = C.coords.box_to_px(C.coords.parse_box(str(a["keep"]), ctx.notes, USAGE[name]), p.W, p.H)
    km = np.zeros((p.H, p.W), bool)
    km[kb[1]:kb[3], kb[0]:kb[2]] = True
    return km


def _run(ctx, name: str, args: List[str]):
    C = _cli()
    a = C.parse(args, C.Spec(USAGE[name], ["region*"], dict(OPTS[name], layer="value", feather="value")))
    p = ctx.project
    from . import over as _over
    spec = a.get("region")
    if spec is not None and _over.is_over(p) and str(spec).strip().lower() not in (
            "", "all", "canvas", "whole", "everything", "*"):
        region = _over._area(ctx, str(spec), USAGE[name])        # a box, a polygon or a region name
    else:
        region = C.resolve_region(p, spec, ctx.notes, USAGE[name])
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
        def _mask_of(key):
            if not a.get(key):
                return None
            if _over.is_over(p):
                return _over._area(ctx, str(a[key]), USAGE[name]).mask
            kb = C.coords.box_to_px(C.coords.parse_box(str(a[key]), ctx.notes, USAGE[name]), p.W, p.H)
            km = np.zeros((p.H, p.W), bool)
            km[kb[1]:kb[3], kb[0]:kb[2]] = True
            return km
        kw = dict(strength=num("strength", None, 0, 1), amount=num("amount", 1.0, 0, 1),
                  focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]), keep=_mask_of("keep"),
                  fine=_mask_of("fine"), ground_only=bool(a.get("ground")), flat=bool(a.get("flat")))
    elif name == "simplify":
        kw = dict(amount=num("amount", 0.4, 0, 1), focus=_point(C, a.get("focus"), ctx.notes, USAGE[name]))
    elif name == "reink":
        kw = dict(weight=num("weight", 1.0, 0.2, 4), amount=num("amount", 0.85, 0, 1),
                  min_contrast=num("contrast", 20.0, 4, 80), keep=_keep_area(ctx, a, name))
    elif name == "grade":
        kw = dict(amount=num("amount", 0.6, 0, 1), knee=num("knee", 22.0, 5, 80))
    elif name == "matte":
        sz = num("size", None, 2, 200)
        kw = dict(amount=num("amount", 0.7, 0, 1), keep=_keep_area(ctx, a, name),
                  size=None if sz is None else sz * max(p.W, p.H) / 1000.0)
        if a.get("objects"):
            kw["objects"] = True
    notes: List[str] = []
    soft = {"soft": False}
    seen: Dict[str, np.ndarray] = {}

    def _measure(op: str, before: np.ndarray, after: np.ndarray) -> None:
        """simplify and deai: the class shares inside the changed area, and a WARNING when it turned soft."""
        if op not in MEASURED:
            return
        m = lowdetail.mush(before, after)
        soft["soft"] = bool(m.get("soft"))
        notes.extend(reversed(lowdetail.mush_lines(m, MEASURED[op])))
        from . import rebuild
        g = rebuild.ground(before)
        if g.get("found"):
            # a plain-ground figure: black must stay black; and deai is not the route there
            fig = ~np.asarray(g["mask"], bool)
            notes.extend(lowdetail.dark_end_lines(lowdetail.dark_end(before, after, fig),
                                                  "undo, or keep the dark cloth and hair out (--keep)"))
            soft["plain"] = True
            if op == "deai":
                notes.append("plain ground: the deai recipe is not the route for a figure on a plain ground (blind "
                             "votes prefer the original to it there); undo, then retouch.md section 3: tells, "
                             "cel --ground, and local ops on the figure's tells")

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

    desc = " ".join(f"{k} {v}" for k, v in kw.items()
                    if v is not None and k not in ("force", "keep", "focus", "fine", "ground_only", "flat"))
    if kw.get("ground_only"):
        desc = (desc + " ground only").strip()
    if kw.get("flat"):
        desc = (desc + " flat").strip()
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
            seen["before"], seen["after"] = pic, out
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
           "cel": "pixelcanvas look <face box> --show both   (face, hands, trims kept? undo, then cel --keep <box>; "
                  "cel --flat for the flat TV-cel style)",
           "matte": "pixelcanvas cel <figure box>",
           "reink": "pixelcanvas look   (compare with the picture; undo an op that hurt)",
           "deai": "pixelcanvas look   (compare; undo and run single ops with other amounts if one hurt)"}[name]
    if soft["soft"]:
        rep.next = {"simplify": "pixelcanvas undo   (then simplify again with --amount 0.25)",
                    "deai": "pixelcanvas undo   (then deai again with --amount 0.6)"}[name]
    elif not getattr(rep, "worse", None):
        rep.next = nxt
    if name == "deai" and soft.get("plain"):
        rep.next = "pixelcanvas undo   (a plain-ground figure: retouch.md section 3, starting with tells)"
    if name == "cel" and "before" in seen and not kw.get("ground_only"):
        _damage_spots(ctx, rep, seen["before"], seen["after"], mask, 1 + len(notes))
    if name == "cel" and kw.get("ground_only"):
        rep.next = "pixelcanvas tells   (the ground exactly flat? then the figure's own tells)"
    return rep


def _damage_spots(ctx, rep, before: np.ndarray, after: np.ndarray, mask, at: int = 1) -> None:
    """After cel: the measures of damage inside the figure (thin detail lost, new hard edges where the original was a
    gradient, dark steps flattened), a WARNING for each past its threshold, and NEXT on the worst place. (The
    VIEW-SPOT close-ups come from the one shared path, ``over.change_spots``.)"""
    from . import rebuild
    p = ctx.project
    C = _cli()
    fig = ~rebuild.ground(before)["mask"]
    if mask is not None:
        fig &= np.asarray(mask, bool)
    d = rebuild.detail_loss(before, after, fig)
    h = rebuild.new_hard_edges(before, after, fig)
    k = rebuild.dark_steps_lost(before, after, fig)
    units = lambda b: C.coords.fmt_box(C.coords.px_box_to_units(b, p.W, p.H))  # noqa: E731
    lines, warns, probs = [], [], []
    if d["spots"]:
        b0, l0 = d["spots"][0]
        lines.append(f"thin detail (lines, trims, creases, fine marks): worst {100 * l0:.0f}% of it lost at "
                     f"{units(b0)}")
        probs.append((d["worst"] / rebuild.DETAIL_LOSS_WARN, b0))
        if d["worst"] > rebuild.DETAIL_LOSS_WARN:
            warns.append(f"WARNING: thin detail (lines, trims, creases, fine marks) lost: {100 * d['worst']:.0f}% "
                         f"of it at {units(b0)}; to bring the original back there: restore {units(b0)}")
    else:
        lines.append("thin detail (lines, trims, creases, fine marks): no tile lost more than 30% of it")
    hb = f" (worst {100 * h['worst']:.0f}% of a tile at {units(h['box'])})" if h["box"] else ""
    lines.append(f"new hard edges (where the original had a gradient): {100 * h['share']:.1f}% of the figure{hb}")
    if h["box"]:
        probs.append((h["worst"] / rebuild.HARD_EDGES_WARN, h["box"]))
        if h["worst"] > rebuild.HARD_EDGES_WARN:
            warns.append(f"WARNING: new hard edges at {units(h['box'])} ({100 * h['worst']:.0f}% of the tile): a "
                         f"soft gradient became patches or bands; restore {units(h['box'])}")
    if k["box"]:
        lines.append(f"dark steps (folds, locks in dark cloth and hair): worst {100 * max(0.0, k['worst']):.0f}% of "
                     f"the light-dark variation flattened at {units(k['box'])}")
        probs.append((k["worst"] / rebuild.DARK_LOST_WARN, k["box"]))
        if k["worst"] > rebuild.DARK_LOST_WARN:
            warns.append(f"WARNING: dark steps lost in {units(k['box'])} ({100 * k['worst']:.0f}% of the folds and "
                         f"locks flattened into one dark); restore {units(k['box'])}")
    if warns:
        probs.sort(key=lambda q: -q[0])
        rep.next = (f"pixelcanvas look {units(probs[0][1])} --show both   (damage there? restore <box> brings the "
                    f"original back)")
    rep.lines[at:at] = lines + warns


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
        rep.next = ("pixelcanvas cel   (if it has not run yet: noise and micro texture cleaned, the shading kept; "
                    "after cel: look --show both; cel --flat is the flat TV-cel style)")
    elif g["found"] and (low_flat or busy or not g["flat"]):
        rep.add("tell: " + ", ".join(t for t, on in (("no flat fills", low_flat), ("too many edges", busy),
                                                      ("an off-white ground", not g["flat"])) if on))
        if not g["flat"]:
            rep.next = ("pixelcanvas cel --ground   (the off-white ground and the fringe at the outline first; then "
                        "pixelcanvas cel: the figure's noise and micro texture cleaned, its shading kept; refocus "
                        "does not apply on a plain ground)")
        else:
            rep.next = ("pixelcanvas cel" + (f" {coords_box(p, region)}" if region is not None else "")
                        + "   (the figure's noise and micro texture cleaned, its shading kept; cel --flat is the "
                        "flat TV-cel style; refocus does not apply on a plain ground)")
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


HELP_LINE = ("retouch: (a finished picture, e.g. an image model's) tells [region]   cel [region] [--keep <area>] [--ground] [--flat] "
             "[--strength]   grade [--amount]   simplify [region] [--amount] "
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
