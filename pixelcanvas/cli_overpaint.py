"""Over-mode repaint commands (overpaint.py, overhand.py): flatten, unshadow, castshadow, hairmass, folds, hand2d,
finger.  Each takes a box, polygon or region (0-1000), works on the picture as it now looks under the paint layer
and puts its result on the paint layer as one undoable step (like paintout and clone)."""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from . import coords, overhand, overpaint

# hairmass leaves the hair as it was below this share of the fine structure (see the hairmass guard)
HAIR_FINE_KEPT = 0.55
# with no --amount, hairmass takes the strongest of HAIR_AMOUNTS that keeps HAIR_FINE_TARGET of the fine structure:
# the hair the sessions accepted (anime-cafe-12 at --amount 0.7, fantasy-mage-42 at 0.5, both --gloss 0) kept 67% and
# 69% of it and 89% / 85% of the sun patches' edge contrast; the rejected full-strength default kept 53% / 41%
# (edge contrast 84% / 69%); 0.6 on the mage hair kept 64%
HAIR_AMOUNTS = (0.7, 0.6, 0.5, 0.4, 0.3)
HAIR_FINE_TARGET = 0.65
HAIR_GLOSS = 0.0           # thin highlight streaks (the sun patches' bright strands) stay; 1 merges them

USAGE = {
    "flatten": 'pixelcanvas flatten "0,600 270,600 275,1000 0,1000" --values 3',
    "unshadow": 'pixelcanvas unshadow "0,915 300,930 600,950 830,1000 0,1000"',
    "castshadow": 'pixelcanvas castshadow "120,940 60,1000 160,1000" --strength 0.4 --softness 6 --from 140,930',
    "hairmass": "pixelcanvas hairmass 300,40,600,250",
    "folds": "pixelcanvas folds 300,450,650,800 --calm --keep 4",
    "hand2d": "pixelcanvas hand2d 28,560,128,675 --shape fist --facing palm --angle 180 --side r",
    "finger": 'pixelcanvas finger "250,610 262,640 266,662" --width 14',
}

OPTS = {
    "flatten": {"values": "value", "radius": "value", "amount": "value", "feather": "value", "no-lines": "flag"},
    "unshadow": {"amount": "value", "feather": "value", "texture": "value", "ring": "value", "grow": "value"},
    "castshadow": {"strength": "value", "softness": "value", "color": "value", "from": "value", "fade": "value"},
    "hairmass": {"merge": "value", "length": "value", "amount": "value", "gloss": "value", "keep": "value",
                 "feather": "value"},
    "folds": {"calm": "flag", "keep": "value", "amount": "value", "scale": "value", "depth": "value"},
    "hand2d": {"shape": "value", "facing": "value", "angle": "value", "side": "value", "roll": "value",
               "clear": "value", "skin": "value", "shadow": "value", "line": "value", "weight": "value",
               "lines": "value", "soft": "value"},
    "finger": {"width": "value", "tip": "value", "nail": "flag", "remove": "flag", "skin": "value",
               "shadow": "value", "line": "value", "weight": "value"},
}

NOTES = {
    "flatten": ["photographic grime, stains and speckle -> a few clean painted planes: mean-shift + edge-preserving "
                "smoothing, the values grouped into --values N soft bands (default 3), each plane's hue kept; "
                "--radius units: the largest stain it removes (default 8); long drawn lines and strong edges stay "
                "(--no-lines paints over lines too); --amount 0-1 (0.9 leaves a whisper of texture). Draw the "
                "polygon round the surface only (a wall, a floor, a road), not over the figure or a railing"],
    "unshadow": ["lifts a wrong cast shadow inside the area to the lit colour around it and keeps the surface's "
                 "texture and colour variation (divides out the shadow's smooth illumination); things darker than the "
                 "shadow (shoes, lines) keep their darkness. Draw the area a little beyond the shadow's soft edge, "
                 "round the surface only; --amount 0-1 softens instead of removing"],
    "castshadow": ["paints a cast shadow: a soft multiply in a cool shadow tint (--color #hex for the picture's own "
                   "shadow colour, e.g. pick@x,y of a shadow), --strength 0-1 (default 0.4), --softness units of edge "
                   "blur, --from x,y the contact point (it fades away from it by --fade 0-1)"],
    "hairmass": ["groups spaghetti strands into a few clean locks: gaps and glossy streaks thinner than --merge units "
                 "close, the hair is smoothed along its own strand flow over --length units, the strongest lock "
                 "separations stay as clean lines (--keep share, default 0.08); --gloss 0 keeps thin highlight "
                 "streaks (default), 1 merges them. Box, polygon or region inside the hair mass: the outer silhouette and "
                 "flyaways outside it stay. --amount 0-1: with none given, the strongest of 0.7/0.6/0.5/0.4/0.3 that "
                 "keeps 65% of the hair's fine structure (lock borders, strand lines, sun patches' edges). When the "
                 "merged locks would come out blurred (the smoothly graded share jumps, or less than 55% of the fine "
                 "structure stays at the --amount given), the hair is left as it was and NEXT names an amount that "
                 "keeps it crisp"],
    "folds": ["--calm: over-busy zigzag folds: the small fold wedges (dark and light, against the cloth's smooth "
              "shading) are painted over with the cloth tone around each one, the --keep N biggest dark folds (and "
              "N/2 light) stay; it works inside one material, the area's main cloth colour: trims, skin, buttons, prints, "
              "drawn lines and other colours stay and are never a source (under half the area in one colour: the "
              "area is left as it was); --scale units of the cloth's base shading"],
    "hand2d": ["redraws a malformed hand at the box in 2D, in the picture's style: the old hand (its skin past the "
               "wrist) painted out, a new hand built from a posed 3D hand skeleton and drawn flat: skin base + one cel "
               "shadow tier (lit from the side the old hand was lit from), a coloured outline at the picture's own "
               "line weight, tapered inner lines. --shape fist|open|relaxed|point|peace|grip|spread|flat|cup|ledge|"
               "wrap|drape  --facing palm|back|side (side = the thumb side)  --angle deg the fingers point to "
               "(0 up, 90 right, 180 down, 270 left)  --side l|r which hand (a mirrored hand: redraw it with the "
               "other side)  --roll deg turns it about the forearm (3/4 views); colours sampled from the old hand "
               "(--skin/--shadow/--line #hex or pick@x,y), --weight line factor, --lines N inner lines, --clear "
               "<box|polygon|none> what to paint out. Make the box cover the old hand plus a little of the forearm"],
    "finger": ["one digit along a path \"knuckle ... tip\" (2-4 points): a tapered skin capsule with a rounded tip, "
               "outlined at the picture's line weight and shaded away from the light, in the colours of the hand "
               "around it (--skin/--shadow/--line to set them). --width units at the knuckle, --tip factor at the "
               "tip (0.8), --nail draws a nail. Fixes: a missing thumb (draw it), \"four digits\" (add one), fused "
               "fingers (draw the front finger over the fused pair). --remove paints a digit out along the path "
               "(an extra finger, a nub)"],
}

NEXT = {
    "flatten": "pixelcanvas look <area> --show both   (planes clean, edges kept? undo and try --radius / --values)",
    "unshadow": "pixelcanvas castshadow <polygon where the shadow belongs> --from <contact x,y>",
    "castshadow": "pixelcanvas look <area> --show both   (soft edge and tint match the picture's other shadows?)",
    "hairmass": "pixelcanvas look <area> --show both   (locks read; undo and lower --merge if it looks blurred)",
    "folds": "pixelcanvas look <area> --show both   (the big folds read; undo and raise --keep if it went flat)",
    "hand2d": "pixelcanvas look <area> --show both   (thumb side right? undo and try --side, --facing, --roll)",
    "finger": "pixelcanvas look <area> --show both   (joins the hand? stroke a crease where it meets the palm)",
}


def _cli():
    from . import cli as C
    return C


def _colour(p, val, usage) -> Optional[tuple]:
    if val is None:
        return None
    s = str(val)
    if s.lower().startswith("pick@"):
        from .draw_ref import pick_colour
        return tuple(float(v) for v in pick_colour(p, s[5:], usage))
    return tuple(float(v) for v in coords.parse_colour(s, usage))


def _run(ctx, name: str, args: List[str]):
    C = _cli()
    from . import over
    usage = USAGE[name]
    pos = ["area*"]
    a = C.parse(args, C.Spec(usage, pos, dict(OPTS[name], layer="value"), min_pos=1))
    p = over._require_canvas(ctx, usage)
    num = lambda k, d, lo, hi: over._num(a, k, d, lo, hi, ctx, usage)  # noqa: E731
    units = lambda u: over._units_to_px(p, u)                            # noqa: E731
    layer = p.layer_entry(a["layer"])["name"] if a.get("layer") else over.REPAIR_LAYER
    info: Dict[str, object] = {}
    extra: List[str] = []
    if name == "finger":
        pts = coords.parse_points(a["area"], ctx.notes, 2, usage)
        px = [tuple(v) for v in coords.points_to_px(pts, p.W, p.H)]
        width = units(num("width", 12.0, 1, 200))
        xs, ys = [q[0] for q in px], [q[1] for q in px]
        pad = width * 1.5
        box = (int(max(0, min(xs) - pad)), int(max(0, min(ys) - pad)), int(min(p.W, max(xs) + pad)),
               int(min(p.H, max(ys) + pad)))
        from . import regions
        region = C.Region("finger", regions.box_mask(p.H, p.W, box), box, "the finger", False)

        def make(base):
            if a.get("remove"):
                rgb, al, inf = overhand.remove_finger(base, px, width)
            else:
                cols = {k: _colour(p, a.get(k), usage) for k in ("skin", "shadow", "line")}
                rgb, al, inf = overhand.finger(base, px, width, cols, tip=num("tip", 0.8, 0.3, 1.5),
                                               nail=bool(a.get("nail")), line_scale=num("weight", 1.0, 0.2, 4))
            info.update(inf)
            return rgb, al
        label = f"finger {'removed' if a.get('remove') else 'drawn'} along {len(px)} points"
    else:
        region = over._area(ctx, a["area"], usage)
        mask = region.mask
        if name == "flatten":
            def make(base):
                return overpaint.flatten(base, mask, int(num("values", 3, 1, 8)), units(num("radius", 8, 1, 60)),
                                         num("amount", 0.9, 0, 1), units(num("feather", 4, 0, 40)),
                                         not a.get("no-lines"))
        elif name == "unshadow":
            grow = units(num("grow", 1.5, 0, 30))

            def make(base):
                import cv2
                m = mask
                if grow >= 0.5:
                    k = int(round(grow))
                    m = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) > 0
                return overpaint.unshadow(base, m, num("amount", 1.0, 0, 1), units(num("feather", 4, 0, 40)),
                                          units(num("texture", 2, 0.3, 20)),
                                          units(float(a["ring"])) if a.get("ring") else None)
        elif name == "castshadow":
            frm = None
            if a.get("from"):
                q = coords.point_to_px(coords.parse_point(str(a["from"]), ctx.notes, usage), p.W, p.H)
                frm = (float(q[0]), float(q[1]))

            def make(base):
                return overpaint.castshadow(base, mask, num("strength", 0.4, 0, 0.95), units(num("softness", 5, 0, 80)),
                                            _colour(p, a.get("color"), usage), frm, num("fade", 0.7, 0, 1))
        elif name == "hairmass":
            def judge(base, rgb, al):
                """lowdetail.mush inside the hair plus the fine structure kept (mean |Laplacian| of lightness)."""
                from . import lowdetail
                b = np.asarray(base, np.float32)[..., :3] / 255.0
                a3 = np.clip(al, 0, 1)[..., None]
                aft = b * (1 - a3) + np.asarray(rgb, np.float32)[..., :3] / 255.0 * a3
                area = (al > 0.05) & mask
                mz = lowdetail.mush(b, aft, area=area)
                # a blur along the strands keeps the graded share low but wipes the lock borders: the fine
                # structure inside the hair; the session-rejected banner hair kept 50% of it, the accepted idol and
                # banner locks 59% and 60%
                if area.sum() >= 64:
                    lap = lambda x: np.abs(cv2.Laplacian(x.mean(-1).astype(np.float32), cv2.CV_32F))[area].mean()  # noqa: E731
                    mz["fine_kept"] = float(lap(aft) / max(1e-6, lap(b)))
                    mz["blurred"] = mz["fine_kept"] < HAIR_FINE_KEPT
                return mz

            def make(base):
                # the merged locks at full strength; --amount only scales the alpha (the op is linear in it)
                rgb, al1 = overpaint.hairmass(base, mask, units(num("merge", 3.0, 0.5, 40)),
                                              units(num("length", 8, 1, 120)), 1.0,
                                              num("gloss", HAIR_GLOSS, 0, 1), num("keep", 0.08, 0, 0.5),
                                              units(num("feather", 4, 0, 40)))
                if a.get("amount") is not None:
                    amt = num("amount", 1.0, 0, 1)
                    mz = judge(base, rgb, al1 * amt)
                    mz["amount"] = amt
                    if mz.get("soft") or mz.get("blurred"):
                        # name a strength that keeps the locks crisp, if there is one
                        for t in HAIR_AMOUNTS:
                            if t < amt:
                                m2 = judge(base, rgb, al1 * t)
                                if not m2.get("soft") and m2.get("fine_kept", 1.0) >= HAIR_FINE_TARGET:
                                    mz["works"] = (t, m2.get("fine_kept", 1.0))
                                    break
                else:
                    mz, amt = None, 0.0
                    for t in HAIR_AMOUNTS:      # the strongest that keeps the hair crisp
                        m2 = judge(base, rgb, al1 * t)
                        m2["amount"], m2["auto"] = t, True
                        if mz is None:
                            mz = m2
                        if not m2.get("soft") and m2.get("fine_kept", 1.0) >= HAIR_FINE_TARGET:
                            mz, amt = m2, t
                            break
                    else:
                        mz["soft"] = mz.get("soft") or False
                        mz["blurred"] = True
                info["mush"] = mz
                if mz.get("soft") or mz.get("blurred"):
                    return base, np.zeros_like(al1)
                return rgb, al1 * amt
        elif name == "folds":
            if not a.get("calm"):
                ctx.notes.append("folds: --calm is the mode (softens the minor fold wedges)")

            def make(base):
                rgb, al, inf = overpaint.calm_folds(base, mask, int(num("keep", 4, 0, 50)), num("amount", 1.0, 0, 1),
                                                    units(num("scale", 10, 2, 100)), 3.0, num("depth", 3.0, 0.5, 30))
                info.update(inf)
                return rgb, al
        elif name == "hand2d":
            shape = str(a.get("shape") or "relaxed").lower()
            facing = str(a.get("facing") or "back").lower()
            if not facing[:1] in ("p", "b", "s"):
                raise coords.UsageError(f"unknown --facing {facing!r}: palm, back or side (the thumb side)", usage)
            side = str(a.get("side") or "r").lower()
            if side[:1] not in ("l", "r"):
                raise coords.UsageError(f"unknown --side {side!r}: l (left hand) or r (right hand)", usage)
            clear = None
            cl = a.get("clear")
            if cl is not None and str(cl).lower() == "none":
                clear = np.zeros((p.H, p.W), bool)
            elif cl is not None:
                clear = over._area(ctx, str(cl), usage).mask

            def make(base):
                cols = {k: _colour(p, a.get(k), usage) for k in ("skin", "shadow", "line")}
                rgb, al, inf = overhand.hand(base, region.box_px, shape, num("angle", 0.0, -360, 360), facing, side,
                                             clear, cols, int(num("lines", 4, 0, 8)), num("weight", 1.0, 0.2, 4),
                                             num("roll", 0.0, -90, 90), num("soft", 0.5, 0, 1))
                info.update(inf)
                return rgb, al
        label = f"{name} {region.label}"
    # the area ops that fade themselves in report the seam at the area's edge (over.seam_lines)
    seam_f = {"flatten": ("feather", 4), "unshadow": ("feather", 4), "hairmass": ("feather", 4),
              "folds": (None, 3.0)}.get(name)
    seam_px = None
    if seam_f is not None:
        seam_px = units(num(seam_f[0], seam_f[1], 0, 40)) if seam_f[0] else seam_f[1]
    rep = over._repair_step(ctx, label, layer, region, make, extra, seam_feather=seam_px)
    if name in ("hand2d", "finger") and info.get("skin") is not None:
        hexs = lambda v: coords.hex_colour(np.asarray(v))  # noqa: E731
        rep.lines.insert(1, f"colours: skin {hexs(info['skin'])}  shadow {hexs(info['shadow'])}  line "
                            f"{hexs(info['line'])}  line width {float(info['width']):.1f} px"
                         + ("" if info.get("found", True) else "  (no skin found in the box: set --skin)"))
    if name == "hairmass" and info.get("mush"):
        from . import lowdetail
        mz = info["mush"]
        lines = lowdetail.mush_lines(mz, "lower --merge (2) and --length (4), or leave the hair as it is",
                                     "inside the hair")
        if "fine_kept" in mz:
            lines.append(f"fine structure (lock borders, strand lines) kept: {100 * mz['fine_kept']:.0f}% at amount "
                         f"{mz.get('amount', 1.0):g}, gloss {num('gloss', HAIR_GLOSS, 0, 1):g} "
                         f"(below {100 * HAIR_FINE_KEPT:.0f}% the locks read blurred)")
        if mz.get("auto"):
            ladder = "/".join(f"{t:g}" for t in HAIR_AMOUNTS)
            lines.append(f"amount {mz['amount']:g}: the strongest of {ladder} that keeps "
                         f"{100 * HAIR_FINE_TARGET:.0f}% of the fine structure (--amount sets it)"
                         if not (mz.get("soft") or mz.get("blurred")) else
                         f"no amount of {ladder} keeps {100 * HAIR_FINE_TARGET:.0f}% of the fine structure")
        if mz.get("soft") or mz.get("blurred"):
            lines.append("hairmass left the hair as it was: the merged locks came out soft, not crisp")
        rep.lines[1:1] = lines
    if name == "folds":
        share = 100 * float(info.get("cloth", 1.0))
        if info.get("refused"):
            rep.lines.insert(1, f"folds left the area as it was: only {share:.0f}% of it is one cloth colour (below "
                                f"{100 * overpaint.FOLD_CLOTH_MIN:.0f}%: trims, skin or another garment fill the rest)")
        else:
            rep.lines.insert(1, f"painted over {info.get('dark', 0)} dark and {info.get('light', 0)} light minor "
                                f"wedges; kept {info.get('kept', 0)} major folds; worked inside the cloth's own colour "
                                f"({share:.0f}% of the area): trims, skin, prints and drawn lines left as they are")
    box = coords.fmt_box(coords.px_box_to_units(coords.pad_box_px(region.box_px, p.W, p.H, 0.4, 48), p.W, p.H))
    rep.next = over.seam_next(p, rep, NEXT[name].replace("<area>", box))
    if name == "folds" and info.get("refused"):
        rep.next = (f"pixelcanvas look {box} --show canvas   (nothing changed; then folds <a box or polygon inside "
                    "one garment, off its trims> --calm)")
    if name == "hairmass" and (info.get("mush", {}).get("soft") or info.get("mush", {}).get("blurred")):
        import shlex
        works = info["mush"].get("works")
        if works:
            rep.next = (f"pixelcanvas hairmass {shlex.quote(str(a['area']))} --amount {works[0]:g} --gloss {num('gloss', HAIR_GLOSS, 0, 1):g}   "
                        f"(nothing changed; at --amount {works[0]:g} the hair keeps {100 * works[1]:.0f}% of its fine "
                        "structure)")
        else:
            # hairmass would blur this hair; calm thins its hair-thin strands and keeps lock outlines exact (vtuber
            # hair: fine detail 1.34 -> 1.19 at 0.8, edge width 1.55 -> 1.52, against hairmass 1.15 and 1.55 -> 1.65)
            rep.next = (f"pixelcanvas calm {shlex.quote(str(a['area']))} --amount 0.8   (nothing changed: hairmass "
                        "would blur these locks; calm thins the strands and keeps the lock outlines)")
    return rep


HELP_LINE = ("repaint: (over mode) flatten <area> [--values N]   unshadow <area>   castshadow <area> [--from x,y]   "
             "hairmass <area>   folds <area> --calm   hand2d <box> --shape --facing --angle --side   "
             "finger \"knuckle .. tip\" --width [--remove]")


def install(commands: Dict) -> None:
    C = _cli()
    if getattr(commands.get("hand2d"), "_overpaint", False):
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
        fn._overpaint = True
        commands[name] = fn
        C.USAGE[name] = USAGE[name]
        C.HELP_NOTES[name] = NOTES[name]
