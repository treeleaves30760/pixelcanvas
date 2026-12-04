"""`pixelcanvas calm <area>`: thin fine detail (grime, speckle, grain) on a surface in over mode without blur and
without flat blocks (calm.py), as one undoable step through ``over.bake_step``; the report gives the measures."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import calm as _calm

USAGE = "pixelcanvas calm 0,300,560,1000 --amount 0.45"
OPTS = {"amount": "value", "focus": "value", "keep": "value", "feather": "value"}
NOTES = [
    "thins fine detail on a surface (grime, speckle, scratchy grain, paper grain, crunchy texture, faint hair-thin "
    "strands inside a hair mass) without blur and without flat blocks: a mark weaker than the threshold goes (the "
    "pixel takes an edge-aware base: a 5 px median, so every step between two areas stays where it is, then a light "
    "bilateral filter); a strong mark (a line, a seam, a chip, a trim, a fold edge, a rim, a lock outline) with its "
    "fainter connected continuation (no line breaks off) and the pixels beside it keep the original pixels exactly, "
    "at their own width; specks of a few pixels go even when dark; smooth shading stays as it is; a plain ground, "
    "lettering, long dark line art, small lights (stars, catchlights, lamps, the shine on glass, gems, glaze) and the "
    "eyes keep the original pixels (no write on the ground, no halo at the silhouette); over the whole picture "
    "(no area, or all) the whole face is kept too. "
    "Strong repeated marks (gold scrollwork, motifs, umbrella ribs, inked strand lines) are not weak detail: calm "
    "keeps them. Area: a box, a polygon (\"x,y x,y x,y ...\") or a region name; none: the whole picture. "
    f"--amount 0-1 (default {_calm.DEFAULT_AMOUNT:g}: the threshold is {_calm.THRESHOLD:g} x amount L*a*b* units on "
    "a light surface, down to 40% of it on a dark one; 0.3 gentle; 0.6-0.8 for a hair mass with too many strands; "
    "above 0.6 on fur or paper texture thin light strokes go too); --focus x,y keeps more detail near the focal "
    "point (a quarter of the threshold at the point, full from 0.45 of the picture away); --keep <area> keeps the "
    "original pixels there exactly; --feather px soft region edge (default 8% of its short side). "
    "Reports: fine detail (the finest band, where no strong mark is near) before -> after, strong edges (a step of "
    f"{_calm.STRONG_EDGE:g} dE or more, at least 2% of the picture long) kept exactly and their worst contrast "
    "loss, edge width before -> after (never higher), new hard edges (0); a WARNING with the box when strong edges "
    "lost contrast, when edges got wider, when new hard edges appeared or when almost nothing changed. Use it where "
    "simplify posterises (hard-surface armour, plate, cloth, satin, fur, paper, hair); simplify repaints busy "
    "clutter (windows, gravel, foliage) as flat shapes."]
HELP_LINE = ("         calm [area] [--amount 0.45] [--keep <area>] [--focus x,y] [--feather px]   (thin grime, speckle "
             "and grain on a surface without blur or flat blocks; seams, chips, lines stay exact)")


def _cli():
    from . import cli as C
    return C


def _fmt_units(C, p, box_px) -> str:
    return C.coords.fmt_box(C.coords.px_box_to_units(box_px, p.W, p.H))


def run(ctx, args: List[str]):
    C = _cli()
    from . import over, cli_deai, rebuild
    a = C.parse(args, C.Spec(USAGE, ["region*"], dict(OPTS)))
    p = ctx.project
    if not over.is_over(p):
        raise C.UsageError("calm retouches a picture in over mode: start the project from the picture with "
                           "--mode over", "pixelcanvas new pic --ref gen.png --mode over")
    spec = a.get("region")
    region = None
    if spec is not None and str(spec).strip().lower() not in ("", "all", "canvas", "whole", "everything", "*"):
        region = over._area(ctx, str(spec), USAGE)
    amount = C._num(a, "amount", _calm.DEFAULT_AMOUNT, 0, 1, ctx.notes, USAGE)
    focus = cli_deai._point(C, a.get("focus"), ctx.notes, USAGE)
    keep = over._area(ctx, str(a["keep"]), USAGE).mask if a.get("keep") else None
    feather = C._num(a, "feather", over.DEFAULT_FEATHER, 0, 60, ctx.notes, USAGE)
    mask = None if region is None else region.mask
    seen: Dict[str, object] = {}

    def compute(pic):
        info: dict = {}
        out, notes = _calm.calm(pic, mask, amount=amount, focus=focus, keep=keep, info=info)
        seen.update(before=pic, notes=notes, info=info)
        return out

    label = f"calm {'the picture' if region is None else region.label} amount {amount:g}"
    rep = over.bake_step(ctx, label, region, compute, feather=feather)
    if "before" not in seen:
        return rep
    before = seen["before"]
    after = over.picture(p)
    area = np.ones((p.H, p.W), bool) if mask is None else np.asarray(mask, bool)
    info = seen["info"]
    r = _calm.report(before, after, area, info["weak"])
    units = lambda b: _fmt_units(C, p, b)  # noqa: E731
    lines = list(seen["notes"])
    moved = np.abs(np.asarray(after, np.float32) - np.asarray(before, np.float32)).max(-1) > 6.0 / 255
    lines.append(f"changed {100 * moved.mean():.1f}% of the picture ({100 * moved[area].mean():.1f}% of the area) by "
                 "more than 6/255")
    kept = []
    if info.get("glint_px"):
        kept.append(f"{100 * info['glint_px'] / area.size:.2f}% small lights")
    if info.get("face_px"):
        kept.append("the face")
    elif info.get("eye_px"):
        kept.append("the eyes")
    if info.get("ground"):
        kept.append("the plain ground")
    if kept:
        lines.append("kept as they are: " + ", ".join(kept))
    fb, fa = r["fine_before"], r["fine_after"]
    drop = 1.0 - fa / fb if fb > 1e-6 else 0.0
    lines.append(f"fine detail (finest band, in the {100 * r['weak_share']:.0f}% of the area with no strong mark "
                 f"near): {fb:.2f} -> {fa:.2f} ({-100 * drop:+.0f}%)")
    e = r["edges"]
    if e["n"] >= 20:
        wb = f", worst contrast loss {100 * e['worst']:.0f}% at {units(e['box'])}" if e["box"] and e["worst"] >= 0.01 \
            else ""
        lines.append(f"strong edges (seams, lines, chips, rims): {100 * e['whole']:.0f}% kept exactly{wb}")
    else:
        lines.append("strong edges (seams, lines, chips, rims): none in the area")
    ewb, ewa = r["ew_before"], r["ew_after"]
    if np.isfinite(ewb) and np.isfinite(ewa):
        lines.append(f"edge width {ewb:.2f} -> {ewa:.2f} px (the same or lower: nothing got blurred)")
    h = r["hard"]
    hb = f" (worst {100 * h['worst']:.0f}% of a tile at {units(h['box'])})" if h["box"] and h["worst"] >= 0.005 else ""
    lines.append(f"new hard edges: {100 * h['share']:.2f}% of the area{hb}")
    warns: List[str] = []
    from . import lowdetail
    if hasattr(lowdetail, "dark_end"):
        dk = lowdetail.dark_end(before, after, area)
        for ln in lowdetail.dark_end_lines(dk, "lower --amount or undo"):
            (warns if ln.startswith("WARNING") else lines).append(ln)
    worst_box = None
    if e["box"] and e["worst"] > _calm.CONTRAST_LOSS_WARN:
        worst_box = units(e["box"])
        warns.append(f"WARNING: strong edges lost {100 * e['worst']:.0f}% of their contrast at {worst_box} (lines "
                     f"thinned away or blurred); to bring the original back there: restore {worst_box}")
    elif np.isfinite(ewb) and np.isfinite(ewa) and ewa > ewb + 0.15:
        worst_box = units(region.box_px) if region is not None else "0,0,1000,1000"
        warns.append(f"WARNING: edges got wider ({ewb:.2f} -> {ewa:.2f} px): it reads as blurred; lower --amount "
                     f"or undo")
    if h["box"] and h["worst"] > rebuild.HARD_EDGES_WARN:
        worst_box = worst_box or units(h["box"])
        warns.append(f"WARNING: new hard edges at {units(h['box'])} ({100 * h['worst']:.0f}% of the tile); "
                     f"restore {units(h['box'])}")
    little = fb > 1e-6 and drop < _calm.LITTLE_WARN
    if little:
        warns.append(f"WARNING: almost nothing changed (fine detail {-100 * drop:+.0f}%): the surface has little weak "
                     f"detail, or --amount {amount:g} is too low; undo, then calm again with --amount "
                     f"{min(1.0, amount + 0.2):g}")
    for i, ln in enumerate(lines + warns):
        rep.lines.insert(1 + i, ln)
    look_box = units(region.box_px) if region is not None else "0,0,1000,1000"
    if worst_box:
        rep.next = (f"pixelcanvas look {worst_box} --show both   (blurred or cut there? restore {worst_box}, or "
                    "undo)")
    elif little:
        rep.next = f"pixelcanvas undo   (then calm again with --amount {min(1.0, amount + 0.2):g})"
    elif warns:
        rep.next = f"pixelcanvas look {look_box} --show both   (darks turned grey? undo, then calm with a lower --amount)"
    elif not getattr(rep, "worse", None):
        rep.next = (f"pixelcanvas look {look_box} --show both   (speckle gone, seams and chips crisp? if a place "
                    "went flat: restore <box>, or undo and calm with a lower --amount)")
    return rep


def install(commands: Dict) -> None:
    C = _cli()
    if getattr(commands.get("calm"), "_calm", False):
        return
    helper = commands.get("help")

    def help_cmd(ctx, args, _orig=helper):
        rep = _orig(ctx, args)
        if not args:
            at = next((i for i, ln in enumerate(rep.lines) if ln.startswith("finish:")), len(rep.lines))
            rep.lines.insert(at, HELP_LINE)
        return rep
    commands["help"] = help_cmd
    fn = (lambda ctx, args: run(ctx, args))
    fn._calm = True
    commands["calm"] = fn
    C.USAGE["calm"] = USAGE
    C.HELP_NOTES["calm"] = NOTES
