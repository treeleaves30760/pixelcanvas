"""`pixelcanvas lights`: thin out the small bright marks of a finished picture (stars, glitter, sparkles, specular
dots, lit windows, gloss on leaves, drips) and dim the glow round them (lights.py), as one undoable over-mode step
(``over.bake_step``: the edit layer, feathered at the area edge)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import lights

USAGE = "pixelcanvas lights 640,0,1000,400 --share 0.5 --glow 0.6"

OPTS = {"share": "value", "glow": "value", "keep": "value", "size": "value", "feather": "value"}

NOTES = ["thins out the small bright marks (stars, glitter, sparkles, specular dots, lit windows, gloss on leaves, "
         "drips): --share 0-1 of them taken out (default 0.5), weakest and smallest first and spread evenly (every "
         "neighbourhood keeps about the same share: no bald patch, no cluster left), each filled from what surrounds "
         "it with the grain of a window beside it; --glow 0-1 scales the soft halo round the lights kept (default "
         "0.6; 1 leaves it). No area: the whole picture; a box, a polygon (\"x,y x,y x,y ...\"), a region name, or "
         "several. Left exactly as they are: lettering, the face (eye highlights), a plain ground, bright shapes "
         "larger than --size (per mille of the short side, default 40) or joined to a larger bright shape (a designed "
         "star with its rays, a highlight along a lock), thin lines, soft out-of-focus blobs, --keep <area>. A light "
         "whose fill would show at its seam, or a larger one on an edge between two shapes, stays. Reports the marks "
         "found / taken out / kept by size class, the spread, the glow before -> after and the worst seam"]

HELP_LINE = ("lights: (a finished picture) lights [area] [--share 0.5] [--glow 0.6] [--keep <area>] [--size 40]: "
             "fewer stars, glitter, sparkles, lit windows, gloss dots, spread evenly; dimmer glow")


def _cli():
    from . import cli as C
    return C


def _units(p, box) -> str:
    from . import coords
    return coords.fmt_box(coords.px_box_to_units(box, p.W, p.H))


def run(ctx, args: List[str]):
    from . import over
    from .coords import UsageError
    C = _cli()
    a = C.parse(args, C.Spec(USAGE, ["area*"], dict(OPTS)))
    p = ctx.project
    if p.ref is None or not over.is_over(p):
        raise UsageError("lights edits a picture in over mode: start the project from the picture with --mode over",
                         "pixelcanvas new pic --ref gen.png --mode over")
    num = lambda k, d, lo, hi: C._num(a, k, d, lo, hi, ctx.notes, USAGE)  # noqa: E731
    share = num("share", lights.SHARE, 0, 1)
    glow = num("glow", lights.GLOW, 0, 1)
    size = num("size", 1000 * lights.SIZE, 3, 150) / 1000.0
    feather = num("feather", over.DEFAULT_FEATHER, 0, 60)
    spec = a.get("area")
    region = None
    if spec is not None and str(spec).strip().lower() not in ("", "all", "canvas", "whole", "everything", "*"):
        region = over._area(ctx, str(spec), USAGE)
    keep = over._area(ctx, str(a["keep"]), USAGE).mask if a.get("keep") else None
    info: Dict[str, object] = {}

    def compute(pic: np.ndarray) -> np.ndarray:
        out, inf = lights.lights(pic, None if region is None else region.mask, keep=keep, share=share, glow=glow,
                                 size=size)
        info.update(inf)
        return out
    where = "the picture" if region is None else region.label
    label = f"lights {where} share {share:g} glow {glow:g}"
    rep = over.bake_step(ctx, label, region, compute, feather=feather)
    lines = _report(p, info, share, glow, where)
    for i, ln in enumerate(lines):
        rep.lines.insert(1 + i, ln)
    box = region.box_px if region is not None else (info.get("hot") or (0, 0, p.W, p.H))
    seams = info.get("seams") or []
    if seams and seams[0][0] > lights.SEAM_WARN:
        box = seams[0][1]
    from . import coords
    pad = 0.05 if region is not None and box == region.box_px else 0.5
    look = _units(p, coords.pad_box_px(box, p.W, p.H, pad, 64))
    if int(info.get("found", 0)) < lights.FEW:
        rep.next = (f"pixelcanvas look {look} --show both   (few lights found: name the area with the stars or "
                    "glitter, or raise --size for larger sparkles)")
    else:
        rep.next = (f"pixelcanvas look {look} --show both   (fewer lights, no bald patch, no smear? undo and lower "
                    "--share if it went bare)")
    return rep


def _report(p, info: dict, share: float, glow: float, where: str) -> List[str]:
    S = min(p.W, p.H)
    n = int(info.get("found", 0))
    lim = int(info.get("limit", 0))
    out: List[str] = []
    cls = info.get("classes") or {}
    names = (("dots", f"dots (up to {lights.DOT_D * S:.0f} px across)"),
             ("small", f"small (up to {lights.SMALL_D * S:.0f} px)"),
             ("medium", f"medium (up to the limit {lim} px)"))
    by = ", ".join(f"{label} {cls[k][1]} of {cls[k][0]}" for k, label in names if k in cls)
    out.append(f"lights in {where}: {n} found, {info.get('removed', 0)} taken out "
               f"({100 * info.get('removed', 0) / max(1, n):.0f}%, asked {100 * share:.0f}%), {info.get('kept', 0)} kept"
               + (f"; taken out by size: {by}" if by else ""))
    prot = {k: v for k, v in (info.get("protected") or {}).items() if v}
    stay = []
    if prot:
        stay.append(", ".join(f"{v} on {k}" for k, v in prot.items()))
    if info.get("seam_kept"):
        stay.append(f"{info['seam_kept']} whose fill would show at its seam")
    if info.get("edge_kept"):
        stay.append(f"{info['edge_kept']} on an edge between two shapes (a fill would smear it)")
    if info.get("rim_kept"):
        stay.append(f"{info['rim_kept']} in a drawn dark rim on a busy surface (a rivet, a framed pane)")
    if info.get("ground"):
        stay.append("the plain ground untouched")
    if stay:
        out.append("kept as they are: " + "; ".join(stay))
    rej = {k: v for k, v in (info.get("rejected") or {}).items() if v}
    if rej:
        out.append("not lights, left alone: " + ", ".join(f"{v} {k}" for k, v in rej.items())
                   + f" (limit {lim} px = {1000 * lim / S:.0f} per mille of the short side)")
    sp = info.get("spread") or {}
    if sp:
        out.append(f"spread: kept share per tile {100 * sp['p10']:.0f}-{100 * sp['p90']:.0f}% (10th-90th percentile "
                   f"of {sp['tiles']} tiles with 3+ lights), {sp['bald']} tiles left bare")
    hb, ha = info.get("halo") or (0.0, 0.0)
    if glow < 1.0:
        out.append(f"glow round the lights kept: {hb:.1f} -> {ha:.1f} L* above the surroundings (mean over the halo, "
                   f"--glow {glow:g})")
    seams = info.get("seams") or []
    if seams:
        med = float(np.median([s for s, _ in seams]))
        worst, wb = seams[0]
        out.append(f"fills: colour step at the seam median {med:.1f}, worst {worst:.1f} at {_units(p, wb)} "
                   f"(<= {lights.SEAM_WARN:.0f}: it blends)")
        if worst > lights.SEAM_WARN:
            out.append(f"WARNING: a fill shows at its seam at {_units(p, wb)} (step {worst:.1f}); look there, undo if "
                       "it reads as a patch")
    if n < lights.FEW:
        out.append(f"WARNING: almost nothing found ({n} small bright marks in {where}); the marks may be larger than "
                   f"the limit ({lim} px: raise --size), joined to larger bright shapes, or not brighter than their "
                   f"surroundings by {lights.CONTRAST:.0f} L*")
    return out


def install(commands: Dict) -> None:
    C = _cli()
    if getattr(commands.get("lights"), "_lights", False):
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
    fn._lights = True
    commands["lights"] = fn
    C.USAGE["lights"] = USAGE
    C.HELP_NOTES["lights"] = NOTES
