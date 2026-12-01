"""Portable stroke file commands; from-step can read, but never writes, a painting project."""
from __future__ import annotations

import json
import math
import os
import shlex
import stat
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import stroke_flow as flow
from .cli import Report, Spec, parse
from .coords import UsageError
from .project import load_image_rgb


EXAMPLES = {
    "trace": "pixelcanvas strokes trace reference.png --out drawing.json",
    "append": "pixelcanvas strokes append base.json --detail patch.json --prefix detail- --out combined.json",
    "from-step": "pixelcanvas strokes from-step pic.pixelcanvas --step 1 --geometry-only --out step1.json",
    "list": "pixelcanvas strokes list drawing.json --box 0,0,500,1000",
    "edit": 'pixelcanvas strokes edit drawing.json --box 0,0,500,1000 --color "#963d50" --out rose.json',
    "pick": "pixelcanvas strokes pick drawing.json --near 500,500 --radius 8 --json",
    "split": "pixelcanvas strokes split drawing.json --id p0001 --new-id tail --at 0.5 --out split.json",
    "render": "pixelcanvas strokes render rose.json --out rose.png",
}


def _spec(verb, names, flags=()):
    opts = dict.fromkeys(names.split(), "value")
    opts.update(dict.fromkeys(flags, "flag"))
    alias = {"output": "out", "to": "out"}
    if "ids" in opts:
        alias["id"] = "ids"
    return Spec(EXAMPLES[verb], ["input"], opts, min_pos=1, alias=alias)


SPECS = {
    "trace": _spec("trace", "out preview max-paths window-px"),
    "append": _spec("append", "detail prefix out preview"),
    "from-step": _spec("from-step", "out preview step", ["geometry-only"]),
    "list": _spec("list", "ids box mask offset limit preview", ["json"]),
    "edit": _spec("edit", "out preview ids box mask color width-scale move bend at radius", ["all", "hide", "show", "delete"]),
    "pick": _spec("pick", "near radius limit", ["json"]),
    "split": _spec("split", "id new-id at out preview"),
    "render": _spec("render", "out overlay background"),
}

SYNTAX = {
    "trace": "trace IMAGE --out FILE.json [--window-px X0,Y0,X1,Y1] [--max-paths N] [--preview FILE.png]",
    "append": "append BASE.json --detail PATCH.json --prefix PREFIX --out NEW.json [--preview FILE.png]",
    "from-step": "from-step PROJECT.pixelcanvas --step N --geometry-only --out FILE.json [--preview FILE.png]",
    "list": "list FILE.json [--ids ID,ID | --box X0,Y0,X1,Y1 | --mask MASK.png] [--offset N --limit N] [--preview IDs.png] [--json]",
    "edit": "edit IN.json --out NEW.json (--ids ID,ID | --box X0,Y0,X1,Y1 | --mask MASK.png | --all) [edits] [--preview FILE.png]",
    "pick": "pick FILE.json --near X,Y [--radius PX] [--limit N] [--json]",
    "split": "split IN.json --id ID --new-id TAIL_ID --at FRACTION --out NEW.json [--preview FILE.png]",
    "render": "render FILE.json --out FILE.png [--overlay IMAGE | --background transparent|#rrggbb]",
}


def help_lines(sub):
    verbs = sub or list(SPECS)
    lines = ["strokes: create, inspect, edit and render portable stroke JSON; no current project needed."]
    for verb in verbs:
        if verb not in SPECS:
            raise UsageError(f"unknown strokes action {verb!r}", "pixelcanvas help strokes")
        lines.append("  " + SYNTAX[verb])
    if "trace" in verbs:
        lines.append("  --window-px traces inside integer source-pixel bounds [x0,x1) x [y0,y1); "
                     "the document keeps the full image size and coordinate frame.")
    if "append" in verbs:
        lines.append("  Keep the base, then paint the detail paths in order on the same-size canvas. "
                     "--prefix is added to each detail ID; resulting IDs must be valid and unused.")
    if "from-step" in verbs:
        lines.append("  Read Stroke/Streak paths from one applied step, not its brush appearance or composite. "
                     "Write both outputs outside the source project.")
    if "list" in verbs or "edit" in verbs:
        lines.append("  Boxes select stroke anchors, left/top inclusive and right/bottom exclusive; 0..1000 per axis.")
        lines.append("  Masks select whole paths by anchor pixel (floor x,y): same-size, single-frame opaque 8-bit grayscale PNG, values >= 128.")
    if "edit" in verbs:
        lines.append('  Edits: --color "#rrggbb", --width-scale FACTOR, --move DX,DY, --hide or --show; '
                     '--delete by itself. Writes a different JSON file.')
        lines.append("  --bend DX,DY [--at FRACTION --radius FRACTION] pulls the path locally with its endpoints pinned. "
                     "Both are fractions of path length: 0 < at < 1 (default .5), 0 < radius <= 1 (default .3).")
        lines.append("  --move and --bend deltas use 1000 units per canvas axis (right, down); JSON points/widths use source pixels.")
    if "pick" in verbs:
        lines.append("  Find nearby visible centerlines without editing. --near uses 0..1000 on each canvas axis; "
                     "--radius is in source pixels (default 8). Return up to --limit hits (default 8).")
        lines.append("  --json returns {\"hits\":[...]} with unrounded point_px, distance_px and at; "
                     "use id and at with split only if can_split is true.")
    if "split" in verbs:
        lines.append("  Cut one path at a fraction of its length (0 < at < 1). The head keeps its ID; "
                     "the tail takes an unused ID and paints next. Separate strokes can antialias differently.")
    lines.append(f"  EXAMPLE: {EXAMPLES[verbs[0]]}")
    return lines


class _JSONReport(Report):
    """A successful --json report is a single JSON value, with no NEXT appended."""
    def __init__(self, payload):
        super().__init__()
        self.payload = payload

    def text(self):
        return json.dumps(self.payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _path(value):
    try:
        return Path(value).expanduser()
    except RuntimeError as e:
        raise ValueError(f"cannot expand path {value!r}: {e}") from e


def _input(value):
    path = _path(value)
    if not path.is_file():
        raise ValueError(f"no input file {path}")
    return path


def _output(a, key, ext, inputs, *, project_guard=True):
    if not a.get(key):
        raise ValueError(f"--{key} needs a {ext} output path")
    dest = _path(a[key])
    if dest.suffix.lower() != ext:
        raise ValueError(f"--{key} must name a {ext} file")
    try:
        resolved = dest.resolve()
    except RuntimeError as e:
        raise ValueError(f"cannot resolve --{key} path {dest}") from e
    if project_guard:
        # Portable stroke files never go inside a painting project (<name>.pixelcanvas/).
        for node in (*Path(os.path.abspath(dest)).parents, *resolved.parents):
            if node.name.lower().endswith(".pixelcanvas"):
                raise ValueError(f"--{key} must be outside a pixelcanvas project folder: {node}")
    if dest.is_symlink() and not dest.exists():
        raise ValueError(f"--{key} must not replace a broken or looping symlink: {dest}")
    for src in inputs:
        other = src.resolve()
        if resolved == other or (dest.exists() and src.exists() and dest.samefile(src)):
            raise ValueError(f"--{key} must not overwrite the input {src}")
        if other in resolved.parents or resolved in other.parents:
            raise ValueError(f"--{key} and {src} cannot use one file as the other's directory")
    if dest.is_dir():
        raise ValueError(f"{dest} is a directory")
    return dest


def _load_doc(path):
    with path.open("rb") as f:
        return flow.loads_paths(f.read(flow.MAX_JSON_BYTES + 1))


def _num(text, name):
    try:
        value = float(text)
        if math.isfinite(value):
            return value
    except ValueError:
        pass
    raise ValueError(f"--{name} needs a finite number, got {text!r}")


def _numbers(text, count, name):
    values = text.split(",")
    if len(values) != count:
        raise ValueError(f"--{name} needs {count} comma-separated numbers")
    return [_num(x, name) for x in values]


def _integer(text, name, minimum):
    try:
        n = int(text)
        if n >= minimum:
            return n
    except ValueError:
        pass
    raise ValueError(f"--{name} needs an integer >= {minimum}")


def _next(verb, path, *args, windows=None):
    argv = ["pixelcanvas", "strokes", verb, str(path), *map(str, args)]
    if windows is None:
        windows = os.name == "nt"
    if windows:
        # list2cmdline quotes ordinary paths with spaces, but does not escape cmd's
        # operators or variable expansion. Never interpolate these in a suggested command.
        if any(c in token for token in argv for c in '%!^&|<>()"\r\n'):
            return f"pixelcanvas help strokes {verb}"
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def _image(path):
    # Check dimensions on the header, before decompressing into memory. Use the
    # project's colour-profile conversion and its white-paper transparency rule.
    with path.open("rb") as f:
        with Image.open(f) as im:
            w, h = im.size
            if max(w, h) > flow.MAX_SIDE or w * h > flow.MAX_PIXELS:
                raise ValueError(f"image {w}x{h} exceeds the {flow.MAX_SIDE}px side / {flow.MAX_PIXELS}px area budget")
        f.seek(0)
        return load_image_rgb(f)


def _publish_pair(json_tmp, png_tmp, dest, preview):
    """Publish a staged pair; on error restore the old JSON directory entry."""
    backup = None
    staged = json_tmp.stat()
    try:
        if os.path.lexists(dest):
            # On Windows renaming an old read-only file out of the way can
            # succeed while deleting that same backup after commit cannot.
            # Inspect the entry, not the target of a symlink. POSIX write bits
            # do not restrict replacing directory entries in a writable folder.
            if getattr(dest.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_READONLY:
                raise PermissionError(f"--out is read-only: {dest}")
            # Same-filesystem rename preserves symlinks and avoids copying an
            # arbitrarily large previous output. Never discard it on rollback failure.
            backup = Path(tempfile.mkdtemp(prefix=".pixelcanvas-backup-", dir=dest.parent)) / "previous"
            os.replace(dest, backup)
        os.replace(json_tmp, dest)
        os.replace(png_tmp, preview)
    except (OSError, KeyboardInterrupt):
        # Do not follow a replacement symlink or undo a later writer's save.
        try:
            current = dest.lstat()
        except FileNotFoundError:
            current = None
        ours = current is not None and os.path.samestat(current, staged)
        if backup is not None and os.path.lexists(backup):
            if current is not None and not ours:
                raise OSError(f"{dest} changed during publication; original is at {backup}")
            try:
                os.replace(backup, dest)
            except OSError as e:
                raise OSError(f"could not restore {dest}; original is at {backup}: {e}") from e
        elif ours:
            dest.unlink(missing_ok=True)
        raise
    else:
        if backup is not None:
            try:
                backup.unlink()
            except OSError as e:
                raise OSError(f"saved {dest} and {preview}; could not remove old output at {backup}: {e}") from e
    finally:
        if backup is not None and not os.path.lexists(backup):
            backup.parent.rmdir()


@contextmanager
def _outputs(*dests):
    """Stage encodings; restore the prior JSON if its paired preview cannot publish."""
    with ExitStack() as cleanup:
        files = []
        for dest in dests:
            dest.parent.mkdir(parents=True, exist_ok=True)
            f = tempfile.NamedTemporaryFile(prefix=".pixelcanvas-tmp-", dir=dest.parent, delete=False)
            cleanup.callback(Path(f.name).unlink, missing_ok=True)
            cleanup.callback(f.close)
            files.append(f)
        yield files
        for f in files:
            f.close()
        if len(dests) == 2:
            _publish_pair(Path(files[0].name), Path(files[1].name), *dests)
        else:
            (dest,) = dests
            os.replace(files[0].name, dest)


def _stats(doc):
    return {"width": doc.width, "height": doc.height, "paths": len(doc.paths),
            "visible": sum(not p.hidden for p in doc.paths), "points": sum(len(p.points) for p in doc.paths)}


def _summary(doc):
    return "{width}x{height} px; {paths} paths ({visible} visible); {points} points".format(**_stats(doc))


def _png(doc, output, rep, background, reference=None, comparison="reference"):
    img = flow.render_paths(doc, background=background)
    if img.shape[2] == 4:
        rep.add(f"coverage: {np.count_nonzero(img[..., 3])} pixels with nonzero alpha")
    if reference is not None:
        # Subtract in signed arithmetic, not uint8. MAE is in 8-bit channel values.
        diff = np.abs(img.astype(np.int16) - reference)
        rep.add(f"vs {comparison}: {np.any(diff, axis=2).sum()} different pixels; mean absolute RGB difference {diff.mean():.3f}/255")
    Image.fromarray(img).save(output, format="PNG")


def _save_doc(doc, dest, preview, rep, reference=None, comparison="reference"):
    with _outputs(*([dest, preview] if preview is not None else [dest])) as files:
        files[0].write(flow.dumps_paths(doc).encode("utf-8"))
        if preview is not None:
            _png(doc, files[1], rep, (255, 255, 255), reference, comparison)
            rep.view = str(preview)
    rep.add(f"JSON: {dest}")
    rep.next = _next("list", dest)
    return rep


def _mask_ids(doc, path):
    from .stroke_sculpt import select_mask

    with path.open("rb") as f, Image.open(f) as im:
        if im.size != (doc.width, doc.height):
            raise ValueError(f"--mask must match the document size: {doc.width}x{doc.height}")
        # Pillow also presents 2- and 4-bit grayscale PNGs as mode L. Check the
        # IHDR bit depth so --mask never silently converts the user's samples.
        if im.format != "PNG" or im.mode != "L":
            raise ValueError("--mask needs an 8-bit grayscale PNG")
        f.seek(24)
        if f.read(1) != b"\x08" or "transparency" in im.info or im.is_animated:
            raise ValueError("--mask needs a single opaque 8-bit grayscale PNG")
        return select_mask(doc, np.asarray(im) >= 128)


def _select(doc, a, *, edit=False):
    n_filters = sum(k in a for k in ("ids", "box", "mask")) + bool(a.get("all"))
    if n_filters > 1 or (edit and not n_filters):
        raise ValueError("select by exactly one of --ids, --box, --mask or --all" if edit else
                         "choose at most one of --ids, --box or --mask")
    if "mask" in a:
        return _mask_ids(doc, a["mask"])
    ids = [v.strip() for v in a["ids"].split(",")] if "ids" in a else None
    if ids is not None and not all(ids):
        raise ValueError("--ids needs one or more comma-separated stroke IDs")
    box = None
    if "box" in a:
        x0, y0, x1, y1 = _numbers(a["box"], 4, "box")
        if x0 >= x1 or y0 >= y1:
            raise ValueError("--box needs x0 < x1 and y0 < y1")
        box = (x0 / 1000 * doc.width, y0 / 1000 * doc.height, x1 / 1000 * doc.width, y1 / 1000 * doc.height)
    return flow.select_paths(doc, ids=ids, box=box)


def _row(doc, p):
    ax, ay = flow.path_anchor(p)
    return {"id": p.id, "anchor": [round(ax * 1000 / doc.width, 3), round(ay * 1000 / doc.height, 3)],
            "points": len(p.points), "width_px": [min(p.widths), max(p.widths)],
            "color": "#%02x%02x%02x" % p.color, "hidden": p.hidden}


def _selection_view(doc, dest, paths):
    """Show this page in context; pins and labels are not part of the document."""
    if len(paths) > 100:
        raise ValueError("use --limit 100 or less for labelled previews")
    visible = [p.id for p in paths if not p.hidden]
    marked = flow.edit_paths(doc, ids=visible, color="#00879e")
    im = Image.fromarray(flow.render_paths(marked))
    draw = ImageDraw.Draw(im)
    for p in paths:
        x, y = map(math.floor, flow.path_anchor(p))
        if not (0 <= x < im.width and 0 <= y < im.height):
            continue
        pin = "#686868" if p.hidden else "#9b2757"
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=pin, outline="white")
        l, t, right, bottom = draw.textbbox((0, 0), p.id)
        pos = (max(-l, min(x + 3, im.width - right - 1)), max(-t, min(y + 1, im.height - bottom - 1)))
        draw.text(pos, p.id, fill=pin, stroke_fill="white", stroke_width=1)
    with _outputs(dest) as files:
        im.save(files[0], format="PNG")


def _list(src, doc, a, dest):
    ids = _select(doc, a)
    offset = _integer(a.get("offset", 0), "offset", 0)
    limit = _integer(a.get("limit", flow.MAX_PATHS if a.get("json") else 12), "limit", 1)
    if not a.get("json") and limit > 100:
        raise ValueError("text pages allow --limit 1..100; use --json for all matches")
    page = set(ids[offset:offset + limit])
    paths = [p for p in doc.paths if p.id in page]
    if dest is not None:
        _selection_view(doc, dest, paths)
    rows = [_row(doc, p) for p in paths]
    if a.get("json"):
        result = {**_stats(doc), "anchor_units": "0-1000", "matched": len(ids), "offset": offset, "strokes": rows}
        if dest:
            result["preview"] = str(dest)
        return _JSONReport(result)
    rep = Report([f"{src}: {_summary(doc)}", f"matched {len(ids)}; offset {offset}; showing {len(rows)}",
                  "id  anchor(x,y in 0-1000)  points  width(min..max px)  color  state"],
                 view=str(dest) if dest else None, view_note="this page's IDs pinned at their anchors")
    for r in rows:
        rep.add(f"{r['id']}  {r['anchor'][0]:g},{r['anchor'][1]:g}  {r['points']}  "
                f"{r['width_px'][0]:.2f}..{r['width_px'][1]:.2f}  {r['color']}  {'hidden' if r['hidden'] else 'visible'}")
    if offset + limit < len(ids):
        filters = [x for k in ("ids", "box", "mask") if k in a for x in ("--" + k, a[k])]
        if dest:
            filters.extend(["--preview", dest])
        rep.next = _next("list", src, *filters, "--offset", offset + limit, "--limit", limit)
    else:
        # A new render invocation won't know which mask or labelled preview to protect.
        suggested = src.with_suffix(".render.png")
        if suggested.exists() or suggested.is_symlink():
            rep.next = "pixelcanvas help strokes render"
        else:
            rep.next = _next("render", src, "--out", suggested)
    return rep


def _delta(doc, a, name):
    dx, dy = _numbers(a[name], 2, name)
    return dx / 1000 * doc.width, dy / 1000 * doc.height


def _edit(src, doc, a):
    ids = _select(doc, a, edit=True)
    if not ids:
        raise ValueError("no strokes match the selection; use strokes list to inspect the anchors")
    edits = {k for k in ("color", "move", "width-scale", "bend") if k in a}
    edits.update(k for k in ("hide", "show", "delete") if a.get(k))
    if ("at" in a or "radius" in a) and "bend" not in edits:
        raise ValueError("--at and --radius require --bend")
    if not edits or {"hide", "show"} <= edits or ("delete" in edits and len(edits) > 1):
        raise ValueError("specify an edit; --hide and --show are exclusive; use --delete alone")
    out = doc
    notes = []
    if "bend" in edits:
        from .stroke_sculpt import bend_paths
        dx, dy = _delta(doc, a, "bend")
        out = bend_paths(doc, ids=ids, delta=(dx, dy), at=_num(a.get("at", .5), "at"),
                         radius=_num(a.get("radius", .3), "radius"))
        changed = sum(p.points != q.points for p, q in zip(doc.paths, out.paths))
        notes.append(f"bend: {changed}/{len(ids)} selected centerlines changed; peak delta {dx:g},{dy:g} source px")
    if edits - {"bend"}:
        out = flow.edit_paths(out, ids=ids, color=a.get("color"), width_scale=_num(a.get("width-scale", 1), "width-scale"),
                              translate=_delta(doc, a, "move") if "move" in a else (0., 0.), delete=a.get("delete", False),
                              hidden=True if a.get("hide") else False if a.get("show") else None)
    rep = Report([f"edit: {len(ids)} selected; input {src} kept", *notes, f"before: {_summary(doc)}", f"after:  {_summary(out)}"])
    return out, rep


def _pick(src, doc, a):
    from .stroke_pick import nearest_paths

    if "near" not in a:
        raise ValueError("pick requires --near X,Y in 0..1000 canvas units")
    x, y = _numbers(a["near"], 2, "near")
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError("--near requires 0..1000 on each canvas axis")
    point = (x * doc.width / 1000, y * doc.height / 1000)
    radius = _num(a.get("radius", 8), "radius")
    hits = nearest_paths(doc, point=point, radius=radius, limit=_integer(a.get("limit", 8), "limit", 1))
    if a.get("json"):
        return _JSONReport({"hits": hits})
    rep = Report([f"pick: {len(hits)} hits within {radius:g} source px of {point[0]:g},{point[1]:g}",
                  "id  projected(x,y px)  distance(px)  at  can_split"], next=_next("list", src), max_lines=len(hits) + 3)
    for h in hits:
        px, py = h["point_px"]
        rep.add(f"{h['id']}  {px:.3f},{py:.3f}  {h['distance_px']:.3f}  {h['at']!r}  "
                f"{'yes' if h['can_split'] else 'no'}")
    return rep


def _split(src, doc, a):
    from .stroke_sculpt import split_path

    if not all(k in a for k in ("id", "new-id", "at")):
        raise ValueError("split requires --id ID, --new-id TAIL_ID and --at FRACTION")
    at = _num(a["at"], "at")
    out = split_path(doc, path_id=a["id"], new_id=a["new-id"], at=at)
    rep = Report([f"split: head {a['id']}, tail {a['new-id']} at {at!r} of path length; input {src} kept",
                  f"before: {_summary(doc)}", f"after:  {_summary(out)}"])
    return out, rep


def _outside_project(path, project):
    """Guard both the directory entry replaced by rename and any aliased target.

    Check ancestry by identity too (case-insensitive filesystems). Canonicalize the
    destination parent before mkdir so that `missing/../` cannot create a stray dir.
    """
    root = project.resolve(strict=True)
    lexical = Path(os.path.abspath(path))
    try:
        parent = path.parent.resolve()
        # Include lexical ancestors for paths entering the project via a directory
        # and leaving it through an outward symlink. Plain ../exports is fine.
        for node in (lexical, *lexical.parents, parent, path.resolve()):
            resolved = node.resolve()
            if resolved.is_relative_to(root) or (resolved.is_dir() and resolved.samefile(root)) or any(
                    p.is_dir() and p.samefile(root) for p in resolved.parents):
                raise ValueError(f"output must be outside the source project: {path}")
        if path.exists() and path.stat().st_nlink > 1:
            raise ValueError(f"choose a fresh output instead of a hard-linked file: {path}")
    except RuntimeError as e:  # symlink loop on Python < 3.13
        raise ValueError(f"cannot resolve output path {path}") from e
    return parent / path.name


def _append(a):
    from .stroke_region import append_paths

    if not a.get("detail") or not a.get("prefix"):
        raise ValueError("append requires --detail PATCH.json and --prefix PREFIX")
    base, patch = _input(a["input"]), _input(a["detail"])
    dest = _output(a, "out", ".json", [base, patch])
    preview = _output(a, "preview", ".png", [base, patch, dest]) if "preview" in a else None
    detail = _load_doc(patch)
    doc = append_paths(_load_doc(base), detail, prefix=a["prefix"])
    rep = Report([f"appended {len(detail.paths)} paths from {patch} with prefix {a['prefix']!r}; "
                  f"base {base} kept", _summary(doc)])
    return _save_doc(doc, dest, preview, rep)


def _from_step(a):
    from .stroke_flow_native import from_step

    project = _path(a["input"])
    if not project.is_dir():
        raise ValueError(f"expected a project directory, got {project}")
    if not a.get("geometry-only") or "step" not in a:
        raise ValueError("from-step requires --step N and --geometry-only")
    step = _integer(a["step"], "step", 1)
    dest = _outside_project(_output(a, "out", ".json", [], project_guard=False), project)
    preview = None
    if "preview" in a:
        preview = _outside_project(_output(a, "preview", ".png", [dest], project_guard=False), project)
    doc, info = from_step(project, step, geometry_only=True)
    rep = Report([f"geometry only: {project}, applied step {step}; {_summary(doc)}"])
    for key in ("included", "omitted"):
        counts = ", ".join(f"{kind}: {n}" for kind, n in sorted(info[key].items())) or "none"
        rep.add(f"{key} native operations: {counts}")
    rep.lines.extend(info["notes"])
    return _save_doc(doc, dest, preview, rep)


def cmd_strokes(ctx, args):
    if not args:
        return Report(help_lines([]), next="pixelcanvas help strokes trace")
    verb = args[0].lower()
    if verb not in SPECS:
        raise UsageError(f"unknown strokes action {verb!r}", "pixelcanvas help strokes")
    a = parse(args[1:], SPECS[verb])
    try:
        if verb == "append":
            return _append(a)
        if verb == "from-step":
            return _from_step(a)
        src = _input(a["input"])
        inputs = [src]
        if "mask" in a:
            a["mask"] = _input(a["mask"])
            inputs.append(a["mask"])
        if verb in ("trace", "edit", "split"):
            dest = _output(a, "out", ".json", inputs)
            inputs.append(dest)
        preview = _output(a, "preview", ".png", inputs) if "preview" in a else None
        if verb == "trace":
            limit = _integer(a.get("max-paths", 1000), "max-paths", 1)
            rgb = _image(src)
            if "window-px" in a:
                from .stroke_region import trace_region

                edges = a["window-px"].split(",")
                if len(edges) != 4:
                    raise ValueError("--window-px needs four comma-separated integer source pixels: X0,Y0,X1,Y1")
                box = tuple(_integer(edge, "window-px", 0) for edge in edges)
                doc = trace_region(rgb, box=box, max_paths=limit)
                rep = Report([f"traced {src}, window {box} in source px: {_summary(doc)}"])
                rep.view_note = "full-size placement preview"
                return _save_doc(doc, dest, preview, rep)
            doc = flow.trace_paths(rgb, max_paths=limit)
            rep = Report([f"traced {src}: {_summary(doc)}"])
            return _save_doc(doc, dest, preview, rep, rgb)
        doc = _load_doc(src)
        if verb == "list":
            return _list(src, doc, a, preview)
        if verb == "pick":
            return _pick(src, doc, a)
        if verb in ("edit", "split"):
            edited, rep = _edit(src, doc, a) if verb == "edit" else _split(src, doc, a)
            before = flow.render_paths(doc) if preview is not None else None
            return _save_doc(edited, dest, preview, rep, before, "input drawing")
        ref = _input(a["overlay"]) if "overlay" in a else None
        if ref is not None and "background" in a:
            raise ValueError("choose either --overlay or --background")
        dest = _output(a, "out", ".png", [src, ref] if ref is not None else [src])
        background = a.get("background", "#ffffff")
        rgb = _image(ref) if ref is not None else None
        rep = Report([f"render {src}: {_summary(doc)}"], next=_next("list", src))
        bg = None if background == "transparent" else background
        with _outputs(dest) as files:
            _png(doc, files[0], rep, rgb if ref is not None else bg, rgb, "overlay background")
        rep.view = str(dest)
        return rep
    except (ValueError, OSError, Image.DecompressionBombError) as e:
        raise UsageError(str(e), EXAMPLES[verb]) from e
