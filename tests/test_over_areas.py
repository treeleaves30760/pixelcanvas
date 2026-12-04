"""Over-mode areas: every over-mode command that takes an area takes a box, a polygon and a region name (found from
the command table and USAGE, so new commands are covered as they arrive); area edits report their edge seam with a
WARNING naming the worst box; the default fade widens to hide a seam; look prints the box its view shows; hairmass
picks the strongest amount that keeps the hair crisp."""
from __future__ import annotations

import inspect
import re
import shlex

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, coords, over, over_ops, workflow
from pixelcanvas.project import Project


@pytest.fixture
def run(tmp_path, monkeypatch):
    from pixelcanvas import cli_draw
    saved_cmds = dict(cli.COMMANDS)
    saved_usage = dict(cli.USAGE)
    names = ("next_action", "check_gate", "build_todo", "plan_lines", "gate_words")
    saved_wf = {n: getattr(workflow, n) for n in names}
    cli_draw.install()
    monkeypatch.chdir(tmp_path)

    def go(*argv, ok=True):
        code, text = cli.run([str(a) for a in argv])
        if ok:
            assert code == 0, text
        return text
    yield go
    cli.COMMANDS.clear()
    cli.COMMANDS.update(saved_cmds)
    cli.USAGE.clear()
    cli.USAGE.update(saved_usage)
    for n, f in saved_wf.items():
        setattr(workflow, n, f)
    if hasattr(workflow, "_draw_patched"):
        del workflow._draw_patched


def small_picture(W=160, H=120):
    """A figure on a soft ground: a skin blob, a dark hair mass with strands, a line, a gradient sky."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([70 + 90 * y / H, 90 + 80 * y / H, 170 - 40 * x / W], -1)
    hair = ((x - 80) ** 2 / 30 ** 2 + (y - 40) ** 2 / 22 ** 2) < 1
    img[hair] = (90, 60, 40)
    img[hair & ((x.astype(int) % 5) == 0)] = (150, 110, 70)
    face = ((x - 80) ** 2 + (y - 70) ** 2) < 18 ** 2
    img[face] = (235, 195, 170)
    img[100:103, 10:150] = (30, 30, 30)
    return np.clip(img, 0, 255).astype(np.uint8)


def start(run, tmp_path, img):
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return Project.find("pic.pixelcanvas")


# ------------------------------------------------------------------------------- every area command, every area kind

OVER_MARKS = ("bake_step", "_repair_step", "_require_canvas", "over._area", "over.adjust", "over.smooth")
# positionals that are a path, not an area (a line to straighten, a finger's knuckle .. tip)
PATHS = {"straighten", "finger"}
# the help and new wrappers live in the over-mode modules but take no area
NOT_AREA = {"help", "new"}
# commands known to take an area: the enumeration must find each of them (none silently skipped)
KNOWN = {"paintout", "clone", "nudge", "restore", "adjust", "smooth", "flatten", "unshadow", "castshadow", "hairmass",
         "folds", "hand2d", "matte", "reink", "simplify", "cel", "grade", "focus"}
STEP = re.compile(r"^step \d+ ", re.M)
BOX, POLY, REGION = "300,200,700,600", "300,200 700,220 650,600 320,560", "blob"
# several areas in one call: each its own shape (never one polygon through all the points), the report says so
BOXES = ["100,100,250,250", "600,600,800,800"]
POLYS = ["100,100 250,120 180,250", "600,600 800,620 700,800"]


def _is_over_command(fn, depth: int = 0) -> bool:
    """A command whose code reads the over-mode picture (bake_step and friends); a plain cli.py command counts when
    its own body sends over mode to over.py (adjust, smooth). Routing wrappers (cli_draw) are looked through."""
    for cell in (getattr(fn, "__closure__", None) or ()):
        try:
            inner = cell.cell_contents
        except ValueError:
            continue
        if callable(inner) and depth < 3 and _is_over_command(inner, depth + 1):
            return True
    mod = inspect.getmodule(fn)
    if mod is not None and mod.__name__ == "pixelcanvas.cli_draw":
        return False
    if mod is None:
        return False
    if mod is cli:
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            return False
        return "over." in src and "mode" in src
    try:
        src = inspect.getsource(mod)
    except (OSError, TypeError):
        return False
    return any(k in src for k in OVER_MARKS)


def _with_area(usage: str, name: str, area):
    """The USAGE example with its first positional replaced by ``area`` (a token or a list of tokens; put first when
    the example has no positional)."""
    area = [area] if isinstance(area, str) else list(area)
    toks = shlex.split(usage)[2:]
    if toks and not toks[0].startswith("-"):
        return area + toks[1:]
    return area + toks


def test_every_over_area_command_takes_box_polygon_and_region(run, tmp_path):
    start(run, tmp_path, small_picture())
    run("region", "add", REGION, "--box", "300,200,700,600")
    run("decompose", "--levels", "3")          # focus needs a decomposition
    names = sorted(n for n, fn in cli.COMMANDS.items()
                   if n in cli.USAGE and n not in PATHS | NOT_AREA and _is_over_command(fn))
    takes_area, refused = [], {}
    for name in names:
        args = _with_area(cli.USAGE[name], name, BOX)
        code, text = cli.run([name] + args)
        if code != 0:
            refused[name] = text.splitlines()[0] if text else ""
            continue
        takes_area.append(name)
        if STEP.search(text):
            run("undo")
        for area in (POLY, REGION, BOXES, POLYS):
            code, text = cli.run([name] + _with_area(cli.USAGE[name], name, area))
            assert code == 0, f"{name} with {area!r}:\n{text}"
            assert "unknown region" not in text, f"{name} {area!r}: {text}"
            if isinstance(area, list):
                assert "2 areas" in text, f"{name} {area!r}: the report does not say 2 areas:\n{text}"
            if STEP.search(text):
                run("undo")
    missing = KNOWN - set(takes_area)
    assert not missing, f"area commands not found or refusing a box: {sorted(missing)}; refused: " + \
        "; ".join(f"{k}: {v}" for k, v in refused.items() if k in missing)
    # the newer over-mode commands are picked up as they arrive: one whose USAGE starts with an area takes it
    for extra in ("calm", "lights"):
        toks = shlex.split(cli.USAGE.get(extra, "x x"))[2:3]
        if extra in names and toks and len(coords._numbers(toks[0])) >= 4:
            assert extra in takes_area, f"{extra}: {refused.get(extra)}"


def test_several_areas_are_separate_shapes(run, tmp_path):
    import cv2
    start(run, tmp_path, small_picture(200, 200))
    ctx = cli.Ctx("pic.pixelcanvas")
    p = ctx.project

    def fill(poly):
        pts = np.round(np.asarray(coords.points_to_px(coords.parse_points(poly, [], 3, ""), p.W, p.H))).astype(np.int32)
        m = np.zeros((p.H, p.W), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        return m > 0
    # two quoted polygons given as two tokens
    cli.parse(POLYS, cli.Spec("u", ["area*"], {}))       # records the tokens as the shell gave them
    r = over._area(ctx, " ".join(POLYS), "u")
    assert r.label == "2 areas" and len(r.parts) == 2
    assert np.array_equal(r.mask, fill(POLYS[0]) | fill(POLYS[1]))
    # eight bare numbers in one string: two boxes, never a 4-point polygon
    r = over._area(ctx, "100,100,250,250 600,600,800,800", "u")
    assert r.label == "2 areas" and [q.label for q in r.parts] == ["box 100,100,250,250", "box 600,600,800,800"]
    assert r.mask[30, 30] and r.mask[140, 140] and not r.mask[80, 80]
    # a box split by the shell, and unquoted points, stay one area
    cli.parse(["100,", "100,", "250,", "250"], cli.Spec("u", ["area*"], {}))
    assert over._area(ctx, "100, 100, 250, 250", "u").label == "box 100,100,250,250"
    cli.parse(["100,100", "250,120", "180,250"], cli.Spec("u", ["area*"], {}))
    assert over._area(ctx, "100,100 250,120 180,250", "u").label == "polygon of 3 points"
    # a region name and a box together
    run("region", "add", "blob", "--box", "300,200,700,600")
    ctx = cli.Ctx("pic.pixelcanvas")
    cli.parse(["blob", "800,800,900,900"], cli.Spec("u", ["area*"], {}))
    r = over._area(ctx, "blob 800,800,900,900", "u")
    assert r.label == "2 areas" and r.parts[0].name == "blob"


def test_resolve_region_takes_a_polygon(run, tmp_path):
    start(run, tmp_path, small_picture())
    p = Project.find("pic.pixelcanvas")
    r = cli.resolve_region(p, POLY, [])
    assert r.name == "poly" and r.mask.sum() > 0 and r.label == "polygon of 4 points"
    with pytest.raises(coords.UsageError) as e:
        cli.resolve_region(p, "nosuchregion", [])
    assert "a polygon" in str(e.value)


# ------------------------------------------------------------------------------------------------- edge seams

def dark_sky(W=200, H=160):
    """A dark smooth sky (where a contrast change shows as a light patch) over a lit building band."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([20 + 10 * y / H, 30 + 10 * y / H, 80 + 20 * y / H], -1)
    img[110:, :] = (200, 190, 170)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_adjust_box_in_a_smooth_sky_warns_of_its_seam(run, tmp_path):
    start(run, tmp_path, dark_sky())
    out = run("adjust", "300,100,600,500", "--brightness", "0.3", "--feather", "3")
    m = re.search(r"edge seam .*median (\d+), worst (\d+) at (\d+,\d+,\d+,\d+); faded in over 3 px", out)
    assert m, out
    assert int(m.group(2)) > over_ops.SEAM_SHOWS
    box = [int(v) for v in m.group(3).split(",")]
    assert 250 <= box[0] <= 650 and box[1] < 520, box
    assert f"WARNING: the edit shows as a seam at {m.group(3)}" in out
    assert "NEXT: pixelcanvas look" in out and "seam" in out.split("NEXT:")[1]


def test_adjust_along_an_object_edge_has_no_seam_warning(run, tmp_path):
    start(run, tmp_path, dark_sky())
    # the building band exactly: its top edge is the picture's own edge, the other sides the canvas edge
    out = run("adjust", "0,688,1000,1000", "--brightness", "-0.2", "--feather", "2")
    assert "edge seam" in out and "WARNING: the edit shows as a seam" not in out, out


def test_default_feather_widens_to_hide_a_seam(run, tmp_path):
    # a ramp dark -> light: darkening the right half makes a step at its left edge that a wider fade hides (the
    # ramp's own rise across the wider band covers it); the right, top and bottom sides are the canvas edge
    x = np.linspace(0, 255, 200)
    start(run, tmp_path, np.repeat(np.repeat(x[None, :, None], 200, 0), 3, 2).astype(np.uint8))
    out = run("adjust", "500,0,1000,1000", "--brightness", "-0.5")
    m = re.search(r"worst (\d+) at [\d,]+; faded in over (\d+) px \(widened from (\d+) px to hide the seam\)", out)
    assert m and int(m.group(2)) > int(m.group(3)) and int(m.group(1)) <= over_ops.SEAM_SHOWS, out
    assert "WARNING: the edit shows as a seam" not in out
    # an explicit --feather is kept as given
    run("undo")
    out = run("adjust", "500,0,1000,1000", "--brightness", "-0.5", "--feather", "8")
    assert "faded in over 8 px;" in out and "WARNING: the edit shows as a seam" in out, out


def test_edge_seam_measure():
    img = np.full((100, 100, 3), 60, np.uint8)
    mask = np.zeros((100, 100), bool)
    mask[30:70, 30:70] = True
    after = img.copy()
    after[mask] = 110
    s = over_ops.edge_seam(img, after, mask, 0.0, 16)
    assert s["worst"] > 20 and s["box"] is not None
    # an edge the original already has hides the same change
    img2 = img.copy()
    img2[mask] = 200
    after2 = img2.copy()
    after2[mask] = 170
    assert over_ops.edge_seam(img2, after2, mask, 0.0, 16)["worst"] < 1.0


def test_adjust_contrast_pivots_on_the_area(run, tmp_path):
    img = dark_sky()
    start(run, tmp_path, img)
    out = run("adjust", "200,100,800,500", "--contrast", "-0.4", "--feather", "0")
    assert "contrast around the area's median value" in out
    p = Project.find("pic.pixelcanvas")
    now = p.composite_u8("score").astype(int)
    # the dark sky keeps its value (around 0.5 it would turn grey)
    assert abs(now[40, 100].mean() - img[40, 100].astype(int).mean()) <= 3


# ------------------------------------------------------------------------------------------------------ look

def test_look_prints_the_box_its_view_shows(run, tmp_path):
    start(run, tmp_path, small_picture(400, 300))
    out = run("look", "0,0,500,500", "--show", "canvas")
    m = re.search(r"the view shows (\d+,\d+,\d+,\d+) \(asked 0,0,500,500; the margin around it shows its edges\), "
                  r"([\d.]+) screen px per picture px; the rulers are picture 0-1000 coordinates", out)
    assert m, out
    shown = [int(v) for v in m.group(1).split(",")]
    assert shown[0] == 0 and shown[2] > 500 and float(m.group(2)) > 0
    out = run("look", "600,100,700,200", "--scale", "2")
    assert "(asked 600,100,700,200;" in out and "2.00 screen px per picture px" in out
    out = run("look")
    assert "the view shows 0,0,1000,1000," in out


# --------------------------------------------------------------------------------------------------- hairmass

def strands(W=240, H=200):
    """Thin light strands with sharp sun patches on dark hair."""
    rng = np.random.default_rng(3)
    img = np.full((H, W, 3), (70, 45, 30), np.float32)
    for x0 in range(5, W, 4):
        img[:, x0] += 40 + 20 * rng.random()
    img[60:90, 60:140] = (200, 150, 100)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_hairmass_default_takes_a_crisp_amount(run, tmp_path):
    start(run, tmp_path, strands())
    out = run("hairmass", "100,100,900,900")
    if "left the hair as it was" in out:
        assert "no amount of 0.7/0.6/0.5/0.4/0.3 keeps 65%" in out, out
    else:
        m = re.search(r"amount ([\d.]+): the strongest of 0.7/0.6/0.5/0.4/0.3 that keeps 65% of the fine structure",
                      out)
        assert m, out
        assert re.search(r"kept: (\d+)% at amount " + re.escape(m.group(1)) + ", gloss 0 ", out)
        assert int(re.search(r"kept: (\d+)%", out).group(1)) >= 65


def test_hairmass_refusal_names_an_amount_that_works(run, tmp_path, monkeypatch):
    from pixelcanvas import cli_overpaint
    start(run, tmp_path, strands())
    # an explicit amount judged blurred (the guard raised past any measure) while the ladder's 0.3 is fine
    monkeypatch.setattr(cli_overpaint, "HAIR_FINE_KEPT", 1.01)
    monkeypatch.setattr(cli_overpaint, "HAIR_FINE_TARGET", 0.0)
    out = run("hairmass", "100,100,900,900", "--amount", "1")
    assert "left the hair as it was" in out
    assert re.search(r"NEXT: pixelcanvas hairmass 100,100,900,900 --amount 0\.7 --gloss 0 ", out), out


# ----------------------------------------------------------------------------------------- folds, restore, paintout

def shorts(W=200, H=200):
    """White cloth with grey fold wedges, a red trim down one side and skin below the hem."""
    img = np.full((H, W, 3), 240, np.uint8)
    for k in range(6):
        x = 30 + 25 * k
        img[40:120, x:x + 4] = (190, 190, 200)
    img[:, 150:160] = (200, 30, 40)
    img[150:, :] = (230, 180, 150)
    return img


def test_folds_stay_inside_one_material(run, tmp_path):
    from pixelcanvas import overpaint
    img = shorts()
    m = np.zeros(img.shape[:2], bool)
    m[20:190, 10:190] = True
    rgb, al, info = overpaint.calm_folds(img, m, 1, 1.0, 12.0, 3.0, 3.0)
    out = (img * (1 - al[..., None]) + rgb * al[..., None])
    assert info["dark"] > 0 and info["cloth"] > 0.5
    # the trim and the skin are neither painted nor smeared into the cloth
    assert np.abs(out[:, 150:160] - img[:, 150:160]).max() < 1
    assert np.abs(out[150:] - img[150:]).max() < 1
    cloth = out[40:150, 20:145]
    assert (np.abs(cloth[..., 0] - cloth[..., 2]) < 15).all()        # no red or skin tint on the white cloth
    # an area mostly of other colours is left as it was
    bands = np.zeros((100, 100, 3), np.uint8)
    for k, col in enumerate(((240, 240, 240), (200, 30, 40), (230, 180, 150), (40, 60, 160))):
        bands[:, 25 * k:25 * k + 25] = col
    _, al2, info2 = overpaint.calm_folds(bands, np.ones((100, 100), bool), 1, 1.0, 12.0, 3.0, 3.0)
    assert info2.get("refused") and not al2.any()


def test_restore_keeps_the_cleaned_ground(run, tmp_path, monkeypatch):
    img = np.full((120, 160, 3), 250, np.uint8)
    img[30:90, 50:110] = (80, 60, 140)
    start(run, tmp_path, img)
    run("adjust", "0,0,1000,1000", "--brightness", "-0.2")
    # no cel step in the history: the hook is a no-op even with a ground clean function set
    monkeypatch.setattr(over, "GROUND_CLEAN", lambda rgb, mask: np.where(mask[..., None], 1.0, rgb))
    out = run("restore", "0,0,300,300", "--feather", "0")
    assert "plain ground kept clean" not in out
    p = Project.find("pic.pixelcanvas")
    assert abs(int(p.composite_u8("score")[10, 10, 0]) - 250) <= 1
    run("undo")
    monkeypatch.setattr(over, "ground_cleaned", lambda p: 1)
    out = run("restore", "0,0,300,300", "--feather", "0")
    assert "the plain ground kept clean as step 1 (cel) left it" in out
    assert int(Project.find("pic.pixelcanvas").composite_u8("score")[10, 10, 0]) == 255


def test_paintout_picks_smooth_for_a_thin_mark(run, tmp_path):
    img = np.full((200, 200, 3), (235, 200, 180), np.uint8)
    img[90:104, 40:160] = (40, 25, 20)            # a closed-eye bar
    img[95:99, 90:106] = (240, 240, 240)          # its highlight
    start(run, tmp_path, img)
    out = run("paintout", "445,470,535,500", "--grow", "1", "--feather", "1")
    assert "method smooth: a thin mark" in out and "(smooth)" in out.splitlines()[0]
    now = Project.find("pic.pixelcanvas").composite_u8("score")
    assert now[96:98, 92:104].max() < 120             # the highlight is gone, the bar dark
    run("undo")
    out = run("paintout", "200,200,600,600")
    assert "method smooth" not in out
    assert over_ops.pick_method(np.pad(np.ones((5, 30), bool), 20), 2) == "smooth"
    assert over_ops.pick_method(np.pad(np.ones((40, 40), bool), 20), 2) == "patch"
