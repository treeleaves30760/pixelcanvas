"""Reliability fixes of the hand tools reported by refiner agents: exact view rulers, hairline strokes, outline-only
shapes, a robust pick@, exact regions in over mode, a wand that stops at edges, several --minus regions."""
from __future__ import annotations

import re

import numpy as np
from scipy import ndimage
import pytest
from PIL import Image

from pixelcanvas import cli, coords, manual, view, workflow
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

    def go(*argv):
        code, text = cli.run([str(a) for a in argv])
        assert code == 0, text
        assert "NEXT:" in text, text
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


def save(arr, path):
    Image.fromarray(arr).save(path)
    return path


def u(v, side):
    """pixel -> 0-1000 units"""
    return int(round(v * 1000 / side))


def over_project(run, tmp_path, img):
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return Project.find("pic.pixelcanvas")


# ------------------------------------------------------------------------------------------- 1. look rulers

@pytest.mark.parametrize("box", [(300, 600, 500, 750), (350, 620, 450, 700), (370, 640, 395, 670),
                                 (0, 0, 1000, 1000), (377, 601, 503, 777), (733, 18, 761, 49)])
def test_view_ruler_ticks_sit_on_the_exact_unit_positions(box):
    """A red line at every 10-unit x / y position of the picture: every major ruler tick lies on its line (within one
    view pixel), and minor ticks split a step into whole 1-2-5 units (never 4 or 2.5 units)."""
    W, H = 1536, 1024
    img = np.full((H, W, 3), 255, np.uint8)
    for uu in range(0, 1000, 10):
        img[:, int(uu * W / 1000)] = (255, 0, 0)
        img[int(uu * H / 1000), :] = (0, 0, 255)
    area = coords.pad_box_px(coords.box_to_px(box, W, H), W, H, 0.05, min_side=61)
    out = view.render([view.Panel(img, "T")], area)
    x0, y0, x1, y1 = area
    ix, iy = view.MARGIN + view.RULER_L, view.MARGIN + view.TITLE_H + view.RULER_T
    _, _, s = view._layout(1, x1 - x0, y1 - y0, view.VIEW_SIDE)
    pw, ph = int(np.floor((x1 - x0) * s)), int(np.floor((y1 - y0) * s))
    for axis, lo, hi, side, length in (("x", x0, x1, W, pw), ("y", y0, y1, H, ph)):
        u0, u1 = lo * 1000.0 / side, hi * 1000.0 / side
        step, ticks = view.ruler_ticks(u0, u1, length, 58 if axis == "x" else 34)
        majors = [(uu, pos) for uu, pos, major in ticks if major]
        assert majors, (axis, box)
        for uu, pos, major in ticks:
            assert pos == pytest.approx((uu - u0) * length / (u1 - u0), abs=1e-6)
            if not major:
                minor_step = min(abs(t[0] - uu) for t in ticks if t[0] != uu)
                mant = minor_step / 10 ** np.floor(np.log10(minor_step))
                assert round(mant, 6) in (1.0, 2.0, 5.0), (axis, minor_step)
        # the pixels: the tick drawn in the ruler band is over the marker line in the picture
        for uu, pos in majors:
            if abs(uu - round(uu / 10) * 10) > 1e-6 or (step * length / (u1 - u0)) < 6:
                continue
            if axis == "x":
                col = int(np.floor(ix + pos))
                tick_cols = np.nonzero(out[iy - 4, ix - 1:ix + pw + 1].max(-1) < 80)[0] + ix - 1
                assert np.min(np.abs(tick_cols - col)) <= 1, (box, uu)
                red = np.nonzero(out[iy + ph // 2, ix:ix + pw, 1].astype(int) < 235)[0]
                red = red + ix
                assert red.size and np.min(np.abs(red - (ix + pos))) <= 1.0 + 0.5 * s, (box, uu)
            else:
                row = int(np.floor(iy + pos))
                tick_rows = np.nonzero(out[iy - 1:iy + ph + 1, ix - 4].max(-1) < 80)[0] + iy - 1
                assert np.min(np.abs(tick_rows - row)) <= 1, (box, uu)
                blue = np.nonzero(out[iy:iy + ph, ix + pw // 2, 1].astype(int) < 235)[0]
                blue = blue + iy
                assert blue.size and np.min(np.abs(blue - (iy + pos))) <= 1.0 + 0.5 * s, (box, uu)


def test_minor_ticks_are_round_units():
    """A 20-unit step is split into 5-unit minors (it was 4), a 50-unit step into 10, a 25 into 5."""
    for step, want in ((20, 5), (50, 10), (25, 5), (10, 2), (100, 20), (200, 50)):
        assert view.minor_step(step, ppu=100.0) == want


def test_look_scale_one_shows_the_box_pixel_for_pixel(run, tmp_path):
    img = np.full((200, 300, 3), 200, np.uint8)
    over_project(run, tmp_path, img)
    out = run("look", "400,400,600,600", "--show", "canvas", "--scale", "1")
    path = re.search(r"VIEW: (\S+)", out).group(1)
    v = np.asarray(Image.open(path).convert("RGB"))
    grey = (np.abs(v.astype(int) - 200).max(-1) == 0)
    lab, n = ndimage.label(grey)                       # the canvas patch, not stray antialiased label pixels
    grey = lab == 1 + int(np.argmax(ndimage.sum(grey, lab, range(1, n + 1))))
    rows = np.nonzero(grey.any(1))[0]
    cols = np.nonzero(grey.any(0))[0]
    x0, y0, x1, y1 = coords.pad_box_px(coords.box_to_px((400, 400, 600, 600), 300, 200), 300, 200, 0.05, 24)
    assert cols[-1] - cols[0] + 1 == x1 - x0 and rows[-1] - rows[0] + 1 == y1 - y0      # the padded area at 1:1


# ------------------------------------------------------------------------------------------- 2. hairlines

def test_stroke_hairline_below_one_px_in_over_mode(run, tmp_path):
    img = np.full((160, 200, 3), 230, np.uint8)
    p0 = over_project(run, tmp_path, img)
    out = run("stroke", "100,500 900,520", "--size", "0.3", "--color", "#202020")
    assert "size 0.3" in out
    p = Project.find("pic.pixelcanvas")
    a = p.composite_u8("score").astype(int)
    d = np.abs(a - img).max(-1)
    assert d.max() > 10                       # it left a mark
    assert d.max() < 200                      # a faint antialiased hairline, not a solid line
    assert p0.W == 200


# ------------------------------------------------------------------------------------------- 3. outline-only shapes

@pytest.mark.parametrize("flag", [["--fill", "none"], ["--fill", "no"], ["--fill=false"], ["--no-fill"]])
def test_shape_fill_none_draws_only_the_outline(run, tmp_path, flag):
    img = np.full((200, 200, 3), 230, np.uint8)
    over_project(run, tmp_path, img)
    out = run("shape", "ellipse", "200,200,800,800", "--color", "#202020", "--outline", "2", *flag)
    assert "filled" not in out
    a = Project.find("pic.pixelcanvas").composite_u8("score")
    assert np.abs(a[100, 100].astype(int) - 230).max() < 5          # the centre is untouched
    assert a[100, 38:44].min() < 120                                 # the left edge (x=40 px) has the outline


def test_shape_help_names_the_kinds(run, tmp_path):
    out = run("help", "shape")
    for k in ("ellipse", "rect", "triangle", "line", "poly", "--fill none"):
        assert k in out


# ------------------------------------------------------------------------------------------- 4. robust pick

def test_pick_median_ignores_a_dark_pixel_and_line_art():
    img = np.full((100, 100, 3), (200, 150, 120), np.uint8)
    img[50, 50] = (10, 10, 10)                 # a dark speck right under the point
    img[40:60, 53] = (20, 20, 30)              # and a line-art stroke next to it
    c = manual.robust_pick(img, (50.2, 50.2), radius=4)
    assert np.abs(np.array(c) - (200, 150, 120)).max() <= 2
    # a box median
    img[0:20, 0:20] = (90, 100, 200)
    c = manual.robust_pick(img, box=(0, 0, 20, 20))
    assert np.abs(np.array(c) - (90, 100, 200)).max() <= 2


def test_pick_at_with_radius_and_box_in_commands(run, tmp_path):
    img = np.full((200, 200, 3), (200, 150, 120), np.uint8)
    img[100, 100] = (5, 5, 5)
    img[0:40, 0:40] = (40, 160, 60)
    over_project(run, tmp_path, img)
    out = run("pick", "500,500")
    assert "#c89678" in out                    # (200,150,120), the dark pixel ignored
    out = run("pick", "500,500,20")
    assert "#c89678" in out
    out = run("pick", "0,0,180,180")
    assert "#28a03c" in out
    run("stroke", "100,700 900,700", "--size", "3", "--color", "pick@500,500")
    a = Project.find("pic.pixelcanvas").composite_u8("score")
    assert np.abs(a[140, 100].astype(int) - (200, 150, 120)).max() < 6
    run("stroke", "100,800 900,800", "--size", "3", "--color", "pick@0,0,180,180")
    a = Project.find("pic.pixelcanvas").composite_u8("score")
    assert np.abs(a[160, 100].astype(int) - (40, 160, 60)).max() < 6
    out = run("help", "pick")
    assert "original" in out and "pick@x,y,r" in out


# ------------------------------------------------------------------------------------------- 5. exact regions

def _blob_picture():
    img = np.full((200, 200, 3), 235, np.uint8)
    img[60:140, 60:140] = (40, 50, 90)          # a dark square: an edge to snap to / a silhouette to refine to
    return img


def test_region_box_and_poly_are_exact_in_over_mode(run, tmp_path):
    over_project(run, tmp_path, _blob_picture())
    out = run("region", "add", "b", "--box", "200,200,800,800")
    assert "refined" not in out
    p = Project.find("pic.pixelcanvas")
    assert p.region_mask("b").sum() == 120 * 120
    out = run("region", "add", "q", "--poly", "200,200 800,200 800,800 200,800")
    assert "snapped" not in out
    q = Project.find("pic.pixelcanvas").region_mask("q")
    assert abs(int(q.sum()) - 120 * 120) < 300
    out = run("region", "add", "r", "--box", "200,200,800,800", "--refine")
    assert "refined" in out
    out = run("region", "add", "s", "--poly", "200,200 800,200 800,800 200,800", "--snap")
    assert "snapped" in out


def test_region_help_documents_snap_and_refine(run, tmp_path):
    out = run("help", "region")
    for k in ("--no-snap", "--no-refine", "--snap", "--refine", "--tol", "--minus"):
        assert k in out


# ------------------------------------------------------------------------------------------- 6. wand

def test_wand_stops_at_an_edge_in_over_mode(run, tmp_path):
    img = np.zeros((200, 200, 3), np.uint8)
    img[:, :100] = (40, 50, 90)               # blazer
    img[:, 100:] = (64, 72, 120)              # trousers: a close colour, Delta E 10 (the old tol 12 took both)
    img[:, 99:101] = (15, 15, 25)             # with line art between them, a gap in it
    img[90:110, 99:101] = (52, 61, 105)
    over_project(run, tmp_path, img)
    out = run("region", "add", "jacket", "--wand", "250,500")
    m = Project.find("pic.pixelcanvas").region_mask("jacket")
    assert m[:, :90].mean() > 0.95
    assert m[:, 110:].mean() < 0.02
    assert re.search(r"wand .*\d+(\.\d)?% of the picture", out)


def test_wand_warns_when_it_covers_much_of_the_picture(run, tmp_path):
    img = np.full((200, 200, 3), 120, np.uint8)
    over_project(run, tmp_path, img)
    out = run("region", "add", "ground", "--wand", "500,500")
    assert "WARNING" in out or "warning" in out


# ------------------------------------------------------------------------------------------- 7. several --minus

def test_region_minus_takes_several_regions(run, tmp_path):
    over_project(run, tmp_path, _blob_picture())
    run("region", "add", "a", "--box", "0,0,300,1000")
    run("region", "add", "b", "--box", "700,0,1000,1000")
    run("region", "add", "c", "--box", "0,0,1000,200")
    run("region", "add", "mid", "--box", "0,0,1000,1000", "--minus", "a,b", "--minus", "c")
    m = Project.find("pic.pixelcanvas").region_mask("mid")
    assert m.sum() == (140 - 60) * (200 - 40)
    run("region", "add", "mid2", "--box", "0,0,1000,1000", "--minus", "a", "b", "c")
    m2 = Project.find("pic.pixelcanvas").region_mask("mid2")
    assert np.array_equal(m, m2)
    run("region", "add", "two", "--box", "0,0,100,100", "--plus", "a,b")
    m3 = Project.find("pic.pixelcanvas").region_mask("two")
    assert m3[:, :60].all() and m3[:, 140:].all()
