"""Over-mode tools: restore (the original back, feathered, part way, from a step), look --show step / --since,
VIEW-SPOT close-ups of every pixel step, help with several names, paintout with several areas and without smears,
export / NEXT after the export, look with several boxes."""
from __future__ import annotations

import re

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, over, over_ops, workflow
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


def gradient(W=200, H=200):
    """A smooth colour field (no flat areas), so every op changes every pixel."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.stack([60 + 120 * x / W, 80 + 100 * y / H, 160 - 60 * x / W], -1)
    return np.clip(a, 0, 255).astype(np.uint8)


def start(run, tmp_path, img):
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return Project.find("pic.pixelcanvas")


def pic(p=None):
    p = Project.find("pic.pixelcanvas")
    return p.composite_u8("score").astype(int)


# ------------------------------------------------------------------------------------------------ restore

def test_restore_box_brings_the_original_back_with_a_soft_seam(run, tmp_path):
    img = gradient()
    start(run, tmp_path, img)
    run("adjust", "all", "--brightness", "-0.3")
    darker = pic()
    assert (img.astype(int) - darker).mean() > 20
    out = run("restore", "250,250,750,750")
    assert "restore" in out and "back in" in out and "VIEW:" in out
    now = pic()
    # well inside the feather: the original
    assert np.abs(now[70:130, 70:130] - img[70:130, 70:130].astype(int)).max() <= 1
    # outside the box: the op stays
    assert np.abs(now[:40] - darker[:40]).max() <= 1
    # the seam is soft: no jump between neighbours across the box edge larger than the op spread over the feather
    row = now[100, 30:110].astype(float)
    assert np.abs(np.diff(row, axis=0)).max() < 12
    # undo gives the darkened picture back
    run("undo")
    assert np.abs(pic() - darker).max() <= 1


def test_restore_amount_half_and_filled_polygon(run, tmp_path):
    img = gradient()
    start(run, tmp_path, img)
    run("adjust", "all", "--brightness", "-0.3")
    darker = pic()
    run("restore", "300,300,700,700", "--amount", "0.5", "--feather", "2")
    now = pic()
    mid = (img[100, 100].astype(int) + darker[100, 100]) / 2.0
    assert np.abs(now[100, 100] - mid).max() <= 2
    run("undo")
    # a polygon is filled (its middle comes back, not only a stroke along the points)
    run("restore", "200,200 800,200 800,800 200,800", "--feather", "2")
    now = pic()
    assert np.abs(now[100, 100] - img[100, 100].astype(int)).max() <= 1
    assert np.abs(now[70:130, 70:130] - img[70:130, 70:130].astype(int)).max() <= 1


def test_restore_step_n_and_bad_steps(run, tmp_path):
    img = gradient()
    start(run, tmp_path, img)
    run("adjust", "all", "--brightness", "-0.2")      # step 1
    after1 = pic()
    run("adjust", "all", "--saturation", "-0.8")      # step 2
    run("restore", "200,200,800,800", "--step", "1", "--feather", "2")
    now = pic()
    assert np.abs(now[100, 100] - after1[100, 100]).max() <= 1
    assert np.abs(over.picture_after(Project.find("pic.pixelcanvas"), 0) * 255 - img).max() < 1
    code, text = cli.run(["restore", "200,200,800,800", "--step", "9"])
    assert code != 0 and "ERROR" in text and "EXAMPLE" in text and "does not exist" in text
    run("undo")
    run("undo")                                        # step 2 undone
    code, text = cli.run(["restore", "200,200,800,800", "--step", "2"])
    assert code != 0 and "was undone" in text


# ------------------------------------------------------------------------------------------------ look

def test_look_show_step_and_since(run, tmp_path):
    img = gradient()
    start(run, tmp_path, img)
    run("adjust", "all", "--brightness", "-0.2")
    run("restore", "400,400,600,600", "--feather", "2")
    out = run("look", "--show", "step")
    assert "step 2" in out and "restore" in out and "VIEW:" in out
    assert re.search(r"changed [\d.]+% of this area", out)
    out = run("look", "--since", "1")
    assert "after step 1" in out
    out = run("look", "--since", "0")
    assert "since the original" in out.lower() or "every step" in out
    out = run("look", "--show", "diff")
    assert "since the original" in out
    code, text = cli.run(["look", "--since", "7"])
    assert code != 0 and "EXAMPLE" in text


def test_look_several_boxes_and_a_polygon(run, tmp_path):
    start(run, tmp_path, gradient())
    out = run("look", "100,100,300,300", "500,200,700,400", "--show", "both")
    assert len(re.findall(r"^VIEW: ", out, re.M)) == 2
    assert len(re.findall(r"^VIEW-REF: ", out, re.M)) == 2
    out = run("look", "100,100 300,120 200,300", "--show", "both")
    assert "polygon" in out and len(re.findall(r"^VIEW: ", out, re.M)) == 1


# ------------------------------------------------------------------------------------------------ VIEW-SPOT

def test_every_over_pixel_step_gets_change_spots(run, tmp_path):
    img = gradient()
    start(run, tmp_path, img)
    run("adjust", "all", "--brightness", "-0.3")
    out = run("restore", "50,50,150,150", "--feather", "2")
    spots = re.findall(r"^VIEW-SPOT: (\S+)   \((.*)\)$", out, re.M)
    assert spots and "largest change 1" in spots[0][1]
    assert re.search(r"^VIEW-SPOT-REF: \S+   \(the reference there\)$", out, re.M)
    assert (tmp_path / spots[0][0]).exists()
    # two separate changes: two spots, the second with its own box
    run("undo")
    run("undo")
    p = Project.find("pic.pixelcanvas")
    b = np.asarray(img, np.uint8)
    a = b.copy()
    a[10:30, 10:30] = 0
    a[160:190, 160:190] = 255
    from pixelcanvas.cli import Ctx, Report
    ctx = Ctx("pic.pixelcanvas")
    ctx._project = p
    rep = Report()
    assert over.change_spots(ctx, rep, b, a, 7) == 2
    assert rep.view_spot and len(rep.spots_extra) == 1
    txt = rep.text()
    assert txt.count("VIEW-SPOT: ") == 2 and txt.count("VIEW-SPOT-REF: ") == 2
    assert over.change_spots(ctx, Report(), b, b, 8) == 0


# ------------------------------------------------------------------------------------------------ help

def test_help_with_several_names_prints_each():
    code, text = cli.run(["help", "erase,restore,mask"])
    assert code == 0
    assert text.startswith("erase")
    assert re.search(r"^restore ", text, re.M)
    assert "mask: no such command" in text
    for args, want in ((["help", "line", "redo"], "line redo"), (["help", "stage", "done"], "stage done")):
        code, text = cli.run(args)
        assert code == 0 and text.startswith(want), text


# ------------------------------------------------------------------------------------------------ paintout

def strip_scene(W=240, H=160):
    """A light strip with dark marks on it, a dark frame line below, wood under that."""
    a = np.zeros((H, W, 3), np.uint8)
    a[:] = (120, 100, 80)                 # wood
    a[40:100, 30:210] = (235, 235, 240)  # strip
    a[100:104, 30:210] = (60, 60, 70)    # frame line
    marks = a.copy()
    for x in range(50, 190, 12):
        marks[84:94, x:x + 6] = (40, 40, 60)
    return marks, a


def test_paintout_of_marks_touching_a_frame_keeps_the_strip_colour(run, tmp_path):
    img, clean = strip_scene()
    start(run, tmp_path, img)
    W, H = 240, 160
    box = f"{round(45 * 1000 / W)},{round(82 * 1000 / H)},{round(195 * 1000 / W)},{round(101 * 1000 / H)}"
    out = run("paintout", box, "--method", "smooth")
    assert "colour step" in out and "at the seam" in out
    now = pic()
    # the strip stays light where the marks were: no grey pulled up from the frame
    assert now[84:96, 50:190].min() > 200
    # the frame line stays dark
    assert now[101:104, 60:180].max() < 100
    sv = float(re.search(r"colour step (\d+)", out).group(1))
    assert sv <= over_ops.SEAM_SHOWS


def test_paintout_several_areas_are_separate_repairs_in_one_step(run, tmp_path):
    img, clean = strip_scene()
    start(run, tmp_path, img)
    W, H = 240, 160

    def bx(x0, y0, x1, y1):
        return f"{round(x0 * 1000 / W)},{round(y0 * 1000 / H)},{round(x1 * 1000 / W)},{round(y1 * 1000 / H)}"
    out = run("paintout", bx(48, 82, 58, 96), bx(144, 82, 154, 96), "--method", "smooth")
    assert "2 areas" in out and "area 1" in out and "area 2" in out
    now = pic()
    assert now[85:93, 50:56].min() > 200 and now[85:93, 146:152].min() > 200
    # the marks between the two areas are not touched (not one joined polygon)
    assert now[85:93, 98:104].max() < 100
    step = Project.find("pic.pixelcanvas").state["step"]
    run("undo")
    assert np.array_equal(pic(), img.astype(int))
    # two quoted polygons: two areas as well
    p1 = f"{round(48 * 1000 / W)},{round(82 * 1000 / H)} {round(58 * 1000 / W)},{round(82 * 1000 / H)} " \
         f"{round(58 * 1000 / W)},{round(96 * 1000 / H)} {round(48 * 1000 / W)},{round(96 * 1000 / H)}"
    p2 = p1.replace(str(round(48 * 1000 / W)), str(round(144 * 1000 / W))).replace(
        str(round(58 * 1000 / W)), str(round(154 * 1000 / W)))
    out = run("paintout", p1, p2, "--method", "smooth")
    assert "2 areas" in out
    now = pic()
    assert now[85:93, 98:104].max() < 100
    assert step >= 1


def test_border_split_leaves_a_thin_frame_out_of_the_fill():
    img, clean = strip_scene()
    hole = np.zeros(img.shape[:2], bool)
    hole[82:101, 45:195] = True
    sp = over_ops.border_split(img, hole, 3)
    assert sp is not None and sp["major"][0] > 80     # the light strip is the surface (Lab L)


# ------------------------------------------------------------------------------------------------ export NEXT

def test_next_after_export_and_after_a_later_change(run, tmp_path):
    start(run, tmp_path, gradient())
    run("adjust", "all", "--brightness", "-0.1")
    out = run("export", "final.png")
    assert "NEXT: pixelcanvas stage done" in out or "NEXT: pixelcanvas look" in out
    run("restore", "100,100,300,300")
    out = run("next")
    assert "changed since the export to final.png" in out
    assert "NEXT: pixelcanvas export final.png" in out
    out = run("export", "final.png")
    assert "changed since the export" not in out
