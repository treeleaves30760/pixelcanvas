"""Over mode reliability: one coherent edit layer whatever the order of commands, feathered region edges, paintout
that honours --from, skips edge-laden donors, does not smear outlines and fills large areas with grain; smooth and
adjust work on the picture."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, deai, over_ops, workflow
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


def scene(W=200, H=160):
    """Saturated sky over a band over a ground, a white blob on the sky."""
    a = np.zeros((H, W, 3), np.uint8)
    a[:] = (230, 90, 200)
    a[80:100] = (240, 200, 160)
    a[100:] = (110, 80, 60)
    a[30:44, 90:110] = (255, 255, 255)
    return a


def u(v, side):
    return int(round(v * 1000 / side))


def start(run, tmp_path, img):
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return Project.find("pic.pixelcanvas")


def nonempty(p):
    return sorted(e["name"] for e in p.state["layers"] if not e.get("empty", True))


def test_paintout_then_grade_leaves_no_stale_patch(run, tmp_path):
    """A repair made before a global grade is graded with everything else: the picture equals grade(picture)."""
    img = scene()
    p = start(run, tmp_path, img)
    run("paintout", f"{u(88, 200)},{u(28, 160)},{u(112, 200)},{u(46, 160)}")
    p = Project.find("pic.pixelcanvas")
    before = p.composite("export")
    run("grade", "--amount", "1")
    p = Project.find("pic.pixelcanvas")
    want, _ = deai.grade(before, None, amount=1.0)
    got = p.composite("export")
    assert np.abs(got - want).max() < 1.5 / 255
    assert nonempty(p) == ["paint", "paper"]
    # the original is untouched and still what look compares with
    assert np.array_equal((p.layer("paper")[..., :3] * 255 + 0.5).astype(np.uint8), img)
    assert "retouched" in run("look", "--show", "diff")


def test_drawing_above_is_merged_by_the_next_pixel_command_and_undo_restores_it(run, tmp_path):
    img = scene()
    p = start(run, tmp_path, img)
    run("stroke", "100,700 900,700", "--size", "4", "--color", "#102030")
    p = Project.find("pic.pixelcanvas")
    drawn = [n for n in nonempty(p) if n not in ("paper",)]
    assert drawn and "paint" not in drawn
    before = p.composite("export")
    run("grade", "--amount", "0.8")
    p = Project.find("pic.pixelcanvas")
    want, _ = deai.grade(before, None, amount=0.8)
    assert np.abs(p.composite("export") - want).max() < 1.5 / 255
    assert nonempty(p) == ["paint", "paper"]
    run("undo")
    p = Project.find("pic.pixelcanvas")
    assert nonempty(p) == sorted(drawn + ["paper"])
    assert np.abs(p.composite("export") - before).max() < 1.0 / 255


def test_order_of_commands_does_not_matter_for_coherence(run, tmp_path):
    """grade then paintout, and paintout then grade: both leave one edit layer and a picture with no ungraded
    rectangle (the patch area matches its graded surroundings)."""
    img = scene()
    p = start(run, tmp_path, img)
    run("grade", "--amount", "1")
    run("paintout", f"{u(88, 200)},{u(28, 160)},{u(112, 200)},{u(46, 160)}")
    p = Project.find("pic.pixelcanvas")
    out = p.composite_u8("export").astype(int)
    sky = out[10:20, 20:60].reshape(-1, 3).mean(0)
    patch = out[32:42, 94:106].reshape(-1, 3).mean(0)
    assert np.abs(sky - patch).max() < 8
    assert nonempty(p) == ["paint", "paper"]


def test_region_ops_fade_in_at_the_region_edge(run, tmp_path):
    img = np.full((160, 200, 3), 128, np.uint8)
    start(run, tmp_path, img)
    run("adjust", "250,250,750,750", "--brightness", "0.3")
    p = Project.find("pic.pixelcanvas")
    row = p.composite_u8("export")[80, :, 0].astype(int)
    inside, outside = row[100], row[10]
    assert inside > outside + 30
    ramp = [v for v in row[40:100] if outside + 5 < v < inside - 5]
    assert len(ramp) >= 2                       # a soft edge, not a one-pixel step
    run("undo")
    run("adjust", "250,250,750,750", "--brightness", "0.3", "--feather", "0")
    p = Project.find("pic.pixelcanvas")
    row = p.composite_u8("export")[80, :, 0].astype(int)
    assert len([v for v in row[40:100] if outside + 5 < v < inside - 5]) == 0


def test_adjust_and_smooth_work_in_over_mode_without_layer(run, tmp_path):
    rng = np.random.default_rng(1)
    img = np.clip(150 + rng.normal(0, 18, (160, 200, 3)), 0, 255).astype(np.uint8)
    img[78:81, :] = 20                           # a dark outline across
    start(run, tmp_path, img)
    out = run("smooth", "100,200,900,800", "--amount", "0.8")
    assert "changed 0 px" not in out
    p = Project.find("pic.pixelcanvas")
    res = p.composite_u8("export").astype(int)
    assert res[60:75, 60:140].std() < 0.6 * img[60:75, 60:140].astype(int).std()
    assert res[79, 60:140].mean() < 40            # the outline stays
    out = run("adjust", "100,200,900,800", "--saturation", "-0.5")
    assert "changed" in out


def test_paintout_from_a_same_size_box_beside_the_hole_is_used():
    rng = np.random.default_rng(3)
    a = np.clip(120 + rng.normal(0, 6, (120, 160, 3)), 0, 255).astype(np.uint8)
    a[:, 100:] = (60, 160, 90)                  # a green area right of the hole
    a[50:70, 60:80] = (250, 250, 250)           # the blob
    hole = np.zeros((120, 160), bool)
    hole[50:70, 60:80] = True
    rgb, al, info = over_ops.paintout(a, hole, "patch", 2.0, (82, 48, 104, 72), 1)
    assert info.get("donor") is not None, info
    dx, dy = info["donor"]
    assert 18 <= dx <= 30 and abs(dy) <= 6


def test_paintout_from_too_small_says_why_and_searches_around():
    a = np.full((120, 160, 3), 120, np.uint8)
    a[50:70, 60:80] = 250
    hole = np.zeros((120, 160), bool)
    hole[50:70, 60:80] = True
    rgb, al, info = over_ops.paintout(a, hole, "patch", 2.0, (100, 10, 106, 16), 1)
    assert "cannot hold" in info["from_why"]
    out = a * (1 - al[..., None]) + rgb * al[..., None]
    assert np.abs(out[52:68, 62:78] - 120).max() < 6


def test_paintout_patch_does_not_paste_thin_strands_into_plain_sky():
    a = np.zeros((160, 200, 3), np.uint8)
    a[:] = (60, 120, 220)
    for x in range(120, 190, 6):                 # thin bright strands below-right
        a[100:150, x:x + 1] = (240, 240, 250)
    a[30:60, 90:100] = (240, 240, 250)            # the loop to remove, on plain sky
    hole = np.zeros((160, 200), bool)
    hole[30:60, 90:100] = True
    rgb, al, info = over_ops.paintout(a, hole, "patch", 2.0, None, 2)
    out = a * (1 - al[..., None]) + rgb * al[..., None]
    assert out[28:62, 86:104, 0].max() < 90


def test_paintout_patch_does_not_copy_an_object_onto_a_plain_floor():
    rng = np.random.default_rng(5)
    a = np.clip(180 + rng.normal(0, 5, (160, 200, 3)), 0, 255).astype(np.uint8)
    a[60:100, 20:50] = (30, 25, 25)              # a dark boot on the floor, left of the hole
    a[70:90, 90:110] = (90, 80, 80)              # the shadow to remove
    hole = np.zeros((160, 200), bool)
    hole[70:90, 90:110] = True
    rgb, al, info = over_ops.paintout(a, hole, "patch", 2.0, None, 2)
    out = a * (1 - al[..., None]) + rgb * al[..., None]
    assert out[72:88, 92:108].min() > 140


def test_paintout_smooth_does_not_smear_an_outline_into_the_hole():
    a = np.full((120, 160, 3), 220, np.uint8)
    a[:, 78:81] = 15                             # an outline right next to the hole
    a[40:70, 82:100] = (200, 60, 60)             # the thing to remove
    hole = np.zeros((120, 160), bool)
    hole[40:70, 82:100] = True
    rgb, al, info = over_ops.paintout(a, hole, "smooth", 3.0, None, 2)
    out = a * (1 - al[..., None]) + rgb * al[..., None]
    assert out[45:65, 86:98].min() > 190         # no grey blob
    assert out[45:65, 78:80].max() < 30          # the outline is kept


def test_paintout_texture_fills_a_large_area_with_grain():
    rng = np.random.default_rng(7)
    base = np.linspace(150, 200, 200)[None, :, None]
    a = np.clip(base + rng.normal(0, 8, (160, 200, 3)), 0, 255).astype(np.uint8)
    a[40:120, 50:150] = 60                       # a big cast shadow band
    hole = np.zeros((160, 200), bool)
    hole[40:120, 50:150] = True
    rgb, al, info = over_ops.paintout(a, hole, "texture", 3.0, None, 2)
    out = a * (1 - al[..., None]) + rgb * al[..., None]
    inner = out[55:105, 70:130, 0]
    assert abs(inner.mean() - base[0, 70:130, 0].mean()) < 10
    assert 3.0 < (inner - cv2_blur(inner)).std() < 14


def cv2_blur(x):
    import cv2
    return cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), 3.0)


def test_paintout_reports_the_source_box(run, tmp_path):
    img = scene()
    start(run, tmp_path, img)
    out = run("paintout", f"{u(88, 200)},{u(28, 160)},{u(112, 200)},{u(46, 160)}", "--from", "600,100,800,350")
    assert "copied from" in out and "inside --from" in out
