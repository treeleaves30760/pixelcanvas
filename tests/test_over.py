"""Over mode: the canvas starts as the picture; repairs (paintout, clone, nudge, straighten) and the drawing tools work
on it; export gives the retouched picture; undo restores it."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, over_ops, workflow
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


def stripes(W=200, H=160):
    """Sky over a light band over a dark ground, a skin-coloured block on the left, a stray blob on the band."""
    a = np.zeros((H, W, 3), np.uint8)
    a[:] = (200, 180, 220)
    a[80:100] = (240, 200, 160)
    a[100:] = (110, 80, 60)
    a[:, :40] = (250, 190, 170)
    clean = a.copy()
    a[84:96, 90:110] = (255, 255, 255)
    return a, clean


def save(arr, path):
    Image.fromarray(arr).save(path)
    return path


def u(v, side):
    """pixel -> 0-1000 units"""
    return int(round(v * 1000 / side))


def test_new_over_starts_as_the_picture_and_exports_it(run, tmp_path):
    img, _ = stripes()
    save(img, tmp_path / "gen.png")
    out = run("new", "pic", "--ref", "gen.png", "--mode", "over")
    assert "mode over" in out
    p = Project.find("pic.pixelcanvas")
    assert p.state["mode"] == "over" and p.scale == 1 and (p.W, p.H) == (200, 160)
    assert np.array_equal(p.composite_u8("score"), img)
    assert all(e["empty"] for e in p.state["layers"] if e["name"] != "paper")
    run("export", "same.png")
    assert np.array_equal(np.asarray(Image.open("same.png").convert("RGB")), img)
    txt = run("look", "200,400,700,700", "--show", "both")
    assert "retouched 0.0%" in txt


def test_paintout_removes_the_blob_and_undo_brings_it_back(run, tmp_path):
    img, clean = stripes()
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    box = f"{u(88, 200)},{u(82, 160)},{u(112, 200)},{u(98, 160)}"
    out = run("paintout", box)
    assert "layer paint" in out
    p = Project.find("pic.pixelcanvas")
    after = p.composite_u8("score")
    err_before = np.abs(img.astype(int) - clean.astype(int))[80:100, 85:115].mean()
    err_after = np.abs(after.astype(int) - clean.astype(int))[80:100, 85:115].mean()
    assert err_after < 0.25 * err_before
    assert np.array_equal(p.layer("paper")[..., :3].round(3), (img / 255.0).astype(np.float32).round(3))
    run("undo")
    p = Project.find("pic.pixelcanvas")
    assert np.array_equal(p.composite_u8("score"), img)


def test_paintout_smooth_and_polygon(run, tmp_path):
    img, clean = stripes()
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    poly = f"{u(88, 200)},{u(82, 160)} {u(112, 200)},{u(82, 160)} {u(112, 200)},{u(98, 160)} {u(88, 200)},{u(98, 160)}"
    run("paintout", poly, "--method", "smooth")
    after = Project.find("pic.pixelcanvas").composite_u8("score")
    assert (after[84:96, 90:110] < 250).all()


def test_clone_box_point_quad_and_keep_dark(run, tmp_path):
    a = np.full((120, 200, 3), 230, np.uint8)
    for x in range(10, 60, 6):
        a[20:80, x] = 30                        # a fence of dark posts on the left
    save(a, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    src = f"{u(8, 200)},{u(20, 120)},{u(60, 200)},{u(80, 120)}"
    run("clone", src, "--to", f"{u(100, 200)},{u(20, 120)}", "--keep", "dark")
    after = Project.find("pic.pixelcanvas").composite_u8("score")
    cols = after[30:70, 100:155].min(axis=(0, 2))
    assert (cols < 120).sum() >= 6                 # the posts arrived
    assert after[30:70, 160:].min() > 200          # nothing beyond the copy
    run("clone", src, "--to", f"{u(60, 200)},{u(85, 120)},{u(190, 200)},{u(118, 120)}", "--flip", "h")
    run("clone", src, "--to", f"{u(150, 200)},{u(10, 120)} {u(195, 200)},{u(20, 120)} {u(195, 200)},{u(60, 120)} "
                              f"{u(150, 200)},{u(50, 120)}")
    after = Project.find("pic.pixelcanvas").composite_u8("score")
    assert after[90:115, 70:185].min() < 120 and after[20:55, 152:193].min() < 120


def test_nudge_moves_a_square_without_a_hole(run, tmp_path):
    a = np.full((160, 160, 3), 200, np.uint8)
    a[60:80, 60:80] = (20, 20, 20)
    save(a, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    run("nudge", f"{u(58, 160)},{u(58, 160)},{u(82, 160)},{u(82, 160)}", "--by", "0,-50")
    after = Project.find("pic.pixelcanvas").composite_u8("score")
    ys = np.nonzero(after[..., 0] < 100)[0]
    assert abs(ys.mean() - (70 - 8)) < 2.5          # 50 units of 160 px = 8 px up
    assert after.min() < 40 and after.max() > 190


def test_straighten_puts_a_wavy_edge_on_the_line():
    H, W = 120, 200
    a = np.zeros((H, W, 3), np.uint8)
    xs = np.arange(W)
    edge = (60 + 4 * np.sin(xs / 12.0)).astype(int)
    for x in range(W):
        a[:edge[x], x] = (220, 220, 230)
        a[edge[x]:, x] = (60, 50, 40)
    rgb, al, info = over_ops.straighten(a, (10, 60), (190, 60), 10)
    out = (a * (1 - al[..., None]) + rgb * al[..., None]).astype(np.uint8)
    rows = [(out[:, x, 0] > 140).sum() for x in range(30, 170)]
    assert info["max_shift"] >= 3
    assert np.std(rows) < 0.8 < np.std([(a[:, x, 0] > 140).sum() for x in range(30, 170)])


def test_drawing_tools_land_on_the_over_canvas(run, tmp_path):
    img, _ = stripes()
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    run("stroke", "300,300 600,320", "--size", "3", "--color", "#202020")
    run("line", "300,700 700,720", "--weight", "1.2")
    run("highlight", "100,100,300,300", "--at", "200,200", "--size", "20")
    p = Project.find("pic.pixelcanvas")
    for name in ("detail", "line"):
        assert not p.layer_entry(name)["empty"], name
    assert p.layer_entry("paint")["empty"]
    run("export", "out.png")
    out = np.asarray(Image.open("out.png").convert("RGB"))
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_over_needs_a_picture(run):
    code, text = cli.run(["new", "pic", "--mode", "over"])
    assert code != 0 and "--ref" in text


def test_paintout_next_to_another_object_takes_no_tint_from_it():
    """A hole on plain sky beside skin: the colour match ignores the skin in the band, the fill stays sky."""
    a = np.zeros((100, 140, 3), np.uint8)
    a[:] = (60, 120, 220)
    a[:, :50] = (240, 180, 160)
    a[40:60, 52:66] = (20, 20, 60)                 # a dark curl on the sky, touching the skin edge
    hole = np.zeros((100, 140), bool)
    hole[38:62, 50:68] = True
    rgb, al, info = over_ops.paintout(a, hole, "patch", 2.0, (70, 20, 130, 90), 1)
    out = (a * (1 - al[..., None]) + rgb * al[..., None])
    sky = out[40:60, 54:66]
    assert np.abs(sky - np.array([60, 120, 220])).max() < 12


def test_a_batch_in_over_mode_reports_no_score_against_the_original(run, tmp_path):
    img, _ = stripes()
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    (tmp_path / "steps.txt").write_text("# a comment\nnudge 400,500,560,620 --by 0,-20\n"
                                        "paintout \"440,520 560,520 560,610 440,610\"\n", encoding="utf-8")
    out = run("do", "@steps.txt")
    assert "worst spots" not in out and "nudge" in out and "paintout" in out


def _wide(W, H):
    yy, xx = np.mgrid[0:H, 0:W]
    a = np.zeros((H, W, 3), np.uint8)
    a[..., 0] = (xx * 255 // W).astype(np.uint8)
    a[..., 1] = (yy * 255 // H).astype(np.uint8)
    a[..., 2] = 120
    return a


def test_over_keeps_the_picture_size_up_to_2048(run, tmp_path):
    from pixelcanvas.project import MAX_SIDE, OVER_MAX_SIDE
    assert OVER_MAX_SIDE >= 2048
    save(_wide(1672, 94), tmp_path / "gen.png")
    out = run("new", "pic", "--ref", "gen.png", "--mode", "over")
    assert "canvas 1672x94" in out and "reduced" not in out
    out = run("export", "final.png")
    assert Image.open("final.png").size == (1672, 94) and "smaller than the original" not in out
    # other modes keep their limit
    p = Project.create(tmp_path / "trace", tmp_path / "gen.png")
    assert max(p.W, p.H) == MAX_SIDE


def test_over_export_says_when_the_picture_was_reduced(run, tmp_path):
    save(_wide(2100, 60), tmp_path / "gen.png")
    out = run("new", "pic", "--ref", "gen.png", "--mode", "over")
    assert "reduced to 2048x59" in out
    out = run("export", "final.png")
    assert Image.open("final.png").size == (2048, 59)
    assert "smaller than the original: the reference was 2100x60" in out and "2048" in out


def test_stage_done_in_over_mode_names_no_todo_list(run, tmp_path):
    img, _ = stripes()
    save(img, tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    run("export", "final.png")
    out = run("stage", "done")
    assert "finished" in out and "todo" not in out.lower()
