"""Stroke decomposition in over mode: decompose / focus / show, undo, and pins that keep retouching through a
re-render."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, workflow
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


def picture(W=120, H=80):
    """A gradient sky, a ground, a disc, a dark diagonal line, a speckled patch and a white blob."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.zeros((H, W, 3), np.float32)
    a[..., 0] = 120 + 80 * xx / W
    a[..., 1] = 150 + 60 * yy / H
    a[..., 2] = 220 - 40 * yy / H
    a[50:] = (110, 85, 60)
    a[(xx - 40) ** 2 + (yy - 30) ** 2 < 14 ** 2] = (230, 160, 90)
    a[60:75, 80:110] += rng.normal(0, 18, (15, 30, 1))
    for t in np.linspace(0, 1, 200):
        x, y = int(10 + 100 * t), int(10 + 55 * t)
        a[y:y + 2, x] = (25, 20, 30)
    a[20:28, 95:105] = (255, 255, 255)
    return np.clip(a, 0, 255).astype(np.uint8)


def big_picture(k=4):
    """``picture`` at ``k`` times the size, the speckled patch re-noised per pixel: flat shapes are sized per mille
    of the short side, so at 80 px they are under a pixel and lowering changes next to nothing."""
    a = np.kron(picture().astype(np.float32), np.ones((k, k, 1), np.float32))
    rng = np.random.default_rng(4)
    a[60 * k:75 * k, 80 * k:110 * k] += rng.normal(0, 18, (15 * k, 30 * k, 1))
    return np.clip(a, 0, 255).astype(np.uint8)


def u(v, side):
    return int(round(v * 1000 / side))


@pytest.fixture
def bigpic(run, tmp_path):
    img = big_picture()
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return img


@pytest.fixture
def pic(run, tmp_path):
    img = picture()
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return img


def exported(run, name="out.png"):
    run("export", name)
    return np.asarray(Image.open(name).convert("RGB")).astype(int)


def visible():
    """The picture as export writes it, without an export step (export is undoable)."""
    return Project.find("pic.pixelcanvas").composite_u8("score").astype(int)


def proj():
    return Project.find("pic.pixelcanvas")


def test_decompose_then_export_equals_original(run, pic):
    out = run("decompose")
    assert "strokes per level" in out and "PSNR" in out and "VIEW:" in out
    p = proj()
    for f in ("strokes.npz", "residual.npy"):
        assert (p.root / "strokes" / f).exists()
    assert np.abs(exported(run) - pic.astype(int)).max() <= 1
    run("focus", "all", "--level", "1")
    assert np.abs(exported(run, "o2.png") - pic.astype(int)).max() <= 1


def test_focus_changes_only_outside_kept_area(run, bigpic):
    pic = bigpic
    run("decompose")
    run("focus", "all", "--level", "0")
    low = visible()
    assert np.abs(low - pic.astype(int)).max() > 10         # the picture changed
    out = run("focus", "300,200,700,800", "--level", "1")
    assert "below 0.5" in out
    now = visible()
    # box 300,200,700,800 -> x 144..336, y 64..256 px; well inside: past the feather
    assert np.abs(now[104:216, 184:296] - pic[104:216, 184:296].astype(int)).max() <= 1
    assert np.abs(now[:, :80] - low[:, :80]).max() <= 1


def test_undo_restores_strokes_files(run, pic):
    run("decompose")
    p = proj()
    focus_file = p.root / "strokes" / "focus.npy"
    before = np.load(focus_file) if focus_file.exists() else None
    run("focus", "all", "--level", "0.3")
    assert focus_file.exists()
    run("undo")
    if before is None:
        assert not focus_file.exists()
    else:
        assert np.array_equal(np.load(focus_file), before)
    assert np.abs(visible() - pic.astype(int)).max() <= 1
    run("undo")
    assert not (proj().root / "strokes" / "strokes.npz").exists()


def test_paintout_after_decompose_survives_focus(run, pic):
    run("decompose")
    box = f"{u(93, 120)},{u(18, 80)},{u(107, 120)},{u(30, 80)}"
    run("paintout", box)
    assert (proj().root / "strokes" / "pins.npz").exists()
    painted = visible()
    assert np.abs(painted[20:28, 95:105] - pic[20:28, 95:105].astype(int)).max() > 30   # the blob went
    run("focus", "all", "--level", "0.2")
    now = visible()
    assert np.abs(now[20:28, 95:105] - painted[20:28, 95:105]).max() <= 1
    run("undo")
    run("undo")
    assert not (proj().root / "strokes" / "pins.npz").exists()


def test_redecompose_clears_pins(run, pic):
    run("decompose")
    run("paintout", f"{u(93, 120)},{u(18, 80)},{u(107, 120)},{u(30, 80)}")
    assert (proj().root / "strokes" / "pins.npz").exists()
    out = run("decompose")
    assert "replace" in out and "pin" in out
    assert not (proj().root / "strokes" / "pins.npz").exists()
    painted = visible()
    run("focus", "all", "--level", "1")
    assert np.abs(visible() - painted).max() <= 1


def test_show_writes_view(run, pic):
    run("decompose")
    run("focus", "all", "--level", "0.5")
    p = proj()
    step = p.state["step"]
    for what in (["strokes"], ["level", "1"], ["residual"], ["lines"], ["focus"], ["pins"],
                 ["residual", "200,200,600,600"]):
        out = run("show", *what)
        assert "VIEW:" in out
        view = out.split("VIEW:")[1].split()[0]
        from pathlib import Path
        assert Path(view).exists(), out
    assert proj().state["step"] == step


def test_commands_need_a_decomposition(tmp_path, run, pic):
    code, text = cli.run(["focus", "all", "--level", "0.5"])
    assert code != 0 and "decompose" in text
    code, text = cli.run(["show", "strokes"])
    assert code != 0 and "decompose" in text


def test_focus_reports_class_shares_of_the_lowered_area(run, pic):
    run("decompose")
    out = run("focus", "all", "--level", "0.3")
    line = next(ln for ln in out.splitlines() if ln.startswith("inside the lowered area"))
    assert "smoothly graded area" in line and "flat" in line and "edge area" in line


def test_effects_after_lowering_do_not_freeze_a_spot_raised_to_one(run, bigpic):
    """fx grain on a lowered picture, then focus <spot> --level 1 gives the original back there, grain on top
    (the grain layer is kept as a difference, not as pinned absolute pixels)."""
    run("decompose")
    run("focus", "all", "--level", "0.3")
    run("fx", "grain", "--amount", "0.4")
    grained = visible()
    run("undo")
    low = visible()
    run("redo")
    out = run("focus", "300,200,700,800", "--level", "1")
    now = visible()
    inner = (slice(104, 216), slice(184, 296))
    assert np.abs(now[inner] - grained[inner]).max() > 10, out            # the spot changed
    grain = (grained - low)[inner]
    assert np.abs(now[inner] - bigpic[inner].astype(int) - grain).mean() < 1.5, out  # the original, grain on top
    assert "stair-stepped" not in out, out                                 # grain noise is not a lowering result
    assert np.abs(now[:, :80] - grained[:, :80]).max() <= 1               # outside: untouched


def test_focus_reports_retouches_pinned_inside_the_area(run, bigpic):
    run("decompose")
    run("focus", "all", "--level", "0.3")
    run("paintout", "650,700,950,950")
    out = run("focus", "600,650,1000,1000", "--level", "1")
    assert "px inside the area hold retouches made after decompose" in out, out
    assert "restore" in out.splitlines()[-1], out


def test_tells_words_a_scene_without_assuming_a_figure(run, tmp_path):
    rng = np.random.default_rng(0)
    scene = np.clip(picture().astype(np.float32) + rng.normal(0, 20, (80, 120, 3)), 0, 255).astype(np.uint8)
    Image.fromarray(scene).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    out = run("tells")
    assert "a scene (no plain ground)" in out and "a figure in a scene" not in out, out
    assert "retouch.md section 3" in out.splitlines()[-1], out
