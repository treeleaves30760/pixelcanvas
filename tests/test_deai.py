"""Rendering-style retouching (deai.py, cli_deai.py) on synthetic pictures."""
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import deai
from pixelcanvas.project import Project

from .finish_helpers import cwd_module, ok, run  # noqa: F401


def _lab(img):
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2Lab)


def airbrushed_leg(h=240, w=240, seed=0):
    """A smooth radial-gradient skin disc (airbrush) with a dark outline, on a noisy textured wall."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (0.62, 0.58, 0.55), np.float32)
    img += rng.normal(0, 0.06, (h, w, 1)).astype(np.float32)          # textured wall
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - 120, yy - 120)
    disc = d < 70
    shade = np.clip(1.0 - (xx - 60) / 140.0, 0, 1)                      # lit on the left, a smooth fall-off
    skin = np.stack([0.98 - 0.25 * (1 - shade), 0.80 - 0.28 * (1 - shade), 0.68 - 0.25 * (1 - shade)], -1)
    img[disc] = skin[disc]
    ring = (d >= 70) & (d < 72.5)
    img[ring] = (0.25, 0.15, 0.12)
    return np.clip(img, 0, 1), disc


def test_cel_turns_an_airbrushed_area_into_few_flat_tones():
    img, disc = airbrushed_leg()
    out, notes = deai.cel(img, tiers=2, min_frac=0.001, max_frac=0.5)
    core = cv2.erode(disc.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    before = np.unique(np.round(img[core] * 255).astype(int), axis=0)
    after = np.unique(np.round(out[core] * 255).astype(int), axis=0)
    assert len(before) > 50
    # two flat value tiers (plus the anti-aliased tier edge); the hue may keep its small variations
    Lc = np.round(_lab(out)[..., 0][core]).astype(int)
    vals, counts = np.unique(Lc, return_counts=True)
    top = vals[np.argsort(counts)[-2:]]
    near = np.min(np.abs(Lc[:, None] - top[None, :]), 1) <= 1
    assert near.mean() > 0.85
    assert abs(int(top[0]) - int(top[1])) > 5
    assert len(after) < len(before)
    sh = _lab(out)[core][np.abs(Lc - top.min()) <= 1]
    assert np.hypot(sh[:, 1], sh[:, 2]).mean() > 8          # a coloured shadow, not grey
    # the textured wall keeps its pixels
    wall = ~cv2.dilate(disc.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    assert np.abs(out[wall] - img[wall]).max() < 1e-4
    assert "cel" in notes[0]


def test_cel_stays_in_its_region():
    img, disc = airbrushed_leg()
    m = np.zeros(disc.shape, bool)
    m[:, :60] = True
    out, _ = deai.cel(img, m, min_frac=0.001, max_frac=0.5)
    assert np.abs(out[:, 70:] - img[:, 70:]).max() < 1e-4


def test_simplify_removes_specks_and_keeps_big_edges():
    h, w = 200, 200
    img = np.full((h, w, 3), 0.7, np.float32)
    img[:, 100:] = (0.3, 0.35, 0.6)
    rng = np.random.default_rng(1)
    for _ in range(60):                                                   # small dark specks: grime
        y, x = rng.integers(5, h - 5), rng.integers(5, 95)
        img[y:y + 3, x:x + 3] = 0.35
    out, notes = deai.simplify(img, amount=0.8)
    assert out[:, :90].std() < 0.4 * img[:, :90].std()
    # the big edge stays sharp
    step = out[100, 104] - out[100, 96]
    assert np.abs(step).max() > 0.3
    assert "simplify" in notes[0]


def test_simplify_focus_keeps_detail_near_the_focal_point():
    w = deai.focus_weight((100, 100), (0.2, 0.2))
    assert w[20, 20] < 0.4 and w[95, 95] > 0.95


def test_reink_draws_a_coloured_line_on_an_object_edge_not_on_shading():
    h, w = 200, 200
    img = np.full((h, w, 3), (0.85, 0.85, 0.9), np.float32)
    cv2.rectangle(img, (60, 40), (140, 160), (0.85, 0.25, 0.2), -1)      # a red object on a pale ground
    out, notes = deai.reink(img)
    edge = out[100, 57:63]
    lab_e = _lab(edge[None])[0]
    assert lab_e[:, 0].min() < _lab(img[100:101, 57:63])[0][:, 0].min() - 5
    # coloured, not black
    k = int(np.argmin(lab_e[:, 0]))
    assert np.hypot(lab_e[k, 1], lab_e[k, 2]) > 10
    # the flat insides stay as they are
    assert np.abs(out[100, 100] - img[100, 100]).max() < 1e-3
    assert np.abs(out[10, 10] - img[10, 10]).max() < 1e-3


def test_grade_calms_a_big_saturated_field_more_than_a_small_accent():
    img = np.zeros((200, 200, 3), np.float32)
    img[:] = (0.95, 0.3, 0.6)                                             # a big magenta sky
    img[90:100, 90:100] = (0.1, 0.4, 0.95)                               # a small blue accent
    out, notes = deai.grade(img, amount=0.8)
    C = lambda a: np.hypot(*_lab(a)[..., 1:].transpose(2, 0, 1))         # noqa: E731
    big = C(out)[20, 20] / C(img)[20, 20]
    acc = C(out)[95, 95] / C(img)[95, 95]
    assert big < 0.92
    assert acc > big
    assert "grade" in notes[0]


def test_matte_flattens_a_glossy_highlight():
    img = np.full((120, 120, 3), (0.35, 0.2, 0.12), np.float32)          # brown leather
    img[55:60, 40:80] = (0.95, 0.9, 0.85)                                # a specular streak
    out, _ = deai.matte(img, amount=1.0)
    L = lambda a: _lab(a)[..., 0]                                          # noqa: E731
    assert L(out)[57, 60] < L(img)[57, 60] - 15
    assert np.abs(out[10, 10] - img[10, 10]).max() < 1e-3


def test_recipe_parses_boxes_and_options():
    name, box, kw = deai.parse_op("simplify 0,0,500,500 --amount 0.4 --focus 300,200")
    assert name == "simplify" and box == (0.0, 0.0, 500.0, 500.0)
    assert kw == {"amount": 0.4, "focus": (0.3, 0.2)}
    assert deai.parse_op("cel --tiers 3")[2] == {"tiers": 3}
    r = deai.recipe_for((100, 0, 600, 1000), (0.4, 0.2))
    assert "cel 100,0,600,1000" in r and "--focus 400,200" in r and "simplify 100,0,600,1000 --outside" in r
    img, _ = airbrushed_leg(120, 120)
    out, _ = deai.run_recipe(img, "simplify 0,0,500,1000 --outside --amount 1")
    assert np.abs(out[:, :55] - img[:, :55]).max() < 1e-6 and np.abs(out[:, 70:] - img[:, 70:]).max() > 0.01
    img, _ = airbrushed_leg(120, 120)
    out, notes = deai.run_recipe(img, "grade --amount 0.5; matte 0,0,500,1000")
    assert len(notes) == 2 and out.shape == img.shape


def test_standalone_entry(tmp_path):
    img, _ = airbrushed_leg(120, 120)
    Image.fromarray((img * 255).astype(np.uint8)).save(tmp_path / "in.png")
    assert deai.main([str(tmp_path / "in.png"), str(tmp_path / "out.png"), "--ops", "grade; cel"]) == 0
    assert Image.open(tmp_path / "out.png").size == (120, 120)


@pytest.mark.usefixtures("cwd_module")
def test_cli_commands_paint_onto_the_canvas_layer_and_undo(tmp_path):
    os.chdir(tmp_path)
    img, _ = airbrushed_leg(160, 160)
    u8 = (img * 255).astype(np.uint8)
    Image.fromarray(u8).save("ref.png")
    ok("new", "pic", "--ref", "ref.png")
    p = Project.find("pic.pixelcanvas")
    pic = np.asarray(Image.fromarray(u8).convert("RGBA").resize((p.W, p.H)), np.float32) / 255
    p.save_layer("paint", pic)
    code, out = run("cel", "100,100,900,900", "--tiers", "3", "--force")
    assert code == 0, out
    assert "cel:" in out and "NEXT:" in out, out
    print(out)
    p = Project.find("pic.pixelcanvas")
    assert np.abs(p.layer("paint")[..., :3] - pic[..., :3]).max() > 0.02
    for cmd in (["grade", "--amount", "0.5"], ["simplify", "--focus", "500,500", "--keep", "300,300,700,700"], ["reink", "100,100,900,900"],
                ["matte"], ["deai", "--figure", "100,100,900,900", "--focus", "500,500"]):
        code, out = run(*cmd)
        assert code == 0, out
    code, out = run("help")
    assert "retouch:" in out
    ok("undo", "6")
    p = Project.find("pic.pixelcanvas")
    assert np.abs(p.layer("paint")[..., :3] - pic[..., :3]).max() < 2 / 255
