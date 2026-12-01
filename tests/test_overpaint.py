"""Over-mode repaint commands (overpaint.py, overhand.py, cli_overpaint.py) on synthetic pictures."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, overhand, overpaint, workflow
from pixelcanvas.project import Project


def comp(img, rgb, a):
    return np.clip(img * (1 - a[..., None]) + rgb * a[..., None], 0, 255)


def wall(h=160, w=200, seed=0):
    """A warm wall with fine grain and big dark stains, a dark drawn line across it."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (190, 150, 120), np.float32)
    img += rng.normal(0, 5, (h, w, 1))
    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy, r in ((50, 50, 14), (120, 90, 18), (160, 40, 10)):
        img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] -= 35
    img[118:121, :] = (40, 30, 25)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_flatten_removes_stains_and_keeps_the_line():
    img = wall()
    m = np.zeros(img.shape[:2], bool)
    m[5:155, 5:195] = True
    rgb, a = overpaint.flatten(img, m, values=2, radius=10, amount=1.0)
    out = comp(img.astype(np.float32), rgb, a)
    L0, L1 = img[20:110, 20:180].astype(float).mean(-1), out[20:110, 20:180].mean(-1)
    assert L1.std() < 0.6 * L0.std()
    assert out[119, 40:160].mean() < 90                      # the drawn line stays dark
    assert (a[~m] == 0).all()


def floor_with_shadow(h=160, w=200, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (210, 200, 195), np.float32) + rng.normal(0, 6, (h, w, 1))
    sh = np.zeros((h, w), bool)
    sh[60:100, 30:170] = True
    img[sh] *= np.array([0.45, 0.45, 0.5])
    return np.clip(img, 0, 255).astype(np.uint8), sh


def test_unshadow_lifts_the_shadow_and_keeps_the_grain():
    img, sh = floor_with_shadow()
    m = cv2.dilate(sh.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    rgb, a = overpaint.unshadow(img, m, texture=2.0)
    out = comp(img.astype(np.float32), rgb, a)
    inner = np.zeros_like(sh)
    inner[66:94, 40:160] = True
    lit = img[10:40, 20:180].astype(float)
    assert abs(out[inner].mean() - lit.mean()) < 15
    assert out[inner].mean(-1).std() > 0.5 * lit.mean(-1).std()     # the grain survives


def test_castshadow_darkens_softly_and_fades_from_the_contact():
    img = np.full((100, 100, 3), 200, np.uint8)
    m = np.zeros((100, 100), bool)
    m[40:60, 10:90] = True
    rgb, a = overpaint.castshadow(img, m, strength=0.5, softness=3, fade_from=(10.0, 50.0), fade=0.8)
    out = comp(img.astype(np.float32), rgb, a)
    assert out[50, 15].mean() < 140 and out[50, 85].mean() > out[50, 15].mean() + 30
    assert 0 < a[38, 50] < a[50, 50]                                  # a soft edge
    assert out[50, 15, 2] > out[50, 15, 0]                           # a cool tint


def test_hairmass_merges_thin_strands():
    h, w = 120, 120
    img = np.full((h, w, 3), (120, 60, 70), np.uint8)
    for x in range(4, w, 6):                                          # thin dark strand gaps every 6 px
        img[:, x] = (60, 25, 30)
    img[:, 60:63] = (30, 10, 15)                                      # one strong lock separation
    m = np.zeros((h, w), bool)
    m[10:110, 10:110] = True
    rgb, a = overpaint.hairmass(img, m, merge=3, length=8, keep=0.05)
    out = comp(img.astype(np.float32), rgb, a)
    row, row0 = out[60, 15:52].mean(-1), img[60, 15:52].astype(float).mean(-1)
    assert row.min() - row0.min() > 25                               # the thin gaps close
    assert out[60, 61].mean() < out[60, 30].mean() - 15              # the big separation is kept


def test_folds_calm_paints_small_wedges_and_keeps_the_big_fold():
    img = np.full((160, 160, 3), 90, np.uint8)
    big = np.array([[20, 20], [140, 60], [140, 75], [20, 35]], np.int32)
    cv2.fillPoly(img, [big], (40, 40, 45))
    for cx, cy in ((40, 110), (80, 120), (120, 110), (60, 140)):
        cv2.fillPoly(img, [np.array([[cx, cy], [cx + 12, cy + 4], [cx, cy + 6]], np.int32)], (55, 55, 60))
    m = np.ones((160, 160), bool)
    m[:4] = m[-4:] = m[:, :4] = m[:, -4:] = False
    rgb, a, info = overpaint.calm_folds(img, m, keep=1, scale=12)
    out = comp(img.astype(np.float32), rgb, a)
    assert info["dark"] >= 3 and info["kept"] >= 1
    assert abs(out[112, 44].mean() - 90) < 15                         # a small wedge is gone
    assert out[45, 80].mean() < 60                                    # the big fold stays


def test_hand_frame_thumb_side_follows_the_hand():
    u, t, n = overhand.frame(0, "palm", "r")
    assert t[0] > 0.9                                                 # right palm, fingers up: thumb at the viewer's right
    _, t2, _ = overhand.frame(0, "palm", "l")
    assert t2[0] < -0.9
    _, t3, _ = overhand.frame(0, "back", "r")
    assert t3[0] < -0.9


def test_hand2d_draws_a_hand_in_sampled_colours():
    img = np.full((200, 160, 3), (90, 120, 200), np.uint8)
    cv2.ellipse(img, (80, 110), (35, 50), 0, 0, 360, (240, 195, 170), -1)
    cv2.ellipse(img, (80, 110), (35, 50), 0, 0, 360, (90, 50, 40), 2)
    rgb, a, info = overhand.hand(img, (20, 30, 140, 190), "open", 0, "palm", "r")
    out = comp(img.astype(np.float32), rgb, a)
    assert info["found"] and np.abs(info["skin"] - np.array([240, 195, 170])).max() < 25
    skinish = (np.abs(out - np.array([240, 195, 170])).max(-1) < 40)
    assert skinish[30:190, 20:140].sum() > 1500
    assert (out[30:190, 20:140].mean(-1) < 140).sum() > 150           # drawn lines
    r = overhand.render_hand((160, 120), "open", 0, "palm", "r", (-0.6, -0.8), 2.0)
    l = overhand.render_hand((160, 120), "open", 0, "palm", "l", (-0.6, -0.8), 2.0)
    cr, cl = r["cover"], l["cover"]
    assert np.abs(cr - cl[:, ::-1]).mean() < 0.08                    # the other hand is its mirror image


def test_finger_draws_and_removes_a_digit():
    img = np.full((120, 120, 3), (240, 200, 180), np.uint8)
    cv2.rectangle(img, (0, 0), (119, 30), (60, 90, 60), -1)
    rgb, a, info = overhand.finger(img, [(60, 40), (60, 70), (62, 95)], 14)
    assert a[70, 60] > 0.9 and a[70, 20] == 0
    out = comp(img.astype(np.float32), rgb, a)
    assert out[70, 52:68].mean(-1).min() < 150                       # its side lines
    rgb2, a2, _ = overhand.remove_finger(out.astype(np.uint8), [(60, 40), (60, 95)], 16)
    back = comp(out, rgb2, a2)
    assert np.abs(back[70, 50:70] - np.array([240, 200, 180])).max() < 30


@pytest.fixture
def run(tmp_path, monkeypatch):
    saved_cmds, saved_usage = dict(cli.COMMANDS), dict(cli.USAGE)
    names = ("next_action", "check_gate", "build_todo", "plan_lines", "gate_words")
    saved_wf = {n: getattr(workflow, n) for n in names}
    monkeypatch.chdir(tmp_path)

    def go(*argv):
        code, text = cli.run([str(x) for x in argv])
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


def test_commands_run_in_over_mode_and_undo(run, tmp_path):
    img, _ = floor_with_shadow()
    img[100:150, 60:120] = (235, 190, 165)
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    assert "repaint:" in run("help")
    for name in ("flatten", "unshadow", "castshadow", "hairmass", "folds", "hand2d", "finger"):
        assert "EXAMPLE" in run("help", name)
    run("unshadow", "140,360 860,360 860,640 140,640")
    run("castshadow", '"100,700 400,700 300,900"', "--from", "120,700")
    run("flatten", "0,0,1000,300", "--values", "2")
    run("hairmass", "0,0,500,300")
    run("folds", "0,0,1000,1000", "--calm")
    out = run("hand2d", "280,600,620,960", "--shape", "fist", "--facing", "back", "--angle", "180", "--side", "l")
    assert "colours: skin" in out
    run("finger", '"400,650 420,800"', "--width", "40")
    run("finger", '"400,650 420,800"', "--width", "40", "--remove")
    p = Project.find("pic.pixelcanvas")
    assert not np.array_equal(p.composite_u8("score"), img)
    for _ in range(8):
        run("undo")
    p = Project.find("pic.pixelcanvas")
    assert np.array_equal(p.composite_u8("score"), img)
