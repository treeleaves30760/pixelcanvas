"""calm (calm.py, cli_calm.py): fine speckle goes, seams stay exact at their width, smooth shading is untouched."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import calm, cli, rebuild
from pixelcanvas.project import Project


def panel(h=240, w=240, seed=0):
    """A smooth light gradient (armour plate), two dark seam lines, fine speckle on the left 150 px; the right part
    is the bare gradient."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 0.62 + 0.2 * xx / w + 0.05 * yy / h
    img = np.stack([g, g * 0.97, g * 0.94], -1)
    speck = np.zeros((h, w), bool)
    speck[:, :150] = True
    img[speck] += rng.normal(0, 0.025, (int(speck.sum()), 1)).astype(np.float32)
    img[190:] *= 0.6                                       # a lower plate in shadow: a step edge
    img[:, 70:72] = (0.18, 0.16, 0.15)                     # a vertical seam
    img[118:120, :] = (0.18, 0.16, 0.15)                   # a horizontal seam
    return np.clip(img, 0, 1).astype(np.float32), speck


def seams(h=240, w=240):
    m = np.zeros((h, w), bool)
    m[:, 70:72] = True
    m[118:120, :] = True
    return m


def test_speckle_goes_seams_stay_exact_and_the_gradient_is_untouched():
    img, speck = panel()
    out, notes = calm.calm(img, amount=0.4)
    s = seams()
    near = np.zeros_like(s)
    near[:, 66:76] = True
    near[114:124, :] = True
    near[186:194, :] = True
    weak = speck & ~near
    before, after = calm.fine_energy(img, weak), calm.fine_energy(out, weak)
    assert after < 0.5 * before, (before, after)
    assert np.array_equal(out[s], img[s])                  # the seams: the original pixels
    ew_b, ew_a = rebuild.edge_width(img), rebuild.edge_width(out)
    assert np.isfinite(ew_b) and ew_a <= ew_b + 0.05, (ew_b, ew_a)
    bare = np.zeros_like(s)
    bare[:, 160:] = True
    bare &= ~near
    assert np.abs(out[bare] - img[bare]).max() <= 1.0 / 255     # smooth shading stays as it is
    assert "calm" in notes[0]
    assert rebuild.new_hard_edges(img, out)["share"] == 0.0


def test_amount_zero_changes_nothing_and_keep_is_exact():
    img, _ = panel()
    out, _ = calm.calm(img, amount=0.0)
    assert np.array_equal(out, img)
    keep = np.zeros(img.shape[:2], bool)
    keep[20:100, 10:60] = True
    out, _ = calm.calm(img, amount=0.6, keep=keep)
    assert np.array_equal(out[keep], img[keep])
    assert not np.array_equal(out[~keep], img[~keep])


def test_mask_limits_the_change():
    img, _ = panel()
    m = np.zeros(img.shape[:2], bool)
    m[130:230, 10:60] = True
    out, _ = calm.calm(img, mask=m, amount=0.5)
    assert np.array_equal(out[~m], img[~m])
    assert calm.fine_energy(out, m) < 0.6 * calm.fine_energy(img, m)


# ------------------------------------------------------------------------------------------------ the command

@pytest.fixture
def go(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run(*argv, ok=True):
        code, text = cli.run([str(a) for a in argv])
        if ok:
            assert code == 0, text
        assert "NEXT:" in text, text
        return text
    img, _ = panel()
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")
    return run


def current():
    return Project.find("pic.pixelcanvas").composite_u8("score").astype(int)


def test_command_reports_numbers_and_undo_restores(go):
    orig = current()
    out = go("calm", "0,0,600,1000")
    for words in ("fine detail", "strong edges", "edge width", "new hard edges", "VIEW-SPOT", "NEXT: pixelcanvas look"):
        assert words in out, out
    after = current()
    assert np.abs(after - orig).max() > 0
    assert np.abs(after[:, 640 * 240 // 1000:] - orig[:, 640 * 240 // 1000:]).max() == 0     # outside the box
    go("undo")
    assert np.abs(current() - orig).max() == 0


def test_command_takes_a_polygon_a_region_and_the_whole_picture(go):
    go("calm", "20,20 600,20 600,900 20,900")
    go("undo")
    go("region", "add", "plate", "--box", "0,500,600,1000")
    out = go("calm", "plate", "--amount", "0.5", "--keep", "0,500,200,700", "--focus", "100,600")
    assert "amount 0.5" in out
    go("undo")
    out = go("calm")
    assert "fine detail" in out


def test_command_warns_when_almost_nothing_changed(go):
    out = go("calm", "700,0,1000,1000", "--amount", "0.05")
    assert "WARNING" in out and "almost nothing changed" in out, out


def test_bad_input_prints_an_error_and_an_example(go):
    out = go("calm", "0,0,600,1000", "--amount", "lots", ok=False)
    assert "ERROR" in out and "EXAMPLE: pixelcanvas calm" in out, out
    out = go("calm", "nowhere", ok=False)
    assert "ERROR" in out and "EXAMPLE:" in out, out


def test_calm_needs_over_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    img, _ = panel()
    Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(tmp_path / "gen.png")
    code, _ = cli.run(["new", "pic", "--ref", "gen.png"])
    assert code == 0
    code, text = cli.run(["calm", "0,0,500,500"])
    assert code != 0 and "ERROR" in text and "--mode over" in text, text


def test_plain_ground_stays_exact_and_no_halo_at_the_silhouette():
    """A figure on a white ground: calm over the whole picture never writes on the ground (exact pixels), the
    outline stays exact, the speckle inside goes."""
    rng = np.random.default_rng(3)
    h = w = 240
    img = np.ones((h, w, 3), np.float32)
    img += rng.integers(-1, 1, (h, w, 1)).astype(np.float32) / 255      # a ground off-white by a level
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - 120, yy - 120)
    body = d < 80
    img[body] = (0.75, 0.55, 0.6)
    img[body] += rng.normal(0, 0.025, (int(body.sum()), 1)).astype(np.float32)
    line = (d >= 80) & (d < 83)
    img[line] = (0.2, 0.12, 0.15)
    img = np.clip(img, 0, 1)
    out, _ = calm.calm(img, amount=0.5)
    ground = d >= 83
    assert np.array_equal(out[ground], img[ground])
    assert np.array_equal(out[line], img[line])
    inner = d < 74
    assert calm.fine_energy(out, inner) < 0.5 * calm.fine_energy(img, inner)


def test_small_lights_stay_exact():
    """A catchlight / a specular dot on a speckled surface: calm thins the speckle around it and keeps the dot."""
    img, speck = panel()
    yy, xx = np.mgrid[0:240, 0:240]
    dots = np.zeros((240, 240), bool)
    for cx, cy in ((30, 40), (110, 160), (40, 215)):
        dots |= np.hypot(xx - cx, yy - cy) <= 2.5
    img[dots] = 1.0
    out, _ = calm.calm(img, amount=0.5)
    assert np.array_equal(out[dots], img[dots])
    weak = speck.copy()
    weak[:, 66:76] = weak[114:124, :] = weak[186:194, :] = False
    for cx, cy in ((30, 40), (110, 160), (40, 215)):
        weak &= np.hypot(xx - cx, yy - cy) > 10
    assert calm.fine_energy(out, weak) < 0.5 * calm.fine_energy(img, weak)
