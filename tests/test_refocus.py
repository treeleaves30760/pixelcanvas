"""refocus: focus map from a config + person mask, L0 smoothing, box object masks, and the refocus command."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

from pixelcanvas import refocus

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cli_decompose import pic, picture, proj, run, visible  # noqa: F401  (fixtures)

NOCUT = {"box_cut": False}


def _person(W=200, H=200):
    m = np.zeros((H, W), np.float32)
    m[60:200, 80:120] = 1          # a standing figure in the middle, feet at the bottom
    return m


def test_focus_map_levels():
    person = _person()
    f = refocus.focus_map(person, {"faces": [[400, 300, 600, 400]]}, NOCUT)
    v = refocus.DEFAULTS
    assert abs(f[150, 100] - v["body"]) < 0.02                   # person at body
    assert abs(f[5, 5] - v["bg_far"]) < 0.03                     # far corner near bg_far
    assert abs(f[70, 100] - v["face"]) < 0.01                    # face core = 1
    assert f[150, 10] < f[150, 70] < f[150, 100] + 1e-6           # falls off away from the figure


def test_quiet_lowers_background_not_person():
    person = _person()
    base = refocus.focus_map(person, {}, NOCUT)
    q = refocus.focus_map(person, {"quiet": [[0, 250, 1000, 1000]]}, NOCUT)
    assert q[150, 40] < base[150, 40] - 0.03                     # background next to the figure goes down
    assert abs(q[150, 40] - refocus.DEFAULTS["bg_far"]) < 0.03
    assert abs(q[150, 100] - base[150, 100]) < 1e-4              # the figure stays


def test_hot_and_props_lift_their_box():
    person = _person()
    f = refocus.focus_map(person, {"hot": [[0, 0, 200, 200]], "props": [[800, 800, 1000, 1000]]},
                          {"box_cut": False, "prop": 0.8})
    assert abs(f[20, 20] - refocus.DEFAULTS["hot"]) < 0.02
    assert abs(f[180, 180] - 0.8) < 0.02


def test_l0_smooth_flattens_noise_keeps_step():
    rng = np.random.default_rng(0)
    I = np.zeros((40, 60, 3), np.float32)
    I[:, 30:] = 0.8
    noisy = np.clip(I + rng.normal(0, 0.03, I.shape), 0, 1).astype(np.float32)
    S = refocus.l0_smooth(noisy, 0.02)
    assert S[:, 5:25].std() < 0.25 * noisy[:, 5:25].std()          # noise flattened
    assert S[:, 35:55].std() < 0.25 * noisy[:, 35:55].std()
    assert abs(S[:, 5:25].mean() - 0.0) < 0.05 and abs(S[:, 35:55].mean() - 0.8) < 0.05
    step = S[:, 31].mean() - S[:, 28].mean()                       # the edge stays sharp and in place
    assert step > 0.7


def test_box_object_mask_picks_disc():
    H = W = 120
    img = np.full((H, W, 3), 200, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    disc = (xx - 60) ** 2 + (yy - 60) ** 2 < 20 ** 2
    img[disc] = (180, 40, 40)
    info = {}
    m = refocus.box_object_mask(img, (25, 25, 95, 95), info=info)
    assert info["cut"]
    assert m[disc].mean() > 0.95                                   # the disc is in
    assert m[27:33, 27:33].max() == 0                              # the box corners are not
    assert m[:20].max() == 0                                       # nothing outside the box
    flat = np.full((H, W, 3), 128, np.uint8)
    m2 = refocus.box_object_mask(flat, (25, 25, 95, 95))         # nothing to cut: the plain box
    assert m2[25:95, 25:95].min() == 1 and m2.sum() == 70 * 70


def test_render_full_focus_is_the_picture():
    from pixelcanvas import strokes_fit
    img = picture()
    d, _ = strokes_fit.decompose(img, n_levels=3, seed=0)
    out = refocus.render(d, img, np.ones((80, 120), np.float32))
    assert np.abs(np.round(out * 255) - img.astype(int)).max() <= 1


def test_refocus_command(run, pic, tmp_path):  # noqa: F811
    run("decompose")
    H, W = pic.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    mask[(np.mgrid[0:H, 0:W][1] - 40) ** 2 + (np.mgrid[0:H, 0:W][0] - 30) ** 2 < 14 ** 2] = 255
    Image.fromarray(mask).save(tmp_path / "person.png")
    cfg = {"faces": [[250, 250, 420, 500]], "props": [[650, 200, 900, 400]], "quiet": [[650, 700, 950, 950]],
           "params": {"bg_near": 0.55, "bg_far": 0.4}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    step = proj().state["step"]
    out = run("refocus", "config.json", "--mask", "person.png", "--show")
    assert "preview" in out and "VIEW:" in out and proj().state["step"] == step
    before = visible()
    out = run("refocus", "config.json", "--mask", "person.png")
    assert "far background" in out and "VIEW:" in out
    root = proj().root / "strokes"
    for f in ("refocus.json", "person.png", "focus.npy", "source.png"):
        assert (root / f).exists(), f
    after = visible()
    assert np.abs(after - before).max() > 10                       # the background changed
    out = run("refocus", "--show")
    assert "refocus config" in out
    out = run("refocus", "config.json", "--tone", "0", "--show")
    assert "tone 0" in out
    run("refocus", "config.json")                                  # the stored mask
    run("focus", "0,0,300,300", "--level", "1")                    # edits the refocus map
    assert (root / "refocus.json").exists()
    run("focus", "clear")
    assert not (root / "refocus.json").exists()
    run("undo")
    assert (root / "refocus.json").exists()


def test_refocus_needs_a_mask(run, pic, tmp_path):  # noqa: F811
    from pixelcanvas import cli
    run("decompose")
    (tmp_path / "config.json").write_text(json.dumps({"faces": [[250, 250, 420, 500]]}))
    code, text = cli.run(["refocus", "config.json"])
    try:
        import rembg  # noqa: F401
    except Exception:  # noqa: BLE001
        assert code != 0 and "--mask" in text and "EXAMPLE" in text
    (tmp_path / "bad.json").write_text(json.dumps({"face": [[1, 2, 3, 4]]}))
    code, text = cli.run(["refocus", "bad.json", "--figure", "200,100,600,700"])
    assert code != 0 and "unknown key" in text
    out = run("refocus", "config.json", "--figure", "150,100,550,600")
    assert "figure" in out


def test_box_cut_skips_big_boxes():
    H = W = 120
    img = np.full((H, W, 3), 200, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    img[(xx - 20) ** 2 + (yy - 20) ** 2 < 8 ** 2] = (180, 40, 40)
    person = np.zeros((H, W), np.float32)
    person[80:, 50:70] = 1
    log = []
    refocus.focus_map(person, {"props": [[90, 90, 250, 250], [400, 0, 1000, 600]]}, {}, img.astype(np.float32) / 255,
                      log=log)
    assert log[0][2] and not log[1][2]          # the small box is cut to its disc, the big one stays whole


def test_face_core_keeps_small_face_at_one():
    person = _person()
    cfg = {"faces": [[480, 320, 520, 360]]}                       # an 8 px face
    soft = refocus.focus_map(person, cfg, {"box_cut": False, "face_core": False, "sigma": 0.03})
    core = refocus.focus_map(person, cfg, {"box_cut": False, "sigma": 0.03})
    assert soft[68, 100] < 0.99                                   # the map's smoothing pulls a small face down
    assert core[68, 100] == 1.0 and np.all(core >= soft - 1e-6)


def test_tone_match_gaussian_and_edge_aware():
    rng = np.random.default_rng(1)
    orig = rng.uniform(0, 1, (60, 80, 3)).astype(np.float32)
    out = np.zeros_like(orig)
    out[:, 40:] = 0.8                                            # a simplified picture with one shape edge
    f = np.full((60, 80), 0.5, np.float32)
    g = refocus.tone_match(out, orig, f, 12)
    e = refocus.tone_match(out, orig, f, 12, edge=True)
    assert abs(g.mean() - orig.mean()) < abs(out.mean() - orig.mean())   # the tone moves toward the original
    assert np.abs(g - e).max() > 0.01
    hi = np.full((60, 80), 1.0, np.float32)
    assert np.abs(refocus.tone_match(out, orig, hi, 12) - out).max() == 0   # focus >= 0.95: untouched
