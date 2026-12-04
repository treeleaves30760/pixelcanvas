"""refocus: focus map from a config + person mask, L0 smoothing, box object masks, and the refocus command."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

from pixelcanvas import refocus

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cli_decompose import bigpic, pic, picture, proj, run, visible  # noqa: F401  (fixtures)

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


def test_refocus_command(run, bigpic, tmp_path):  # noqa: F811
    pic = bigpic
    run("decompose")
    H, W = pic.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    mask[(np.mgrid[0:H, 0:W][1] - 160) ** 2 + (np.mgrid[0:H, 0:W][0] - 120) ** 2 < 56 ** 2] = 255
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
    patch = np.abs(after - before)[240:300, 320:440].max(-1)        # the speckled patch in the quiet box
    assert patch.max() > 10 and (patch > 3).mean() > 0.2            # was calmed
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


def _write_cfg(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"faces": [[250, 250, 420, 500]],
                                                      "params": {"bg_near": 0.55, "bg_far": 0.4}}))


def test_show_stores_the_mask_and_its_next_runs(run, pic, tmp_path):  # noqa: F811
    run("decompose")
    _write_cfg(tmp_path)
    person = proj().root / "strokes" / "person.png"
    step = proj().state["step"]
    out = run("refocus", "config.json", "--figure", "150,100,550,600", "--show")
    assert proj().state["step"] == step and person.exists()                      # a preview: no step, mask kept
    nxt = [ln for ln in out.splitlines() if ln.startswith("NEXT:")][0]
    assert "pixelcanvas refocus config.json" in nxt and "--mask" not in nxt
    out = run("refocus", "config.json")                                           # what NEXT said
    assert "the stored person mask" in out


def test_undo_of_a_refocus_keeps_the_mask(run, pic, tmp_path):  # noqa: F811
    run("decompose")
    _write_cfg(tmp_path)
    person = proj().root / "strokes" / "person.png"
    run("refocus", "config.json", "--figure", "150,100,550,600")
    before = np.asarray(Image.open(person))
    run("undo")
    assert not (proj().root / "strokes" / "refocus.json").exists()               # the render is undone
    assert np.array_equal(np.asarray(Image.open(person)), before)                 # the figure stays
    out = run("refocus", "config.json")
    assert "the stored person mask" in out
    run("undo")
    run("redo")
    assert np.array_equal(np.asarray(Image.open(person)), before)


def test_figure_polygon_is_the_soft_edged_mask(run, pic, tmp_path):  # noqa: F811
    from pixelcanvas import cli_decompose
    run("decompose")
    _write_cfg(tmp_path)
    H, W = pic.shape[:2]
    poly = "200,150 600,150 600,900 200,900"
    out = run("refocus", "config.json", "--figure", poly, "--show")
    assert "figure polygon of 4 points" in out
    m = np.asarray(Image.open(proj().root / "strokes" / "person.png"), np.float32) / 255
    assert m.shape == (H, W)
    assert m[H // 2, W * 4 // 10] > 0.99 and m[H // 2, W * 9 // 10] < 0.01 and m[H // 2, W // 20] < 0.01
    edge = m[H // 2, int(0.15 * W):int(0.25 * W)]
    assert ((edge > 0.05) & (edge < 0.95)).any()                                  # a soft edge, not a cut
    mm = cli_decompose.figure_polygon_mask(poly, 1000, 1000, None, "x")
    assert abs(float((mm > 0.5).mean()) - 0.4 * 0.75) < 0.01
    code, text = __import__("pixelcanvas.cli", fromlist=["run"]).run(
        ["refocus", "config.json", "--figure", "200,150 600,150 600"])
    assert code != 0 and "EXAMPLE" in text


def test_focus_view_tint_contrasts_with_the_picture():
    H = W = 64
    blue = np.zeros((H, W, 3), np.float32)
    blue[...] = (0.2, 0.25, 0.9)
    name, _ = refocus.tint_against(blue)
    assert name != "blue"
    orange = np.zeros((H, W, 3), np.float32)
    orange[...] = (0.95, 0.55, 0.1)
    assert refocus.tint_against(orange)[0] != "orange"
    grey = np.full((H, W, 3), 0.5, np.float32)
    assert refocus.tint_against(grey)[0] == "blue"
    f = np.ones((H, W), np.float32)
    f[:, : W // 2] = 0.5
    out, name = refocus.focus_overlay(blue, f)
    col = out[H // 2]
    assert (col.max(-1) >= 0.999).any() and (col.max(-1) <= 0.001).any()        # the border line: white + black
    assert np.abs(out[H // 2, W - 5] - blue[0, 0]).max() < 1e-5                   # focus 1 untouched
    assert np.abs(out[H // 2, 3] - blue[0, 0]).max() > 0.1                        # low focus tinted


def test_render_near_full_focus_is_the_picture():
    """A level close to 1 (a figure at body 0.85) looks like the original: no shapes painted on skin."""
    from pixelcanvas import strokes_fit
    img = picture()
    d, _ = strokes_fit.decompose(img, n_levels=3, seed=0)
    for lv in (0.85, 0.9):
        out = refocus.render(d, img, np.full((80, 120), lv, np.float32))
        diff = np.abs(np.round(out * 255) - img.astype(int))
        assert diff.max() <= 3 and diff.mean() < 0.2


def test_structure_lines_never_add_a_mark_the_original_lacks():
    src = np.full((40, 40, 3), 0.8, np.float32)
    src[19:21] = 0.2                                     # a thin dark wire
    lr = np.full((40, 40, 3), 0.2, np.float32)           # the decomposition's line, drawn too wide and dark
    ag = refocus.line_agreement(lr, src)
    assert ag[20, 20] == 1.0                             # on the wire: drawn
    assert ag[10, 20] == 0.0                             # beside it, over the light ground: not drawn


def test_light_source_survives_lowering():
    rng = np.random.default_rng(0)
    H = W = 300
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), np.float32)
    img[...] = (0.85, 0.55, 0.45)
    img += rng.normal(0, 0.03, (H, W, 1)).astype(np.float32)
    sun = (xx - 200) ** 2 + (yy - 120) ** 2 < 7 ** 2
    img[sun] = (1.0, 0.98, 0.9)
    img = np.clip(img, 0, 1)
    m = refocus.light_sources(img)
    assert m[120, 200] > 0.9 and m[30, 30] == 0
    from pixelcanvas import strokes_fit
    u8 = (img * 255 + 0.5).astype(np.uint8)
    d, _ = strokes_fit.decompose(u8, n_levels=3, seed=0)
    out = refocus.render(d, u8, np.full((H, W), 0.4, np.float32))
    assert np.abs(out[sun] - img[sun]).max() < 0.03


def test_quiet_box_overrides_the_lettering_keeper():
    import cv2
    img = np.full((200, 300, 3), 200, np.uint8)
    for i, row in enumerate(("12:05 TOKYO", "13:40 OSAKA")):
        cv2.putText(img, row, (20, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 30), 2, cv2.LINE_AA)
    src = img.astype(np.float32) / 255
    f = np.full((200, 300), 0.5, np.float32)
    v = refocus.merged_params({})
    kept = refocus.text_protect(src, f, v)
    assert kept.max() >= v["exact"]
    v["quiet_boxes"] = [[0, 0, 1000, 1000]]
    assert refocus.text_protect(src, f, v).max() < v["exact"]


def test_refocus_again_keeps_earlier_focus_edits(run, bigpic, tmp_path):  # noqa: F811
    run("decompose")
    (tmp_path / "config.json").write_text(json.dumps({"faces": [], "params": {"bg_near": 0.6, "bg_far": 0.5}}))
    run("refocus", "config.json", "--figure", "200,200,500,500")
    run("focus", "600,600,900,900", "--level", "1")
    run("focus", '"0,0 300,0 0,300"', "--level", "0.3")
    f1 = np.load(proj().root / "strokes" / "focus.npy").astype(np.float32)
    (tmp_path / "config.json").write_text(json.dumps({"faces": [], "params": {"bg_near": 0.7, "bg_far": 0.6}}))
    out = run("refocus", "config.json")
    assert "kept 2 earlier focus edits" in out and "600,600,900,900 -> 1" in out, out
    f2 = np.load(proj().root / "strokes" / "focus.npy").astype(np.float32)
    H, W = f2.shape
    inner = (slice(int(0.68 * H), int(0.82 * H)), slice(int(0.68 * W), int(0.82 * W)))
    assert np.allclose(f2[inner], 1.0, atol=0.01)                  # the raised box stays raised
    assert abs(float(f2[5, 5]) - 0.3) < 0.02 and abs(float(f1[5, 5]) - 0.3) < 0.02
    run("undo")
    run("focus", "clear")
    out = run("refocus", "config.json")
    assert "earlier focus edit" not in out, out
