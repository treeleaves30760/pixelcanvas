"""Lowering detail without mush (lowdetail.py): flat shapes with crisp borders instead of soft gradients, lettering
kept, and the report lines / WARNING that measure the change."""
from __future__ import annotations

import cv2
import numpy as np

from pixelcanvas import deai, lowdetail


def textured(h=240, w=240, seed=0):
    """Two big fields of fine, busy texture (grass, grime) with a straight border between them."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    img[:, : w // 2] = (0.35, 0.55, 0.25)
    img[:, w // 2:] = (0.6, 0.5, 0.4)
    img += rng.normal(0, 0.05, (h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 1)


def lettered(h=240, w=360):
    """A busy ground with a sign: three rows of dark digits on a light plate."""
    img = (textured(h, w, seed=4) * 255 + 0.5).astype(np.uint8)
    img[40:200, 40:320] = 235
    for i, row in enumerate(("12:05 TOKYO", "12:40 OSAKA", "13:10 KYOTO")):
        cv2.putText(img, row, (52, 85 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 38), 2, cv2.LINE_AA)
    return img.astype(np.float32) / 255


def test_textured_field_lowered_becomes_flat_shapes_not_gradient():
    img = textured()
    out = lowdetail.shapes(img, 8.0)
    c = lowdetail.classes(out)
    inner = np.zeros(img.shape[:2], bool)
    inner[10:-10, 10:110] = True
    inner[10:-10, 130:-10] = True
    assert c["flat"][inner].mean() > 0.5
    assert c["graded"][inner].mean() < 0.1
    # the border between the fields stays a step of a pixel or two, not a ramp
    assert np.abs(out[120, 122] - out[120, 117]).max() > 0.15
    m = lowdetail.mush(img, out)
    assert not m["soft"]


def test_blur_is_measured_as_soft_and_warned():
    img = textured()
    blur = cv2.GaussianBlur(img, (0, 0), 4.0)
    m = lowdetail.mush(img, blur)
    assert m["soft"] and m["graded_after"] > m["graded_before"] + lowdetail.MUSH_RISE
    lines = lowdetail.mush_lines(m, "lower --amount or undo")
    assert lines[0].startswith("inside the changed area (")
    assert "smoothly graded area" in lines[0] and "flat" in lines[0] and "edge area" in lines[0]
    assert lines[1].startswith("WARNING:") and lines[1].endswith("lower --amount or undo")


def test_simplify_reports_no_warning_on_texture():
    img = textured()
    out, _ = deai.simplify(img, amount=0.8)
    m = lowdetail.mush(img, out)
    lines = lowdetail.mush_lines(m, "x")
    assert len(lines) == 1 and "WARNING" not in lines[0]


def test_lettering_is_found_and_survives_simplify():
    img = lettered()
    info: dict = {}
    tm = lowdetail.text_mask(img, info=info)
    assert len(info["boxes"]) >= 3
    plate = np.zeros(img.shape[:2], bool)
    plate[40:200, 40:320] = True
    ink = (img.mean(-1) < 0.3) & plate
    assert tm[ink].mean() > 0.8
    out, notes = deai.simplify(img, amount=1.0)
    assert "lettering kept" in notes[0]
    assert np.abs(out[ink] - img[ink]).max() < 0.05
    # the busy ground around the sign was simplified
    assert np.abs(out[210:, :] - img[210:, :]).mean() > 0.01


def test_thin_marks_survive_simplify():
    img = textured()
    cv2.line(img, (20, 30), (100, 200), (0.95, 0.95, 0.95), 1, cv2.LINE_AA)   # a light strand / rain streak
    out, _ = deai.simplify(img, amount=1.0)
    for t in np.linspace(0.1, 0.9, 9):
        x, y = int(round(20 + 80 * t)), int(round(30 + 170 * t))
        assert out[y - 1:y + 2, x - 1:x + 2].mean(-1).max() > 0.8


def _edge_picture(aa: bool, h=200, w=200):
    """A shallow diagonal edge between two flat colours: anti-aliased, or stair-stepped (posterised)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = yy - (0.3 * xx + 60)
    t = np.clip(0.5 + d, 0, 1) if aa else (d > 0).astype(np.float32)
    a, b = np.array([0.8, 0.6, 0.5], np.float32), np.array([0.3, 0.35, 0.5], np.float32)
    return a * (1 - t[..., None]) + b * t[..., None]


def test_roughness_tells_stair_steps_from_a_smooth_border_and_warns():
    smooth, steps = _edge_picture(True), _edge_picture(False)
    assert lowdetail.roughness(steps) > lowdetail.JAG_RATIO * lowdetail.roughness(smooth)
    m = lowdetail.mush(smooth, steps, np.ones(smooth.shape[:2], bool))
    assert m["blocky"]
    lines = lowdetail.mush_lines(m, "raise the level")
    assert any(ln.startswith("WARNING: shape borders became stair-stepped") for ln in lines)
    assert not lowdetail.mush(smooth, smooth, np.ones(smooth.shape[:2], bool))["blocky"]


def test_shape_borders_stay_smooth_on_a_small_picture():
    rng = np.random.default_rng(2)
    img = np.clip(_edge_picture(True) + rng.normal(0, 0.04, (200, 200, 1)).astype(np.float32), 0, 1)
    out = lowdetail.shapes(img, 6.0)
    # no rougher than the picture it came from, and far from a stair-stepped border
    assert lowdetail.roughness(out) <= 1.05 * lowdetail.roughness(img)
    assert lowdetail.roughness(out) < 0.75 * lowdetail.roughness(_edge_picture(False))


def test_big_title_lettering_is_found():
    img = (textured(360, 600, seed=5) * 255 + 0.5).astype(np.uint8)
    img[40:200, 20:580] = 30
    cv2.putText(img, "MOON", (40, 170), cv2.FONT_HERSHEY_TRIPLEX, 4.0, (240, 230, 200), 14, cv2.LINE_AA)
    info: dict = {}
    tm = lowdetail.text_mask(img.astype(np.float32) / 255, info=info)
    ink = (img.mean(-1) > 200)
    ink[200:] = False
    assert tm[ink].mean() > 0.8


def _sign(word_img_w=700, h=300):
    img = (textured(h, word_img_w, seed=7) * 255 + 0.5).astype(np.uint8)
    img[60:260, 20:word_img_w - 20] = 30
    return img


def test_a_whole_title_is_kept_end_letters_included():
    """The letters at a title's ends are kept with the rest: two letters the detector sees as one shape, and a
    display letter whose swash runs on under the row."""
    img = _sign()
    cv2.putText(img, "LANTERN", (60, 200), cv2.FONT_HERSHEY_TRIPLEX, 3.2, (240, 200, 140), 12, cv2.LINE_AA)
    cv2.line(img, (40, 230), (640, 222), (240, 200, 140), 9, cv2.LINE_AA)        # a swash under the word
    cv2.line(img, (60, 110), (40, 232), (240, 200, 140), 12, cv2.LINE_AA)         # the first letter joins it
    tm = lowdetail.text_mask(img.astype(np.float32) / 255)
    ink = (img.astype(int)[..., 0] > 200) & (img.astype(int)[..., 2] < 180)
    cols = np.nonzero(ink[100:205].any(0))[0]
    assert tm[150, cols.min() + 4] and tm[150, cols.max() - 4], (cols.min(), cols.max())
    assert tm[100:205][ink[100:205]].mean() > 0.9


def test_a_tilted_row_is_lettering():
    img = np.full((400, 700, 3), 40, np.uint8)
    canvas = np.full((400, 700, 3), 40, np.uint8)
    cv2.putText(canvas, "HANGAR A", (90, 230), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (220, 220, 230), 6, cv2.LINE_AA)
    M = cv2.getRotationMatrix2D((350, 200), -14, 1.0)
    img = cv2.warpAffine(canvas, M, (700, 400), borderValue=(40, 40, 40))
    info: dict = {}
    tm = lowdetail.text_mask(img.astype(np.float32) / 255, info=info)
    ink = img.mean(-1) > 150
    assert info["rows"] >= 1 and tm[ink].mean() > 0.9


def test_hair_strands_side_by_side_are_not_lettering():
    img = np.full((300, 400, 3), 225, np.uint8)
    for i in range(9):                       # tall thin dark strands in a row
        x = 40 + 36 * i
        cv2.line(img, (x, 60), (x + 6, 220), (40, 30, 30), 5, cv2.LINE_AA)
    info: dict = {}
    lowdetail.text_mask(img.astype(np.float32) / 255, info=info)
    assert info["rows"] == 0
