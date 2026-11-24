"""The final tone of ``pixelcanvas polish``: a lifted, tinted black floor, lights that reach near white at night,
softly compressed saturation peaks; and the dark floor of cloth and ink colours."""
from __future__ import annotations

import numpy as np

from pixelcanvas import draw_core as dc
from pixelcanvas import draw_figure2d as F2
from pixelcanvas import draw_finish as DF
from pixelcanvas import draw_render as DR


def _lum(rgb):
    return 255 * (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])


def _night_picture():
    rng = np.random.default_rng(1)
    img = np.zeros((120, 160, 3), np.float32)
    img[:] = (0.12, 0.14, 0.25)                              # a dark blue place
    img[40:110, 60:100] = (0.10, 0.12, 0.45)                 # a saturated navy coat
    img[50:60, 70:74] = 0.0                                  # pure black ink
    img[5:12, 10:18] = (0.62, 0.55, 0.42)                    # a dim lamp
    img += rng.normal(0, 0.01, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def test_tone_lifts_the_black_floor_whitens_the_lights_and_caps_saturation(monkeypatch):
    monkeypatch.setattr(DF, "_scene_kit", lambda p: ("", "night"))
    monkeypatch.setattr(DF.dc, "dstate", lambda p: {"key_light": {"amb": 266.0, "time": "night"}})
    img = _night_picture()
    out, msg = DF.tone(None, img, None, 1.0)
    assert any("one dark" in m for m in msg) and any("lights lifted" in m for m in msg)
    assert _lum(out[50:60, 70:74]).min() > 12.0               # the ink is a dark, not pure black
    assert _lum(out[5:12, 10:18]).mean() > 215.0              # the lamp reaches near white
    mx, mn = out.max(-1), out.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    assert np.percentile(sat[40:110, 60:100], 90) < 0.8       # the large navy area no longer at full saturation
    assert _lum(out[60:100, 80:100]).mean() < 90.0            # the coat stays a dark coat


def test_tone_leaves_a_bright_day_picture_bright(monkeypatch):
    monkeypatch.setattr(DF, "_scene_kit", lambda p: ("", "day"))
    img = np.full((80, 80, 3), 0.85, np.float32)
    img[20:60, 20:60] = (0.95, 0.80, 0.70)                    # skin
    img[30:32, 30:50] = 0.08                                  # ink
    out, _ = DF.tone(None, img, None, 1.0)
    assert abs(_lum(out[20:60, 20:60][12:, :]).mean() - _lum(img[20:60, 20:60][12:, :]).mean()) < 6.0


def test_black_cloth_and_its_ink_are_never_pure_black():
    L, C, _ = dc.rgb_to_lch(DR.dark_floor((0, 0, 0)))
    assert L >= DR.DARK_FLOOR_L - 0.5 and C > 2.0
    assert DR.dark_floor((200, 40, 40)) == (200, 40, 40)
    Lb, _, _ = dc.rgb_to_lch(F2._ink_rgb((10, 10, 12), "sil"))
    assert 8.0 <= Lb < 15.0
