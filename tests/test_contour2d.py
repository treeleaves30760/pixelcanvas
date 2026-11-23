"""The figure's line art: weight tied to its size on the picture, coloured ink, lit-side thinning and breaks; the
polish never rings the focus figure with black, and takes only real fringe (fill outside the line) away."""
from __future__ import annotations

import math

import numpy as np

from pixelcanvas import draw_core as dc
from pixelcanvas import draw_figure2d as F2
from pixelcanvas import draw_finish as DF


def test_silhouette_ink_is_a_dark_tint_of_the_fill_not_black():
    L, C, h = dc.rgb_to_lch(F2._ink_rgb((240, 200, 180), "sil"))      # skin
    assert 13.0 <= L <= 30.0 and C > 8.0
    Li, _, _ = dc.rgb_to_lch(F2._ink_rgb((240, 200, 180), "in"))
    assert Li > L                                                       # inner lines lighter than the contour
    Lb, _, _ = dc.rgb_to_lch(F2._ink_rgb((26, 26, 34), "sil"))        # black hair: near black
    assert Lb < 15.0


def test_line_profile_thins_toward_the_light_and_keeps_a_floor():
    t = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    P = np.stack([100 + 80 * np.cos(t), 100 + 80 * np.sin(t)], 1)
    N = np.stack([np.cos(t), np.sin(t)], 1)                              # outward normals (y down)
    prof = np.asarray(F2.line_profile(P, 10.0, N, 180.0, 1, floor_px=3.0))   # light from the left
    k, f = prof[:, 0], prof[:, 1]
    left = f[np.abs(k - 0.5) < 0.05].mean()                             # t = pi: the left side
    right = f[(k < 0.05) | (k > 0.95)].mean()
    assert left < 0.75 * right
    assert f.min() >= 0.3 - 1e-6


def test_a_long_lit_silhouette_gets_one_break_with_free_ends():
    n = 400
    P = np.stack([np.zeros(n), np.arange(n, dtype=float)], 1)
    N = np.tile([[-1.0, 0.0]], (n, 1))                                    # faces left, toward a light at 180 deg
    st = {"pts": P, "nrm": N, "closed": False, "ends": ("under", "under"), "i0": 0, "i1": n - 1}
    pieces = F2.lit_breaks(st, 180.0, 1000.0, 1.0)
    assert len(pieces) == 2
    assert pieces[0]["ends"] == ("under", "free") and pieces[1]["ends"] == ("free", "under")
    gap = pieces[1]["pts"][0, 1] - pieces[0]["pts"][-1, 1]
    assert 5.0 <= gap <= 20.0
    shade = F2.lit_breaks(dict(st, nrm=-N), 180.0, 1000.0, 1.0)         # the shadow side: unbroken
    assert len(shade) == 1


def test_fill_from_leaves_no_black_hole_far_from_the_source():
    img = np.full((80, 80, 3), 0.8, np.float32)
    src = np.ones((80, 80), bool)
    src[20:60, 20:60] = False                                            # a figure-sized hole
    out = DF._fill_from(img, src, 2.0)
    assert out[~src].min() > 0.7


class _P:
    W = H = 120


def test_fringe_is_only_the_fill_outside_the_line():
    F = np.zeros((120, 120), bool)
    F[20:100, 20:100] = True
    line = np.zeros((120, 120), np.float32)
    line[22:98, 22:25] = 1.0                                             # left outline 2 px inside the mask edge
    line[24:27, 24:98] = 1.0
    line[93:96, 24:98] = 1.0
    line[22:98, 93:96] = 1.0
    line[50:70, 22:25] = 0.0                                             # a light break in the left outline
    fr = DF.figure_fringe(_P(), {"figs": {"girl": F}}, line)
    assert fr[30:45, 20:22].all()                                        # outside the line: fringe
    assert not fr[30:45, 25:40].any()                                    # inside the line: kept
    assert not fr[55:65, 20:30].any()                                    # at the break nothing is taken
