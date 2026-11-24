"""envlight: sun maps, window light, cast-shadow tones, bounce, halos, wet reflections."""
import numpy as np

from pixelcanvas import envlight as EL


def test_key_screen_by_time_and_side():
    assert EL.key_screen({"time": "night"}) is None
    d, z = EL.key_screen({"time": "day"})
    assert d > 90 and z == 0.5                       # from the left by default
    d2, _ = EL.key_screen({"time": "day", "light": "right"})
    assert d2 < 90
    d3, z3 = EL.key_screen({"time": "sunset"})
    assert z3 < z and d3 > d                          # lower and more from the side


def test_sunmap_box_shadows_the_floor_behind_it():
    L = np.array([-0.6, 0.6, 0.0])
    L /= np.linalg.norm(L)
    box = np.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]], float)        # a wall 1 m tall at x = 0
    pts = np.array([[0.5, 0.0, 0.5], [-0.5, 0.0, 0.5], [3.0, 0.0, 0.5]])
    sm = EL.SunMap.around(L, np.concatenate([box, pts]), 0.01)
    sm.add_polygon(box)
    g = sm.gap(pts)
    assert g[0] > 0.05                                 # behind the wall (away from the light): shadowed
    assert not (g[1] > 0.05)                           # on the light's side: lit
    assert not (g[2] > 0.05)                           # beyond the shadow's length: lit


def test_through_windows_lights_floor_inside_only():
    class K:
        faces = [{"region": "window", "sheen": True, "emit": True,
                  "P": np.array([[0, 1, 0], [0, 2, 0], [0, 2, 2], [0, 1, 2]], float)}]
    panes = EL.window_panes(K)
    assert len(panes) == 1 and panes[0]["bars"]          # a middle mullion on a 2 m pane
    L = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)
    P = np.array([[1.5, 0.0, 0.5], [5.0, 0.0, 0.5], [1.5, 0.0, 1.0]])
    lit = EL.through_windows(P, L, panes)
    assert lit[0] and not lit[1] and not lit[2]          # the patch; too far; under the mullion


def test_shadow_multiply_darkest_at_contact():
    m = np.zeros((60, 60), bool)
    m[20:40, 10:50] = True
    gap = np.full((60, 60), np.inf, np.float32)
    gap[20:40, 10:50] = np.tile(np.linspace(0.0, 2.0, 40, dtype=np.float32), (20, 1))
    f = EL.shadow_multiply(m, gap, 60.0, (0.7, 0.7, 0.8), (0.45, 0.45, 0.55))
    assert f.shape == (60, 60, 3) and f.max() <= 1.0
    assert f[30, 12].mean() < f[30, 47].mean() < 1.0     # the contact end is darker than the far end
    assert np.allclose(f[5, 5], 1.0)


def test_bounce_lifts_shadow_toward_ground_colour():
    img = np.full((40, 40, 3), 0.3, np.float32)
    fig = np.zeros((40, 40), bool)
    fig[5:35, 10:30] = True
    sh = np.zeros((40, 40), np.float32)
    sh[20:35, 10:30] = 1.0
    out, share = EL.bounce(img, {"a": fig}, sh, None, (220, 160, 100), (150, 190, 240))
    assert share > 0
    d = out[33, 20] - img[33, 20]
    assert d[0] > d[2] > -1e-6                           # warm ground light at the feet
    assert np.allclose(out[10, 20], img[10, 20])         # lit parts untouched


def test_lamp_halos_and_reflection():
    img = np.full((80, 80, 3), 0.1, np.float32)
    lm = np.zeros((80, 80), bool)
    lm[20:23, 38:42] = True
    out = EL.lamp_halos(img, lm, (255, 220, 160), 1.0)
    assert out[21, 45].sum() > img[21, 45].sum() and out[70, 5].sum() < out[25, 40].sum()
    fig = np.zeros((80, 80), bool)
    fig[30:50, 35:45] = True
    img2 = img.copy()
    img2[fig] = (0.9, 0.2, 0.2)
    ground = np.zeros((80, 80), bool)
    ground[50:, :] = True
    out2, share = EL.wet_figure_reflection(img2, {"a": fig}, ground, {"a": 50}, 1.0, 80.0)
    assert share > 0 and out2[53, 40, 0] > img2[53, 40, 0]
    assert np.allclose(out2[fig], img2[fig])
