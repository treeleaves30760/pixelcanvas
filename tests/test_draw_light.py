"""Figure lighting of drawn figures: shadow colours, the angel ring's helpers, sliver cleanup."""
import numpy as np

from pixelcanvas import draw_core as dc
from pixelcanvas import draw_figure2d as F


def test_cel_shadow_is_hue_shifted_not_grey():
    for amb in F.AMBIENT_HUE.values():
        L0 = dc.rgb_to_lch((255, 255, 255))[0]
        L, C, h = dc.rgb_to_lch(F._cel_shadow((255, 255, 255), 1.0, amb))
        assert L < L0 - 12                      # a clear step
        assert C > 8                            # tinted, not grey
        assert abs(((h - amb + 540) % 360) - 180) < 30


def test_dark_cloth_keeps_a_coloured_step_not_black():
    navy = (44, 52, 96)
    L0, C0, _ = dc.rgb_to_lch(navy)
    L, C, _ = dc.rgb_to_lch(F._cel_shadow(navy, 1.0, F.AMBIENT_HUE["day"]))
    assert 0.6 * L0 < L < L0
    assert C > 0.8 * C0


def test_dark_neutral_does_not_turn_saturated():
    L, C, _ = dc.rgb_to_lch(F._cel_shadow((42, 32, 32), 1.0, F.AMBIENT_HUE["night"]))
    assert C < 14


def test_skin_shadow_is_rosy_and_lighter_than_cloth_shadow():
    skin = (255, 224, 205)
    L, C, h = dc.rgb_to_lch(F._skin_shadow(skin, 1.0, F.AMBIENT_HUE["day"]))
    L0, C0, _ = dc.rgb_to_lch(skin)
    assert L0 - 16 < L < L0 - 6
    assert C > C0
    assert h < 45 or h > 345                    # toward red, not brown or grey


def test_desliver_removes_thin_strips_of_large_parts_only():
    lab = np.full((60, 60), -1, np.int32)
    lab[5:30, 5:55] = 0                          # a blazer
    lab[31:55, 5:55] = 1                         # trousers
    lab[30, 5:55] = 2                            # a 1 px shirt strip between them
    lab[0:4, 20:23] = 3                          # a part of its own, thin (a ribbon)
    lab[40:50, 56:58] = 2                        # ... and the shirt's main body elsewhere is thin too
    tb = [{"mat": "cloth", "group": "clothes", "subj": "boy", "name": f"p{i}"} for i in range(4)]
    out = F._desliver(lab, tb)
    assert (out == 3).sum() == (lab == 3).sum()  # a thin part of its own stays
    # the shirt is a thin part of its own here (no thick body): kept
    assert (out == 2).sum() == (lab == 2).sum()
    lab[10:25, 25:45] = 2                        # now the shirt has a body: its strip is a sliver
    out = F._desliver(lab, tb)
    assert not (out[30, 7:53] == 2).any()          # inside the figure (its rim keeps what it had)
    assert (out[10:25, 25:45] == 2).all()


def test_desliver_fills_shirt_pieces_walled_in_by_the_outer_clothes():
    lab = np.full((400, 400), -1, np.int32)
    lab[5:200, 10:370] = 0                       # blazer
    lab[200:390, 10:370] = 1                     # trousers
    lab[197:203, 130:135] = 2                    # a shirt tail between them
    lab[5:11, 160:165] = 2                       # the shirt's V at the collar, next to the neck
    lab[0:5, 150:175] = 3                        # neck (skin, head)
    tb = [{"mat": "blazer", "group": "clothes", "subj": "boy", "name": "blazer"},
          {"mat": "pants", "group": "clothes", "subj": "boy", "name": "pants"},
          {"mat": "shirt", "group": "clothes", "subj": "boy", "name": "shirt"},
          {"mat": "skin", "group": "head", "subj": "boy", "name": "neck"}]
    out = F._desliver(lab, tb)
    assert not (out[197:203, 130:135] == 2).any()
    assert (out[5:11, 160:165] == 2).all()
