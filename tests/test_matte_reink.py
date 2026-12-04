"""matte and reink on a figure on a white ground: matte lowers a highlight inside its own material only (the plain
ground and a white part with its own outline stay exact); reink keeps --keep exact, leaves an open mouth uninked and
does not draw a second line beside an existing outline."""
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import deai
from pixelcanvas.project import Project

from .finish_helpers import cwd_module, ok, run  # noqa: F401


def _L(img):
    return cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2Lab)[..., 0]


def _changed(a, b):
    return np.abs(a - b).max(-1) > 0.5 / 255


def metal_figure(h=240, w=240):
    """A grey metal plate (dark outline) on a white ground: a bright specular streak runs along its edge, right
    beside the outline and the ground; inside the plate a white clip with its own dark outline."""
    img = np.ones((h, w, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    plate = (np.abs(xx - 120) < 70) & (np.abs(yy - 120) < 90)
    shade = 0.50 + 0.10 * (xx - 50) / 140.0                                # a soft grey metal gradient
    img[plate] = np.repeat(shade[..., None], 3, -1)[plate] * np.array([1.0, 1.0, 1.04], np.float32)
    streak = plate & (xx >= 56) & (xx < 66) & (np.abs(yy - 120) < 70)     # chrome streak at the left edge
    img[streak] = (0.88, 0.88, 0.90)                                      # (pure white would count as ground)
    outline = ((np.abs(xx - 120) < 73) & (np.abs(yy - 120) < 93)) & ~plate
    img[outline] = (0.15, 0.15, 0.17)
    # a narrow slot of ground cut into the plate from the top (the ground between an arm and the body)
    slot = (np.abs(xx - 100) < 4) & (yy < 90)
    img[slot] = 1.0
    img[(np.abs(xx - 100) >= 4) & (np.abs(xx - 100) < 6) & (yy < 92) & (yy > 27)] = (0.15, 0.15, 0.17)
    plate &= ~(np.abs(xx - 100) < 6) | (yy >= 92)
    cv2.rectangle(img, (128, 100), (160, 130), (0.12, 0.1, 0.12), 2)        # the clip's outline
    clip = np.zeros((h, w), bool)
    clip[102:129, 130:159] = True
    img[clip] = (0.98, 0.98, 0.98)                                          # a white clip: its own part
    return np.clip(img, 0, 1), plate, streak, clip


def test_matte_lowers_the_streak_and_never_writes_the_ground_or_a_white_part():
    img, plate, streak, clip = metal_figure()
    out, notes = deai.matte(img, amount=1.0, size=30)
    ground = np.all(img > 0.995, -1) & ~clip & ~plate
    assert not _changed(img, out)[ground].any()                             # the ground exactly
    assert not _changed(img, out)[clip].any()                               # the white clip exactly
    Lb, La = _L(img)[streak], _L(out)[streak]
    assert La.mean() < Lb.mean() - 6                                        # the streak is lowered ...
    assert La.mean() > _L(img)[plate & ~streak].mean()                      # ... toward the metal, a sheen kept
    assert any("plain ground" in n for n in notes)


def test_matte_keep_is_exact():
    img, plate, streak, clip = metal_figure()
    keep = np.zeros(img.shape[:2], bool)
    keep[:, :62] = True
    out, _ = deai.matte(img, amount=1.0, keep=keep, size=30)
    assert not _changed(img, out)[keep].any()
    assert _changed(img, out)[streak & ~keep].any()


def face_with_mouth(h=260, w=260):
    """A skin face (dark outline) on white with an open mouth: a dark red hollow holding a light row of teeth."""
    img = np.ones((h, w, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot((xx - 130) / 95.0, (yy - 130) / 115.0)
    face = d < 1.0
    img[face] = (0.99, 0.88, 0.82)
    img[face & (yy < 75 + 0.25 * xx)] = (0.45, 0.30, 0.62)                 # a slanted fringe of purple hair
    img[(d >= 1.0) & (d < 1.03)] = (0.30, 0.15, 0.12)
    mouth = (np.hypot((xx - 130) / 34.0, (yy - 185) / 18.0) < 1.0)
    img[mouth] = (0.78, 0.36, 0.36)                                       # the pink hollow
    teeth = mouth & (yy < 178)
    img[teeth] = (0.97, 0.97, 0.96)
    return np.clip(img, 0, 1).astype(np.float32), face, mouth


def test_reink_leaves_an_open_mouth_with_teeth_uninked():
    img, face, mouth = face_with_mouth()
    mo = deai.open_mouths(img)
    assert mo[mouth].mean() > 0.95
    out, notes = deai.reink(img, min_contrast=15.0)
    assert not _changed(img, out)[mouth].any()
    assert any("1 open mouth" in n for n in notes)
    # the face's outline is still inked (reink is not switched off)
    assert _changed(img, out)[face & ~mouth].any() or _changed(img, out).any()


def test_reink_keep_is_exact():
    img, face, mouth = face_with_mouth()
    keep = np.zeros(img.shape[:2], bool)
    keep[:, :130] = True
    out, notes = deai.reink(img, keep=keep, mouths=False, min_contrast=15.0)
    assert not _changed(img, out)[keep].any()
    assert _changed(img, out)[:, 140:].any()


def test_reink_does_not_double_an_outline():
    """A contour 3 px beside an existing dark line and parallel to it is not drawn (it would double the line); one
    1 px beside it moves onto the line; a contour crossing the line is drawn."""
    h, w = 120, 120
    lines = np.zeros((h, w), bool)
    lines[10:110, 50:52] = True                                            # the face's drawn outline
    par3 = np.zeros((h, w), bool)
    par3[20:100, 55] = True                                                # parallel, 3-4 px off
    dbl, onto = deai._doubling(par3, lines)
    assert dbl[par3].mean() > 0.9
    par1 = np.zeros((h, w), bool)
    par1[20:100, 53] = True                                                # parallel, 1-2 px off
    dbl, onto = deai._doubling(par1, lines)
    assert dbl[par1].mean() > 0.9 and onto[20:100, 50:52].any(axis=1).mean() > 0.9
    cross = np.zeros((h, w), bool)
    cross[60, 30:80] = True                                                # crossing it
    dbl, onto = deai._doubling(cross, lines)
    assert not dbl.any()


@pytest.mark.usefixtures("cwd_module")
def test_cli_matte_and_reink_keep(tmp_path):
    os.chdir(tmp_path)
    img, plate, streak, clip = metal_figure()
    u8 = (img * 255 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save("gen.png")
    ok("new", "pic", "--ref", "gen.png", "--mode", "over")
    code, out = run("matte", "--amount", "1", "--keep", "0,0,250,1000 600,0,1000,300")
    assert code == 0, out
    assert "highlights lowered" in out and "NEXT:" in out, out
    face, _, _ = face_with_mouth()
    Image.fromarray((face * 255 + 0.5).astype(np.uint8)).save("face.png")
    ok("new", "face", "--ref", "face.png", "--mode", "over")
    code, out = run("reink", "--keep", "0,0,500,1000", "--contrast", "15")
    assert code == 0, out
    assert "exactly the original" in out and "1 open mouth" in out, out
    code, out = run("matte", "--keep", "nonsense,1")
    assert code != 0 and "EXAMPLE:" in out, out
