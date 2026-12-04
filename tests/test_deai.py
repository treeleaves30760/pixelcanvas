"""Rendering-style retouching (deai.py, cli_deai.py) on synthetic pictures."""
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import deai
from pixelcanvas.project import Project

from .finish_helpers import cwd_module, ok, run  # noqa: F401


def _lab(img):
    return cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2Lab)


def airbrushed_leg(h=240, w=240, seed=0):
    """A smooth radial-gradient skin disc (airbrush) with a dark outline, on a noisy textured wall."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (0.62, 0.58, 0.55), np.float32)
    img += rng.normal(0, 0.06, (h, w, 1)).astype(np.float32)          # textured wall
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - 120, yy - 120)
    disc = d < 70
    shade = np.clip(1.0 - (xx - 60) / 140.0, 0, 1)                      # lit on the left, a smooth fall-off
    skin = np.stack([0.98 - 0.25 * (1 - shade), 0.80 - 0.28 * (1 - shade), 0.68 - 0.25 * (1 - shade)], -1)
    img[disc] = skin[disc]
    ring = (d >= 70) & (d < 72.5)
    img[ring] = (0.25, 0.15, 0.12)
    return np.clip(img, 0, 1), disc


def test_cel_turns_an_airbrushed_area_into_few_flat_tones():
    img, disc = airbrushed_leg()
    out, notes = deai.cel(img, tiers=2, min_frac=0.001, max_frac=0.5)
    core = cv2.erode(disc.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    before = np.unique(np.round(img[core] * 255).astype(int), axis=0)
    after = np.unique(np.round(out[core] * 255).astype(int), axis=0)
    assert len(before) > 50
    # two flat value tiers (plus the anti-aliased tier edge); the hue may keep its small variations
    Lc = np.round(_lab(out)[..., 0][core]).astype(int)
    vals, counts = np.unique(Lc, return_counts=True)
    top = vals[np.argsort(counts)[-2:]]
    near = np.min(np.abs(Lc[:, None] - top[None, :]), 1) <= 1
    assert near.mean() > 0.85
    assert abs(int(top[0]) - int(top[1])) > 5
    assert len(after) < len(before)
    sh = _lab(out)[core][np.abs(Lc - top.min()) <= 1]
    assert np.hypot(sh[:, 1], sh[:, 2]).mean() > 8          # a coloured shadow, not grey
    # the textured wall keeps its pixels
    wall = ~cv2.dilate(disc.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    assert np.abs(out[wall] - img[wall]).max() < 1e-4
    assert "cel" in notes[0]


def test_cel_stays_in_its_region():
    img, disc = airbrushed_leg()
    m = np.zeros(disc.shape, bool)
    m[:, :60] = True
    out, _ = deai.cel(img, m, min_frac=0.001, max_frac=0.5)
    assert np.abs(out[:, 70:] - img[:, 70:]).max() < 1e-4


def test_simplify_removes_grime_keeps_marks_and_big_edges():
    h, w = 600, 600
    img = np.full((h, w, 3), 0.7, np.float32)
    img[:, 300:] = (0.3, 0.35, 0.6)
    rng = np.random.default_rng(1)
    for _ in range(300):                                                  # small low-contrast specks: grime
        y, x = rng.integers(5, h - 5), rng.integers(5, 285)
        img[y:y + 3, x:x + 3] = 0.6
    img[100:104, 100:104] = 0.1                                           # one dark dot that stands out: a mole
    out, notes = deai.simplify(img, amount=0.8)
    grime = np.ones((h, 290), bool)
    grime[95:110, 95:110] = False
    assert out[:, :290][grime].std() < 0.4 * img[:, :290][grime].std()
    assert out[101:103, 101:103].max() < 0.3                              # the mark that stands out stays
    # the big edge stays sharp: a step over at most 2 px
    step = out[300, 302] - out[300, 297]
    assert np.abs(step).max() > 0.3
    assert "simplify" in notes[0]


def test_simplify_focus_keeps_detail_near_the_focal_point():
    w = deai.focus_weight((100, 100), (0.2, 0.2))
    assert w[20, 20] < 0.4 and w[95, 95] > 0.95


def test_reink_draws_a_coloured_line_on_an_object_edge_not_on_shading():
    h, w = 200, 200
    img = np.full((h, w, 3), (0.85, 0.85, 0.9), np.float32)
    cv2.rectangle(img, (60, 40), (140, 160), (0.85, 0.25, 0.2), -1)      # a red object on a pale ground
    out, notes = deai.reink(img)
    edge = out[100, 57:63]
    lab_e = _lab(edge[None])[0]
    assert lab_e[:, 0].min() < _lab(img[100:101, 57:63])[0][:, 0].min() - 5
    # coloured, not black
    k = int(np.argmin(lab_e[:, 0]))
    assert np.hypot(lab_e[k, 1], lab_e[k, 2]) > 10
    # the flat insides stay as they are
    assert np.abs(out[100, 100] - img[100, 100]).max() < 1e-3
    assert np.abs(out[10, 10] - img[10, 10]).max() < 1e-3


def test_grade_calms_a_big_saturated_field_more_than_a_small_accent():
    img = np.zeros((200, 200, 3), np.float32)
    img[:] = (0.95, 0.3, 0.6)                                             # a big magenta sky
    img[90:100, 90:100] = (0.1, 0.4, 0.95)                               # a small blue accent
    out, notes = deai.grade(img, amount=0.8)
    C = lambda a: np.hypot(*_lab(a)[..., 1:].transpose(2, 0, 1))         # noqa: E731
    big = C(out)[20, 20] / C(img)[20, 20]
    acc = C(out)[95, 95] / C(img)[95, 95]
    assert big < 0.92
    assert acc > big
    assert "grade" in notes[0]


def test_matte_flattens_a_glossy_highlight():
    img = np.full((120, 120, 3), (0.35, 0.2, 0.12), np.float32)          # brown leather
    img[55:60, 40:80] = (0.95, 0.9, 0.85)                                # a specular streak
    out, _ = deai.matte(img, amount=1.0)
    L = lambda a: _lab(a)[..., 0]                                          # noqa: E731
    assert L(out)[57, 60] < L(img)[57, 60] - 15
    assert np.abs(out[10, 10] - img[10, 10]).max() < 1e-3


def test_recipe_parses_boxes_and_options():
    name, box, kw = deai.parse_op("simplify 0,0,500,500 --amount 0.4 --focus 300,200")
    assert name == "simplify" and box == (0.0, 0.0, 500.0, 500.0)
    assert kw == {"amount": 0.4, "focus": (0.3, 0.2)}
    assert deai.parse_op("cel --tiers 3")[2] == {"tiers": 3}
    r = deai.recipe_for((100, 0, 600, 1000), (0.4, 0.2))
    assert "cel 100,0,600,1000" in r and "--focus 400,200" in r and "simplify 100,0,600,1000 --outside" in r
    img, _ = airbrushed_leg(120, 120)
    out, _ = deai.run_recipe(img, "simplify 0,0,500,1000 --outside --amount 1")
    assert np.abs(out[:, :55] - img[:, :55]).max() < 1e-6 and np.abs(out[:, 70:] - img[:, 70:]).max() > 0.01
    img, _ = airbrushed_leg(120, 120)
    out, notes = deai.run_recipe(img, "grade --amount 0.5; matte 0,0,500,1000")
    assert len(notes) == 2 and out.shape == img.shape


def test_standalone_entry(tmp_path):
    img, _ = airbrushed_leg(120, 120)
    Image.fromarray((img * 255).astype(np.uint8)).save(tmp_path / "in.png")
    assert deai.main([str(tmp_path / "in.png"), str(tmp_path / "out.png"), "--ops", "grade; cel"]) == 0
    assert Image.open(tmp_path / "out.png").size == (120, 120)


@pytest.mark.usefixtures("cwd_module")
def test_cli_commands_paint_onto_the_canvas_layer_and_undo(tmp_path):
    os.chdir(tmp_path)
    img, _ = airbrushed_leg(160, 160)
    u8 = (img * 255).astype(np.uint8)
    Image.fromarray(u8).save("ref.png")
    ok("new", "pic", "--ref", "ref.png")
    p = Project.find("pic.pixelcanvas")
    pic = np.asarray(Image.fromarray(u8).convert("RGBA").resize((p.W, p.H)), np.float32) / 255
    p.save_layer("paint", pic)
    code, out = run("cel", "100,100,900,900", "--tiers", "3", "--force")
    assert code == 0, out
    assert "cel:" in out and "NEXT:" in out, out
    print(out)
    p = Project.find("pic.pixelcanvas")
    assert np.abs(p.layer("paint")[..., :3] - pic[..., :3]).max() > 0.02
    for cmd in (["grade", "--amount", "0.5"], ["simplify", "--focus", "500,500", "--keep", "300,300,700,700"], ["reink", "100,100,900,900"],
                ["matte"], ["deai", "--figure", "100,100,900,900", "--focus", "500,500"]):
        code, out = run(*cmd)
        assert code == 0, out
    code, out = run("help")
    assert "retouch:" in out
    ok("undo", "6")
    p = Project.find("pic.pixelcanvas")
    assert np.abs(p.layer("paint")[..., :3] - pic[..., :3]).max() < 2 / 255


# ---------------------------------------------------------------------------- cel / reink fixes


def _disc(h=220, w=220, slope=0.3, line=0.0, step=0.0):
    """A light airbrushed disc shaded along a tilted direction, a dark outline, on a flat grey ground; `step` mixes
    in an aliased (pixel-stepped) shadow edge along the slant; `line` draws a thin faint dark fold line (its
    darkening share) across the shading."""
    img = np.full((h, w, 3), (0.55, 0.55, 0.58), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - w / 2, yy - h / 2)
    disc = d < 0.42 * w
    s = np.clip(((xx + slope * yy) - 0.1 * w) / (1.2 * w), 0, 1)            # light on the left
    s = (1 - step) * s + step * ((xx + slope * yy) > 0.6 * w)
    skin = np.stack([0.97 - 0.30 * s, 0.82 - 0.32 * s, 0.72 - 0.28 * s], -1)
    img[disc] = skin[disc]
    ring = (d >= 0.42 * w) & (d < 0.42 * w + 2.5)
    img[ring] = (0.25, 0.15, 0.12)
    if line:
        lay = np.zeros((h * 4, w * 4), np.uint8)
        cv2.line(lay, (int(0.25 * w * 4), int(0.2 * h * 4)), (int(0.8 * w * 4), int(0.75 * h * 4)), 255, 4)
        a = cv2.resize(lay.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA) * disc
        img = img * (1 - line * a[..., None])
    return np.clip(img, 0, 1).astype(np.float32), disc


def test_cel_tier_edge_is_antialiased_not_stair_stepped():
    img, disc = _disc(slope=0.3, step=0.3)
    out, _ = deai.cel(img, tiers=2, min_frac=0.001, max_frac=0.9)
    L = _lab(out)[..., 0]
    core = cv2.erode(disc.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
    pos = []
    soft_rows = 0
    for y in range(img.shape[0]):
        xs = np.nonzero(core[y])[0]
        if len(xs) < 60:
            continue
        row = L[y, xs]
        j = int(np.argmax(np.abs(np.diff(row))))                    # the tier edge in this row
        if j < 5 or j > len(row) - 7 or abs(row[j - 4] - row[j + 5]) < 4:
            continue
        a = np.clip((row[j - 4:j + 6] - row[j + 5]) / (row[j - 4] - row[j + 5]), 0, 1)
        soft_rows += int(((a > 0.1) & (a < 0.9)).any())              # an anti-aliased (in-between) pixel
        pos.append((y, xs[0] + j - 4 + a.sum()))                     # the sub-pixel edge position
    pos = np.array(pos)
    assert len(pos) > 100
    assert soft_rows > 0.7 * len(pos)
    fit = np.polyval(np.polyfit(pos[:, 0], pos[:, 1], 1), pos[:, 0])
    assert np.abs(pos[:, 1] - fit).std() < 0.2                     # a straight slanted edge, not a staircase


def test_cel_keeps_a_thin_fold_line_whole():
    img, disc = _disc(line=0.14)
    out, _ = deai.cel(img, tiers=2, min_frac=0.001, max_frac=0.9)
    h, w = img.shape[:2]
    L0, L1 = _lab(img)[..., 0], _lab(out)[..., 0]

    def depth(L, yi, xi):
        # the line's darkness against the pixels 3 px off it on both sides (perpendicular to the line)
        return min(L[yi - 3, xi + 3], L[yi + 3, xi - 3]) - L[yi - 1:yi + 2, xi - 1:xi + 2].min()
    gaps = 0
    n = 0
    for t in np.linspace(0.08, 0.92, 120):
        xi = int(round(0.25 * w + t * 0.55 * w))
        yi = int(round(0.2 * h + t * 0.55 * h))
        if not disc[yi, xi]:
            continue
        n += 1
        if depth(L1, yi, xi) < 0.5 * depth(L0, yi, xi):
            gaps += 1
    assert n > 60 and gaps == 0
    assert np.abs(out - img).max() > 0.02                         # the area was still flattened


def _face(h=220, w=220):
    """A soft face-like disc (light skin, a low-contrast round gradient) with a soft pink blush blob."""
    img = np.full((h, w, 3), (0.42, 0.45, 0.52), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - w / 2, yy - h / 2)
    disc = d < 0.4 * w
    s = np.clip(d / (0.4 * w), 0, 1) ** 2 * 0.6 + (xx / w) * 0.4
    skin = np.stack([0.99 - 0.08 * s, 0.90 - 0.10 * s, 0.84 - 0.09 * s], -1)
    blush = np.exp(-((xx - 0.38 * w) ** 2 + (yy - 0.58 * h) ** 2) / (2 * (0.07 * w) ** 2))[..., None]
    skin = skin * (1 - 0.5 * blush) + np.array([0.98, 0.70, 0.70], np.float32) * 0.5 * blush
    img[disc] = skin[disc]
    ring = (d >= 0.4 * w) & (d < 0.4 * w + 2.5)
    img[ring] = (0.3, 0.18, 0.15)
    return np.clip(img, 0, 1).astype(np.float32), disc


def test_cel_treats_a_soft_face_gently_without_force():
    img, disc = _face()
    out, notes = deai.cel(img, tiers=2, min_frac=0.001, max_frac=0.9)
    core = cv2.erode(disc.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    assert np.abs(out - img)[core].max() > 0.01, notes             # changed without --force
    gy, gx = np.gradient(_lab(out)[..., 0])
    # no hard tier edge anywhere on the face (the blush stays a soft shape)
    assert np.hypot(gx, gy)[core].max() < 3.0
    out_f, _ = deai.cel(img, tiers=2, force=True, amount=0.5, min_frac=0.001, max_frac=0.9)
    gy, gx = np.gradient(_lab(out_f)[..., 0])
    assert np.hypot(gx, gy)[core].max() < 3.0


def test_cel_leaves_no_small_tier_islands_on_mottled_cloth():
    h, w = 240, 240
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blot = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6)
    blot /= blot.std()
    v = 0.45 - 0.25 * (xx / w) + 0.05 * blot                       # dark cloth: a gradient plus mottling
    img = np.dstack([v * 0.9, v * 0.85, v]).astype(np.float32)
    box = np.zeros((h, w), bool)
    box[20:220, 20:220] = True
    out, _ = deai.cel(img, box, tiers=3, force=True, min_frac=0.001, max_frac=0.9)
    L = _lab(out)[..., 0][30:210, 30:210]
    Lin = _lab(img)[..., 0][30:210, 30:210]
    assert np.abs(L - Lin).max() > 1.0
    t = (np.percentile(L, 20) + np.percentile(L, 80)) / 2
    for b in (L < t, L >= t):
        n, cc, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), connectivity=4)
        assert st[1:, 4].min() >= 150, sorted(st[1:, 4])[:5]


def _ring(m, r=3):
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    u = m.astype(np.uint8)
    return cv2.dilate(u, k).astype(bool) & ~cv2.erode(u, k).astype(bool)


def test_reink_skips_highlight_shapes_inside_one_material():
    h, w = 240, 240
    img = np.full((h, w, 3), (0.35, 0.6, 0.35), np.float32)          # a green ground
    img[30:210, 30:210] = (0.72, 0.70, 0.90)                         # a lavender blouse
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hl = ((xx - 100) / 10) ** 2 + ((yy - 110) / 30) ** 2 < 1         # a lighter highlight shape on it
    img[hl] = (0.95, 0.94, 0.99)
    sh = ((xx - 160) / 14) ** 2 + ((yy - 150) / 35) ** 2 < 1         # and a darker shadow shape
    img[sh] = (0.52, 0.49, 0.70)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    out, _ = deai.reink(img)
    assert np.abs(out - img)[_ring(hl)].max() < 0.04
    assert np.abs(out - img)[_ring(sh)].max() < 0.04
    blouse = np.zeros((h, w), bool)
    blouse[30:210, 30:210] = True
    L0, L1 = _lab(img)[..., 0], _lab(out)[..., 0]
    assert (L0 - L1)[_ring(blouse)].max() > 10                        # the blouse against the ground is inked


def test_reink_leaves_no_light_specks_beside_the_line():
    h, w = 200, 200
    sup = 4
    yy, xx = np.mgrid[0:h * sup, 0:w * sup].astype(np.float32) / sup
    d = (xx - 0.25 * yy) - 80                                         # a slanted edge, anti-aliased
    big = np.where((d > 0)[..., None], np.float32([0.82, 0.77, 0.79]), np.float32([0.33, 0.32, 0.34]))
    big[(d > 0) & (d < 1.5)] = (0.99, 0.97, 0.97)                     # a bright rim-light fringe on the shirt
    img = cv2.resize(big.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    out, _ = deai.reink(img)
    L1 = _lab(out)[..., 0]
    L0 = _lab(img)[..., 0]
    inked = 0
    for y in range(20, 180):
        x0 = int(80 + 0.25 * y)
        row = L1[y, x0 - 12:x0 + 12]
        k = int(np.argmin(row[4:-4])) + 4
        if row[k] < L0[y, x0 - 12:x0 + 12].min() - 3:
            inked += 1
        # no pixel beside the line is lighter than both the line and the colour beyond it
        assert row[k + 1:k + 5].max() <= max(row[k + 7], row[k]) + 2.0, (y, np.round(row, 1))
        assert row[k - 4:k].max() <= max(row[k - 7], row[k]) + 2.0, (y, np.round(row, 1))
    assert inked > 100
