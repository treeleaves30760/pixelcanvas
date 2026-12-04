"""cel in over mode (rebuild.py): a line-art figure rebuilt as flat colour shapes under its own lines; tells."""
import os

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import rebuild
from pixelcanvas.project import Project

from .finish_helpers import cwd_module, ok, run  # noqa: F401


def _lab(img):
    return cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2Lab)


def character(h=260, w=220, seed=0):
    """A generated-looking character on an off-white ground: an airbrushed skin head with a soft blush and an eye,
    a shaded blue body with a thin gold trim, dark outlines with a light fringe, a red mark on the ground; every
    pixel carries a little colour noise."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 253 / 255, np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    head = np.hypot(xx - 110, yy - 85) < 55
    s = np.clip((xx - 60) / 110.0, 0, 1)
    skin = np.stack([0.99 - 0.10 * s, 0.86 - 0.12 * s, 0.78 - 0.11 * s], -1)
    blush = np.exp(-((xx - 88) ** 2 + (yy - 100) ** 2) / (2 * 8.0 ** 2))[..., None]
    skin = skin * (1 - 0.55 * blush) + np.float32([0.97, 0.62, 0.64]) * 0.55 * blush
    img[head] = skin[head]
    body = (yy > 140) & (yy < 250) & (np.abs(xx - 110) < 60 + (yy - 140) * 0.15)
    sb = np.clip((xx - 50) / 140.0, 0, 1)
    cloth = np.stack([0.30 - 0.12 * sb, 0.42 - 0.15 * sb, 0.85 - 0.25 * sb], -1)
    img[body] = cloth[body]
    trim = body & (np.abs(yy - 200) < 1.5)
    img[trim] = (0.90, 0.75, 0.30)
    eye = ((xx - 128) / 9) ** 2 + ((yy - 78) / 6) ** 2 < 1
    img[eye] = (0.15, 0.10, 0.12)
    img[(np.abs(xx - 131) < 1.5) & (np.abs(yy - 76) < 1.5)] = (1.0, 1.0, 1.0)
    fig = head | body
    k3 = np.ones((3, 3), np.uint8)
    ring = cv2.dilate(fig.astype(np.uint8), k3, iterations=2).astype(bool) & ~cv2.erode(
        fig.astype(np.uint8), k3).astype(bool)
    img[ring] = (0.28, 0.16, 0.14)
    fringe = cv2.dilate(ring.astype(np.uint8), k3).astype(bool) & ~ring & ~fig
    img[fringe] = 0.93
    mark = (xx > 12) & (xx < 50) & (yy > 12) & (yy < 22)
    img[mark] = (0.86, 0.16, 0.22)
    img = img + rng.normal(0, 1.2 / 255, img.shape).astype(np.float32)
    parts = dict(head=head, body=body, trim=trim, eye=eye, ring=ring, mark=mark, fig=fig, fringe=fringe,
                 blush=blush[..., 0] > 0.5)
    return np.clip(img, 0, 1).astype(np.float32), parts


def _flat_share(img, m):
    u8 = np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    rng = np.zeros(u8.shape[:2], np.uint8)
    for c in range(3):
        rng = np.maximum(rng, cv2.dilate(u8[..., c], k5) - cv2.erode(u8[..., c], k5))
    return float((rng <= 1)[m].mean())


def _inner(m, r=4):
    return cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def test_flat_rebuild_flattens_the_figure_and_keeps_its_lines():
    img, P = character()
    out, info = rebuild.rebuild(img, flat=True)
    inside = _inner(P["fig"], 4)
    assert _flat_share(out, inside) > 2 * _flat_share(img, inside) + 0.3
    u = lambda a: len(np.unique(np.round(a[inside] * 255).astype(int), axis=0))  # noqa: E731
    assert u(out) * 4 < u(img)                                     # (soft transitions keep their own pixels)
    L0, L1 = _lab(img)[..., 0], _lab(out)[..., 0]
    assert np.median(L1[P["ring"]]) < 40                          # the outline is still drawn
    assert np.median(L1[P["ring"]]) < np.median(L0[P["ring"]]) + 6
    # the gold trim and the eye keep their own colours
    assert np.abs(out[P["trim"] & _inner(P["body"], 6)] - np.float32([0.90, 0.75, 0.30])).max(-1).mean() < 0.12
    assert L1[_inner(P["eye"], 1)].mean() < 30


def test_rebuild_makes_the_ground_one_colour_and_keeps_marks_on_it():
    img, P = character()
    g = rebuild.ground(img)
    assert g["found"] and not g["flat"]
    out, info = rebuild.rebuild(img)
    assert info["ground"]["after"].tolist() == [1.0, 1.0, 1.0]
    ground = ~cv2.dilate((P["fig"] | P["ring"] | P["mark"]).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    assert (out[ground] == 1.0).all()
    assert rebuild.ground(out)["flat"]
    # the light fringe beside the outline went to the ground colour
    assert out[P["fringe"]].min(-1).mean() > 0.97
    # the red mark on the ground keeps its own pixels; only the ground round it changed
    assert np.array_equal(out[P["mark"]], img[P["mark"]])
    assert info["kept"]["lettering and marks"] > 0


def test_rebuild_keeps_a_blush_soft():
    img, P = character()
    out, info = rebuild.rebuild(img)
    assert info.get("blush_px", 0) > 0
    lab = _lab(out)
    zone = cv2.dilate(P["blush"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & _inner(P["head"], 3)
    gy, gx = np.gradient(cv2.GaussianBlur(lab[..., 1], (0, 0), 0.5))
    assert np.hypot(gx, gy)[zone].max() < 4.0                     # no hard-edged disc
    skin = _inner(P["head"], 3) & ~zone & ~cv2.dilate(P["eye"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert lab[..., 1][P["blush"]].mean() > np.median(lab[..., 1][skin]) + 3   # still a pink tint


def test_rebuild_stays_in_its_region_and_is_deterministic():
    img, P = character()
    m = np.zeros(img.shape[:2], bool)
    m[:, :110] = True
    out, _ = rebuild.rebuild(img, m)
    assert np.array_equal(out[:, 110:], img[:, 110:])
    assert np.abs(out[:, :100] - img[:, :100]).max() > 0.02
    out2, _ = rebuild.rebuild(img, m)
    assert np.array_equal(out, out2)


def test_strength_gives_fewer_colours():
    img, P = character()
    _, lo = rebuild.rebuild(img, strength=0.0)
    _, hi = rebuild.rebuild(img, strength=1.0)
    assert hi["colours"] < lo["colours"]


def test_a_dark_red_lining_stays_apart_from_a_black_coat():
    h, w = 200, 200
    img = np.full((h, w, 3), 254 / 255, np.float32)
    rng = np.random.default_rng(2)
    img[30:180, 30:100] = (0.10, 0.09, 0.10)                      # a black coat
    img[30:180, 100:170] = (0.30, 0.10, 0.12)                     # its dark red lining
    img[30:180, 98:102] = (0.03, 0.02, 0.03)
    img += rng.normal(0, 1.5 / 255, img.shape).astype(np.float32)
    out, _ = rebuild.rebuild(np.clip(img, 0, 1))
    lab = _lab(out)
    a, b = np.median(lab[60:150, 45:85], axis=(0, 1)), np.median(lab[60:150, 115:155], axis=(0, 1))
    assert np.sqrt(((a - b) ** 2).sum()) > 8


def test_edge_width_tells_a_sharp_edge_from_a_blurred_one():
    img = np.zeros((120, 120, 3), np.uint8)
    img[:, 60:] = 230
    img[30:90, 20:40] = 200
    sharp = rebuild.edge_width(img)
    blurred = rebuild.edge_width(cv2.GaussianBlur(img, (0, 0), 2.5))
    assert sharp < 1.6 and blurred > 2.5 * sharp


def test_area_measures_report_the_cel_signature():
    img, P = character()
    out, _ = rebuild.rebuild(img)
    b, a = rebuild.area_measures(img, P["fig"]), rebuild.area_measures(out, P["fig"])
    assert a["colours_px"] < b["colours_px"]
    assert a["edge_w"] < 2.0


@pytest.mark.usefixtures("cwd_module")
def test_cli_tells_cel_undo_and_bad_input(tmp_path):
    os.chdir(tmp_path)
    img, P = character()
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save("gen.png")
    ok("new", "pic", "--ref", "gen.png", "--mode", "over")
    out = ok("tells")
    assert "plain ground: yes" in out and "not exactly flat" in out and "flat area" in out, out
    assert out.splitlines()[-1].startswith("NEXT: pixelcanvas cel"), out
    out = ok("cel")
    assert "cel: rebuilt" in out and "inside the figure: flat area" in out and "edge width" in out, out
    assert "kept its own pixels" in out and "lettering and marks" in out, out
    assert "-> 255,255,255 (exactly flat)" in out, out
    p = Project.find("pic.pixelcanvas")
    assert p.layer("paint")[..., 3].max() > 0
    out = ok("tells")
    assert "exactly flat" in out and "not exactly flat" not in out, out
    code, out = run("cel", "--tiers", "2")
    assert code != 0 and "ERROR" in out and "EXAMPLE: pixelcanvas cel" in out, out
    code, out = run("cel", "--strength", "lots")
    assert code != 0 and "EXAMPLE:" in out, out
    code, out = run("cel", "--keep", "10,10")
    assert code != 0 and "EXAMPLE:" in out, out
    out = ok("cel", "0,0,500,1000", "--strength", "0.3", "--focus", "500,330")
    assert "cel: rebuilt" in out, out
    ok("undo", "2")
    p = Project.find("pic.pixelcanvas")
    assert p.layer("paint") is None or p.layer("paint")[..., 3].max() == 0


def test_a_plaid_keeps_its_pattern_and_a_gradient_beside_it_goes_flat():
    img, P = character()
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    plaid = P["body"] & (yy > 205) & (yy < 245) & (xx > 70) & (xx < 150)
    stripes = ((xx // 4) % 2 == 0) ^ ((yy // 4) % 2 == 0)
    img[plaid & stripes] = (0.85, 0.35, 0.55)
    img[plaid & ~stripes] = (0.95, 0.70, 0.80)
    out, info = rebuild.rebuild(img, flat=True)
    core = _inner(plaid, 6)
    assert np.abs(out[core] - img[core]).max() < 0.02              # the plaid is the design: kept
    assert info["kept"]["pattern"] > 0
    cloth = _inner(P["body"], 6) & (yy < 190)
    assert _flat_share(out, cloth) > _flat_share(img, cloth) + 0.3   # the airbrushed cloth above it is rebuilt


def test_a_small_mark_on_the_face_stays():
    img, P = character()
    nose = (np.abs(np.mgrid[0:260, 0:220][1] - 112) <= 1) & (np.abs(np.mgrid[0:260, 0:220][0] - 95) <= 1)
    img[nose] = img[nose] * 0.7 + np.float32([0.85, 0.45, 0.45]) * 0.3
    out, info = rebuild.rebuild(img)
    L0, L1 = _lab(img)[..., 0], _lab(out)[..., 0]
    ring = cv2.dilate(nose.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~cv2.dilate(
        nose.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    assert np.median(L1[ring]) - L1[nose].mean() > 0.6 * (np.median(L0[ring]) - L0[nose].mean())


def test_a_shape_takes_the_colour_of_its_own_pixels():
    img, P = character()
    out, _ = rebuild.rebuild(img)
    body = _inner(P["body"], 6) & ~cv2.dilate(P["trim"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    d = np.sqrt(((_lab(out)[body] - _lab(img)[body]) ** 2).sum(-1))
    assert np.median(d) < 10


def test_no_plain_ground_means_a_light_default_strength():
    img, P = character()
    img[:] = np.clip(img * 0.6 + np.float32([0.1, 0.3, 0.1]) * np.linspace(0, 1, img.shape[1])[None, :, None], 0, 1)
    _, info = rebuild.rebuild(img)
    assert not info.get("ground") and info["strength"] == 0.1


def test_keep_is_the_original_exactly():
    img, P = character()
    k = np.zeros(img.shape[:2], bool)
    k[40:130, 60:160] = True
    out, info = rebuild.rebuild(img, keep=k, flat=True)
    core = _inner(k, 4)
    assert np.array_equal(out[core], img[core])
    assert np.abs(out[P["body"] & ~k] - img[P["body"] & ~k]).max() > 0.02
    # a soft seam: the edge of the kept box blends over a few pixels, no step
    assert info["keep_px"] > 0


def test_fine_is_not_keep():
    img, P = character()
    f = np.zeros(img.shape[:2], bool)
    f[40:130, 60:160] = True
    out, _ = rebuild.rebuild(img, fine=f)
    assert not np.array_equal(out[_inner(f, 4)], img[_inner(f, 4)])


def test_ground_only_cleans_the_ground_and_leaves_the_figure():
    img, P = character()
    out, info = rebuild.rebuild(img, ground_only=True)
    inside = _inner(P["fig"], 2)
    assert np.array_equal(out[inside], img[inside])
    ground = ~cv2.dilate((P["fig"] | P["ring"] | P["mark"]).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    assert (out[ground] == 1.0).all()
    assert out[P["fringe"]].min(-1).mean() > 0.97
    assert np.array_equal(out[P["mark"]], img[P["mark"]])
    assert info["fringe_px"] > 0


def test_a_black_dress_with_folds_and_trims_stays():
    img, P = character()
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    dress = P["body"] & (yy > 150)
    shade = np.clip((xx - 50) / 140.0, 0, 1)[..., None]
    img[dress] = (np.float32([0.12, 0.10, 0.12]) * (1 - 0.5 * shade) + 0.02)[dress]
    fold = dress & (np.abs(xx - 0.4 * yy - 20) < 1.2)
    img[fold] = (0.20, 0.18, 0.21)
    out, info = rebuild.rebuild(img)
    assert info["kept"]["dark material"] > 0.05
    core = _inner(dress, 6)
    assert np.abs(out[core] - img[core]).max() < 0.02                # folds and trims on the black cloth kept


def test_detail_loss_names_the_spot_that_lost_thin_detail():
    img, P = character()
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    out = img.copy()
    lines = P["body"] & (((xx // 6) % 3) == 0) & (yy > 150) & (yy < 245)
    img2 = img.copy()
    img2[lines] = (0.10, 0.10, 0.20)
    d = rebuild.detail_loss(img2, img2)
    assert d["worst"] < 0.05 and not d["spots"]
    d = rebuild.detail_loss(img2, out)
    assert d["worst"] > rebuild.DETAIL_LOSS_WARN and d["spots"]
    (x0, y0, x1, y1), loss = d["spots"][0]                          # pixels, over the lost lines
    assert lines[y0:y1, x0:x1].any()


def test_reink_never_inks_the_plain_ground():
    from pixelcanvas import deai
    img, P = character()
    out, _ = deai.reink(img, min_contrast=20)
    ground = ~cv2.dilate((P["fig"] | P["ring"] | P["mark"]).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert np.abs(out[ground] - img[ground]).max() < 0.02


@pytest.mark.usefixtures("cwd_module")
def test_cli_cel_keep_ground_polygon_and_damage_spots(tmp_path):
    os.chdir(tmp_path)
    img, P = character()
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save("gen.png")
    ok("new", "pic", "--ref", "gen.png", "--mode", "over")
    out = ok("cel", "--keep", "300,150,700,450")
    assert "--keep:" in out and "kept the original exactly" in out, out
    assert "VIEW-SPOT" in out or "thin detail (lines, trims, creases, fine marks): no tile" in out, out
    ok("undo")
    out = ok("tells")
    assert out.splitlines()[-1].startswith("NEXT: pixelcanvas cel --ground"), out
    out = ok("cel", "--ground")
    assert "cel --ground" in out and "nothing inside the figure changed" in out, out
    assert out.splitlines()[-1].startswith("NEXT: pixelcanvas tells"), out
    out = ok("tells")
    assert "exactly flat" in out and "not exactly flat" not in out, out
    assert out.splitlines()[-1].startswith("NEXT: pixelcanvas cel ") and "--flat" in out, out
    out = ok("cel")
    assert "smoothed" in out and "new hard edges" in out, out
    ok("undo", "2")
    out = ok("cel", "--flat")
    assert "as flat shapes under its own lines (--flat)" in out, out
    ok("undo")
    out = ok("cel", "0,0 600,0 600,1000 0,1000")
    assert "cel: rebuilt" in out and "inside the region" in out, out
    ok("undo")


@pytest.mark.usefixtures("cwd_module")
@pytest.mark.parametrize("cmd", ["cel", "grade", "matte", "simplify", "reink", "deai"])
def test_every_retouch_command_takes_a_polygon(tmp_path, cmd):
    os.chdir(tmp_path)
    img, P = character()
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save("gen.png")
    ok("new", "pic", "--ref", "gen.png", "--mode", "over")
    code, out = run(cmd, "100,100 900,100 900,950 100,950")
    assert code == 0 and "unknown region" not in out and "ERROR" not in out, out


def test_the_default_keeps_gradients_and_removes_noise():
    img, P = character()
    out, info = rebuild.rebuild(img)
    assert info.get("smooth")
    head = _inner(P["head"], 6) & ~cv2.dilate(P["eye"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    # no new hard edge inside the airbrushed head or round the blush
    h = rebuild.new_hard_edges(img, out, _inner(P["fig"], 4))
    assert h["share"] < 0.002 and h["worst"] < rebuild.HARD_EDGES_WARN
    # the skin gradient stays a gradient: lightness still falls from left to right across the head
    L0, L1 = _lab(img)[..., 0], _lab(out)[..., 0]
    row = 85
    xs = [x for x in range(70, 150) if head[row, x]]
    assert L1[row, xs[-1]] < L1[row, xs[0]] - 3
    # the noise inside it is gone (pixel-to-pixel jitter much lower than the original's)
    j0 = np.abs(np.diff(L0[head.nonzero()[0].min():, :], axis=1))[head[head.nonzero()[0].min():, 1:]].mean()
    j1 = np.abs(np.diff(L1[head.nonzero()[0].min():, :], axis=1))[head[head.nonzero()[0].min():, 1:]].mean()
    assert j1 < 0.6 * j0
    # the blush is still a pink tint, the outline still drawn, the ground exactly one colour
    assert np.median(L1[P["ring"]]) < 40
    assert rebuild.ground(out)["flat"]


def test_the_flat_style_is_flatter_than_the_default():
    img, P = character()
    out_d, _ = rebuild.rebuild(img)
    out_f, _ = rebuild.rebuild(img, flat=True)
    fig = _inner(P["fig"], 4)
    assert _flat_share(out_f, fig) > _flat_share(out_d, fig) + 0.2


def test_new_hard_edges_finds_a_gradient_cut_into_bands():
    h, w = 160, 160
    xx = np.mgrid[0:h, 0:w][1].astype(np.float32)
    v = 0.3 + 0.5 * xx / w
    img = np.dstack([v, v * 0.9, v * 0.8]).astype(np.float32)
    bands = np.dstack([np.round(c * 5) / 5 for c in (v, v * 0.9, v * 0.8)]).astype(np.float32)
    assert rebuild.new_hard_edges(img, bands)["worst"] > rebuild.HARD_EDGES_WARN
    assert rebuild.new_hard_edges(img, img)["worst"] == 0.0


def test_dark_steps_lost_tells_a_crushed_black_from_kept_folds():
    h, w = 200, 200
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w, 3), 0.12, np.float32)
    img[((xx // 12) % 2) == 0] = 0.20                                 # folds: light-dark steps in black cloth
    crushed = np.full_like(img, 0.14)
    assert rebuild.dark_steps_lost(img, crushed)["worst"] > rebuild.DARK_LOST_WARN
    assert rebuild.dark_steps_lost(img, img)["worst"] < 0.05


def _sticker(inside, seed=4):
    """A figure on an off-white ground: a rounded mass with a dark outline whose inside is ``inside(yy, xx)`` (H x W
    x 3 at 4x supersampling, reduced with area averaging so every edge is anti-aliased), with a little noise."""
    h = w = 200
    s = 4
    yy, xx = np.mgrid[0:h * s, 0:w * s].astype(np.float32) / s
    big = np.full((h * s, w * s, 3), 254 / 255, np.float32)
    body = (np.abs(xx - 100) < 80) & (np.abs(yy - 100) < 80)
    big[body] = inside(yy, xx)[body]
    ring = body & ~((np.abs(xx - 100) < 78) & (np.abs(yy - 100) < 78))
    big[ring] = (0.12, 0.10, 0.18)
    img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    img = img + np.random.default_rng(seed).normal(0, 1.5 / 255, img.shape).astype(np.float32)
    inner = np.zeros((h, w), bool)
    inner[26:174, 26:174] = True
    return np.clip(img, 0, 1).astype(np.float32), inner


def test_a_pointed_highlight_keeps_a_clean_border():
    from pixelcanvas import lowdetail

    def inside(yy, xx):
        base = np.dstack([0.25 + 0 * xx, 0.35 + 0.1 * xx / 200, 0.75 + 0 * xx])
        # a light highlight shape with a pointed tip (a long thin triangle down the mass)
        tip = (yy > 40) & (yy < 150) & (np.abs(xx - 100) < 18 * (150 - yy) / 110)
        base[tip] = (0.45, 0.62, 0.95)
        return base
    img, inner = _sticker(inside)
    out, _ = rebuild.rebuild(img)
    assert lowdetail.roughness(out, inner) <= lowdetail.roughness(img, inner) + 1e-3
    assert rebuild.new_hard_edges(img, out, inner)["worst"] < rebuild.HARD_EDGES_WARN


def test_a_soft_two_colour_transition_gets_no_new_extreme():
    def inside(yy, xx):
        t = np.clip((xx - 80) / 40.0, 0, 1)[..., None]               # blue into near-white over 40 px
        return (np.float32([0.30, 0.40, 0.80]) * (1 - t) + np.float32([0.97, 0.96, 0.99]) * t).astype(np.float32)
    img, inner = _sticker(inside)
    out, _ = rebuild.rebuild(img)
    L0 = cv2.GaussianBlur(_lab(img)[..., 0], (0, 0), 0.7)
    L1 = _lab(out)[..., 0]
    k5 = np.ones((5, 5), np.uint8)
    over = np.maximum(L1 - cv2.dilate(L0, k5), cv2.erode(L0, k5) - L1)
    assert over[inner].max() < 3.0                                    # never lighter or darker than every pixel round it
    assert rebuild.new_hard_edges(img, out, inner)["share"] == 0.0


def _ground_effects(seed=5):
    """An off-white noisy ground with a dark-outlined figure, a soft orange glow ring on the ground (a spin ring) and
    a soft grey drop shadow under the figure; returns (picture, strength of the ring, strength of the shadow)."""
    h = w = 240
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 254 / 255, np.float32)
    ring = 0.5 * np.exp(-((np.hypot(xx - 60, yy - 60) - 30) / 6.0) ** 2)
    img = img * (1 - ring[..., None]) + np.float32([0.90, 0.55, 0.35]) * ring[..., None]
    shadow = 0.3 * np.exp(-((yy - 206) / 6.0) ** 2) * np.clip(1 - np.abs(xx - 170) / 50.0, 0, 1) * (yy > 200)
    img = img * (1 - shadow[..., None]) + np.float32([0.45, 0.45, 0.48]) * shadow[..., None]
    fig = (xx > 125) & (xx < 215) & (yy > 40) & (yy < 200)
    img[fig] = (0.85, 0.82, 0.92)
    edge = fig & ~((xx > 127) & (xx < 213) & (yy > 42) & (yy < 198))
    img[edge] = (0.15, 0.12, 0.16)
    img = img + np.random.default_rng(seed).normal(0, 1.2 / 255, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32), ring, shadow


@pytest.mark.parametrize("ground_only", [True, False])
def test_soft_effects_on_the_ground_keep_their_pixels(ground_only):
    img, ring, shadow = _ground_effects()
    out, info = rebuild.rebuild(img, ground_only=ground_only)
    shift = 1.0 - 254 / 255
    for eff in (ring, shadow):
        body = eff >= 0.15
        # the effect keeps its own graded pixels (only the ground's own shift; the default may smooth what touches
        # the figure), no fragments cut into it
        assert np.abs(out[body] - img[body] - shift).max() < (2.5 if ground_only else 10.0) / 255
        zone = cv2.dilate((eff > 0.01).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        assert rebuild.new_hard_edges(img, out, zone)["share"] == 0.0
    far = (ring < 1e-4) & (shadow < 1e-4) & ~cv2.dilate(
        (np.abs(img - 254 / 255).max(-1) > 0.03).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert (out[far] == 1.0).all()                                   # the plain ground: exactly white
    assert rebuild.ground(out)["flat"]
    assert info["ground"]["soft"] > 0


def test_cel_ground_reports_the_soft_effects_it_kept():
    img, _, _ = _ground_effects()
    _, notes = rebuild.cel(img, ground_only=True)
    assert any(n.startswith("soft effects on the ground") for n in notes), notes


def _lettering(seed=6):
    """A light-lavender figure (no outline) on an off-white ground; a red word with a white sticker outline runs
    from the ground into the figure, its white outline joining the ground."""
    h, w = 200, 300
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 254 / 255, np.float32)
    fig = (xx > 110) & (xx < 280) & (yy > 20) & (yy < 180)
    img[fig] = (0.86, 0.83, 0.93)
    letters = (np.abs(yy - 100) < 9) & (xx > 30) & (xx < 250)
    band = cv2.dilate(letters.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~letters
    img[band] = 0.995
    img[letters] = (0.75, 0.10, 0.20)
    img = img + np.random.default_rng(seed).normal(0, 1.0 / 255, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32), fig, band


@pytest.mark.parametrize("ground_only", [True, False])
def test_the_white_outline_of_lettering_is_not_ground(ground_only):
    img, fig, band = _lettering()
    band_in = band & cv2.erode(fig.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
    assert rebuild.ground(img)["mask"][band_in].mean() < 0.05
    out, _ = rebuild.rebuild(img, ground_only=ground_only)
    # the outline over the figure keeps its own pixels (the ground's shift at most): no jagged white cut
    assert np.abs(out[band_in] - img[band_in]).max() <= 1.6 / 255
    if ground_only:
        beside = cv2.dilate(band_in.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & fig & ~band
        assert np.array_equal(out[beside], img[beside])               # the shirt round it untouched


def _hatched(erase=False):
    """Smooth skin with faint blush hatching (short red strokes, about 5 times the noise) and a faint long seam."""
    def inside(yy, xx):
        base = np.dstack([np.full_like(xx, 0.97), 0.86 - 0.0004 * xx, 0.80 - 0.0003 * xx]).astype(np.float32)
        if not erase:
            for k in range(6):
                x0 = 60 + 7 * k
                hatch = (np.abs((xx - x0) - 0.3 * (yy - 60)) < 0.8) & (yy > 54) & (yy < 68)
                base[hatch] += np.float32([-0.02, -0.07, -0.055])
            seam = (np.abs(yy - 130) < 0.7) & (xx > 50) & (xx < 150)
            base[seam] += np.float32([-0.08, -0.08, -0.07])
        return base
    return _sticker(inside)


def test_short_faint_marks_are_kept_and_their_loss_warns():
    img, inner = _hatched()
    flat_img, _ = _hatched(erase=True)
    marks = np.abs(_lab(img) - _lab(flat_img)).sum(-1) > 1.0
    assert marks.sum() > 50
    out, info = rebuild.rebuild(img)
    before = np.abs(_lab(img) - _lab(flat_img)).sum(-1)[marks].mean()
    after = np.abs(_lab(out) - _lab(flat_img)).sum(-1)[marks].mean()
    assert after > 0.6 * before                                      # the strokes are still drawn
    assert info["kept"].get("fine marks", 0) > 0
    assert rebuild.detail_loss(img, out, inner)["worst"] <= rebuild.DETAIL_LOSS_WARN
    # the same marks erased: the thin-detail measure warns, with the box
    lost = rebuild.detail_loss(img, flat_img, inner)
    assert lost["worst"] > rebuild.DETAIL_LOSS_WARN and lost["spots"]


def _face_and_arm(eyes=True):
    """A figure on white: dark hair over a small face (two dark eyes) and a larger raised arm of skin beside it with
    nothing above it."""
    h, w = 320, 260
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w, 3), 1.0, np.float32)
    skin = np.float32([0.98, 0.84, 0.74])
    hair = (np.hypot(xx - 150, yy - 70) < 42) & (yy < 80)
    face = ((xx - 150) / 30) ** 2 + ((yy - 95) / 34) ** 2 < 1
    body = (np.abs(xx - 150) < 45) & (yy > 125) & (yy < 300)
    arm = (xx > 30) & (xx < 75) & (yy > 40) & (yy < 230)
    img[body] = (0.20, 0.30, 0.70)
    img[arm] = skin
    img[face] = skin
    img[hair] = (0.25, 0.15, 0.10)
    if eyes:
        for ex in (138, 162):
            img[((xx - ex) / 5) ** 2 + ((yy - 98) / 7) ** 2 < 1] = (0.15, 0.10, 0.20)
    img = img + np.random.default_rng(7).normal(0, 1.0 / 255, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32), face, arm


def test_the_face_guess_takes_the_face_not_a_raised_arm():
    img, face, arm = _face_and_arm()
    fig = ~rebuild.ground(img)["mask"]
    fg = rebuild.face_guess(_lab(img), fig)
    assert fg is not None and face[int(fg[1]), int(fg[0])] and fg[4]
    _, notes = rebuild.cel(img, measure=False)
    assert any("finest at" in n and "a pair of eyes" in n for n in notes), notes


def test_an_unsure_face_guess_says_so_and_names_fine():
    img, face, arm = _face_and_arm(eyes=False)
    _, notes = rebuild.cel(img, measure=False)
    line = [n for n in notes if n.startswith("finest at")][0]
    assert "unsure" in line and "--fine" in line, line
    fine = np.zeros(img.shape[:2], bool)
    fine[:, 100:] = True
    _, info = rebuild.rebuild(img, fine=fine)
    fx, fy, how = info["focus"]
    assert "--fine" in how and face[int(fy * img.shape[0]), int(fx * img.shape[1])]


def test_clean_ground_is_the_one_ground_clean():
    img, ring, _ = _ground_effects()
    out, changed, info = rebuild.clean_ground(img)
    assert info["found"] and changed.any()
    assert np.array_equal(out[~changed], img[~changed])              # nothing outside the ground and its fringe
    assert rebuild.ground(out)["flat"]
    full, _ = rebuild.rebuild(img, ground_only=True)
    assert np.array_equal(full, out)                                  # cel --ground is exactly this clean
    box = np.zeros(img.shape[:2], bool)
    box[:120, :120] = True
    part, ch2, _ = rebuild.clean_ground(img, box)
    assert not ch2[~box].any() and np.array_equal(part[~box], img[~box])
