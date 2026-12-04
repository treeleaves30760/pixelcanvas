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


def test_rebuild_flattens_the_figure_and_keeps_its_lines():
    img, P = character()
    out, info = rebuild.rebuild(img)
    inside = _inner(P["fig"], 4)
    assert _flat_share(out, inside) > 2 * _flat_share(img, inside) + 0.3
    u = lambda a: len(np.unique(np.round(a[inside] * 255).astype(int), axis=0))  # noqa: E731
    assert u(out) * 5 < u(img)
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
    out, info = rebuild.rebuild(img)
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
