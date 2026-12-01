"""camera --frame: a shot fills the picture with the named figures; kit anchors to sit on."""
import numpy as np
import pytest

from pixelcanvas import pose3d as P3

from .test_draw_wear import draw, ok, state  # noqa: F401  (draw is a fixture)
from .test_pose3d import _scene


def _girl(cam, at=(330, 880), preset="wave"):
    return P3.solve_figure({"preset": preset, "at": list(at), "heads": 6.5, "yaw": 20}, cam, {}, {})


@pytest.mark.parametrize("shot", ["full", "cowboy", "medium", "bust", "closeup"])
def test_frame_fills_the_picture(shot):
    base = P3.Camera(1000, 800, 430, 1.3, 50)
    g = _girl(base)
    cam, lines = P3.frame_camera(base, [g], shot)
    assert cam.placer is base and lines
    pts, cuts = P3._frame_points(g, shot)
    U = cam.project_units(pts)
    top = U[:, 1].min()
    assert 30 <= top <= 120                      # head room
    assert 0 <= U[:, 0].min() and U[:, 0].max() <= 1000
    if cuts:
        assert cam.project_units(np.array(cuts))[:, 1].max() == pytest.approx(1000, abs=40)
    else:
        assert U[:, 1].max() == pytest.approx(960, abs=30)


def test_closer_shots_are_bigger():
    base = P3.Camera(1000, 1250, 700, 1.4, 40)
    g = _girl(base, (500, 1900), "look-back")
    sizes = []
    for shot in ("full", "cowboy", "medium", "bust", "closeup"):
        cam, _ = P3.frame_camera(base, [g], shot)
        a, b = cam.project_units(np.array([g["J"]["head-top"], g["J"]["chin"]]))
        sizes.append(b[1] - a[1])
    assert sizes == sorted(sizes)


def test_two_figures_both_in_frame():
    base = P3.Camera(1000, 800, 430, 1.3, 50)
    g = _girl(base)
    b = P3.solve_figure({"preset": "arms-crossed", "at": [680, 860], "heads": 6.5, "yaw": -25}, base, {}, {})
    cam, _ = P3.frame_camera(base, [g, b], "full")
    for r in (g, b):
        U = cam.project_units(np.array(list(r["J"].values())))
        assert U.min() >= 0 and U.max() <= 1000


def test_parse_frame():
    from pixelcanvas.draw_pose import parse_frame
    assert parse_frame("girl,boy:full") == {"who": ["girl", "boy"], "shot": "full"}
    assert parse_frame("close-up") == {"who": [], "shot": "closeup"}
    assert parse_frame("none") is None


def test_frame_resolves_after_figures_and_the_scene_follows(draw):
    _scene(draw)
    ok(draw("camera", "--horizon", "520", "--eye-height", "1.2", "--frame", "girl:full"))
    ok(draw("scene", "rooftop", "--ledge", "0.95", "--fence", "none"))
    out = ok(draw("pose", "girl", "--preset", "sit-ledge", "--on", "ledge", "--at", "520,860"))
    assert "seat on the ledge" in out and "framed full" in out
    st = state()
    cam = [e for e in st["draw"]["sketch"] if e["kind"] == "horizon"][0]["camera"]
    assert cam["frame"]["shot"] == "full" and cam["framed"]["z"] > 2
    out = ok(draw("render"))
    assert "painted again from the framed camera" in out
    assert st["draw"]["scene3d"].get("cam") != state()["draw"]["scene3d"].get("cam")
