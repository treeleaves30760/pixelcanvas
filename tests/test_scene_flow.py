"""Real CPU scene draws. The CodefyUI gallery checks live in the codefyui-pixelcanvas repository."""

import numpy as np
import pytest

from pixelcanvas import scene_flow


@pytest.mark.parametrize("kit", scene_flow.KITS)
def test_scene_kit_rgb(kit):
    image = scene_flow.generate_scene(kit=kit, width=144, height=96)
    assert image.shape == (96, 144, 3)
    assert image.dtype == np.uint8
    assert image.reshape(-1, 3).std(axis=0).max() > 1


def test_camera_kit_and_time_each_change_the_picture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def draw(**params):
        return scene_flow.generate_scene(width=160, height=112, **params)

    day = draw(kit="classroom")
    assert np.array_equal(day, draw(kit="classroom"))
    for variant in [draw(kit="beach"), draw(kit="classroom", time="night"),
                    draw(kit="classroom", framing="wide"), draw(kit="classroom", framing="low-angle")]:
        assert np.mean(np.max(np.abs(day.astype(int) - variant), axis=2) > 10) > .1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("params", [{"kit": "my custom scene"}, {"time": "noon"}, {"framing": []},
                                    {"width": True}, {"width": 768.0}, {"height": 95}, {"width": 769},
                                    {"height": "240"}, {"width": 768, "height": 513}])
def test_bad_scene_requests_never_build_geometry(params, monkeypatch):
    monkeypatch.setattr(scene_flow.scene3d, "build_kit", lambda *args: pytest.fail("invalid request reached engine"))
    with pytest.raises(ValueError):
        scene_flow.generate_scene(**params)
