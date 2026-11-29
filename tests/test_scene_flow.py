"""Real CPU scene draws, plus the native tensor boundary when running in a CodefyUI backend."""
import importlib
import json
from pathlib import Path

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


PACK = Path(__file__).resolve().parents[1] / "integrations" / "codefyui-pixelcanvas"


def _scene_gallery():
    return json.loads((PACK / "examples/Pixelcanvas/Generate-Scene/graph.json").read_text(encoding="utf-8"))


def test_thumbnails_are_preview_only():
    graph = _scene_gallery()
    nodes = {n['id']: n for n in graph['nodes']}
    upstream = {(e['target'], e['targetHandle']): (e['source'], e['sourceHandle'])
                for e in graph['edges'] if 'targetHandle' in e}
    for source, thumb, view in [('scene', 'source_thumb', 'source_view'), ('render', 'ink_thumb', 'ink_view')]:
        assert nodes[thumb]['type'] == 'AdaptiveAvgPool2d'
        assert nodes[thumb]['data']['params'] == {'output_width': 96, 'output_height': 60}
        assert upstream[thumb, 'tensor'] == (source, 'image')
        assert upstream[view, 'data'] == (thumb, 'tensor')
    assert upstream['trace', 'image'] == ('scene', 'image')
    assert upstream['write', 'image'] == ('render', 'image')


def test_codefy_gallery_scene_to_edited_pixels(monkeypatch):
    """Optional integration: exercise the shipped graph settings with real CodefyUI and real pack classes."""
    pytest.importorskip("app.core.node_base", reason="requires the CodefyUI backend")
    import torch

    monkeypatch.syspath_prepend(str(PACK.parent))
    node_path = PACK.name + ".nodes."
    scene_cls = importlib.import_module(node_path + "generate_scene").GenerateScene
    strokes = importlib.import_module(node_path + "strokes")
    graph = _scene_gallery()
    p = {node["id"]: node["data"]["params"] for node in graph["nodes"]}
    assert scene_cls.define_inputs() == []
    assert {d.name for d in scene_cls.define_params()} == set(p["scene"])
    image = scene_cls().execute({}, p["scene"])["image"]
    assert image.shape == (3, p["scene"]["height"], p["scene"]["width"])
    assert image.device.type == "cpu" and image.is_contiguous() and image.dtype == torch.float32
    assert 0 <= image.min() < image.max() <= 1
    traced = strokes.TraceStrokes().execute({"image": image}, p["trace"])
    edited = strokes.EditStrokes().execute(traced, p["edit"])
    assert traced["document"] != edited["document"]
    renderer = strokes.RenderStrokes()
    before = renderer.execute(traced, p["render"])["image"]
    result = renderer.execute(edited, p["render"])["image"]
    assert result.shape == image.shape and not torch.equal(result, before)
    ink = torch.tensor(list(bytes.fromhex(p["edit"]["color"][1:])))[:, None, None]
    ink_pixels = ((result * 255).round() == ink).all(dim=0)
    assert ink_pixels.sum() > 20
