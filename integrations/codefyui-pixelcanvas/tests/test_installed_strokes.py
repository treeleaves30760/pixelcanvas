"""Run in an isolated CodefyUI 3.5.0 backend *after* normal local pack installation."""

import json

import numpy as np
import pytest
import torch
from app.core.node_registry import registry
from app.core.runtime import initialize_runtime
from pixelcanvas import stroke_flow as flow


@pytest.fixture(scope="module", autouse=True)
def installed_pack():
    initialize_runtime()
    for name in ("TraceStrokes", "InspectStrokes", "EditStrokes", "PickStroke", "SplitStroke", "RenderStrokes"):
        assert registry.get("pixelcanvas:" + name), "Install the local Pixelcanvas Strokes pack first"


def execute(name, inputs, **params):
    return registry.get("pixelcanvas:" + name)().execute(inputs, params)


def document():
    left = flow.StrokePath("left", [(8, 8), (8, 24)], [2, 4], (20, 30, 40))
    right = flow.StrokePath("right", [(48, 8), (48, 24)], [3, 5], (90, 60, 30))
    return flow.StrokeDocument(64, 32, [left, right])


def test_reader_layouts_match_core_bytes_and_trace_does_not_mutate():
    from cdui_plugins.pixelcanvas.image_tensor import to_rgb_u8

    rgb = np.full((40, 64, 3), 255, dtype=np.uint8)
    rgb[7:31, 9:14] = (17, 35, 70)
    chw = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    expected = flow.trace_paths(rgb, max_paths=30)
    assert expected.paths
    for image in (chw, chw.float().div(255).unsqueeze(0).requires_grad_()):
        original = image.clone()
        result = execute("TraceStrokes", {"image": image}, max_paths=30)["document"]
        assert result == flow.dumps_paths(expected)
        assert torch.equal(image, original)
    near_half = torch.tensor([[[0.5 - 1e-10, 0.5]]], dtype=torch.float64)
    assert to_rgb_u8(near_half).tolist() == [[[127] * 3, [128] * 3]]
    gray = torch.tensor([[[0, 192]]], dtype=torch.uint8)
    assert to_rgb_u8(gray).tolist() == [[[0, 0, 0], [192, 192, 192]]]
    rgba = torch.tensor([[[80, 5]], [[20, 45]], [[0, 85]], [[0, 255]]], dtype=torch.uint8)
    assert to_rgb_u8(rgba).tolist() == [[[255, 255, 255], [5, 45, 85]]]


@pytest.mark.parametrize("image", [torch.zeros(2, 3, 8, 8), torch.zeros(16, 24, 3),
                                   torch.zeros(3, 0, 1), torch.tensor([[[float("nan")]]]),
                                   torch.full((3, 1, 1), -0.5), torch.ones(1, 4, 4, dtype=torch.long),
                                   torch.ones(1).expand(3, 4096, 4096)])
def test_invalid_images(image):
    with pytest.raises(ValueError):
        execute("TraceStrokes", {"image": image})


def test_inspect_id_box_page_and_anchor():
    inputs = {"document": flow.dumps_paths(document())}
    report = json.loads(execute("InspectStrokes", inputs, selection="ids", ids="right,left", limit=1, offset=1)["report"])
    assert (report["total"], report["selected"], report["width"], report["height"]) == (2, 2, 64, 32)
    assert report["paths"] == [{"id": "right", "points": 2, "anchor_px": [48, 16], "hidden": False,
                                "bounds_px": [48, 8, 48, 24], "color": "#5a3c1e", "width_range_px": [3, 5]}]
    box = json.loads(execute("InspectStrokes", inputs, selection="box", box="8,16,48,30")["report"])
    assert [p["id"] for p in box["paths"]] == ["left"]  # right boundary is excluded


@pytest.mark.parametrize("params,changes", [({"operation": "recolor", "color": "#b0182a"}, {"color": "#b0182a"}),
    ({"operation": "resize widths", "width_scale": 1.75}, {"width_scale": 1.75}),
    ({"operation": "translate", "dx": -3, "dy": 2.5}, {"translate": (-3, 2.5)}),
    ({"operation": "hide"}, {"hidden": True}), ({"operation": "show"}, {"hidden": False}),
    ({"operation": "delete"}, {"delete": True})])
def test_edit_only_selected_path_like_engine(params, changes):
    source = document()
    if params["operation"] == "show":
        source = flow.edit_paths(source, ids=["right"], hidden=True)
    inputs = {"document": flow.dumps_paths(source)}
    edited = execute("EditStrokes", inputs, selection="ids", ids="right", **params)["document"]
    assert edited == flow.dumps_paths(flow.edit_paths(source, ids=["right"], **changes))
    assert flow.loads_paths(edited).paths[0] == source.paths[0]
    assert inputs["document"] == flow.dumps_paths(source)


@pytest.mark.parametrize("name", ["PickStroke", "SplitStroke"])
def test_pick_and_split_reject_document_arrays(name):
    text = flow.dumps_paths(document())
    with pytest.raises(ValueError):
        execute(name, {"document": f"[{text},{text}]"}, path_id="left", new_id="tail", at=.5)


def test_split_then_recolor_suffix_by_id():
    doc = document()
    inputs = {"document": flow.dumps_paths(doc)}
    split = execute("SplitStroke", inputs, path_id="left", new_id="tail", at=.25)
    colored = execute("EditStrokes", split, selection="ids", ids="tail", color="#6d0482")
    prefix, suffix, other = flow.loads_paths(colored["document"]).paths
    assert prefix.id == "left" and prefix.color == doc.paths[0].color
    assert suffix.id == "tail" and suffix.color == (109, 4, 130)
    assert prefix.points[-1] == suffix.points[0] == (8, 12)
    assert prefix.widths[-1] == suffix.widths[0] == 2.5
    assert other == doc.paths[1] and inputs["document"] == flow.dumps_paths(doc)
    with pytest.raises(ValueError):
        execute("SplitStroke", inputs, path_id="left", new_id="right", at=.5)


@pytest.mark.asyncio
async def test_pick_crossing_to_split_over_native_ports():
    from app.core.graph_engine import execute_graph, validate_graph

    doc = document()
    top = flow.StrokePath("cross", [(0, 12), (60, 12)], [2, 2], (3, 4, 5))
    text = flow.dumps_paths(flow.StrokeDocument(doc.width, doc.height, (*doc.paths, top)))
    nodes = [{"id": key, "type": kind, "data": {"params": params}} for key, kind, params in (
        ("start", "Start", {}), ("doc", "TextInput", {"value": text}),
        ("pick", "pixelcanvas:PickStroke", {"x": 8, "y": 12, "radius": 0}),
        ("split", "pixelcanvas:SplitStroke", {"path_id": "left", "new_id": "tail", "at": .5}))]
    edges = [{"id": "go", "source": "start", "sourceHandle": "trigger", "target": "doc", "type": "trigger"}]
    edges.extend({"id": f"e{i}", "source": src, "sourceHandle": out, "target": dst, "targetHandle": inp}
                 for i, (src, out, dst, inp) in enumerate([("doc", "text", "pick", "document"),
                     ("doc", "text", "split", "document"), ("pick", "path_id", "split", "path_id"),
                     ("pick", "at", "split", "at")]))
    assert validate_graph(nodes, edges) == []
    result = await execute_graph(nodes, edges)
    hits = json.loads(result["pick"]["report"])
    assert [h["id"] for h in hits] == ["cross", "left"]
    assert hits[0]["at"] == result["pick"]["at"] == 8 / 60
    assert hits[0]["point_px"] == [8, 12]
    paths = flow.loads_paths(result["split"]["document"]).paths
    assert paths[:2] == doc.paths and [p.id for p in paths[2:]] == ["cross", "tail"]
    assert paths[-1].points[0] == (8, 12)
    endpoint = execute("PickStroke", {"document": text}, x=60, y=12, radius=16)
    first, second = json.loads(endpoint["report"])
    assert first["at"] == 1 and not first["can_split"] and second["can_split"]
    assert endpoint["path_id"] == "cross" and endpoint["at"] == 0.0
    miss = execute("PickStroke", {"document": text}, x=1, y=1, radius=0)
    assert miss == {"report": "[]", "path_id": "", "at": 0.0}
    with pytest.raises(ValueError):
        execute("SplitStroke", {"document": text, "path_id": miss["path_id"], "at": miss["at"]}, path_id="left")


@pytest.mark.parametrize("batch", [True, False])
def test_masked_bend_intersects_selection_and_keeps_unmatched(batch):
    from pixelcanvas.stroke_sculpt import bend_paths

    doc = document()
    text = flow.dumps_paths(doc)
    mask = torch.zeros(1, 64, 32, dtype=torch.float64).transpose(1, 2)
    mask[0, 16, 48] = .5
    mask[0, 16, 8] = np.nextafter(.5, 0.)
    before = mask.clone()
    inputs = {"document": text, "mask": mask[None] if batch else mask}
    out = execute("EditStrokes", inputs, operation="bend", dx=4, dy=-1)["document"]
    expected = bend_paths(doc, ids=["right"], delta=(4, -1), at=.5, radius=.3)
    assert out == flow.dumps_paths(expected)
    new = flow.loads_paths(out).paths[1]
    assert new.points != doc.paths[1].points and (new.points[0], new.points[-1]) == doc.paths[1].points
    assert flow.loads_paths(out).paths[0] == doc.paths[0]
    assert execute("EditStrokes", inputs, selection="box", box="0,0,20,32", operation="hide")["document"] == text
    with pytest.raises(ValueError, match="unknown path id"):
        execute("EditStrokes", inputs, selection="ids", ids="missing")
    assert torch.equal(mask, before) and inputs['document'] == text
    inputs['mask'] = inputs['mask'] >= .5
    assert execute("EditStrokes", inputs, selection="ids", ids="left", operation="delete")["document"] == text


@pytest.mark.parametrize("mask", [torch.zeros(3, 32, 64), torch.zeros(4, 32, 64), torch.zeros(32, 64),
    torch.zeros(2, 1, 32, 64), torch.zeros(1, 64, 32), torch.zeros(1, 32, 64, dtype=torch.uint8),
    torch.empty(1, 32, 64, device="meta"), *[torch.full((1, 32, 64), v) for v in (-1., 1.1, float('nan'), float('inf'))]])
def test_invalid_mask_never_changes_selection_to_all(mask):
    with pytest.raises(ValueError):
        execute("EditStrokes", {"document": flow.dumps_paths(document()), "mask": mask}, operation="delete")


def test_recolor_region_output_drives_whole_path_edit():
    # Only the anchor pixel of the right line is in this region; its ends are outside.
    photo = torch.zeros(3, 32, 64)
    photo[:, 16, 48] = 1.
    mask = execute("RecolorRegion", {"image": photo}, seed_x=762, seed_y=516, tolerance=0.)["mask"]
    assert mask.shape == (1, 32, 64) and mask.count_nonzero() == 1 and mask[0, 16, 48] == 1
    source = document()
    out = execute("EditStrokes", {"document": flow.dumps_paths(source), "mask": mask}, color="#8546a8")
    assert out["document"] == flow.dumps_paths(flow.edit_paths(source, ids=["right"], color="#8546a8"))


def test_render_and_overlay_parity():
    source = document()
    text = flow.dumps_paths(source)
    bg = np.full((32, 64, 3), (90, 30, 99), dtype=np.uint8)
    for extra, paper in [({}, "#fff8ea"), ({"background": torch.from_numpy(bg.copy()).permute(2, 0, 1)}, bg)]:
        image = execute("RenderStrokes", {"document": text, **extra}, paper="#fff8ea")["image"]
        assert image.is_contiguous() and image.dtype == torch.float32 and tuple(image.shape) == (3, 32, 64)
        pixels = image.permute(1, 2, 0).mul(255).round().byte().numpy()
        np.testing.assert_array_equal(pixels, flow.render_paths(source, background=paper))
    with pytest.raises(ValueError, match="size"):
        execute("RenderStrokes", {"document": text, "background": torch.empty(3, 32, 32, device="meta")})
    with pytest.raises(ValueError, match="[Pp]aper"):
        execute("RenderStrokes", {"document": text}, paper=None)


@pytest.mark.parametrize("params", [{"selection": "ids", "ids": "typo"}, {"selection": "ids", "ids": " "},
                                    {"selection": "box", "box": "0,0,nan,5"}, {"selection": "bogus"},
                                    {"operation": "recolor", "color": "not RGB"}, {"color": None}])
def test_bad_edit_does_not_fall_back_to_all(params):
    with pytest.raises(ValueError):
        execute("EditStrokes", {"document": flow.dumps_paths(document())}, **params)


@pytest.mark.parametrize("name", ["EditStrokes", "InspectStrokes", "PickStroke", "SplitStroke", "RenderStrokes"])
def test_document_ports_take_json_not_filenames(name):
    with pytest.raises(ValueError):
        execute(name, {"document": "drawing.json"})


@pytest.mark.asyncio
async def test_installed_gallery_graphs_load_and_validate():
    from app.api.routes_examples import list_examples, load_example
    from app.core.graph_engine import validate_graph

    gallery = {entry["path"] for entry in await list_examples() if entry["source"] == "plugin:pixelcanvas"}
    for slug in ("Ink-Edit", "Edit-Portable-JSON", "Generate-Scene", "Recolor-Region", "Glaze-Linework"):
        path = "plugin:pixelcanvas/Pixelcanvas/" + slug
        assert path in gallery
        graph = await load_example(path)
        assert validate_graph(graph["nodes"], graph["edges"]) == []
