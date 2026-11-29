"""Run from the checkout with a torch-capable PixelCanvas host Python."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from pixelcanvas.comfy_install import install
from pixelcanvas.photo_flow import recolor_seed
from pixelcanvas.stroke_flow import StrokeDocument, StrokePath, dumps_paths, edit_paths, loads_paths, render_paths, trace_paths
from pixelcanvas.stroke_sculpt import bend_paths, select_mask

# Load the pack by directory, like ComfyUI, rather than importing a checkout-only namespace.
ROOT = Path(__file__).resolve().parents[1]
PACK_KEY = str(ROOT).replace(".", "_x_")
spec = importlib.util.spec_from_file_location(PACK_KEY, ROOT / "__init__.py")
pack = importlib.util.module_from_spec(spec)
sys.modules[PACK_KEY] = pack
spec.loader.exec_module(pack)
NODES, NAMES = pack.NODE_CLASS_MAPPINGS, pack.NODE_DISPLAY_NAME_MAPPINGS
image_frames = importlib.import_module(PACK_KEY + ".bridge").image_frames


def call(name, **kwargs):
    node = NODES["PixelCanvas" + name]()
    return getattr(node, node.FUNCTION)(**kwargs)


def drawings():
    # Rectangular, asymmetric frames (one blank catches accidental batch broadcasting).
    images = torch.full((2, 65, 113, 3), 255, dtype=torch.uint8)
    images[0, 9:13, 9:85] = torch.tensor([11, 24, 16], dtype=torch.uint8)
    images[0, 30:61, 48:52] = 38
    return images


def style(docs, **overrides):
    inputs = dict(documents=docs, selection="all", path_ids="", box="", operation="style",
                  color="#186e79", width_scale=1.25, move_x=3, move_y=-2)
    return call("Edit", **dict(inputs, **overrides))[0]


def test_trace_edit_render_round_trip_against_core():
    image = drawings()
    before = image.clone()
    docs, = call("Trace", image=image, max_paths=20)
    assert torch.equal(image, before)
    assert isinstance(docs, tuple) and tuple(dumps_paths(trace_paths(f.numpy(), max_paths=20)) for f in before) == docs
    assert loads_paths(docs[0]).paths and not loads_paths(docs[1]).paths
    edited = style(docs)
    assert docs[0] != edited[0] and docs[1] == edited[1]
    old = loads_paths(docs[0]).paths[0]
    new = loads_paths(edited[0]).paths[0]
    assert new.id == old.id and new.color == (24, 110, 121)
    np.testing.assert_allclose(new.points, np.array(old.points) + [3, -2])
    np.testing.assert_allclose(new.widths, np.array(old.widths) * 1.25)
    image, mask = call("Render", documents=edited, background="#efdfcf")
    assert image.shape == (2, 65, 113, 3) and mask.shape == (2, 65, 113)
    for x in image, mask:
        assert x.dtype == torch.float32 and x.is_contiguous() and x.device.type == "cpu"
        assert x.min() >= 0 and x.max() <= 1
    assert mask[0].max() > 0 and mask[1].max() == 0
    for i, s in enumerate(edited):
        d = loads_paths(s)
        np.testing.assert_array_equal(np.rint(image[i].numpy() * 255), render_paths(d, background="#efdfcf"))
        np.testing.assert_array_equal(np.rint(mask[i].numpy() * 255), render_paths(d, background=None)[..., 3])
    inspected = call("Inspect", documents=edited)
    text, summary = inspected["result"]
    assert summary.startswith("Frame 1: 113 x 65") and old.id in summary
    assert inspected["ui"]["text"] == [text] and len(json.loads(text)) == 2
    assert call("Import", text=text) == (edited,)
    # Single-image export is exactly the native document, not a host envelope or path.
    text = call("Inspect", documents=edited[:1])["result"][0]
    assert dumps_paths(loads_paths(text)) == text and call("Import", text=text) == (edited[:1],)


def test_exact_photo_overlay_has_independent_coverage_and_checks_batch_alignment():
    images = drawings()
    docs, = call("Trace", image=images, max_paths=20)
    docs = style(docs)
    result, coverage = call("Render", documents=docs, background="ignored", reference=images)
    for i, text in enumerate(docs):
        doc = loads_paths(text)
        np.testing.assert_array_equal(np.rint(result[i].numpy() * 255), render_paths(doc, background=images[i].numpy()))
        np.testing.assert_array_equal(np.rint(coverage[i].numpy() * 255), render_paths(doc, background=None)[..., 3])
    for bad in (images[:1], images[:, :-1], images[..., 0], images.transpose(1, 2)):
        with pytest.raises(ValueError, match="match the document batch"):
            call("Render", documents=docs, background="#112233", reference=bad)


def test_select_edit_visibility_branch_and_empty_mask():
    docs, = call("Trace", image=drawings()[:1], max_paths=20)
    paths = loads_paths(docs[0]).paths
    assert len(paths) > 1
    one, = call("Select", documents=docs, selection="ids in box", path_ids=paths[-1].id, box="0,0,113,65")
    assert loads_paths(one[0]).paths == paths[-1:]
    hidden = style(one, operation="hide")
    assert loads_paths(hidden[0]).paths[0].hidden
    _, mask = call("Render", documents=hidden, background="#000000")
    assert mask.count_nonzero() == 0
    assert style(hidden, operation="show") == one
    deleted = style(docs, operation="delete", selection="ids", path_ids=paths[0].id)
    assert loads_paths(deleted[0]).paths == paths[1:]
    assert loads_paths(docs[0]).paths == paths
    empty, = call("Select", documents=docs, selection="box", path_ids="", box="-20,-20,-1,-1")
    assert loads_paths(empty[0]).paths == ()
    with pytest.raises(ValueError, match="unknown path id"):
        style(docs, selection="ids", path_ids="missing")
    with pytest.raises(ValueError, match="box"):
        style(docs, selection="box", box="0,0,0,0")


@pytest.mark.parametrize("selection", ["ids", "ids in box"])
def test_ids_never_select_unrelated_strokes_in_other_frames(selection):
    imgs = drawings()
    # Same path IDs in both nonempty frames but different geometry, plus a blank frame.
    imgs = torch.cat([imgs[:1], imgs[:1].flip(2), imgs[1:]])
    docs, = call("Trace", image=imgs, max_paths=20)
    first, second = (loads_paths(s).paths[0] for s in docs[:2])
    assert first.id == second.id and first.points != second.points and not loads_paths(docs[2]).paths
    selectors = dict(selection=selection, path_ids=first.id, box="0,0,113,65")
    with pytest.raises(ValueError, match="Split the IMAGE batch"):
        style(docs, **selectors)
    with pytest.raises(ValueError, match="Split the IMAGE batch"):
        call("Select", documents=docs, **selectors)
    assert style(docs[:1], **selectors) != docs[:1]


def two_lines():
    return StrokeDocument(20, 10, [StrokePath(f"p000{i}", [(1, y), (17, y)], [2, 3], (4, 5, 6))
                                   for i, y in enumerate((2, 7), start=1)])


def test_split_and_edit_suffix_without_changing_other_ids():
    doc = two_lines()
    docs, = call("Import", text=dumps_paths(doc))
    result, = call("Split", documents=docs, path_id="p0001", new_id="tail", at=.25)
    prefix, suffix, other = loads_paths(result[0]).paths
    assert (prefix.id, suffix.id, other.id) == ("p0001", "tail", "p0002")
    assert prefix.points[-1] == suffix.points[0] == (5, 2)
    assert prefix.widths[-1] == suffix.widths[0] == 2.25
    assert other == doc.paths[1] and docs == (dumps_paths(doc),)
    hidden = style(result, selection="ids", path_ids="tail", operation="hide")
    assert [p.hidden for p in loads_paths(hidden[0]).paths] == [False, True, False]


def test_pick_reports_every_crossing_and_passes_unrounded_fraction_to_split():
    base = two_lines().paths[0]
    top = StrokePath("cross", [(5, 0), (5, 9)], [3, 3], (10, 20, 30))
    docs = (dumps_paths(StrokeDocument(20, 10, (base, top))),)
    report, path_id, at = call("Pick", documents=docs, x=5, y=2, radius=0)
    hits = json.loads(report)
    assert [h["id"] for h in hits] == ["cross", "p0001"]
    assert hits[0] == {"id": path_id, "point_px": [5, 2], "distance_px": 0, "at": at, "can_split": True}
    assert at == 2 / 9
    split, = call("Split", documents=docs, path_id=path_id, at=at, new_id="tail")
    assert [p.id for p in loads_paths(split[0]).paths] == [base.id, "cross", "tail"]
    assert call("Pick", documents=docs, x=19, y=9, radius=1) == ("[]", "", 0.0)
    endpoint_report, endpoint_id, endpoint_at = call("Pick", documents=docs, x=5, y=9, radius=8)
    endpoint, nearby = json.loads(endpoint_report)
    assert endpoint["at"] == 1 and not endpoint["can_split"] and nearby["can_split"]
    assert (endpoint_id, endpoint_at) == ("cross", 0.0)
    with pytest.raises(ValueError):
        call("Split", documents=docs, path_id=endpoint_id, new_id="tail", at=endpoint_at)
    with pytest.raises(ValueError, match="one drawing"):
        call("Pick", documents=docs * 2, x=5, y=2, radius=0)


def test_split_refuses_multiple_frames_with_same_id():
    doc = dumps_paths(two_lines())
    with pytest.raises(ValueError, match="one drawing"):
        call("Split", documents=(doc, doc), path_id="p0001", new_id="tail", at=.5)


@pytest.mark.parametrize("overrides", [{"path_id": "missing"}, {"new_id": "p0002"}, {"at": 1.0}])
def test_split_rejects_invalid_request(overrides):
    args = dict(documents=(dumps_paths(two_lines()),), path_id="p0001", new_id="tail", at=.5)
    with pytest.raises(ValueError):
        call("Split", **dict(args, **overrides))


def test_masked_bend_pins_ends_and_pairs_each_frame_even_with_shared_ids():
    source = two_lines()
    docs = (dumps_paths(source),) * 2
    # Noncontiguous float64; the pixel just below 0.5 must not round up to 0.5.
    mask = torch.zeros(2, 20, 10, dtype=torch.float64).transpose(1, 2)
    mask[0, 2, 9] = mask[1, 7, 9] = 0.5
    mask[1, 2, 9] = np.nextafter(0.5, 0.)
    before = mask.clone()
    result = style(docs, mask=mask, operation="bend", move_x=0, move_y=-2)
    for i, text in enumerate(result):
        expected = bend_paths(source, ids=[source.paths[i].id], delta=(0, -2), at=.5, radius=.3)
        assert text == dumps_paths(expected)
        new, old = loads_paths(text).paths[i], source.paths[i]
        assert new.points != old.points and new.points[::len(new.points)-1] == old.points
        assert loads_paths(text).paths[1-i] == source.paths[1-i]
    assert torch.equal(mask, before) and docs == (dumps_paths(source),) * 2
    with pytest.raises(ValueError, match="Split the IMAGE batch"):
        style(docs, mask=mask, selection="ids", path_ids="p0001", operation="bend")
    # Boolean mask and another selector intersect; empty selection is never 'all'.
    assert style(docs[:1], mask=mask[:1].bool(), selection="ids", path_ids="p0002") == docs[:1]
    assert style(docs[:1], mask=mask[:1].bool(), selection="box", box="0,5,20,10", operation="delete") == docs[:1]
    with pytest.raises(ValueError, match="unknown path id"):
        style(docs[:1], mask=mask[:1].bool(), selection="ids", path_ids="missing")


@pytest.mark.parametrize("mask", [torch.zeros(1, 10, 20), torch.zeros(2, 20, 10), torch.zeros(10, 20),
    torch.zeros(2, 10, 20, 1), torch.zeros(2, 10, 20, dtype=torch.uint8), torch.empty(2, 10, 20, device="meta"),
    *[torch.full((2, 10, 20), v) for v in (-0.1, 1.1, float("nan"), float("inf"))]])
def test_bad_mask_never_broadcast_or_ignored(mask):
    with pytest.raises(ValueError, match="MASK"):
        style((dumps_paths(two_lines()),) * 2, operation="hide", mask=mask)


def test_glaze_gui_graph_uses_photo_mask_to_edit_whole_lines():
    from PIL import Image

    graph = json.loads((ROOT / "example_workflows/Re-ink the mug glaze.json").read_text())
    nodes = {n['id']: n for n in graph['nodes']}
    for link, src, slot, dst, inlet, port_type in graph['links']:
        out, inp = nodes[src]['outputs'][slot], nodes[dst]['inputs'][inlet]
        assert link in out['links'] and inp['link'] == link and inp['type'] == out['type'] == port_type
    # Drive the actual nodes from the GUI's saved links and positional widget values.
    mug = Image.open(ROOT.parents[1] / 'examples/stroke-flow/mug.jpg').convert('RGB')
    values = {1: (torch.from_numpy(np.array(mug))[None],)}
    wires = {link: (src, slot) for link, src, slot, *_ in graph['links']}
    for i in (2, 3, 4, 5):
        node = nodes[i]
        cls = NODES[node['type']]
        args = {}
        for port in node['inputs']:
            if port['link'] is not None:
                src, slot = wires[port['link']]
                args[port['name']] = values[src][slot]
        widgets = [k for k in cls.INPUT_TYPES()['required'] if k not in args]
        assert len(widgets) == len(node['widgets_values'])
        args.update(zip(widgets, node['widgets_values']))
        values[i] = getattr(cls(), cls.FUNCTION)(**args)
    assert wires[nodes[4]['inputs'][1]['link']] == (3, 1)
    doc = loads_paths(values[2][0][0])
    selected = select_mask(doc, values[3][1][0].numpy() >= .5)
    assert 0 < len(selected) < len(doc.paths)
    expected = edit_paths(doc, ids=selected, color='#8546a8')
    assert values[4][0] == (dumps_paths(expected),)
    np.testing.assert_array_equal((values[5][0][0].numpy() * 255).round(), render_paths(expected, background='#fff8ea'))


def test_tiled_quantization_matches_eager_for_float64_ties_and_checks_last_row():
    # Width/height span several tiles; values on either side of a tie must not first narrow to float32.
    values = np.array([0.5, np.nextafter(0.5, 0.0), np.nextafter(0.5, 1.0)])
    image = torch.from_numpy(np.broadcast_to(values, (1, 67, 13, 3)).copy())
    expected = np.rint(image[0].numpy() * 255).astype(np.uint8)
    np.testing.assert_array_equal(next(image_frames(image)), expected)
    image[0, -1, -1, -1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        list(image_frames(image))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.uint8])
def test_noncontiguous_channel_order_and_dtypes(dtype):
    base = torch.zeros((1, 3, 9, 5), dtype=dtype)
    base[:, 0] = 200 if dtype == torch.uint8 else 0.5
    image = base.permute(0, 2, 3, 1)
    if image.is_floating_point():
        image.requires_grad_()
    frame, = image_frames(image)
    assert frame.shape == (9, 5, 3) and frame.dtype == np.uint8 and frame.flags.c_contiguous
    assert list(frame[0, 0]) == [200 if dtype == torch.uint8 else 128, 0, 0]
    frame.fill(0)
    assert image.max() > 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1 + 1.e-14])
def test_float_must_be_finite_normalized(value):
    with pytest.raises(ValueError, match="finite"):
        list(image_frames(torch.full((1, 1, 2, 3), value, dtype=torch.float64)))


@pytest.mark.parametrize("shape", [(4, 5, 3), (1, 3, 9, 5), (1, 9, 5, 4), (0, 3, 3, 3),
                                    (9, 2, 2, 3), (1, 4097, 1, 3), (1, 0, 3, 3), (4, 1025, 1024, 3)])
def test_tensor_limits_before_materializing(shape):
    with pytest.raises(ValueError):
        list(image_frames(torch.tensor(1.0).expand(shape)))


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.bool])
def test_other_dtypes_rejected(dtype):
    with pytest.raises(ValueError, match="normalized float or a uint8"):
        list(image_frames(torch.ones((1, 1, 1, 3), dtype=dtype)))


def test_import_rejects_malformed_and_mismatched_batches():
    a = json.loads(dumps_paths(trace_paths(np.zeros((8, 12, 3), np.uint8))))
    bad = json.dumps(a).replace('"width": 12', '"width": 12, "width": 24')
    for text in (bad, f"[{bad}]", "/tmp/picture.json", "[]", "{}", json.dumps([a] * 9),
                 json.dumps([a, dict(a, height=2)]), json.dumps(dict(a, version=737)),
                 json.dumps([dict(a, width=2048, height=2048)] * 2), " " * (16 * 1024 * 1024 + 1)):
        with pytest.raises(ValueError):
            call("Import", text=text)


def test_array_elements_preserve_core_json_checks():
    doc = dumps_paths(trace_paths(np.zeros((9, 4, 3), np.uint8)))
    # No stripping/allocation of a large nested element before core limits are applied.
    inflated = "{" + " " * (8 * 1024 * 1024) + doc[1:]
    for text in (inflated, "[" + inflated + "]", f"[{doc},]", f"[{doc}] junk", f"[{doc}{doc}]"):
        with pytest.raises(ValueError):
            call("Import", text=text)
    assert call("Import", text=f"\n [ {doc}\t,\r {doc}  ] ") == ((doc, doc),)


def test_copied_pack_imported_as_standalone_directory(tmp_path, monkeypatch):
    custom_nodes = tmp_path / "ComfyUI" / "custom_nodes"
    custom_nodes.mkdir(parents=True)
    dest = install(custom_nodes, ROOT)
    monkeypatch.chdir(tmp_path)
    # The real v1 loader uses spec_from_file_location on this __init__, not a top-level `nodes` import.
    key = str(dest).replace(".", "_x_")
    spec = importlib.util.spec_from_file_location(key, dest / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, key, mod)
    search_path = list(sys.path)
    try:
        spec.loader.exec_module(mod)
        assert mod.NODE_CLASS_MAPPINGS.keys() == NODES.keys()
        assert mod.NODE_CLASS_MAPPINGS["PixelCanvasTrace"].__module__ == key + ".nodes"
        assert list(sys.path) == search_path
        docs, = mod.NODE_CLASS_MAPPINGS["PixelCanvasTrace"]().trace(drawings()[:1], 20)
        assert loads_paths(docs[0]).paths
        assert {p.name for p in (dest / "example_workflows").glob("*.json")} == {
            p.name for p in (ROOT / "example_workflows").glob("*.json")}
        assert not (dest / "examples").exists() and not (dest / "tests").exists()
    finally:
        for name in list(sys.modules):
            if name.startswith(key + "."):
                del sys.modules[name]


def test_registry_and_photo_cpu_parity():
    assert set(NODES) == set(NAMES) == {"PixelCanvas" + s for s in
                                        ("Trace", "Select", "Edit", "Pick", "Split", "Render", "Inspect", "Import", "RecolorRegion")}
    source = drawings()
    rgb, mask = call("RecolorRegion", image=source, seed_x=400, seed_y=160,
                     target="#58a176", tolerance=32, contiguous=True)
    assert rgb.shape == source.shape and mask.shape == source.shape[:-1]
    assert rgb.dtype == mask.dtype == torch.float32 and mask[0].count_nonzero() > 0
    for i, frame in enumerate(source):
        expected, selected = recolor_seed(frame.numpy(), (400, 160), "#58a176", 32, True)
        np.testing.assert_array_equal(np.rint(rgb[i].numpy() * 255), expected)
        np.testing.assert_array_equal(mask[i].numpy(), selected)


def test_example_editor_workflow_matches_api_graph_and_node_schema():
    graph = json.loads((ROOT / "example_workflows/Trace and edit strokes.json").read_text())
    prompt = json.loads((ROOT / "api_prompts/trace_edit_api.json").read_text())["prompt"]
    assert graph["version"] == 0.4 and graph["config"] == {} and graph["groups"] == []
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert sorted(nodes) == sorted(map(int, prompt))
    for n in nodes.values():
        api = prompt[str(n["id"])]
        assert n["type"] == api["class_type"]
        cls = NODES.get(n["type"])
        if cls is None:
            assert n["type"] in {"LoadImage", "PreviewImage", "PreviewAny"}
            continue
        assert [o["type"] for o in n["outputs"]] == list(cls.RETURN_TYPES)
        ports = cls.INPUT_TYPES()["required"]
        assert set(api["inputs"]) == set(ports)
        widgets = [api["inputs"][k] for k in ports if k not in {i["name"] for i in n["inputs"]}]
        assert widgets == n["widgets_values"]
    for link, src, slot, dst, inlet, port_type in graph["links"]:
        out = nodes[src]["outputs"][slot]
        inp = nodes[dst]["inputs"][inlet]
        assert link in out["links"] and inp["link"] == link and out["type"] == port_type
        assert inp["type"] in (port_type, "*")
        assert prompt[str(dst)]["inputs"][inp["name"]] == [str(src), slot]
