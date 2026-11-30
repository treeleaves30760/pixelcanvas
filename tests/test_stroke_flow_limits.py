"""Validate before tracing, raster allocation, or accepting portable documents from other tools."""
import json

import numpy as np
import pytest

from pixelcanvas import stroke_flow_doc as schema
from pixelcanvas.stroke_flow import (MAX_JSON_BYTES, MAX_PATHS, MAX_PIXELS, MAX_SIDE, StrokeDocument,
                                     StrokePath, dumps_paths, edit_paths, loads_paths, render_paths,
                                     select_paths, trace_paths)


def mark():
    return StrokePath("a", [[.99999999, 0]], [2], [101, 99, 0])


def doc():
    return StrokeDocument(4, 6, [mark()])


def test_v1_minimal_golden_json_and_half_open_precision():
    d = doc()
    assert dumps_paths(d) == ('{"format":"pixelcanvas.stroke-paths","version":1,"width":4,"height":6,'
                              '"paths":[{"id":"a","points":[[0.99999999,0.0]],"widths":[2.0],'
                              '"color":[101,99,0],"hidden":false}]}')
    assert select_paths(d, box=(0, 0, 1, 1)) == ("a",)
    reordered = json.dumps(json.loads(dumps_paths(d)), indent=2, sort_keys=True)
    assert dumps_paths(loads_paths(reordered)) == dumps_paths(d)


@pytest.mark.parametrize("data", ["", b"\xff", "[]", 12, '{"format":"x","format":"y"}',
                                  '{"number":NaN}', '{"v":-Infinity}', '{"v":1e999}', '[' * 2000 + ']' * 2000,
                                  '{"v":' + '5' * 8192 + '}', b' ' * (MAX_JSON_BYTES + 1)],
                         ids=lambda v: repr(v)[:40])
def test_rejects_malformed_and_oversize_serialized_data(data):
    with pytest.raises(ValueError):
        loads_paths(data)


def test_caps_structure_before_decoding(monkeypatch):
    monkeypatch.setattr(schema.json, 'loads', lambda *a, **k: pytest.fail('unbounded parse'))
    with pytest.raises(ValueError, match="structure"):
        loads_paths("[" + "[]," * 90_000 + "0]")
    with pytest.raises(ValueError, match="structure"):
        loads_paths("[" + "0," * 250_000 + "0]")


@pytest.mark.parametrize("field,value", [("format", "other"), ("version", 2), ("version", True),
                                         ("width", 2.0), ("width", True), ("height", -1), ("height", MAX_SIDE + 1),
                                         ("paths", {}), ("paths", [None]), ("unexpected", 1)])
def test_rejects_wrong_document_fields(field, value):
    data = json.loads(dumps_paths(doc()))
    data[field] = value
    with pytest.raises(ValueError):
        loads_paths(json.dumps(data))


@pytest.mark.parametrize("field,value", [("id", []), ("id", "x" * 65), ("id", "bad id"), ("points", []),
                                         ("points", [[1, True]]), ("points", [[1, "2"]]), ("points", [[0, 1, 2]]),
                                         ("points", [[1e15, 0]]), ("points", [[float("nan"), 3]]),
                                         ("widths", []), ("widths", [0]), ("widths", [-2]), ("widths", [float("inf")]),
                                         ("widths", [schema.MAX_WIDTH + 1]), ("color", "#xyz123"),
                                         ("color", [256, 5, 2]), ("color", [2.5, 0, 2]), ("hidden", 0), ("seed", 1)])
def test_rejects_wrong_path_fields(field, value):
    data = json.loads(dumps_paths(doc()))
    data['paths'][0][field] = value
    with pytest.raises(ValueError):
        loads_paths(json.dumps(data))


def test_duplicate_ids_missing_fields_and_limits():
    data = json.loads(dumps_paths(doc()))
    p = data['paths'][0]
    data['paths'].append(p)
    with pytest.raises(ValueError, match="duplicate"):
        loads_paths(json.dumps(data))
    data['paths'] = [p] * (MAX_PATHS + 1)
    with pytest.raises(ValueError, match="paths"):
        loads_paths(json.dumps(data))
    data['paths'] = [p]
    del p['widths']
    with pytest.raises(ValueError, match="fields"):
        loads_paths(json.dumps(data))
    with pytest.raises(ValueError, match="points"):
        StrokePath("a", [(0, 0)] * (schema.MAX_PATH_POINTS + 1), [], [0, 0, 0])


def test_points_and_brush_work_caps():
    # Dense short pulls cost memory; wide bounding boxes cost supersampled masks; zigzags cost resampling.
    n = schema.MAX_PATH_POINTS
    points, widths = [[1, 1]] * n, [1] * n
    paths = [StrokePath(str(i), points, widths, [0, 0, 0]) for i in range(1 + schema.MAX_POINTS // n)]
    with pytest.raises(ValueError, match="budget"):
        StrokeDocument(2, 2, paths)
    with pytest.raises(ValueError, match="budget"):
        StrokeDocument(2048, 2048, [StrokePath('x', [[0, 0], [2000, 2000]], [1, 1], [0, 0, 0])])
    zig = StrokePath('zig', [[0, 0], [100, 0]] * 1024, [1] * 2048, [0, 0, 0])
    with pytest.raises(ValueError, match="budget"):
        StrokeDocument(101, 10, [zig])
    assert len(dumps_paths(StrokeDocument(2, 2, paths[:-1]))) < MAX_JSON_BYTES


@pytest.mark.parametrize("edit", [dict(width_scale=False), dict(width_scale=float('nan')), dict(width_scale=1e99),
                                  dict(width_scale=0), dict(width_scale=100), dict(translate='1,2'),
                                  dict(translate=(float('inf'), 0)), dict(translate=(1, 1e8)),
                                  dict(hidden=1), dict(delete=1), dict(delete=True, hidden=False),
                                  dict(delete=True, color='#010203'), dict(ids='a'), dict(ids=['missing']),
                                  dict(ids=[['nested']]), dict(box=(3, 3, 2, 4)), dict(box=(1, 2, 3)),
                                  dict(box=(float('nan'), 2, 3, 4)), dict(color=(1, 2, True))])
def test_edit_rejects_invalid_parameters_without_mutation(edit):
    d = doc()
    before = dumps_paths(d)
    with pytest.raises(ValueError):
        edit_paths(d, **edit)
    assert dumps_paths(d) == before


@pytest.mark.parametrize("image", [np.empty((0, 1, 3), np.uint8), np.empty((1, 0, 3), np.uint8),
                                   np.empty((8, 7), np.uint8), np.empty((8, 7, 4), np.uint8),
                                   np.empty((1, 2, 3), np.float32), object(),
                                   np.broadcast_to(np.uint8(2), (1, MAX_SIDE + 1, 3)),
                                   np.broadcast_to(np.uint8(2), (MAX_SIDE, 1 + MAX_PIXELS // MAX_SIDE, 3))])
def test_image_dimensions_and_type(image):
    with pytest.raises(ValueError):
        trace_paths(image)


@pytest.mark.parametrize("limit", [True, 0, -1, 1., 1 + MAX_PATHS])
def test_max_paths(limit):
    with pytest.raises(ValueError):
        trace_paths(np.zeros((1, 1, 3), np.uint8), max_paths=limit)


@pytest.mark.parametrize("bg", [False, [1, 1, -2], '#ab', np.zeros((4, 6, 3), np.uint8),
                                np.zeros((6, 4, 4), np.uint8), np.zeros((6, 4, 3), np.float32)])
def test_background(bg):
    with pytest.raises(ValueError):
        render_paths(doc(), background=bg)


def test_long_two_row_image_keeps_vertical_contrast():
    a = np.full((2, 4096, 3), 255, np.uint8)
    a[0] = 0
    d = trace_paths(a)
    assert d.paths and np.mean(render_paths(d)[0]) < 32
