"""Local tracing spends the tracer's budget on the box, in original canvas coordinates."""
from dataclasses import replace

import numpy as np
import pytest

from pixelcanvas import stroke_flow_doc as schema
from pixelcanvas.stroke_flow import (StrokeDocument, StrokePath, dumps_paths, loads_paths, render_paths,
                                     trace_paths)
from pixelcanvas.stroke_region import append_paths, trace_region


def test_offset_thin_stroke_in_strided_source_matches_local_trace():
    rgb = np.full((134, 1001, 3), 245, np.uint8)[:, ::-1]
    rgb[90:92, 822:885] = (31, 64, 113)
    rgb[:, 140:146] = 0  # outside box
    snapshot = rgb.copy()
    rgb.setflags(write=False)
    box = (809, 69, 903, 115)
    x, y, right, bottom = box
    crop = trace_paths(rgb[y:bottom, x:right])
    detail = trace_region(rgb, box=box)
    assert (detail.width, detail.height) == (1001, 134)
    assert crop.paths and detail.paths == tuple(
        replace(p, points=tuple((px + x, py + y) for px, py in p.points)) for p in crop.paths)
    assert any(p.color == (31, 64, 113) for p in detail.paths)
    assert loads_paths(dumps_paths(detail)) == detail
    image = render_paths(detail, background=None)
    assert image[90:92, 850, 3].max() > 0
    assert not image[:, :x, 3].any() and not image[:, right:, 3].any()
    np.testing.assert_array_equal(rgb, snapshot)


@pytest.mark.parametrize("w,h", [(1, 1), (1, 13), (17, 1), (120, 65)])
def test_flat_crop_against_contrasting_surround_has_no_synthetic_perimeter(w, h):
    rgb = np.full((h + 10, w + 23, 3), (252, 250, 244), np.uint8)
    rgb[4:4 + h, 7:7 + w] = (3, 22, 59)
    d = trace_region(rgb, box=(7, 4, 7 + w, 4 + h))
    assert d == StrokeDocument(w + 23, h + 10, ())


def test_full_frame_is_stock_tracer_in_original_order_and_budget():
    rgb = np.full((60, 130, 3), 240, np.uint8)
    rgb[11:13, 4:121] = 0
    rgb[32:57, 70:73] = (168, 41, 56)
    stock = trace_paths(rgb)
    assert len(stock.paths) >= 2
    assert trace_region(rgb, box=[0, 0, 130, 60]) == stock
    assert trace_region(rgb, box=(0, 0, 130, 60), max_paths=1).paths == stock.paths[:1]


@pytest.mark.parametrize("rgb", [None, np.zeros((3, 4), np.uint8), np.zeros((3, 4, 4), np.uint8),
                                 np.zeros((3, 4, 3), np.float32), np.empty((0, 3, 3), np.uint8),
                                 np.broadcast_to(np.uint8(0), (1, 4097, 3)),
                                 np.broadcast_to(np.uint8(0), (2049, 2048, 3))])
def test_invalid_or_oversize_source_is_not_accepted_for_a_tiny_crop(rgb):
    with pytest.raises(ValueError):
        trace_region(rgb, box=(0, 0, 1, 1))


@pytest.mark.parametrize("box", [None, (0, 1), [0] * 5, "0,0,1,1", (-1, 0, 1, 1), (0, -1, 1, 1),
                                 (0, 0, 14, 1), (0, 0, 1, 9), (0, 2, 1, 2), (3, 2, 2, 4),
                                 (0, 0, 1.0, 1), (False, 0, 1, 1), (0, np.bool_(True), 1, 3)])
def test_invalid_box_is_not_rounded_clamped_or_reversed(box):
    with pytest.raises(ValueError, match="box"):
        trace_region(np.zeros((8, 13, 3), np.uint8), box=box)


@pytest.mark.parametrize("limit", [0, schema.MAX_PATHS + 1, False, 4.5])
def test_trace_limit_applies_even_to_blank_crop(limit):
    with pytest.raises(ValueError, match="max_paths"):
        trace_region(np.zeros((8, 13, 3), np.uint8), box=(0, 0, 1, 1), max_paths=limit)


def record(name="p0001", color=(178, 69, 35), hidden=False):
    return StrokePath(name, ((2, 5), (12, 5)), (3, 4), color, hidden)


def test_append_paints_above_base_and_keeps_coincident_and_hidden_paths():
    base = StrokeDocument(18, 11, [record()])
    top = StrokeDocument(18, 11, [record(color=(28, 98, 136)), record("ghost", hidden=True)])
    originals = dumps_paths(base), dumps_paths(top)
    result = append_paths(base, top, prefix="ink-")
    assert result.paths[0] is base.paths[0]
    assert result.paths[1:] == (replace(top.paths[0], id="ink-p0001"), replace(top.paths[1], id="ink-ghost"))
    np.testing.assert_array_equal(render_paths(result)[5, 6], top.paths[0].color)
    assert loads_paths(dumps_paths(result)) == result == append_paths(base, top, prefix="ink-")
    with pytest.raises(ValueError, match="ink-p0001"):
        append_paths(result, top, prefix="ink-")
    assert (dumps_paths(base), dumps_paths(top)) == originals
    assert append_paths(base, StrokeDocument(18, 11, ()), prefix="ok") == base


@pytest.mark.parametrize("prefix", [None, "", "cap/", "雪", "x" * 64])
def test_invalid_prefix_or_overlong_combined_id_fails(prefix):
    d = StrokeDocument(4, 5, [record()])
    with pytest.raises(ValueError, match="id"):
        append_paths(d, d, prefix=prefix)


def test_append_validates_document_types_and_exact_canvas_dimensions():
    d = StrokeDocument(3, 4, ())
    for a, b in ((None, d), (d, {}), (d, StrokeDocument(4, 3, ()))):
        with pytest.raises(ValueError):
            append_paths(a, b, prefix="local-")


def test_combined_path_count_cannot_silently_truncate():
    d = StrokeDocument(32, 32, [record(str(i)) for i in range(schema.MAX_PATHS // 2 + 1)])
    with pytest.raises(ValueError, match="path count"):
        append_paths(d, d, prefix="more-")


def test_combined_work_budget_is_checked_even_for_hidden_paths():
    d = StrokeDocument(1024, 1024, [StrokePath(str(i), [(5, 5), (980, 980)], [2, 2], (0, 0, 0), True)
                                    for i in range(10)])
    with pytest.raises(ValueError, match="budget"):
        append_paths(d, d, prefix="more-")
