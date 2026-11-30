"""Pixel geometry, edit locality, and portable replay of the in-memory workflow."""
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from pixelcanvas.ops import Stroke, apply_ops
from pixelcanvas.stroke_flow import (StrokeDocument, StrokePath, dumps_paths, edit_paths, loads_paths,
                                     path_anchor, render_paths, select_paths, trace_paths)


def two_lines():
    rgb = np.full((72, 120, 3), 255, np.uint8)
    rgb[12:16, 8:72] = (40, 70, 110)
    rgb[35:68, 90:95] = (110, 30, 12)
    return rgb


def test_trace_measures_geometry_width_and_color_in_original_image():
    rgb = two_lines()
    snapshot = rgb.copy()
    rgb.setflags(write=False)
    doc = trace_paths(rgb)
    assert (doc.width, doc.height) == (120, 72)
    top = max((p for p in doc.paths if p.color == (40, 70, 110)), key=lambda p: len(p.points))
    x, y = np.asarray(top.points).T
    assert x.max() - x.min() > 55
    assert np.all((12 <= y) & (y <= 16))
    assert 3.5 < np.median(top.widths) < 4.5
    bottom = max((p for p in doc.paths if p.color == (110, 30, 12)), key=lambda p: len(p.points))
    x, y = np.asarray(bottom.points).T
    assert np.ptp(y) > 26 and np.ptp(x) < 4
    assert np.median(bottom.widths) > np.median(top.widths)
    rendered = render_paths(doc)
    np.testing.assert_equal(rendered[14, 37], rgb[14, 37])
    np.testing.assert_equal(rendered[50, 92], rgb[50, 92])
    assert (rendered[25:32] == 255).all()
    # Trace has no global RNG dependency or alias to the caller's raster.
    assert dumps_paths(doc) == dumps_paths(trace_paths(rgb))
    assert trace_paths(rgb, max_paths=1).paths == doc.paths[:1]
    np.testing.assert_array_equal(rgb, snapshot)


def test_horizontal_rescaling_and_noncontiguous_input():
    rgb = np.full((127, 1027, 3), 255, np.uint8)
    rgb[41:48, 750:950] = (24, 34, 88)
    doc = trace_paths(rgb[:, ::-1])
    assert (doc.width, doc.height) == (1027, 127)
    p = max(doc.paths, key=lambda p: len(p.points))
    assert 78 < path_anchor(p)[0] < 278
    assert 40 < path_anchor(p)[1] < 49
    assert min(p.widths) > 4
    assert (render_paths(doc)[44, 180] != 255).any()


def test_anchor_is_arclength_not_middle_vertex_and_filter_intersection():
    left = StrokePath("left", [(0, 5), (2, 5), (30, 5)], [2, 2, 2], (0, 0, 0))
    right = StrokePath("right", [(28, 1)], [4], (2, 4, 6), True)
    doc = StrokeDocument(30, 10, [left, right])
    assert path_anchor(left) == (15, 5)
    assert path_anchor(right) == (28, 1)
    assert select_paths(doc, box=(15, 5, 29, 6)) == ("left",)
    assert select_paths(doc, box=(0, 0, 15, 8)) == ()
    assert select_paths(doc, ids=["right", "left", "left"]) == ("left", "right")
    assert select_paths(doc, ids=["right"], box=(15, 5, 29, 6)) == ()
    assert select_paths(doc, ids=[]) == ()


def test_selected_edits_move_only_whole_paths_and_are_replayable():
    doc = trace_paths(two_lines())
    old = dumps_paths(doc)
    top_ids = select_paths(doc, box=(0, 0, 75, 25))
    assert 0 < len(top_ids) < len(doc.paths)
    changed = edit_paths(doc, box=(0, 0, 75, 25), width_scale=1.5, color="#ed560d", translate=(2, 8))
    assert [p.id for p in changed.paths] == [p.id for p in doc.paths]
    for orig, new in zip(doc.paths, changed.paths):
        if orig.id not in top_ids:
            assert orig is new
            continue
        assert new.color == (237, 86, 13)
        np.testing.assert_allclose(new.widths, np.array(orig.widths) * 1.5)
        np.testing.assert_allclose(new.points, np.array(orig.points) + [2, 8])
    image = render_paths(changed)
    assert (image[14, 37] == 255).all() and tuple(image[22, 39]) == (237, 86, 13)
    np.testing.assert_equal(render_paths(doc)[32:], image[32:])
    assert dumps_paths(doc) == old
    saved = dumps_paths(changed)
    assert saved == dumps_paths(loads_paths(saved.encode("utf-8")))
    np.testing.assert_array_equal(render_paths(loads_paths(saved)), image)
    assert json.loads(saved)["paths"][0]["points"] == [list(p) for p in changed.paths[0].points]


def test_hide_delete_and_off_canvas_edits():
    doc = trace_paths(two_lines())
    ids = [doc.paths[0].id]
    hidden = edit_paths(doc, ids=ids, hidden=True)
    deleted = edit_paths(doc, ids=ids, delete=True)
    assert hidden.paths[0].hidden and ids[0] in select_paths(hidden)
    assert deleted.paths == doc.paths[1:]
    np.testing.assert_equal(render_paths(hidden), render_paths(deleted))
    assert edit_paths(hidden, ids=ids, hidden=False) == doc
    shifted = edit_paths(doc, ids=ids, translate=(-200, 0))
    assert shifted.paths[0].points[0][0] < 0
    np.testing.assert_equal(render_paths(shifted), render_paths(deleted))
    assert edit_paths(doc, ids=[], delete=True) == doc


def test_alpha_and_order_exact_engine_replay_and_photo_background():
    p = StrokePath("base", [(2.5, 5.5), (9.5, 5.5)], [4, 4], (20, 50, 70))
    q = StrokePath("dot", [(6.5, 5.5)], [3], (250, 90, 20))
    doc = StrokeDocument(11, 9, [p, q])
    overlay = render_paths(doc, background=None)
    layer = np.zeros((9, 11, 4), np.float32)
    apply_ops(layer, [Stroke(s.points, np.asarray(s.widths), s.color, brush="liner") for s in (p, q)])
    np.testing.assert_array_equal(overlay, (layer * 255).round().astype(np.uint8))
    assert tuple(overlay[5, 6]) == (250, 90, 20, 255)
    assert (overlay[0, 0] == 0).all() and ((overlay[..., 3] > 0) & (overlay[..., 3] < 255)).any()
    bg = np.arange(9 * 11 * 3).astype(np.uint8).reshape(9, 11, 3)
    bg.setflags(write=False)
    alpha = overlay[..., 3:] / 255
    rgb = render_paths(doc, background=bg)
    np.testing.assert_allclose(rgb, overlay[..., :3] * alpha + bg * (1 - alpha), atol=1.5)
    np.testing.assert_equal(rgb[0, 0], bg[0, 0])


def test_constructor_freezes_nested_inputs():
    points, widths, color = [[1, 2]], [3], [4, 5, 6]
    p = StrokePath("mark", points, widths, color)
    paths = [p]
    doc = StrokeDocument(20, 15, paths)
    points[0][0] = widths[0] = color[0] = 42
    paths.clear()
    assert (doc.paths[0].points, p.widths, p.color) == (((1., 2.),), (3.,), (4, 5, 6))
    with pytest.raises(FrozenInstanceError):
        doc.width = 7
    with pytest.raises(FrozenInstanceError):
        p.hidden = True


@pytest.mark.parametrize("h,w", [(1, 1), (1, 193), (87, 1), (2, 7), (37, 53)])
def test_blank_small_and_skinny(h, w):
    bg = np.full((h, w, 3), 123, np.uint8)
    d = trace_paths(bg)
    assert d.paths == ()
    assert render_paths(d).shape == bg.shape and (render_paths(d) == 255).all()
    assert not render_paths(d, background=None).any()
    np.testing.assert_equal(render_paths(d, background=bg), bg)
    assert loads_paths(dumps_paths(d)) == d


@pytest.mark.parametrize('rotate', [True, False])
def test_thin_strip_scales_diameter_perpendicular_to_the_trajectory(rotate):
    source = np.full((8, 4096, 3), 255, np.uint8)
    source[4:6, 512:3000] = 0
    d = trace_paths(source.transpose(1, 0, 2) if rotate else source)
    assert d.paths
    assert abs(np.median([w for p in d.paths for w in p.widths]) - 2) < .2


def test_one_pass_color_and_coverage_matches_both_renders(monkeypatch):
    from pixelcanvas import brush
    from pixelcanvas.stroke_flow import render_with_coverage
    doc = StrokeDocument(25, 30, [StrokePath('a', [[3, 12], [20, 16]], [1.23, 3.44], '#334499'),
                                 StrokePath('b', [[4, 12], [20, 15]], [1.25, 3.57], '#cc0088'),
                                 StrokePath('skip', [[3, 9]], [2.2], '#004499', True)])
    bg = np.random.default_rng(7).integers(256, size=(30, 25, 3), dtype=np.uint8)
    rgb = render_paths(doc, background=bg)
    alpha = render_paths(doc, background=None)[..., 3]
    calls = []
    render = brush.render_stroke
    def observe(st, shape):
        calls.append(st)
        return render(st, shape)
    monkeypatch.setattr(brush, 'render_stroke', observe)
    actual_rgb, actual_alpha = render_with_coverage(doc, background=bg)
    assert len(calls) == 2  # once per visible path, not once per output
    np.testing.assert_array_equal(actual_rgb, rgb)
    np.testing.assert_array_equal(actual_alpha, alpha)
