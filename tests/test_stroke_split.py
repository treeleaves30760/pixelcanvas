"""Split portable geometry without changing the source document or its schema."""
import math

import numpy as np
import pytest

from pixelcanvas import stroke_flow_doc as schema
from pixelcanvas.stroke_flow import StrokeDocument, StrokePath, dumps_paths, edit_paths, loads_paths
from pixelcanvas.stroke_sculpt import split_path


def stroke(points, widths=None, *, id='pull', hidden=False):
    return StrokePath(id, points, widths or [2] * len(points), '#346890', hidden)


def split(doc, at):
    return split_path(doc, path_id='pull', new_id='tail', at=at)


def test_fraction_of_length_not_vertex_count_and_independent_portable_halves():
    before = stroke([(1, 2)], id='before')
    p = stroke([(-2, -3), (1, 1), (1, 12)], [2, 7, 18], hidden=True)
    after = stroke([(3, 4)], id='after')
    doc = StrokeDocument(8, 8, [before, p, after])
    saved = dumps_paths(doc)
    out = split(doc, .5)
    # Arc = 5 + 11; half lies three pixels into segment two, not at the corner.
    assert (out.width, out.height) == (8, 8)
    assert [q.id for q in out.paths] == ['before', 'pull', 'tail', 'after']
    assert out.paths[0] is before and out.paths[3] is after
    a, b = out.paths[1:3]
    assert a.points == ((-2., -3.), (1., 1.), (1., 4.)) and b.points == ((1., 4.), (1., 12.))
    assert a.widths == (2., 7., 10.) and b.widths == (10., 18.)
    assert a.color == b.color == p.color and a.hidden and b.hidden
    replay = loads_paths(dumps_paths(out))
    assert replay == out
    edited = edit_paths(replay, ids=['tail'], translate=(2, 0), hidden=False)
    assert edited.paths[1] is replay.paths[1] and edited.paths[2].points[0] == (3., 4.)
    assert dumps_paths(doc) == saved


def test_split_at_existing_vertex_and_not_at_neighboring_float():
    doc = StrokeDocument(4, 4, [stroke([(0, -1), (0, 0), (2, 0)], [2, 9, 1])])
    a, b = split(doc, 1/3).paths
    assert a.points == ((0., -1.), (0., 0.)) and b.points == ((0., 0.), (2., 0.))
    assert a.widths == (2., 9.) and b.widths == (9., 1.)
    # A distinct representable request immediately below the vertex stays below it.
    near, tail = split(doc, math.nextafter(1/3, 0.)).paths
    assert near.points[-1] == tail.points[0] and near.points[-1][1] < 0
    assert tail.points[1:] == b.points


@pytest.mark.parametrize('at,seam_width,head_widths,tail_widths', [
    (.25, 2, (1, 2), (2, 3, 5, 7, 9)),
    (.5, 3, (1, 3), (3, 5, 7, 9)),
    (.75, 8, (1, 3, 5, 7, 8), (8, 9)),
])
def test_width_discontinuity_shared_first_vertex_of_station_run(at, seam_width, head_widths, tail_widths):
    p = stroke([(0, 0), (4, 0), (4, 0), (4, 0), (4, 4)], [1, 3, 5, 7, 9])
    a, b = split(StrokeDocument(8, 8, [p]), at).paths
    assert a.points[-1] == b.points[0] and a.widths[-1] == b.widths[0] == seam_width
    assert a.widths == head_widths and b.widths == tail_widths
    if at == .5:
        assert a.points + b.points[1:] == p.points and a.widths + b.widths[1:] == p.widths


def test_exact_midpoint_after_long_segment_and_tiny_distinct_segments():
    h = 2**-53
    p = stroke([(0, 0)] + [(1, k*h) for k in range(9)] + [(0, 8*h)])
    a, b = split(StrokeDocument(2, 2, [p]), .5).paths
    assert a.points[-1] == b.points[0] == (1., 4*h)
    assert a.points + b.points[1:] == p.points


def test_distinct_tiny_segment_brackets_cut_inside_a_single_normalized_ulp():
    h = 2**-55
    p = stroke([(0, 0), (1, 0), (1, h), (0, h)], [2, 2, 8, 8])
    a, b = split(StrokeDocument(2, 2, [p]), .5).paths
    assert a.points[-1] == b.points[0] == (1., h/2)
    assert a.widths[-1] == b.widths[0] == 5.


def test_rounded_interior_cut_does_not_duplicate_an_identical_station():
    p = stroke([(16, 0), (20, 0), (24, 0)])
    a, b = split(StrokeDocument(32, 8, [p]), math.nextafter(.5, 1.)).paths
    assert a.points == p.points[:2] and b.points == p.points[1:]


def test_closed_prefix_is_not_degenerate():
    p = stroke([(0, 0), (2, 0), (0, 0), (0, 4)])
    a, b = split(StrokeDocument(8, 8, [p]), .5).paths
    assert a.points == p.points[:3] and b.points == p.points[2:]


@pytest.mark.parametrize('kwargs', [dict(path_id='missing'), dict(new_id='pull'), dict(new_id='occupied'),
                                    dict(path_id=None), dict(path_id=['pull']), dict(new_id='bad id'),
                                    dict(new_id=''), dict(new_id='a' * 65), dict(new_id=None), dict(at=True),
                                    dict(at=np.bool_(True)), dict(at=0), dict(at=1), dict(at=-.1), dict(at=1.1),
                                    dict(at=np.nan), dict(at=np.inf), dict(at='0.5')])
def test_invalid_requests_are_atomic(kwargs):
    doc = StrokeDocument(8, 8, [stroke([(1, 1), (4, 3)]), stroke([(1, 1)], id='occupied')])
    saved = dumps_paths(doc)
    args = dict(path_id='pull', new_id='tail', at=.5)
    args.update(kwargs)
    with pytest.raises(ValueError):
        split_path(doc, **args)
    assert dumps_paths(doc) == saved


@pytest.mark.parametrize('pts,at', [([(0, 0)], .5), ([(2, 3)] * 3, .1),
                                    ([(10, 2), (10, 2), (11, 2)], math.nextafter(0., 1.)),
                                    ([(10, 2), (11, 2), (11, 2)], math.nextafter(1., 0.)),
                                    ([(1, 1), (math.nextafter(1., 2.), 1)], .5)])
def test_zero_length_input_or_rounded_output(pts, at):
    p = stroke(pts, list(range(1, len(pts) + 1)))
    doc = StrokeDocument(8, 8, [p])
    saved = dumps_paths(doc)
    with pytest.raises(ValueError, match='zero-length'):
        split(doc, at)
    assert dumps_paths(doc) == saved


@pytest.mark.parametrize('limit,value,at', [('MAX_PATHS', 1, .5), ('MAX_POINTS', 3, .5),
                                           ('MAX_POINTS', 4, .25), ('MAX_TOTAL_AREA', 200, .5)])
def test_split_rechecks_document_budgets(monkeypatch, limit, value, at):
    doc = StrokeDocument(8, 8, [stroke([(0, 0), (4, 0), (8, 0)])])
    saved = dumps_paths(doc)
    monkeypatch.setattr(schema, limit, value)
    with pytest.raises(ValueError, match='budget'):
        split(doc, at)
    assert dumps_paths(doc) == saved


def test_vertex_split_uses_one_extra_point_in_document_not_two(monkeypatch):
    doc = StrokeDocument(8, 8, [stroke([(0, 0), (4, 0), (8, 0)])])
    monkeypatch.setattr(schema, 'MAX_POINTS', 4)
    assert sum(len(p.points) for p in split(doc, .5).paths) == 4
