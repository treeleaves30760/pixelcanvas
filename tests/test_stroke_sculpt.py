"""Contracts for host-side mask ownership and local, bounded v1 geometry edits."""
import math
from dataclasses import replace

import numpy as np
import pytest

from pixelcanvas import stroke_flow_doc as schema
from pixelcanvas.stroke_flow import (StrokeDocument, StrokePath, dumps_paths, loads_paths, path_anchor,
                                     render_paths, select_paths)
from pixelcanvas.stroke_sculpt import bend_paths, select_mask


def line(id='pull', points=((10, 20), (110, 20)), widths=(2, 6), hidden=False):
    return StrokePath(id, points, widths, '#245472', hidden)


def dot(id, x, y):
    return line(id, [(x, y)], [1])


@pytest.mark.parametrize('points,expected', [
    ([(i, i) for i in range(8, -1, -1)], (4., 4.)),  # exact interior vertex
    ([(.99999999, 0), (.99999999, 2)], (.99999999, 1.)),
    ([(0, 0), (math.nextafter(2., 0.), 0)], (math.nextafter(1., 0.), 0.)),
])
def test_anchor_mask_and_half_open_box_are_independent_of_traversal(points, expected):
    doc = StrokeDocument(9, 9, [line('forward', points, [2]*len(points)),
                                line('reverse', points[::-1], [2]*len(points))])
    assert [path_anchor(p) for p in doc.paths] == [expected, expected]
    x, y = map(math.floor, expected)
    mask = np.zeros((9, 9), bool)
    mask[y, x] = True
    assert select_mask(doc, mask) == select_paths(doc, box=(x, y, x+1, y+1)) == ('forward', 'reverse')
    assert not select_mask(doc, ~mask)


def test_mask_samples_anchor_not_vertices_or_painted_pixels():
    # The path crosses a selected pixel before turning. Its anchor after the turn
    # is also selected, though neither its middle vertex nor its bounds center is.
    path = line(points=[(0, 0), (0, 2), (10, 2)], widths=[3, 2, 3])
    doc = StrokeDocument(10, 6, [dot('right', 10, 1), path, dot('neg', -.1, 1),
                                 replace(dot('hidden', 4.99999999, 2.5), hidden=True),
                                 dot('bottom', 4, 6), dot('top', 4, -.01)])
    mask = np.zeros((6, 20), bool)[:, ::2]  # non-contiguous, non-square
    mask[2, 4] = True
    mask.setflags(write=False)
    assert select_mask(doc, mask) == ('pull', 'hidden')
    assert select_mask(doc, np.ones_like(mask)) == ('pull', 'hidden')
    crossing = np.zeros_like(mask)
    crossing[0, 0] = True
    assert select_mask(doc, crossing) == ()  # not intersection, cropping or feathering


@pytest.mark.parametrize('mask', [np.ones((3, 2), bool), np.ones((2, 3), np.uint8),
                                  np.ones((2, 3, 1), bool), [[True] * 3] * 2, None])
def test_invalid_mask(mask):
    with pytest.raises(ValueError, match='mask'):
        select_mask(StrokeDocument(3, 2, []), mask)


def test_two_station_tapered_bend_and_local_render():
    # Source x=10..110. At .4/radius .2 the shoulders are x=30 and 70,
    # and the peak is (50,40). Check the ease on each shoulder, not just the peak.
    doc = StrokeDocument(128, 80, [line(), line('rail', [(8, 66), (114, 66)], [3, 3])])
    saved = dumps_paths(doc)
    mask = np.zeros((80, 128), bool)
    mask[20, 60] = True  # select by half-arclength; bend somewhere else
    args = dict(ids=select_mask(doc, mask), delta=(0, 20), at=.4, radius=.2)
    new = bend_paths(doc, **args)
    p = new.paths[0]
    assert new.paths[1] is doc.paths[1] and (p.id, p.color) == (doc.paths[0].id, doc.paths[0].color)
    assert p.points[0] == (10., 20.) and p.points[-1] == (110., 20.)
    assert len(p.points) <= len(doc.paths[0].points) + 17
    x, y = np.array(p.points).T
    assert np.all(np.diff(x) > 0)
    np.testing.assert_allclose(p.widths, 2 + (x - 10) * .04)
    for where, height in [(30, 20), (35, 23.125), (40, 30), (45, 36.875), (50, 40),
                          (55, 36.875), (60, 30), (65, 23.125), (70, 20)]:
        assert np.any(np.isclose(x, where) & np.isclose(y, height))

    before, after = render_paths(doc), render_paths(new)
    assert tuple(after[39, 50]) == p.color and (after[20, 50] == 255).all()
    assert (after[23, 35] != 255).any() and (after[23, 65] != 255).any()
    np.testing.assert_array_equal(before[54:], after[54:])  # disjoint unselected rail
    assert dumps_paths(doc) == saved and dumps_paths(new) == dumps_paths(bend_paths(doc, **args))
    assert dumps_paths(loads_paths(dumps_paths(new))) == dumps_paths(new)


def test_bend_follows_arc_around_corner_and_keeps_repeated_stations_and_widths():
    points = [(0, 0), (0, 20), (0, 32), (0, 32), (0, 40), (8, 40), (40, 40), (60, 40)]
    widths = list(range(1, 9))
    p = line(points=points, widths=widths, hidden=True)
    doc = StrokeDocument(100, 80, [p])
    q, = bend_paths(doc, ids=['pull', 'pull'], at=.4, radius=.16, delta=(8, -4)).paths
    assert q.hidden and q.id == p.id and len(q.points) <= len(points) + 17
    originals = [q.widths.index(w) for w in widths]
    assert originals == sorted(originals) and originals[3] == originals[2] + 1
    expected = [(0, 0), (0, 20), (4, 30), (4, 30), (8, 36), (12, 38), (40, 40), (60, 40)]
    np.testing.assert_allclose([q.points[i] for i in originals], expected)
    # Source (0,30) is 10/12 along the 20..32 segment, before the width jump.
    u = (30 - 24) / 16
    weight = u**2 * (3 - 2*u)
    xyw = np.column_stack((q.points, q.widths))
    assert np.isclose(xyw, (8*weight, 30 - 4*weight, 2 + 10/12)).all(axis=1).any()


@pytest.mark.parametrize('at,radius', [(.125, .5), (.875, .5), (.25, 1), (.5, 1e-30),
                                       (math.nextafter(0., 1.), 1), (math.nextafter(1., 0.), 1)])
def test_asymmetric_clipped_support_and_sub_ulp_halfwidth(at, radius):
    p = line(points=[(0., 0.), (1., 0.)])
    doc = StrokeDocument(2, 4, [p])
    q, = bend_paths(doc, ids=['pull'], at=at, radius=radius, delta=(0, 2)).paths
    assert len(q.points) <= 19 and (at, 2) in q.points
    assert q.points[0] == p.points[0] and q.points[-1] == p.points[-1]
    peak = q.points.index((at, 2))
    assert 8 <= peak <= len(q.points) - 9
    left, right = max(0., at - radius), min(1., at + radius)
    for j in range(9):
        u = j / 8
        dy = 2 * u**2 * (3 - 2*u)
        # Even for a sub-ULP shoulder, its zero-weight end must be present:
        # the two generated x values can round to the same pixel coordinate.
        assert q.points[peak - 8 + j] == pytest.approx((left + u*(at-left), dy))
        assert q.points[peak + 8 - j] == pytest.approx((right + u*(at-right), dy))


def test_narrow_support_does_not_move_distinct_sub_ulp_arc_stations():
    # Each short segment is smaller than an ULP of the cumulative length, but
    # its vertices are distinct source positions. Only the middle one bends.
    h = 2**-53
    points = [(0, 0)] + [(1, k*h) for k in range(9)] + [(0, 8*h)]
    p = line(points=points, widths=[2] * len(points))
    doc = StrokeDocument(2, 2, [p])
    q, = bend_paths(doc, ids=['pull'], delta=(.25, 0), at=.5, radius=1e-30).paths
    assert (1.25, 4*h) in q.points
    for k in (0, 1, 2, 3, 5, 6, 7, 8):
        assert (1, k*h) in q.points


def test_noop_and_zero_length_are_byte_identical():
    p = line('same', [(3, 4), (3, 4)], [1, 2])
    doc = StrokeDocument(128, 80, [p, dot('dab', 5, 8), line()])
    for ids, d in [(['same', 'dab'], (1, 2)), ([], (1, 2)), (['pull'], (0, -0.))]:
        assert bend_paths(doc, ids=ids, delta=d) is doc
    q = bend_paths(doc, ids=['same', 'dab', 'pull'], delta=(0, 1))
    assert q.paths[0] is p and q.paths[1] is doc.paths[1]


@pytest.mark.parametrize('params', [dict(ids=None), dict(ids='pull'), dict(ids=['missing']), dict(ids=[True]),
                                    dict(at=0), dict(at=1), dict(at=np.nan), dict(at=False), dict(radius=0),
                                    dict(radius=1.01), dict(radius=np.inf), dict(radius=True), dict(delta=[1]),
                                    dict(delta=(True, 1)), dict(delta=(0, 1e9)), dict(delta=(np.nan, 0))])
def test_invalid_even_if_noop(params):
    doc = StrokeDocument(128, 80, [line()])
    args = dict(ids=[], delta=(0, 0))
    args.update(params)
    before = dumps_paths(doc)
    with pytest.raises(ValueError):
        bend_paths(doc, **args)
    assert dumps_paths(doc) == before


def test_per_path_limit_and_late_document_budget_rejection(monkeypatch):
    n = schema.MAX_PATH_POINTS
    dense = line('dense', [(0, 0)] * (n - 1) + [(10, 0)], [1] * n)
    doc = StrokeDocument(128, 80, [line(), dense])
    before = dumps_paths(doc)
    with pytest.raises(ValueError, match='point'):
        bend_paths(doc, ids=['pull', 'dense'], delta=(0, 1))
    assert dumps_paths(doc) == before

    doc = StrokeDocument(128, 80, [line(), line('next')])
    monkeypatch.setattr(schema, 'MAX_POINTS', 21)  # first fits, second does not
    before = dumps_paths(doc)
    with pytest.raises(ValueError, match='point'):
        bend_paths(doc, ids=['pull', 'next'], delta=(0, 1))
    assert dumps_paths(doc) == before


@pytest.mark.parametrize('dy', [10_000, schema.MAX_COORD])
def test_rechecks_final_work_and_coordinate_limits(dy):
    doc = StrokeDocument(128, 80, [line()])
    before = dumps_paths(doc)
    with pytest.raises(ValueError):
        bend_paths(doc, ids=['pull'], delta=(0, dy))
    assert dumps_paths(doc) == before
