"""Geometry-only pointer queries on portable paths, including a pick → split round trip."""
import json
import math

import numpy as np
import pytest

from pixelcanvas.stroke_flow_doc import MAX_COORD, MAX_PATHS, StrokeDocument, StrokePath, dumps_paths
from pixelcanvas.stroke_pick import nearest_paths
from pixelcanvas.stroke_sculpt import split_path


def path(name, pts, *, width=2, hidden=False):
    return StrokePath(name, pts, (width,) * len(pts), (30, 60, 90), hidden)


def drawing(*paths):
    return StrokeDocument(80, 40, paths)


def test_diagonal_projection_is_a_split_fraction_not_an_index():
    # One-pixel segment, then a 3-4-5 triangle. Project to 4/5 along segment 2,
    # i.e. 5/6 of the whole path's arclength.
    p = StrokePath("a", [(0, 1), (1, 1), (4, 5)], [2, 6, 11], (5, 6, 7))
    doc = drawing(p)
    original = dumps_paths(doc)
    hits = nearest_paths(doc, point=(1, 6), radius=3)
    assert isinstance(hits, tuple) and len(hits) == 1
    row, = json.loads(json.dumps(hits, allow_nan=False))
    assert row == {"id": "a", "point_px": [3.4, 4.2], "distance_px": 3.0, "at": 5 / 6, "can_split": True}
    cut = split_path(doc, path_id=row['id'], new_id='tail', at=row['at'])
    assert cut.paths[0].points[-1] == pytest.approx(row['point_px'])
    assert cut.paths[1].points[0] == cut.paths[0].points[-1]
    assert cut.paths[0].widths[-1] == pytest.approx(10)
    assert dumps_paths(doc) == original
    assert not nearest_paths(doc, point=(1, 6), radius=math.nextafter(3, 0))


def test_order_radius_hidden_limit_width_and_endpoints():
    near = path('near', [(0, 0), (8, 0)])
    far = path('far', [(0, 4), (8, 4)], width=16)
    tie = path('top', [(8, 0), (0, 0)])
    hidden = path('hidden', [(0, 0), (8, 0)], hidden=True)
    doc = drawing(near, far, tie, hidden)
    def ids(**opts):
        return [h['id'] for h in nearest_paths(doc, point=(1, 0), **opts)]
    assert ids(radius=4) == ['top', 'near', 'far']
    assert ids(radius=4, limit=1) == ['top']
    assert ids(radius=0, include_hidden=True) == ['hidden', 'top', 'near']
    assert not nearest_paths(doc, point=(1, 6), radius=1)  # inside brush footprint but not near centerline
    assert not nearest_paths(drawing(), point=(1, 0), radius=8)
    for point, xy, at in (((-2, 0), [0, 0], 0), ((10, 0), [8, 0], 1)):
        row, = nearest_paths(drawing(near), point=point, radius=2)
        assert row['point_px'] == xy and row['distance_px'] == 2 and row['at'] == at and not row['can_split']


def test_degenerate_and_repeated_stations_and_self_ties():
    doc = drawing(path('dot', [(8, 3)]), path('zero', [(8, 3)] * 4),
                  path('backtrack', [(0, 3), (0, 3), (16, 3), (16, 3), (0, 3)]))
    rows = nearest_paths(doc, point=(8, 4), radius=1)
    assert [r['id'] for r in rows] == ['backtrack', 'zero', 'dot']
    assert all(r['point_px'] == [8, 3] and r['distance_px'] == 1 for r in rows)
    assert [(r['at'], r['can_split']) for r in rows] == [(.25, True), (0, False), (0, False)]
    row, = nearest_paths(doc, point=(16, 3), radius=0)
    assert row['at'] == .5 and row['can_split']
    rows = nearest_paths(drawing(path('self', [(0, 0), (8, 8), (8, 0), (0, 8)])), point=(4, 4), radius=0)
    assert len(rows) == 1 and rows[0]['at'] == pytest.approx(math.hypot(4, 4) / (8 + 2 * math.hypot(8, 8)))


def test_tiny_segment_and_radius_do_not_underflow_to_a_dot():
    tiny = math.ulp(0.)
    p = path('micro', [(0., 0.), (4 * tiny, 0.)])
    doc = drawing(p)
    query = (tiny, tiny)
    row, = nearest_paths(doc, point=query, radius=tiny)
    assert row['point_px'] == [tiny, 0.] and row['distance_px'] == tiny
    assert row['at'] == .25 and row['can_split']
    assert not nearest_paths(doc, point=query, radius=0)
    assert split_path(doc, path_id='micro', new_id='end', at=row['at']).paths[1].points[0] == (tiny, 0.)


def test_unrepresentable_cut_is_not_advertised_as_splittable():
    # An interior projection falls exactly between adjacent representable stations.
    x = math.nextafter(1., 2.)
    doc = drawing(path('ulp', [(1., 1.), (x, x)]))
    row, = nearest_paths(doc, point=(1., x), radius=1.)
    assert row['point_px'] == [1., 1.] and row['at'] == .5 and not row['can_split']
    with pytest.raises(ValueError, match='zero-length'):
        split_path(doc, path_id='ulp', new_id='tail', at=row['at'])


def test_indistinguishable_station_fraction_can_change_seam_width():
    high_y = math.nextafter(100., math.inf)
    p = StrokePath('variable', [(0, 100), (256, 100), (256, high_y), (512, high_y)], [2, 2, 8, 8], (5, 6, 7))
    doc = drawing(p)
    for y in (100., high_y):
        row, = nearest_paths(doc, point=(256, y), radius=0)
        assert row['point_px'] == [256., y] and row['at'] == .5 and not row['can_split']
        cut = split_path(doc, path_id='variable', new_id='tail', at=row['at'])
        assert cut.paths[0].widths[-1] == 5  # neither of the picked diameters
    # With the same diameter the subpixel rounding is harmless: do not reject all such arcs.
    row, = nearest_paths(drawing(path('constant', p.points)), point=(256, 100), radius=0)
    assert row['at'] == .5 and row['can_split']


def test_pointer_normal_to_start_cannot_split_a_zero_length_prefix():
    doc = drawing(path('slope', [(10, 10), (13, 14)]))
    row, = nearest_paths(doc, point=(9.6, 10.3), radius=1)
    assert row['point_px'] == [10., 10.] and not row['can_split']


def test_off_canvas_query_and_representable_interior_fraction():
    doc = drawing(path('off', [(-8, -5), (-2, -5)]))
    x = math.nextafter(-2., -8.)
    row, = nearest_paths(doc, point=(x, -5), radius=0)
    assert row['point_px'] == [x, -5.] and row['at'] == math.nextafter(1., 0.) and row['can_split']
    cut = split_path(doc, path_id='off', new_id='off2', at=row['at'])
    assert cut.paths[0].points[-1] == pytest.approx((x, -5.), abs=1e-15, rel=0.)


@pytest.mark.parametrize('options', [
    {'point': '10,20'}, {'point': [1]}, {'point': (1, 2, 3)}, {'point': (False, 1)},
    {'point': (MAX_COORD + 1, 0)}, {'point': (0, float('nan'))}, {'point': (-float('inf'), 0)},
    {'radius': -1}, {'radius': float('nan')}, {'radius': float('inf')}, {'radius': '1'}, {'radius': True},
    {'radius': MAX_COORD + 1}, {'limit': 0}, {'limit': MAX_PATHS + 1}, {'limit': 1.0}, {'limit': True},
    {'include_hidden': 1}, {'include_hidden': None}, {'include_hidden': np.bool_(True)},
])
def test_rejects_invalid_queries_even_on_empty_document(options):
    args = dict(point=(0, 0), radius=4)
    args.update(options)
    with pytest.raises(ValueError):
        nearest_paths(drawing(), **args)


def test_doc_type_and_limit_default():
    with pytest.raises(ValueError):
        nearest_paths({}, point=(1, 2), radius=3)
    doc = drawing(*(path('x' + str(i), [(0, 0)]) for i in range(12)))
    ids = [r['id'] for r in nearest_paths(doc, point=(0, 0), radius=0)]
    assert ids == ['x' + str(i) for i in range(11, 3, -1)]
