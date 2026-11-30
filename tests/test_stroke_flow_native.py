"""Native project -> portable geometry, without trusting caches, redirectable paths or masks."""
import base64
import gzip
import hashlib
import json

import numpy as np
import pytest

from pixelcanvas import stroke_flow_native as native
from pixelcanvas.ops import Fill, Streak, Stroke, apply_ops, ops_to_jsonable
from pixelcanvas.project import Project
from pixelcanvas.stroke_flow import dumps_paths, loads_paths, render_paths


def fingerprint(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).digest() for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def step(tmp_path):
    # A real authored project, with its real transaction, saved native paint and journal.
    p = Project.create(tmp_path / 'creek', size=(80, 48))
    p.set_work_scale(2)
    group = Streak(pts=[[12, 11], [16, 20], [35, 33], [80, 10], [81, 12]], n=[3, 2],
                   width=[3., 2., 4., 5., 6.], colors=[[2, 3, 4], [200, 20, 123], [21, 80, 41],
                                                        [100, 20, 200], [106, 24, 204]])
    penciled = Stroke([[24.25, 34.5], [43., 47.25]], [2.25], (123, 50, 20), brush='pencil', opacity=.65)
    ops = [penciled, Fill(polygons=[[[32, 2], [41, 4], [57, 10]]], color=(30, 140, 10)), group]
    n = p.begin_step(['layers/paint.png'])
    layer = p.layer('paint').copy()
    apply_ops(layer, ops)
    p._write_layer_file('paint', layer)
    name = p.save_ops(n, dict(cmd='test paint', layer='paint', ops=ops_to_jsonable(ops)))
    p.end_step(n, dict(cmd='test paint', layer='paint', ops=name, n_ops=len(ops)))
    return p, n


def get(step):
    return native.from_step(step[0].root, step[1], geometry_only=True)


def replace_ops(step, ops, **kwargs):
    p, n = step
    file = p.save_ops(n, dict(ops=ops, **kwargs))
    p.journal(dict(step=n, ops=file, n_ops=len(ops)))


def test_real_mixed_and_packed_native_geometry_and_no_mutation(step):
    p, n = step
    snap = fingerprint(p.root)
    d, r = get(step)
    assert (d.width, d.height) == (80, 48)
    assert r['step'] == n and r['work_scale'] == 2 and r['native_ops'] == 3
    assert r['included'] == {'stroke': 1, 'streak': 1} and r['omitted'] == {'fill': 1}
    assert r['paths'] == 3 and r['points'] == 7
    assert 'Clipping' in ' '.join(r['notes']) and 'median' in ' '.join(r['notes'])
    a, b, c = d.paths
    assert [p.id for p in d.paths] == [f'n{n}-o1', f'n{n}-o3-s1', f'n{n}-o3-s2']
    assert a.points == ((12.125, 17.25), (21.5, 23.625)) and a.widths == (1.125, 1.125)
    assert a.color == (123, 50, 20)
    assert b.points == ((6., 5.5), (8., 10.), (17.5, 16.5)) and b.widths == (1.5, 1., 2.)
    assert b.color == (21, 20, 41)
    assert c.points == ((40., 5.), (40.5, 6.)) and c.widths == (2.5, 3.) and c.color == (103, 22, 202)
    assert render_paths(d).shape == (48, 80, 3)
    assert loads_paths(dumps_paths(d)) == d
    assert (d, r) == get(step)
    assert fingerprint(p.root) == snap


def test_opt_in_applied_step_and_own_canvas_snapshot(step):
    p, n = step
    with pytest.raises(ValueError, match='geometry-only'):
        native.from_step(p.root, n)
    before = get(step)
    p.undo()
    assert (p.root / 'ops' / f'{n:04d}.json.gz').is_file()
    with pytest.raises(ValueError, match='not applied'):
        get(step)
    p.redo()
    assert get(step) == before
    # Installing a different display size on the current state cannot change older working-pixel geometry.
    p.state['deliver'] = [4, 3]
    p.save_state()
    assert get(step) == before


def test_eraser_and_per_station_colors_are_explicit(step):
    replace_ops(step, [{'op': 'stroke', 'pts': [[8, 9], [12, 16]], 'w': [2, 4],
                        'c': [[200, 10, 30], [104, 50, 44]], 'e': 1},
                       {'op': 'fill', 'rle': {'counts': [10**18], 'size': [10**8, 10**8]}},
                       {'op': 'spray', 'pts': 'not decoded'}, {'op': 'retouch'}, {'op': 'blend'}])
    d, r = get(step)
    assert d.paths[0].color == (152, 30, 37) and d.paths[0].widths == (1, 2)
    assert all(s in ' '.join(r['notes']) for s in ['positive liner', 'station colors'])
    assert r['omitted'] == {'fill': 1, 'spray': 1, 'blend': 1, 'retouch': 1}


@pytest.mark.parametrize('value', ['../../file', None, 0, -1, 1.0, False, native.MAX_STEP + 1])
def test_bounded_step_identifier_before_io(value):
    with pytest.raises(ValueError, match='step'):
        native.from_step('absent.pixelcanvas', value, geometry_only=True)


@pytest.mark.parametrize('op', [None, {'op': 'pickle'}, {'op': 'fill'},
    {'op': 'stroke', 'pts': '!!!'}, {'op': 'stroke', 'pts': 'AAAA'},
    {'op': 'stroke', 'pts': [[1, True]]}, {'op': 'stroke', 'pts': [[1, 3]], 'w': [.5, .5]},
    {'op': 'stroke', 'pts': [[1, 3]], 'w': 0}, {'op': 'stroke', 'pts': [[1, 3]], 'c': [0, -1, 0]},
    {'op': 'stroke', 'pts': base64.b64encode(np.array([1, np.nan], '<f4').tobytes()).decode()},
    {'op': 'stroke', 'pts': [[1, 3]], 'e': 3},
    {'op': 'streak', 'pts': [[1, 2], [4, 5]], 'w': [1, 2], 'c': [[1, 2, 3], [4, 5, 6]], 'n': [2147483647]},
    {'op': 'streak', 'pts': [[1, 2], [4, 5]], 'w': [1, 2], 'c': [[1, 2, 3], [4, 5, 6]], 'n': [1, 1]},
    {'op': 'streak', 'pts': [[1, 2], [4, 5]], 'n': [2], 'w': [1, 2]}])
def test_invalid_records_never_render_or_expand(step, op):
    replace_ops(step, [op])
    with pytest.raises(ValueError):
        get(step)


@pytest.mark.parametrize('raw', [b'not gzip', gzip.compress(b'{"ops":[],"ops":[]}'),
                                  gzip.compress(b'{"ops":[],"filter":"smooth"}'),
                                  gzip.compress(b'{}') + gzip.compress(b'{}'), gzip.compress(b'{}')[:-3],
                                  gzip.compress(b'{"ops":NaN}'), gzip.compress(b"\x80\x04N.")],
                         ids=['not-gzip', 'duplicate-key', 'filter', 'two-members', 'truncated', 'nan', 'pickle'])
def test_gzip_and_json(step, raw):
    p, n = step
    (p.root / 'ops' / f'{n:04d}.json.gz').write_bytes(raw)
    with pytest.raises(ValueError):
        get(step)


def test_native_size_caps_before_conversion(step, monkeypatch):
    monkeypatch.setattr(native, 'MAX_DECOMPRESSED', 2048)
    replace_ops(step, [{'op': 'stroke', 'pts': 'x' * 8096}])
    with pytest.raises(ValueError, match='decompressed byte'):
        get(step)
    monkeypatch.setattr(native, 'MAX_COMPRESSED', 8)
    with pytest.raises(ValueError, match='bounded regular'):
        get(step)


@pytest.mark.parametrize('directory', [False, True])
def test_symlinks_to_data_or_directories_are_rejected(step, tmp_path, directory):
    p, n = step
    archive = p.root / 'ops' / f'{n:04d}.json.gz'
    source = archive.parent if directory else archive
    moved = tmp_path / 'outside'
    link = tmp_path / 'pending-link'
    try:
        link.symlink_to(moved, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'symlink creation unavailable on this host: {exc}')
    source.rename(moved)
    link.rename(source)
    with pytest.raises(ValueError):
        get(step)


def test_inconsistent_stack_and_archive_dimensions(step):
    p, n = step
    snap = p.root / 'history' / str(n) / 'before' / 'state.json'
    state = json.loads(snap.read_bytes())
    state['width'] += 3
    snap.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='do not agree'):
        get(step)
    (p.root / 'history' / 'stack.json').write_text(json.dumps({'applied': [n], 'undone': [n], 'counter': n}))
    with pytest.raises(ValueError, match='conflicting'):
        get(step)


def test_stale_archive_after_aborting_paint_is_not_reused(step):
    p, _ = step
    n = p.begin_step([])
    p.save_ops(n, dict(ops=[{'op': 'stroke', 'pts': [[1, 2]]}]))
    p.abort_step(n)
    assert p.begin_step([]) == n
    p.end_step(n, {'cmd': 'change todo'})
    with pytest.raises(ValueError, match='no matching committed'):
        native.from_step(p.root, n, geometry_only=True)
    p.journal(dict(step=n, ops='../../unrelated.gz', n_ops=1))
    with pytest.raises(ValueError, match='no matching committed'):
        native.from_step(p.root, n, geometry_only=True)


def test_work_scale_twenty_returns_delivered_geometry(tmp_path):
    p = Project.create(tmp_path / 'miniature', size=(32, 32))
    p.set_work_scale(20)
    step = p.begin_step([])
    op = Stroke([[10., 50.], [590., 610.]], 40., (10, 20, 30))
    archive = p.save_ops(step, dict(ops=ops_to_jsonable([op])))
    p.end_step(step, dict(cmd='test stroke', ops=archive, n_ops=1))
    d, report = get((p, step))
    assert (d.width, d.height, report['work_scale']) == (32, 32, 20)
    assert d.paths[0].points == ((.5, 2.5), (29.5, 30.5))
    assert d.paths[0].widths == (2., 2.)


def test_flat_arrays_and_implicit_delivered_size(step):
    p, n = step
    snap = p.root / 'history' / str(n) / 'before' / 'state.json'
    state = json.loads(snap.read_bytes())
    del state['deliver']
    snap.write_text(json.dumps(state))
    replace_ops(step, [{'op': 'stroke', 'pts': [4.25, 8, 30, 21.5], 'w': [4]}])
    d, _ = get(step)
    assert (d.width, d.height) == (80, 48)
    assert d.paths[0].points == ((2.125, 4), (15, 10.75)) and d.paths[0].widths == (2, 2)
