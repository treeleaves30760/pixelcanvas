"""Full-canvas detail traces and non-destructive grafts through the public CLI."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, stroke_flow as flow


def run(*argv, code=0):
    status, report = cli.run([str(a) for a in argv])
    assert status == code, report
    if code:
        assert 'EXAMPLE:' in report and 'NEXT:' in report
    return report


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def source():
    rgb = np.full((64, 120, 3), 255, np.uint8)
    rgb[8:12, 4:53] = (10, 20, 30)
    rgb[42:46, 76:106] = (54, 25, 104)
    Image.fromarray(rgb).save('source.png')
    return rgb


def save(path, ids, w=120):
    doc = flow.StrokeDocument(w, 64, [flow.StrokePath(i, [(7, 10), (80, 12)], [2, 3], '#754421') for i in ids])
    Path(path).write_text(flow.dumps_paths(doc))
    return doc


def test_trace_window_append_and_reopen(source):
    from pixelcanvas.stroke_region import trace_region

    original = Path('source.png').read_bytes()
    report = run('strokes', 'trace', 'source.png', '--window-px', '70,32,115,60', '--max-paths', 1,
                 '--out', 'patch.json', '--preview', 'patch.png')
    assert 'window' in report and '120x64' in report and 'VIEW: patch.png' in report
    assert 'full-size placement preview' in report and 'vs reference' not in report and 'RGB difference' not in report
    patch = flow.loads_paths(Path('patch.json').read_bytes())
    assert patch == trace_region(source, box=(70, 32, 115, 60), max_paths=1)
    assert len(patch.paths) == 1 and (patch.width, patch.height) == (120, 64)
    assert all(x >= 70 and y >= 32 for x, y in patch.paths[0].points)
    with Image.open('patch.png') as im:
        assert im.size == (120, 64) and np.all(np.asarray(im)[:32] == 255)

    base = save('base.json', ['existing'])
    inputs = [Path(name).read_bytes() for name in ('base.json', 'patch.json')]
    report = run('strokes', 'append', 'base.json', '--detail', 'patch.json', '--prefix', 'eye-',
                 '--out', 'with detail.json', '--preview', 'with detail.png')
    assert 'VIEW: with detail.png' in report and 'NEXT:' in report
    new = flow.loads_paths(Path('with detail.json').read_bytes())
    assert new.paths[:1] == base.paths and new.paths[1].id == 'eye-' + patch.paths[0].id
    assert new.paths[1].points == patch.paths[0].points and new.paths[1].widths == patch.paths[0].widths
    listing = json.loads(run('strokes', 'list', 'with detail.json', '--json'))
    assert listing['paths'] == 2
    with Image.open('with detail.png') as im:
        np.testing.assert_array_equal(np.asarray(im), flow.render_paths(new))
    assert inputs == [Path(name).read_bytes() for name in ('base.json', 'patch.json')]
    assert Path('source.png').read_bytes() == original


def test_blank_window_and_half_open_edge():
    rgb = np.full((32, 64, 3), 255, np.uint8)
    rgb[2:30, 32:36] = 0  # starts exactly at x1, and must not leak into the crop
    Image.fromarray(rgb).save('edge.png')
    run('strokes', 'trace', 'edge.png', '--window-px', '0,0,32,32', '--out', 'left.json')
    assert flow.loads_paths(Path('left.json').read_bytes()) == flow.StrokeDocument(64, 32, [])


@pytest.mark.parametrize('box', ['0,0,1', '0,0,1,2,3', '0,0,1.5,2', '0,0,4e1,20', '-1,0,2,2',
                                 '4,0,4,5', '1,4,5,3', '0,0,121,64', '0,0,120,65', '0,0,1000,1000'])
def test_bad_windows_are_not_normalized_clipped_or_written(source, box):
    Path('keep.json').write_bytes(b'old drawing')
    run('strokes', 'trace', 'source.png', '--window-px', box, '--out', 'keep.json', '--preview', 'no.png', code=2)
    assert Path('keep.json').read_bytes() == b'old drawing' and not Path('no.png').exists()


@pytest.mark.parametrize('failure', ['size', 'collision', 'prefix', 'missing-prefix', 'missing-detail', 'malformed'])
def test_append_validates_before_replacing_any_output(failure):
    save('base.json', ['d-p1'])
    save('patch.json', ['p1' if failure == 'collision' else 'p2'], w=119 if failure == 'size' else 120)
    if failure == 'malformed':
        Path('patch.json').write_bytes(b'not a document')
    args = ['--detail', 'patch.json'] if failure != 'missing-detail' else []
    if failure != 'missing-prefix':
        args.extend(['--prefix', 'bad prefix' if failure == 'prefix' else 'd-'])
    Path('keep.json').write_bytes(b'old drawing')
    Path('keep.png').write_bytes(b'old preview')
    snapshot = {p: p.read_bytes() for p in Path('.').iterdir()}
    run('strokes', 'append', 'base.json', *args, '--out', 'keep.json', '--preview', 'keep.png', code=2)
    assert {p: p.read_bytes() for p in Path('.').iterdir()} == snapshot


@pytest.mark.parametrize('input_path', ['base.json', 'patch.json'])
@pytest.mark.parametrize('alias', ['direct', 'hard-out', 'sym-preview'])
def test_append_protects_both_inputs_and_aliases(alias, input_path):
    save('base.json', ['base'])
    save('patch.json', ['p1'])
    dest, preview = 'joined.json', 'view.png'
    try:
        if alias == 'direct':
            dest = input_path
        elif alias == 'hard-out':
            os.link(input_path, dest)
        else:
            Path(preview).symlink_to(input_path)
    except OSError as e:
        pytest.skip(f'filesystem link unavailable: {e}')
    snapshot = {p: p.read_bytes() for p in Path('.').iterdir()}
    run('strokes', 'append', 'base.json', '--detail', 'patch.json', '--prefix', 'd-',
        '--out', dest, '--preview', preview, code=2)
    assert {p: p.read_bytes() for p in Path('.').iterdir()} == snapshot


@pytest.mark.parametrize('old_json', ['absent', 'regular', 'symlink'])
def test_failed_preview_publication_rolls_back_json(monkeypatch, old_json):
    save('base.json', ['base'])
    save('patch.json', ['p1'])
    Path('keep.png').write_bytes(b'old preview')
    if old_json == 'regular':
        Path('keep.json').write_bytes(b'old JSON')
    elif old_json == 'symlink':
        Path('old.json').write_bytes(b'foreign target')
        try:
            Path('keep.json').symlink_to('old.json')
        except OSError as e:
            pytest.skip(f'symlink unavailable: {e}')
    before = {p: p.read_bytes() for p in Path('.').iterdir()}
    replace = Path.replace

    def fail_preview(self, dest):
        if dest == Path('keep.png'):
            raise PermissionError('preview locked')
        return replace(self, dest)

    monkeypatch.setattr(Path, 'replace', fail_preview)
    run('strokes', 'append', 'base.json', '--detail', 'patch.json', '--prefix', 'd-',
        '--out', 'keep.json', '--preview', 'keep.png', code=2)
    assert {p: p.read_bytes() for p in Path('.').iterdir()} == before
    if old_json == 'symlink':
        assert os.readlink('keep.json') == 'old.json'


def test_rollback_does_not_write_through_replacement_symlink(monkeypatch):
    save('base.json', ['base'])
    save('patch.json', ['p1'])
    Path('keep.json').write_bytes(b'original output')
    Path('keep.png').write_bytes(b'original preview')
    Path('other.json').write_bytes(b'unrelated')
    try:
        Path('incoming-link').symlink_to('other.json')
    except OSError as e:
        pytest.skip(f'symlink unavailable: {e}')
    replace = Path.replace

    def late_conflict(self, dest):
        if dest == Path('keep.png'):
            os.replace('incoming-link', 'keep.json')
            raise PermissionError('preview locked')
        return replace(self, dest)

    monkeypatch.setattr(Path, 'replace', late_conflict)
    report = run('strokes', 'append', 'base.json', '--detail', 'patch.json', '--prefix', 'd-',
                 '--out', 'keep.json', '--preview', 'keep.png', code=2)
    assert 'original is at' in report
    backup, = Path('.').glob('*/previous')
    assert str(backup) in report and backup.read_bytes() == b'original output'
    assert os.readlink('keep.json') == 'other.json' and Path('other.json').read_bytes() == b'unrelated'
    assert Path('keep.png').read_bytes() == b'original preview'


def test_dangling_output_is_rejected_without_replacing_link():
    save('base.json', ['base'])
    save('patch.json', ['p1'])
    try:
        Path('dangling.json').symlink_to('missing.json')
    except OSError as e:
        pytest.skip(f'symlink unavailable: {e}')
    run('strokes', 'append', 'base.json', '--detail', 'patch.json', '--prefix', 'd-',
        '--out', 'dangling.json', '--preview', 'no.png', code=2)
    assert os.readlink('dangling.json') == 'missing.json' and not Path('missing.json').exists()
    assert not Path('no.png').exists()


def test_help_distinguishes_window_units_and_append_syntax():
    trace = run('help', 'strokes', 'trace')
    assert '--window-px' in trace and 'integer source-pixel' in trace and '[x0,x1)' in trace
    append = run('strokes', 'append', '--help')
    assert '--detail PATCH.json --prefix PREFIX' in append and 'list FILE.json' not in append
