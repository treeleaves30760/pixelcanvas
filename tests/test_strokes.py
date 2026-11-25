import numpy as np
import pytest

from pixelcanvas.strokes import (Decomp, Lines, Strokes, compose, load, make_residual, reconstruct,
                                 render_lines, render_strokes, save)


def _pack(paths, radius, rgb, alpha, level):
    count = np.array([len(p) for p in paths], np.int32)
    start = (np.cumsum(count) - count).astype(np.int32)
    return Strokes(np.array(level, np.int16), np.array(radius, np.float32), np.array(rgb, np.float32),
                   np.array(alpha, np.float32), start, count, np.concatenate(paths).astype(np.float32))


def _strokes(W, H):
    paths = [np.array([[0, H / 2], [W, H / 2]]), np.array([[10, 10], [W - 10, 30], [W / 2, H - 10]]),
             np.array([[W / 2, H / 2]]), np.array([[5, H - 5], [W - 5, 5]])]
    return _pack(paths, [H, 6, 4.5, 2.2], [[.2, .4, .6], [.9, .3, .1], [.1, .8, .3], [1, 1, .2]],
                 [1, .8, .7, 1], [0, 1, 1, 2])


def _lines(W, H):
    pts = np.array([[8, 8], [W / 2, H / 3], [W - 8, H - 8]], np.float32)
    return Lines(np.array([1.5, 3.0, 2.0]), np.array([[0.05, 0.05, 0.1]]), np.array([.9]), np.array([0]),
                 np.array([3]), pts)


def _decomp(W, H):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (H, W, 3)).astype(np.uint8)
    s, l = _strokes(W, H), _lines(W, H)
    lrgb, la = render_lines(l, W, H)
    composed = compose(render_strokes(s, W, H), lrgb, la)
    return img, Decomp(W, H, 3, s, l, make_residual(img, composed))


def test_roundtrip_save_load(tmp_path):
    _, d = _decomp(120, 80)
    save(d, tmp_path)
    e = load(tmp_path)
    assert (e.W, e.H, e.n_levels) == (120, 80, 3)
    for n in ["level", "radius", "rgb", "alpha", "start", "count", "pts"]:
        np.testing.assert_array_equal(getattr(d.strokes, n), getattr(e.strokes, n))
    for n in ["width", "rgb", "alpha", "start", "count", "pts"]:
        np.testing.assert_array_equal(getattr(d.lines, n), getattr(e.lines, n))
    assert e.residual.dtype == np.float16
    np.testing.assert_array_equal(d.residual, e.residual)


@pytest.mark.parametrize("W,H", [(120, 80), (96, 144)])
def test_reconstruct_exact(W, H):
    img, d = _decomp(W, H)
    assert d.residual.dtype == np.float16
    assert np.abs(reconstruct(d).astype(int) - img).max() <= 1


def test_level_weight_zero_hides_fine():
    W, H = 120, 80
    s = _strokes(W, H)
    lw = np.ones((3, H, W), np.float32)
    lw[1] = 0
    got = render_strokes(s, W, H, level_w=lw)
    ref = render_strokes(s.take(np.flatnonzero(s.level != 1)), W, H)
    np.testing.assert_allclose(got, ref, atol=1e-6)
    assert np.abs(got - render_strokes(s, W, H)).max() > 0.05


def test_concat_take():
    s = _strokes(100, 60)
    c = Strokes.concat(s, s)
    assert len(c) == 2 * len(s)
    np.testing.assert_array_equal(c.path(len(s) + 1), s.path(1))
    t = c.take([5, 1])
    np.testing.assert_array_equal(t.path(0), s.path(1))
    np.testing.assert_array_equal(t.path(1), s.path(1))
    assert len(Strokes.empty()) == 0 and len(Lines.empty()) == 0


def _hline(width):
    pts = np.array([[10, 20], [90, 20]], np.float32)
    return Lines(np.array([width, width]), np.array([[0, 0, 0]]), np.array([1.0]), np.array([0]),
                 np.array([2]), pts)


def test_line_width_mul_keeps_edges_sharp():
    W, H = 100, 40
    l = _hline(8.0)
    _, a_full = render_lines(l, W, H)
    _, a_half = render_lines(l, W, H, width_mul=np.full((H, W), 0.5, np.float32))
    col_f, col_h = a_full[:, 50], a_half[:, 50]
    assert abs(col_f.sum() - 8) <= 1 and abs(col_h.sum() - 4) <= 1
    assert abs(col_f.sum() / 2 - col_h.sum()) <= 1
    # edge transition: pixels that are neither ~0 nor ~1
    assert ((col_h > 0.05) & (col_h < 0.95)).sum() <= 2
