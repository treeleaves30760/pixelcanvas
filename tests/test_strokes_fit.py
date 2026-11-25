import numpy as np
import pytest

from pixelcanvas.strokes import Strokes, reconstruct, render_strokes
from pixelcanvas.strokes_fit import decompose, fit_lines, fit_strokes, remove_lines

W, H = 160, 120
BOX = (50, 40, 110, 90)   # x0, y0, x1, y1 of the flat block; the outline is drawn on its border (2 px)


def _synthetic():
    rng = np.random.default_rng(1)
    img = np.zeros((H, W, 3), np.float32)
    t = np.linspace(0, 1, H)[:, None]
    img[:, :] =(np.array([90, 150, 230])[None, None] * (1 - t[..., None]) + np.array([200, 225, 250])[None, None]
                 * t[..., None])
    x0, y0, x1, y1 = BOX
    img[y0:y1, x0:x1] = [220, 120, 80]
    img[95:118, 5:60] = np.array([120, 160, 90]) + rng.normal(0, 18, (23, 55, 3))   # noise texture
    out = np.clip(img, 0, 255).astype(np.uint8)
    out[y0:y0 + 2, x0:x1] = 20
    out[y1 - 2:y1, x0:x1] = 20
    out[y0:y1, x0:x0 + 2] = 20
    out[y0:y1, x1 - 2:x1] = 20
    return out


@pytest.fixture(scope="module")
def synth():
    img = _synthetic()
    d, stats = decompose(img, seed=0)
    return img, d, stats


def test_decompose_exact(synth):
    img, d, _ = synth
    rec = reconstruct(d)
    assert np.abs(rec.astype(int) - img.astype(int)).max() <= 1


def test_level0_covers_all(synth):
    _, d, _ = synth
    s0 = d.strokes.take(np.flatnonzero(d.strokes.level == 0))
    white = Strokes(s0.level, s0.radius, np.ones_like(s0.rgb), np.ones_like(s0.alpha), s0.start, s0.count, s0.pts)
    cov = render_strokes(white, W, H)[..., 0]
    assert cov.min() >= 0.999


def test_flat_no_lines():
    img = np.full((H, W, 3), (120, 200, 90), np.uint8)
    lines, mask = fit_lines(img)
    assert len(lines) == 0 and not mask.any()
    d, stats = decompose(img, seed=0)
    assert stats["n_lines"] == 0
    assert np.array_equal(reconstruct(d), img)


def test_lines_found():
    img = _synthetic()
    lines, mask = fit_lines(img)
    assert len(lines) >= 1
    x0, y0, x1, y1 = BOX
    # outline centre: the 2 px band, centre at +1 px from the box edge
    cx0, cy0, cx1, cy1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
    ok = 0
    for i in range(len(lines)):
        p = lines.pts[lines.start[i]:lines.start[i] + lines.count[i]]
        dx = np.minimum(np.abs(p[:, 0] - cx0), np.abs(p[:, 0] - cx1))
        dy = np.minimum(np.abs(p[:, 1] - cy0), np.abs(p[:, 1] - cy1))
        inside = ((p[:, 0] >= cx0 - 2) & (p[:, 0] <= cx1 + 2) & (p[:, 1] >= cy0 - 2) & (p[:, 1] <= cy1 + 2))
        near = inside & (np.minimum(dx, dy) <= 2.0)
        if near.all():
            ok += 1
    assert ok >= 1
    out = remove_lines(img, mask)
    assert out.shape == img.shape and out.dtype == np.uint8
    # the outline is gone: the box border is now close to the block or sky colour, not dark
    assert out[y0:y0 + 2, x0 + 5:x1 - 5].mean() > 60


def test_deterministic():
    img = _synthetic()
    a = fit_strokes(img, seed=3)
    b = fit_strokes(img, seed=3)
    for n in ("level", "radius", "rgb", "alpha", "start", "count", "pts"):
        assert np.array_equal(getattr(a, n), getattr(b, n)), n
    d1, _ = decompose(img, seed=3)
    d2, _ = decompose(img, seed=3)
    assert np.array_equal(d1.residual, d2.residual)
    assert np.array_equal(d1.lines.pts, d2.lines.pts)


def test_psnr_reasonable(synth):
    _, _, stats = synth
    assert stats["psnr_strokes_lines"] >= 24
    assert set(stats) >= {"n_strokes_per_level", "n_lines", "psnr_strokes_lines", "seconds"}
    assert len(stats["n_strokes_per_level"]) == 5
