"""VIEW-SPOT: a whole-canvas view with worst spots also writes the worst spot up close (and the reference there)."""
import re
from pathlib import Path

import numpy as np
from PIL import Image

from pixelcanvas import coords
from pixelcanvas.project import Project

from .shell_helpers import run, synthetic_ref


def _line(out: str, head: str):
    for ln in out.splitlines():
        if ln.startswith(head + " "):
            return ln
    return None


def _project(tmp_path, monkeypatch, error: bool = True):
    """A reference project whose canvas is the reference, with (or without) one dark square of error."""
    monkeypatch.chdir(tmp_path)
    Image.fromarray(synthetic_ref(200, 240)).save(tmp_path / "ref.png")
    code, out = run("new", "pic", "--ref", "ref.png")
    assert code == 0, out
    p = Project(tmp_path / "pic.pixelcanvas")
    arr = np.concatenate([p.ref.astype(np.float32) / 255.0, np.ones((p.H, p.W, 1), np.float32)], -1)
    box = None
    if error:          # a dark square on the grey background, top right (units 800-900 x, 100-180 y)
        box = (800, 100, 900, 180)
        x0, y0, x1, y1 = coords.box_to_px(box, p.W, p.H)
        arr[y0:y1, x0:x1, :3] = 0.05
    p.save_layer("flat", arr)
    return p, box


def _box_of(line: str):
    m = re.search(r"up close: (\d+),(\d+),(\d+),(\d+)", line)
    assert m, line
    return tuple(int(v) for v in m.groups())


def test_whole_canvas_look_zooms_into_the_worst_spot(tmp_path, monkeypatch):
    p, err = _project(tmp_path, monkeypatch)
    code, out = run("look")
    assert code == 0, out
    spot = _line(out, "VIEW-SPOT:")
    assert spot is not None, out
    path = spot[len("VIEW-SPOT: "):].split("   (")[0].strip()
    assert (p.root.parent / path).exists() or Path(path).exists(), path
    bx = _box_of(spot)
    cx, cy = (err[0] + err[2]) / 2, (err[1] + err[3]) / 2
    assert bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3], (bx, err)
    assert bx[2] - bx[0] < 1000 and bx[3] - bx[1] < 1000, bx       # a close look, not the whole canvas
    ref = _line(out, "VIEW-SPOT-REF:")
    assert ref is not None, out
    rpath = ref[len("VIEW-SPOT-REF: "):].split("   (")[0].strip()
    assert (p.root.parent / rpath).exists() or Path(rpath).exists(), rpath
    assert out.strip().splitlines()[-1].startswith("NEXT:")


def test_close_look_gives_no_spot_view(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    code, out = run("look", "780,80,920,200")
    assert code == 0, out
    assert "worst spots" in out
    assert _line(out, "VIEW-SPOT:") is None, out
    assert _line(out, "VIEW-SPOT-REF:") is None, out


def test_no_spots_no_spot_view(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch, error=False)
    code, out = run("look")
    assert code == 0, out
    assert "none above the noise level" in out, out
    assert _line(out, "VIEW-SPOT:") is None, out
