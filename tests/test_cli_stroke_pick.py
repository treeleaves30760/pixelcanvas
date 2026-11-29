"""Read-only centerline picking in canvas units; hit fractions feed strokes split."""
import json
from pathlib import Path

import pytest

from pixelcanvas import cli


@pytest.fixture
def src(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def stroke(name, pts, hidden=False):
        return {"id": name, "points": pts, "widths": [3] * len(pts), "color": [10, 130, 80], "hidden": hidden}

    lines = [stroke("wire", [[12, 20], [195, 20]]), stroke("other", [[12, 26], [195, 26]]),
             stroke("covered", [[12, 22], [195, 22]], hidden=True), stroke("dot", [[120, 60]])]
    path = Path("wires.json")
    path.write_text(json.dumps({"format": "pixelcanvas.stroke-paths", "version": 1,
                                "width": 240, "height": 80, "paths": lines}))
    return path


def pick(src, *args, code=0):
    status, text = cli.run(["strokes", "pick", str(src), *args])
    assert status == code, text
    return text


def test_pick_coordinates_radius_precision_and_split(src):
    original = src.read_bytes()
    where = ["--near", "250,275"]  # (60, 22) source pixels
    hits = json.loads(pick(src, *where, "--json"))["hits"]
    assert [h["id"] for h in hits] == ["wire", "other"]  # not the hidden coincident path
    assert hits[0] == {"id": "wire", "at": 48 / 183, "distance_px": 2, "point_px": [60, 20], "can_split": True}
    assert json.loads(pick(src, *where, "--limit", "1", "--json")) == {"hits": hits[:1]}
    assert json.loads(pick(src, *where, "--radius", "2", "--json")) == {"hits": hits[:1]}
    assert json.loads(pick(src, *where, "--radius", "1.99", "--json")) == {"hits": []}
    text = pick(src, *where, "--limit", "1")
    assert "wire  60.000,20.000  2.000" in text and str(hits[0]["at"]) in text
    assert src.read_bytes() == original and list(Path.cwd().iterdir()) == [src.resolve()]
    h = hits[0]
    status, text = cli.run(["strokes", "split", str(src), "--id", h["id"], "--new-id", "tail", "--at", str(h["at"]),
                            "--out", "cut.json"])
    assert status == 0, text
    head, tail, *_ = json.loads(Path("cut.json").read_bytes())["paths"]
    assert head["points"][-1] == tail["points"][0] == pytest.approx(h["point_px"], abs=1e-12, rel=0)


@pytest.mark.parametrize("near,path_id,at", [("50,250", "wire", 0), ("812.5,250", "wire", 1), ("500,750", "dot", 0)])
def test_pick_reports_unsplittable_endpoints_and_dots(src, near, path_id, at):
    h, = json.loads(pick(src, "--near", near, "--radius", "0", "--json"))["hits"]
    assert h["id"] == path_id and h["at"] == at and h["can_split"] is False


@pytest.mark.parametrize("args", [[], ["--near", "1"], ["--near", "nan,0"], ["--near", "1001,0"],
                                  ["--near", "0,0", "--radius", "-1"], ["--near", "0,0", "--limit", "0"]])
def test_pick_invalid(src, args):
    assert "EXAMPLE: pixelcanvas strokes pick" in pick(src, *args, code=2)


def test_pick_help():
    status, text = cli.run(["help", "strokes", "pick"])
    assert status == 0 and "--near" in text and "source pixels" in text and "can_split" in text
