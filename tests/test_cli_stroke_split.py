"""A portable stroke can be split, then either piece edited by its own ID."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli


def strokes(*args, code=0):
    status, text = cli.run(["strokes", *map(str, args)])
    assert status == code, text
    if code:
        assert "EXAMPLE: pixelcanvas strokes split" in text
    return text


@pytest.fixture
def src(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("drawing.json")
    path.write_text(json.dumps({"format": "pixelcanvas.stroke-paths", "version": 1, "width": 80, "height": 40,
                                "paths": [{"id": "thread", "color": [10, 20, 60], "hidden": False,
                                           "points": [[10, 20], [20, 20], [70, 20]], "widths": [2, 3, 8]}]}))
    return path


def test_split_interpolate_list_recolor_and_replay(src):
    original = src.read_bytes()
    report = strokes("split", src, "--id", "thread", "--new-id", "end", "--at", ".5", "--out", "pieces.json",
                     "--preview", "proof.png")
    assert "JSON: pieces.json" in report and "VIEW: proof.png" in report and "vs input drawing:" in report
    assert src.read_bytes() == original
    head, tail = json.loads(Path("pieces.json").read_bytes())["paths"]
    assert head["points"] == [[10, 20], [20, 20], [40, 20]] and tail["points"] == [[40, 20], [70, 20]]
    assert head["widths"] == [2, 3, 5] and tail["widths"] == [5, 8]
    src.unlink()
    rows = json.loads(strokes("list", "pieces.json", "--json"))["strokes"]
    assert [r["id"] for r in rows] == ["thread", "end"]
    strokes("render", "pieces.json", "--out", "replay.png")
    assert np.array_equal(np.asarray(Image.open("proof.png")), np.asarray(Image.open("replay.png")))
    strokes("edit", "pieces.json", "--ids", "end", "--color", "#ff0088", "--out", "tint.json")
    tinted = json.loads(Path("tint.json").read_bytes())["paths"]
    assert tinted == [head, {**tail, "color": [255, 0, 136]}]


@pytest.mark.parametrize("args", [[], ["--id", "thread", "--new-id", "end"], ["--id", "thread", "--at", ".5"],
                                  ["--new-id", "end", "--at", ".5"], ["--id", "thread", "--new-id", "thread", "--at", ".5"],
                                  ["--id", "thread,other", "--new-id", "end", "--at", ".5"],
                                  *[["--id", "thread", "--new-id", "end", "--at", f] for f in ("nan", "0", "1", "-1")]])
def test_split_invalid_keeps_outputs(src, args):
    for path in ("keep.json", "keep.png"):
        Path(path).write_bytes(b"sentinel")
    strokes("split", src, *args, "--out", "keep.json", "--preview", "keep.png", code=2)
    assert Path("keep.json").read_bytes() == Path("keep.png").read_bytes() == b"sentinel"


def test_split_refuses_file_collisions(src):
    original = src.read_bytes()
    args = ["split", src, "--id", "thread", "--new-id", "end", "--at", ".5"]
    strokes(*args, "--out", src, code=2)
    strokes(*args, "--out", "pieces.json", "--preview", "pieces.json/proof.png", code=2)
    try:
        os.link(src, "alias.png")
    except OSError as exc:
        pytest.skip(f"hard-link creation unavailable: {exc}")
    strokes(*args, "--out", "pieces.json", "--preview", "alias.png", code=2)
    assert src.read_bytes() == original and Path("alias.png").samefile(src) and not Path("pieces.json").exists()


def test_split_stages_both_outputs_before_publishing(src, monkeypatch):
    def fail_encode(*args, **kwargs):
        raise OSError("preview encoding failed")

    for name in ("saved.json", "proof.png"):
        Path(name).write_bytes(b"keep")
    monkeypatch.setattr(Image.Image, "save", fail_encode)
    text = strokes("split", src, "--id", "thread", "--new-id", "suffix", "--at", ".3", "--out", "saved.json",
                   "--preview", "proof.png", code=2)
    assert "preview encoding failed" in text
    assert Path("saved.json").read_bytes() == Path("proof.png").read_bytes() == b"keep"
    assert {p.name for p in Path.cwd().iterdir()} == {src.name, "saved.json", "proof.png"}


def test_split_help():
    status, text = cli.run(["help", "strokes", "split"])
    assert status == 0 and "--new-id" in text and "--at" in text and "antialias" in text
