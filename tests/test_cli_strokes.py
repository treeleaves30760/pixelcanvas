"""Portable file workflow through the public CLI, with no current painting project."""
import json
import shlex
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pixelcanvas import cli


def ok(*args):
    code, text = cli.run(["strokes", *map(str, args)])
    assert code == 0, text
    return text


def bad(*args):
    code, text = cli.run(["strokes", *map(str, args)])
    assert code == 2 and "EXAMPLE:" in text and "NEXT:" in text, text
    assert not Path("errors.log").exists()
    return text


@pytest.fixture
def ink(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = Image.new("RGB", (128, 80), "white")
    pen = ImageDraw.Draw(image)
    pen.line((12, 20, 44, 20), fill="black", width=4)
    pen.line((82, 50, 116, 65), fill="black", width=5)
    image.save("source.png")
    report = ok("trace", "source.png", "--out", "lines.json", "--preview", "lines.png")
    assert "VIEW:" in report and "NEXT:" in report and "vs reference:" in report
    assert Image.open("lines.png").size == image.size
    return Path("lines.json")


def listing(doc, *args):
    return json.loads(ok("list", doc, *args, "--json"))


def test_trace_edit_move_and_reopen(ink, tmp_path):
    original = ink.read_bytes()
    left = listing(ink, "--box", "0,0,500,1000")["strokes"]
    all_strokes = listing(ink)["strokes"]
    assert 0 < len(left) < len(all_strokes)
    ids = ",".join(s["id"] for s in left)
    assert listing(ink, "--ids", ids)["strokes"] == left
    assert listing(ink, "--offset", "1", "--limit", "1")["strokes"] == all_strokes[1:2]
    text = ok("edit", ink, "--ids", ids, "--color", "#cc132c", "--out", "edited.json", "--preview", "edit.png")
    assert "vs input drawing:" in text and "different pixels" in text
    assert ink.read_bytes() == original
    after = listing("edited.json")["strokes"]
    assert [s["id"] for s in after] == [s["id"] for s in all_strokes]
    assert [s for s in after if s["id"] not in ids.split(",")] == [s for s in all_strokes if s not in left]
    # Copying the JSON alone to another folder is enough; no reference or project lookup.
    other = tmp_path / "other folder"
    other.mkdir()
    moved = other / "new name.json"
    moved.write_bytes(Path("edited.json").read_bytes())
    ok("render", moved, "--out", "render.png")
    raster = np.asarray(Image.open("render.png").convert("RGBA"))
    assert np.array_equal(np.asarray(Image.open("edit.png").convert("RGBA")), raster)
    assert ((raster[..., 0] > raster[..., 1]) & (raster[..., 3] > 100)).any()
    assert not list(tmp_path.glob("*.pixelcanvas"))


def test_render_overlay_and_repeatability(ink):
    Image.new("RGB", (128, 80), "#d4dcb9").save("paper.png")
    original = Path("paper.png").read_bytes()
    for name in ("a", "b"):
        ok("edit", ink, "--all", "--color", "#2244cc", "--out", name + ".json")
        text = ok("render", name + ".json", "--overlay", "paper.png", "--out", name + ".png")
        assert "VIEW:" in text and "NEXT:" in text
    assert np.array_equal(np.asarray(Image.open("a.png")), np.asarray(Image.open("b.png")))
    assert Path("paper.png").read_bytes() == original
    rendered = np.asarray(Image.open("a.png").convert("RGB"))
    assert tuple(rendered[0, 0]) == (212, 220, 185)
    diff = np.abs(rendered.astype(np.int16) - np.asarray(Image.open("paper.png")))
    assert f"{np.any(diff, axis=2).sum()} different pixels" in text and f"{diff.mean():.3f}/255" in text
    assert (rendered[..., 2] > rendered[..., 0]).any()


def test_rejects_ambiguous_edits_and_input_overwrite(ink):
    original = ink.read_bytes()
    for args in ([], ["--ids", "no-such-id"], ["--all", "--box", "0,0,500,500"],
                 ["--ids", ""], ["--box", "0,0,10,10"]):
        bad("edit", ink, *args, "--color", "#ff00ff", "--out", "bad.json")
    assert not Path("bad.json").exists()
    bad("edit", ink, "--all", "--hide", "--out", ink)
    bad("edit", ink, "--all", "--out", "bad.json")
    bad("render", ink, "--overlay", "source.png", "--out", "source.png")
    bad("trace", "source.png", "--preview", "source.png", "--out", "bad.json")
    assert ink.read_bytes() == original and not Path("bad.json").exists()


def test_edit_box_move_hide_restore_delete(ink):
    original = listing(ink)["strokes"]
    left = listing(ink, "--box", "0,0,500,1000")["strokes"]
    ok("edit", ink, "--box", "0,0,500,1000", "--width-scale", "1.5", "--move", "150,-10", "--out", "moved.json")
    for old, new in zip(original, listing("moved.json")["strokes"]):
        if old in left:
            assert old["id"] == new["id"]
            assert new["anchor"] == pytest.approx([old["anchor"][0] + 150, old["anchor"][1] - 10], abs=.002)
            assert new["width_px"] == pytest.approx(np.asarray(old["width_px"]) * 1.5)
        else:
            assert old == new
    ok("edit", ink, "--all", "--hide", "--out", "hidden.json")
    assert listing("hidden.json")["visible"] == 0
    text = ok("render", "hidden.json", "--background", "transparent", "--out", "empty.png")
    assert "coverage: 0 pixels" in text
    assert not np.asarray(Image.open("empty.png"))[..., 3].any()
    ok("edit", "hidden.json", "--all", "--show", "--out", "back.json")
    assert Path("back.json").read_bytes() == ink.read_bytes()
    ok("edit", "back.json", "--ids", original[0]["id"], "--delete", "--out", "trimmed.json")
    assert listing("trimmed.json")["strokes"] == original[1:]


def test_list_annotated_preview_and_next(ink):
    first = listing(ink, "--limit", "1", "--preview", "label.png")
    assert first["preview"] == "label.png" and len(first["strokes"]) == 1 < first["matched"]
    pixels = np.asarray(Image.open("label.png"))
    assert pixels.shape == (80, 128, 3) and not np.array_equal(pixels, np.asarray(Image.open("lines.png")))
    report = ok("list", ink, "--limit", "1", "--preview", "labels with spaces.png")
    argv = shlex.split(report.split("NEXT: ")[-1])
    assert argv[:3] == ["pixelcanvas", "strokes", "list"]
    next_text = ok(*argv[2:])
    assert "offset 1" in next_text and "VIEW: labels with spaces.png" in next_text


def test_bad_outputs_and_bounds(ink):
    for flags in (["--move", "1"], ["--move", "inf,0"], ["--width-scale", "0"],
                  ["--delete", "--hide"], ["--hide", "--show"], ["--color", "bad"]):
        bad("edit", ink, "--all", *flags, "--out", "invalid.json")
    for bg in (["--overlay", "lines.png", "--background", "#ffffff"], ["--background", "abc"]):
        bad("render", ink, *bg, "--out", "invalid.png")
    Path("invalid.png").write_bytes(b"old output")
    Image.new("RGB", (8, 8)).save("small.png")
    bad("render", ink, "--overlay", "small.png", "--out", "invalid.png")
    assert Path("invalid.png").read_bytes() == b"old output"
    bad("trace", "small.png", "--max-paths", "4097", "--out", "invalid.json")
    Image.new("RGB", (4097, 1)).save("wide.png")
    bad("trace", "wide.png", "--out", "invalid.json")
    assert not Path("invalid.json").exists()


def test_failed_staging_leaves_outputs_alone(ink):
    Path("keep.png").write_bytes(b"old preview")
    bad("edit", ink, "--all", "--hide", "--preview", "keep.png", "--out", "keep.png/latest.json")
    assert Path("keep.png").read_bytes() == b"old preview"
    bad("list", "~nonexistent-pixelcanvas-account/test.json")
    bad("render", ink, "--overlay", ".", "--out", "new.png")
    assert not Path("new.png").exists()
    # A file called 'help' is data, not a request for help.
    Path("help").write_bytes(ink.read_bytes())
    assert listing("help") == listing(ink)


def test_half_open_box_uses_path_anchor_not_stroke_bounds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc = {"format": "pixelcanvas.stroke-paths", "version": 1, "width": 100, "height": 50, "paths": [
        {"id": "center", "points": [[40, 25], [60, 25]], "widths": [2, 2], "color": [20, 30, 40], "hidden": False}]}
    Path("one.json").write_text(json.dumps(doc))
    assert listing("one.json", "--box", "0,0,500,1000")["strokes"] == []
    assert listing("one.json", "--box", "500,500,1000,1000")["strokes"][0]["id"] == "center"


def test_help_and_invalid_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args in (["help", "strokes"], ["help", "strokes", "edit"], ["strokes", "edit", "--help"]):
        code, text = cli.run(args)
        assert code == 0 and "--ids" in text and "--color" in text
    bad("trace", "missing.png", "--out", "drawing.json")
    Path("bad.json").write_text("{oops", encoding="utf8")
    bad("list", "bad.json")
    assert not Path("drawing.json").exists()
