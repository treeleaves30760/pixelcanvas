"""Portable file workflow through the public CLI, with no current painting project."""
import json
import os
import shlex
import struct
import zlib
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


CORD_DEMO = Path(__file__).resolve().parents[1] / "examples" / "bend-stroke"


@pytest.fixture
def cord(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src = Path("taut.json")
    src.write_bytes((CORD_DEMO / "taut.json").read_bytes())
    return src


def test_list_pin_uses_native_anchor_before_report_rounding(cord, monkeypatch):
    boxes = []
    ellipse = ImageDraw.ImageDraw.ellipse

    def record_pin(draw, xy, **kwargs):
        boxes.append(xy)
        return ellipse(draw, xy, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "ellipse", record_pin)
    page = listing(cord, "--ids", "cord", "--preview", "cord-id.png")
    assert page["strokes"][0]["anchor"] == [500, 303.571]  # presentation units only
    assert boxes == [(126, 32, 130, 36)]  # 2px pin around floor((128, 34)), not (128, 33)


def test_bend_cord_portable_proof(cord):
    original = cord.read_bytes()
    ok("render", cord, "--out", "before.png")
    report = ok("edit", cord, "--ids", "cord", "--bend", "0,375", "--at", ".5", "--radius", ".5",
                "--out", "slack.json", "--preview", "after.png")
    assert "1/1 selected centerlines changed" in report
    assert cord.read_bytes() == original
    before = json.loads(original)["paths"]
    after = json.loads(Path("slack.json").read_bytes())["paths"]
    assert after == json.loads((CORD_DEMO / "slack.json").read_bytes())["paths"]
    assert [p["id"] for p in before] == [p["id"] for p in after]
    for old, new in zip(before, after):
        if old["id"] != "cord":
            assert new == old
            continue
        assert (new["points"][0], new["points"][-1]) == ([24, 34], [232, 34])
        assert [128, 76] in new["points"]  # normalized dy=375 on 112px => +42, exactly at half arclength
        assert (new["color"], new["hidden"]) == (old["color"], old["hidden"])
        # All original stations still occur, in order, with unchanged diameters.
        original_x = [x for x, y in old["points"]]
        stations = [(x, w) for (x, _), w in zip(new["points"], new["widths"]) if x in original_x]
        assert stations == list(zip(original_x, old["widths"]))
    cord.unlink()  # replay requires only the edited portable JSON
    ok("render", "slack.json", "--out", "replay.png")
    before, after = [np.asarray(Image.open(name)) for name in ("before.png", "after.png")]
    assert np.array_equal(after, np.asarray(Image.open("replay.png")))
    assert before[34, 128, 1] < 100 and after[34, 128, 1] == 255
    assert after[76, 128, 1] < 100 and before[76, 128, 1] == 255
    assert np.array_equal(before[:, :22], after[:, :22])


def test_bend_units_and_defaults(cord):
    ok("edit", cord, "--ids", "cord", "--bend", "-125,125", "--out", "default.json")
    ok("edit", cord, "--ids", "cord", "--bend", "-125,125", "--at", ".5", "--radius", ".3", "--out", "explicit.json")
    assert Path("default.json").read_bytes() == Path("explicit.json").read_bytes()
    path = next(p for p in json.loads(Path("default.json").read_bytes())["paths"] if p["id"] == "cord")
    assert [128 - 32, 34 + 14] in path["points"]
    ok("edit", cord, "--ids", "cord", "--bend", "0,125", "--at", ".25", "--radius", ".125", "--out", "local.json")
    pts = next(p["points"] for p in json.loads(Path("local.json").read_bytes())["paths"] if p["id"] == "cord")
    assert [76, 48] in pts and [128, 34] in pts


def test_invalid_bend_never_publishes_a_partial_edit(cord):
    for flags in (["--at", ".25"], ["--radius", ".3"], ["--bend", "50"], ["--bend", "nan,0"],
                  ["--bend", "1,0", "--radius", "0"], ["--bend", "1,0", "--at", "1"],
                  ["--bend", "1,0", "--delete"]):
        bad("edit", cord, "--all", "--color", "#000000", *flags, "--out", "bad.json", "--preview", "bad.png")
    bad("edit", cord, "--all", "--bend", "5,0", "--delete", "--out", "bad.json")
    bad("edit", cord, "--ids", "cord", "--bend", "0,10", "--out", "proof.png/out.json", "--preview", "proof.png")
    assert not Path("proof.png").exists()
    assert not Path("bad.json").exists() and not Path("bad.png").exists()


def test_mask_selects_whole_paths_at_threshold_and_pages(cord):
    mask = Image.new("L", (256, 112), 127)
    name = "selection mask.png"
    mask.putpixel((128, 34), 128)  # the rest of the cord is outside the mask
    mask.save(name)
    assert listing(cord, "--mask", name)["strokes"] == listing(cord, "--ids", "cord")["strokes"]
    ok("edit", cord, "--mask", name, "--bend", "0,250", "--move", "0,125", "--out", "moved.json")
    path = next(p for p in json.loads(Path("moved.json").read_bytes())["paths"] if p["id"] == "cord")
    assert path["points"][0] == [24, 48] and path["points"][-1] == [232, 48]  # whole path translated
    assert [128, 76] in path["points"]  # bend and move both applied to the original selection
    mask.putpixel((232, 34), 255)
    mask.save(name)
    page = ok("list", cord, "--mask", name, "--limit", "1")
    argv = shlex.split(page.split("NEXT: ")[-1])
    assert listing(cord, "--mask", name)["matched"] == 2
    assert "matched 2; offset 1; showing 1" in ok(*argv[2:])
    for clash in (["--ids", "cord"], ["--box", "0,0,1000,1000"]):
        bad("list", cord, "--mask", name, *clash)
    bad("edit", cord, "--all", "--mask", name, "--hide", "--out", "bad.json")
    assert not Path("bad.json").exists()


@pytest.mark.parametrize("depth", [2, 4])
def test_mask_rejects_packed_grayscale(cord, depth):
    # PNG with black scanlines at the right size; Pillow expands these to mode L.
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 256, 112, depth, 0, 0, 0, 0)
    data = zlib.compress(bytes((1 + 256 * depth // 8) * 112))
    Path("packed.png").write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b""))
    assert "8-bit grayscale PNG" in bad("list", cord, "--mask", "packed.png")


def test_mask_format_size_and_direct_overwrites(cord):
    path = Path("mask.png")
    for mode, dims in [("RGB", (256, 112)), ("P", (256, 112)), ("1", (256, 112)), ("L", (112, 256))]:
        Image.new(mode, dims).save(path)
        bad("list", cord, "--mask", path, "--preview", "bad.png")
    gray = Image.new("L", (256, 112), 255)
    for options in ({"format": "JPEG"}, {"transparency": 0},
                    {"save_all": True, "append_images": [Image.new("L", gray.size, 0)]}):
        gray.save(path, **options)
        bad("list", cord, "--mask", path, "--preview", "bad.png")
    gray.save(path)
    data = path.read_bytes()
    bad("list", cord, "--mask", path, "--preview", path)
    bad("edit", cord, "--mask", path, "--hide", "--out", "bad.json", "--preview", path)
    assert path.read_bytes() == data
    assert not Path("bad.png").exists() and not Path("bad.json").exists()


def test_mask_next_does_not_offer_to_overwrite_it(cord):
    mask = cord.with_suffix(".render.png")
    Image.new("L", (256, 112), 255).save(mask)
    assert "NEXT: pixelcanvas help strokes render" in ok("list", cord, "--mask", mask)


def test_mask_hardlink_output_guard(cord):
    path = Path("mask.png")
    Image.new("L", (256, 112), 255).save(path)
    try:
        os.link(path, "linked.json")
    except OSError as exc:
        pytest.skip(f"hard-link creation unavailable on this host: {exc}")
    bad("edit", cord, "--mask", path, "--hide", "--out", "linked.json")
    assert Path("linked.json").samefile(path)


def test_mask_symlink_preview_guard(cord):
    Image.new("L", (256, 112), 255).save("mask.png")
    alias = Path("alias.png")
    try:
        alias.symlink_to("mask.png")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable on this host: {exc}")
    bad("list", cord, "--mask", "mask.png", "--preview", alias)
    assert alias.is_symlink()


def test_help_and_invalid_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args in (["help", "strokes"], ["help", "strokes", "edit"], ["strokes", "edit", "--help"]):
        code, text = cli.run(args)
        assert code == 0 and "--ids" in text and "--color" in text
    bad("trace", "missing.png", "--out", "drawing.json")
    Path("bad.json").write_text("{oops", encoding="utf8")
    bad("list", "bad.json")
    assert not Path("drawing.json").exists()


@pytest.mark.parametrize("dest", ["pic.pixelcanvas/state.json", "PIC.PixelCanvas/new/lines.json",
                                  "pic.pixelcanvas/../pic.pixelcanvas/x.json"])
def test_outputs_refuse_a_pixelcanvas_project_folder(ink, dest):
    project = Path("pic.pixelcanvas")
    project.mkdir()
    (project / "state.json").write_text("{}", encoding="utf-8")
    png = dest[:-5] + ".png"
    for args in (["trace", "source.png", "--out", dest], ["trace", "source.png", "--out", "ok.json", "--preview", png],
                 ["edit", ink, "--all", "--hide", "--out", dest], ["edit", ink, "--all", "--hide", "--out", "ok.json",
                                                                   "--preview", png],
                 ["render", ink, "--out", png],
                 ["split", ink, "--id", "p0001", "--new-id", "tail", "--at", ".5", "--out", dest],
                 ["split", ink, "--id", "p0001", "--new-id", "tail", "--at", ".5", "--out", "ok.json",
                  "--preview", png],
                 ["append", ink, "--detail", ink, "--prefix", "d-", "--out", dest],
                 ["append", ink, "--detail", ink, "--prefix", "d-", "--out", "ok.json", "--preview", png]):
        assert "pixelcanvas project" in bad(*args)
    assert (project / "state.json").read_text(encoding="utf-8") == "{}"
    assert sorted(p.name for p in project.iterdir()) == ["state.json"] and not Path("ok.json").exists()


def test_failed_preview_publish_keeps_the_previous_json(ink, monkeypatch):
    ok("edit", ink, "--all", "--hide", "--out", "out.json")
    previous = Path("out.json").read_bytes()
    real = os.replace

    def refuse_png(src, target):
        if str(target).endswith(".png"):
            raise PermissionError("preview locked")
        return real(src, target)

    monkeypatch.setattr(os, "replace", refuse_png)
    assert "preview locked" in bad("edit", ink, "--all", "--color", "#ff0000", "--out", "out.json",
                                   "--preview", "out.png")
    assert Path("out.json").read_bytes() == previous and not Path("out.png").exists()
