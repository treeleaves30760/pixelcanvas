"""Failure of the final preview rename must not discard a previous JSON version."""
import json
import os
import stat
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from pixelcanvas import cli


DEST_STATES = ("regular", "absent", "symlink")


def _exercise_publish_failure(verb, state, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = {"id": "line", "points": [[3, 9], [20, 9]], "widths": [2, 2], "color": [10, 20, 30], "hidden": False}
    drawing = {"format": "pixelcanvas.stroke-paths", "version": 1, "width": 24, "height": 20, "paths": [path]}
    if verb == "trace":
        src = Path("ink.png")
        image = Image.new("RGB", (24, 20), "white")
        ImageDraw.Draw(image).line((3, 9, 20, 9), fill="black", width=2)
        image.save(src)
        options = []  # ordinary whole-image trace, not --window-px
    else:
        src = Path("ink.json")
        src.write_text(json.dumps(drawing), encoding="utf-8")
        options = (["--id", "line", "--new-id", "tail", "--at", ".5"] if verb == "split" else
                   ["--ids", "line", "--color", "#9a3045"])

    dest, proof = Path("result.json"), Path("proof.png")
    old_json = json.dumps({**drawing, "paths": []}, indent=2).encode()
    if state == "regular":
        dest.write_bytes(old_json)
    elif state == "symlink":
        previous = Path("previous.json")
        previous.write_bytes(old_json)
        try:
            dest.symlink_to(previous)
        except OSError as exc:
            pytest.skip(f"symlinks not available: {exc}")
    Image.new("RGB", (3, 4), "red").save(proof)
    source_bytes, preview_bytes = src.read_bytes(), proof.read_bytes()
    original_entries = set(tmp_path.rglob("*"))

    # Exercise the real staging and first publication. Fail *only* the rename to
    # proof.png, not temp-file writes, JSON publication, or backup restoration.
    real_replace = os.replace
    observed = []

    def replace(old, new, *args, **kwargs):
        if Path(new).absolute() == proof.absolute():
            observed.append((dest.read_bytes(), Path(old).read_bytes()[:8]))
            raise PermissionError("test: preview is locked")
        return real_replace(old, new, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    status, report = cli.run(["strokes", verb, str(src), *options, "--out", str(dest), "--preview", str(proof)])
    assert status == 2 and "test: preview is locked" in report, report
    assert len(observed) == 1
    staged_json, staged_signature = observed[0]
    assert staged_json != old_json and json.loads(staged_json)["format"] == drawing["format"]
    assert staged_signature == b"\x89PNG\r\n\x1a\n"
    assert src.read_bytes() == source_bytes and proof.read_bytes() == preview_bytes
    assert set(tmp_path.rglob("*")) == original_entries  # no spurious output, temp files or backup dir
    if state == "absent":
        assert not os.path.lexists(dest)
    else:
        assert dest.read_bytes() == old_json
        if state == "symlink":
            assert dest.is_symlink() and os.readlink(dest) == str(previous)
            assert previous.read_bytes() == old_json
        else:
            assert not dest.is_symlink()


@pytest.mark.parametrize("verb", ["edit", "trace"])
@pytest.mark.parametrize("state", DEST_STATES)
def test_edit_and_trace_rollback_after_preview_publish_error(verb, state, tmp_path, monkeypatch):
    _exercise_publish_failure(verb, state, tmp_path, monkeypatch)


@pytest.mark.parametrize("state", DEST_STATES)
def test_split_rollback_after_preview_publish_error(state, tmp_path, monkeypatch):
    _exercise_publish_failure("split", state, tmp_path, monkeypatch)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows read-only file attributes")
def test_windows_readonly_json_refused_before_publishing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    src, dest, preview = Path("photo.png"), Path("drawing.json"), Path("proof.png")
    Image.new("RGB", (18, 16), "white").save(src)
    dest.write_bytes(b"prior drawing")
    preview.write_bytes(b"prior proof")
    dest.chmod(stat.S_IREAD)
    try:
        status, report = cli.run(["strokes", "trace", str(src), "--out", str(dest), "--preview", str(preview)])
        assert status == 2 and "--out is read-only: drawing.json" in report, report
        assert dest.read_bytes() == b"prior drawing" and preview.read_bytes() == b"prior proof"
        assert dest.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY
        assert {p.name for p in tmp_path.iterdir()} == {src.name, dest.name, preview.name}
    finally:
        dest.chmod(stat.S_IWRITE)
