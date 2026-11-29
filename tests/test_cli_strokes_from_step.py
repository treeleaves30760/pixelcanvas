"""The CLI project bridge is read-only, including failures and path aliases."""
import json
import os
import shlex
from pathlib import Path

import pytest
from PIL import Image

from pixelcanvas import cli
from pixelcanvas.cli_strokes import _next
from pixelcanvas.ops import Fill, Stroke, ops_to_jsonable
from pixelcanvas.project import Project


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    project = Project.create(root="native art", size=(160, 100))
    ops = [Fill(polygons=[[(10, 10), (80, 10), (10, 90)]]),
           Stroke([(10, 12), (15, 20), (35, 42)], width=5.5, brush="pencil", color=(62, 50, 92))]
    step = project.begin_step([])
    path = project.save_ops(step, {"cmd": "fixture", "layer": "line", "ops": ops_to_jsonable(ops)})
    project.end_step(step, {"cmd": "fixture", "ops": path, "n_ops": len(ops), "layer": "line"})
    return project.root.resolve()


def snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


def bridge(root, *args, code=0):
    status, text = cli.run(["strokes", "from-step", str(root), *map(str, args)])
    assert status == code, text
    assert "NEXT:" in text and (code != 2 or "EXAMPLE:" in text), text
    return text


def test_from_applied_step_to_portable_json(project):
    before = snapshot(project)
    text = bridge(project, "--step", 1, "--geometry-only", "--out", "drawing.json", "--preview", "step.png")
    assert "included native operations: stroke: 1" in text and "omitted native operations: fill: 1" in text
    assert "clipping" in text.lower() and "geometry only" in text.lower()
    with Image.open("step.png") as im:
        assert im.size == (160, 100) and len(im.getcolors(maxcolors=16000)) > 1
    with open("drawing.json") as f:
        path, = json.load(f)["paths"]
    assert path["points"] == [[10, 12], [15, 20], [35, 42]] and path["widths"] == [5.5] * 3
    assert path["id"] == "n1-o2"
    status, text = cli.run(["strokes", "edit", "drawing.json", "--ids", path["id"], "--color", "#862054",
                            "--out", "variant.json"])
    assert status == 0, text
    assert snapshot(project) == before


def test_requires_explicit_applied_step_and_geometry_consent(project):
    before = snapshot(project)
    for flags in (("--step", "1"), ("--geometry-only",), ("--step", "2", "--geometry-only"),
                  ("--step", "0", "--geometry-only")):
        bridge(project, *flags, "--out", "drawing.json", code=2)
    assert snapshot(project) == before and not Path("drawing.json").exists()


def test_rejects_both_outputs_under_source_or_alias(project, monkeypatch):
    before = snapshot(project)
    flags = ["--step", "1", "--geometry-only"]
    monkeypatch.chdir(project)
    for options in (["--out", "state.json"], ["--out", "history/1/before/state.json"],
                    ["--out", "new/nested/file.json"], ["--out", "../good.json", "--preview", "layers/line.png"]):
        text = bridge(project, *flags, *options, code=2)
        assert "outside the source project" in text
    assert snapshot(project) == before and not Path("../good.json").exists()


def test_rejects_hardlink_to_source(project):
    os.link(project / "state.json", "hard.json")
    before = snapshot(project)
    bridge(project, "--step", 1, "--geometry-only", "--out", "hard.json", code=2)
    assert Path("hard.json").samefile(project / "state.json") and snapshot(project) == before


def test_rejects_symlinks_to_or_from_source(project):
    # Add an outbound link as well: replacing an outbound symlink inside the project is a mutation.
    Path("outside.png").write_bytes(b"unmodified")
    try:
        (project / "outbound.png").symlink_to(Path.cwd() / "outside.png")
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable on this host: {exc}")
    (project / "outdir").symlink_to(Path.cwd(), target_is_directory=True)
    before = snapshot(project)
    Path("alias").symlink_to(project, target_is_directory=True)
    Path("state-copy.json").symlink_to(project / "state.json")
    Path("loop.png").symlink_to(Path.cwd() / "loop.png")
    for out in ("state-copy.json", "alias/new/file.json", project / "outdir" / "bad.json"):
        bridge(project, "--step", 1, "--geometry-only", "--out", out, code=2)
    previews = [project / "outbound.png", "alias/outbound.png", "alias/views/last.png", "loop.png"]
    different_case = project.with_name(project.name.upper())
    if different_case.is_dir() and different_case.samefile(project):
        previews.append(different_case / "outbound.png")
    for preview in previews:
        bridge(project, "--step", 1, "--geometry-only", "--out", "ok.json", "--preview", preview, code=2)
    assert (project / "outbound.png").is_symlink() and Path("outside.png").read_bytes() == b"unmodified"
    assert snapshot(project) == before and not Path("ok.json").exists()


def test_case_insensitive_project_alias_when_supported(project):
    alias = project.with_name(project.name.upper())
    if not alias.is_dir() or not alias.samefile(project):
        pytest.skip("case-sensitive volume")
    before = snapshot(project)
    result = bridge(project, "--geometry-only", "--step", 1, "--out", alias / "alien" / "state.json", code=2)
    assert "outside the source project" in result and snapshot(project) == before


def test_portable_next_spaced_paths_and_cmd_metacharacters():
    path = r"C:\My Drawing\ink.json"
    assert _next("list", path, windows=True) == r'pixelcanvas strokes list "C:\My Drawing\ink.json"'
    for name in ("%TEMP%.json", "name&tool.json", "picture!.json"):
        assert _next("list", name, windows=True) == "pixelcanvas help strokes list"
    posix = "one & two's file.json"
    assert shlex.split(_next("list", posix, windows=False)) == ["pixelcanvas", "strokes", "list", posix]
