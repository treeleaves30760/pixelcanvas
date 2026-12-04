"""The skill is split for progressive disclosure: a small SKILL.md core and one file per mode beside it, read only
when the agent enters that mode. Every file ships, installs, and `pixelcanvas new` names the one to read."""
import re
import types

import pytest

from pixelcanvas import change
from pixelcanvas import skill_install as si

from .shell_helpers import install_fake_engine, run, write_ref

MODE_FILES = ["trace.md", "change.md", "retouch.md", "refocus.md", "hand.md", "free.md", "new-picture.md", "portable-strokes.md"]


def _table_files():
    text = (si.skill_source() / "SKILL.md").read_text(encoding="utf-8")
    return sorted(set(re.findall(r"`([\w-]+\.md)`", text)) - {"SKILL.md"})


def test_core_is_small():
    assert (si.skill_source() / "SKILL.md").stat().st_size <= 6500


def test_every_file_in_the_table_exists():
    names = _table_files()
    assert set(MODE_FILES) <= set(names), names
    missing = [n for n in names if not (si.skill_source() / n).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("name", [n for n in MODE_FILES if n != "new-picture.md"])
def test_mode_file_says_when_and_points_back_to_the_loop(name):
    text = (si.skill_source() / name).read_text(encoding="utf-8")
    head = text.split("\n\n")[1]   # the paragraph under the title
    assert "You are here" in head and "SKILL.md" in head, head


def test_installed_skill_holds_every_mode_file(tmp_path):
    assert si.main(["--to", str(tmp_path)]) == 0
    dst = tmp_path / "pixelcanvas"
    for n in ["SKILL.md"] + MODE_FILES:
        assert (dst / n).is_file(), n
        assert (dst / n).read_bytes() == (si.skill_source() / n).read_bytes()


@pytest.mark.parametrize("args,want", [
    (["--ref", "ref.png", "--mode", "trace"], "trace.md"),
    (["--ref", "ref.png"], "trace.md"),
    (["--ref", "ref.png", "--mode", "hand"], "hand.md"),
    (["--ref", "ref.png", "--mode", "over"], "retouch.md"),
    (["--mode", "free", "--size", "200x200"], "free.md"),
])
def test_new_names_the_skill_file_to_read(tmp_path, monkeypatch, args, want):
    monkeypatch.chdir(tmp_path)
    install_fake_engine(monkeypatch)
    write_ref(tmp_path / "ref.png")
    code, out = run("new", "pic", *args)
    assert code == 0, out
    assert f"SKILL: read {want} (beside SKILL.md)" in out, out


def test_new_over_next_is_the_first_step_of_retouch_md(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    install_fake_engine(monkeypatch)
    write_ref(tmp_path / "ref.png")
    code, out = run("new", "pic", "--ref", "ref.png", "--mode", "over")
    assert code == 0, out
    nxt = [ln for ln in out.splitlines() if ln.startswith("NEXT:")][-1]
    assert nxt.startswith("NEXT: pixelcanvas look --show canvas") and "retouch.md" in nxt, nxt
    text = (si.skill_source() / "retouch.md").read_text(encoding="utf-8")
    first = re.search(r"```bash\n(.*?)```", text, re.S).group(1).splitlines()
    assert first[0].startswith("pixelcanvas new pic --ref gen.png --mode over")
    assert first[1].startswith("pixelcanvas look --show canvas")


def test_retouch_md_is_small():
    assert (si.skill_source() / "retouch.md").stat().st_size < 7000


def test_change_prompt_names_change_md():
    st = {"has_ref": True, "request": "with green hair", "mode": "trace", "stage": "plan"}
    why, cmd = change.next_step(types.SimpleNamespace(state=st), "plan")
    assert "change.md" in why
