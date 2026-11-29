"""Test the copy-only workflow installer without importing ComfyUI or torch."""
import pytest

from pixelcanvas import comfy_install as pack


def fixture_source(tmp_path):
    src = tmp_path / "source"
    for name in pack.FILES:
        p = src / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("test: " + name, encoding="utf-8")
    (src / "private.txt").write_text("not part of pack", encoding="utf-8")
    return src


def test_install_is_complete_and_never_replaces_files(tmp_path):
    src = fixture_source(tmp_path)
    root = tmp_path / "custom_nodes"
    root.mkdir()
    dest = pack.install(root, src)
    installed = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    assert installed == set(pack.FILES)
    assert all((dest / p).read_bytes() == (src / p).read_bytes() for p in installed)
    (dest / "nodes.py").write_text("local edits", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pack.install(root, src)
    assert (dest / "nodes.py").read_text(encoding="utf-8") == "local edits"


def test_incomplete_source_and_missing_host_leave_no_tree(tmp_path):
    src = fixture_source(tmp_path)
    with pytest.raises(NotADirectoryError):
        pack.install(tmp_path / "nonexistent", src)
    (src / pack.FILES[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        pack.install(tmp_path, src)
    assert not (tmp_path / pack.NAME).exists()


def test_existing_symlink_never_redirects_install(tmp_path):
    src = fixture_source(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    try:
        (tmp_path / pack.NAME).symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation not available")
    with pytest.raises(FileExistsError):
        pack.install(tmp_path, src)
    assert not list(other.iterdir())


def test_declared_assets_are_really_shipped():
    src = pack.source()
    assert all((src / p).is_file() for p in pack.FILES)
    for folder in ("example_workflows", "api_prompts"):
        offered = {p.relative_to(src).as_posix() for p in (src / folder).glob("*.json")}
        assert offered == {p for p in pack.FILES if p.startswith(folder + "/")}
