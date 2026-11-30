"""Copy the bundled PixelCanvas nodes and example workflows into ComfyUI's custom_nodes directory."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

NAME = "comfyui_pixelcanvas"
FILES = (
    "__init__.py", "bridge.py", "nodes.py", "photo_node.py", "README.md", "LICENSE",
    "example_workflows/Trace and edit strokes.json", "example_workflows/Recolor a photo region.json",
    "example_workflows/Re-ink the mug glaze.json", "example_workflows/Split one stroke.json",
    "api_prompts/trace_edit_api.json",
)


def source() -> Path:
    here = Path(__file__).resolve().parent
    for folder in (here / "_comfyui", here.parent / "integrations" / NAME):
        if (folder / "__init__.py").is_file():
            return folder
    raise FileNotFoundError("the ComfyUI adapter is missing; install a wheel or checkout with workflow support")


def install(custom_nodes: Path, src: Optional[Path] = None) -> Path:
    """Create exactly one new node pack. Never replace an existing pack or install dependencies."""
    src = source() if src is None else src
    for name in FILES:
        if not (src / name).is_file():
            raise FileNotFoundError(f"incomplete ComfyUI adapter: missing {name}")
    root = Path(custom_nodes).expanduser()
    if not root.is_dir():
        raise NotADirectoryError(f"choose the existing custom_nodes directory, not a new path: {root}")
    dst = root / NAME
    try:
        dst.mkdir()  # exclusive: an existing installation (even an empty folder) is never overwritten
    except FileExistsError:
        raise FileExistsError(f"{dst} already exists; move it out of custom_nodes before reinstalling") from None
    try:
        for name in FILES:
            where = dst / name
            where.parent.mkdir(exist_ok=True)
            shutil.copyfile(src / name, where)
    except OSError:
        shutil.rmtree(dst)
        raise
    return dst


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="pixelcanvas install-comfyui", description=__doc__)
    parser.add_argument("--to", type=Path, required=True, metavar="CUSTOM_NODES",
                        help="existing ComfyUI custom_nodes directory (a new comfyui_pixelcanvas folder is created)")
    args = parser.parse_args(argv)
    try:
        dst = install(args.to)
    except OSError as exc:
        print(f"pixelcanvas install-comfyui: {exc}", file=sys.stderr)
        return 1
    print(f"Installed PixelCanvas nodes in {dst}")
    print(f"Example workflows: {dst / 'example_workflows'}")
    print("Restart ComfyUI using the Python environment in which you installed this PixelCanvas build.")
    return 0
