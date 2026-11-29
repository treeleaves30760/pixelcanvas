"""Package discovery for setuptools; all metadata lives in pyproject.toml.

The skill and ComfyUI adapter live beside the checkout's Python package. Map them into
its wheel so the two install commands can copy the same files without a source tree.
"""
from setuptools import find_packages, setup

# The ComfyUI adapter is copied into the host on request; importing pixelcanvas does not load it.
PACKS = ["pixelcanvas.skill", "pixelcanvas._comfyui"]

setup(packages=find_packages(include=["pixelcanvas", "pixelcanvas.*"]) + PACKS)
