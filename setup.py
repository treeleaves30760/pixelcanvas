"""Package discovery for setuptools; all metadata lives in pyproject.toml.

The skill lives beside the checkout's Python package. Map it into the wheel so
`pixelcanvas install-skill` can copy the same files without a source tree.
"""
from setuptools import find_packages, setup

PACKS = ["pixelcanvas.skill"]

setup(packages=find_packages(include=["pixelcanvas", "pixelcanvas.*"]) + PACKS)
