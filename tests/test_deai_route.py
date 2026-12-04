"""deai on a plain ground names the other route; simplify reports the dark end on a plain-ground figure; the
default deai recipe runs the frozen cel engine it was voted on."""
from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import deai, lowdetail

from .finish_helpers import cwd_module, ok, run  # noqa: F401
from .test_rebuild import character


def test_dark_end_measures_a_lift():
    rng = np.random.default_rng(0)
    a = rng.random((60, 60, 3)).astype(np.float32)
    d = lowdetail.dark_end(a, np.clip(a + 0.05, 0, 1))
    assert d["lifted"] and d["after"] > d["before"] + 2
    assert not lowdetail.dark_end(a, a)["lifted"]
    lines = lowdetail.dark_end_lines(d, "undo")
    assert lines[0].startswith("dark end (darkest 5% L*)") and lines[1].startswith("WARNING: the darks were lifted")


def test_default_recipe_uses_the_voted_cel_engine():
    r = deai.recipe_for(amount=0.5)
    assert "cel1 " in r and "simplify --amount 0.25" in r
    assert "cel1" in deai.OPS


@pytest.mark.usefixtures("cwd_module")
def test_deai_on_a_plain_ground_names_the_route(tmp_path):
    os.chdir(tmp_path)
    img, _ = character()
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save("gen.png")
    ok("new", "pic", "--ref", "gen.png", "--mode", "over")
    out = ok("simplify")
    assert "dark end (darkest 5% L*)" in out, out
    ok("undo")
    out = ok("deai", "--amount", "0.5")
    assert "not the route for a figure on a plain ground" in out, out
    assert out.splitlines()[-1].startswith("NEXT: pixelcanvas undo"), out
