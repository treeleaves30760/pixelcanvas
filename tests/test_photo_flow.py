"""Photo recoloring changes only the wand selection, with no project or file state."""
import importlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixelcanvas import change_ops, regions
from pixelcanvas.photo_flow import recolor_seed


def islands():
    rgb = np.full((23, 79, 3), (32, 130, 136), np.uint8)
    rgb[4:20, 3:19] = rgb[4:20, 51:75] = (211, 87, 32)
    return rgb


@pytest.mark.parametrize("contiguous", [True, False])
def test_uses_existing_wand_and_recolor_on_strided_nonsquare_rgb(contiguous):
    # Negative stride, hard edge and two disjoint islands of the same color.
    rgb = islands()[:, ::-1]
    snapshot = rgb.copy()
    rgb.setflags(write=False)
    out, mask = recolor_seed(rgb, (200, 500), "#79459a", 16, contiguous)
    expected_mask = regions.wand(rgb, (15, 11), 16, contiguous)
    expected, _ = change_ops.recolor(rgb, expected_mask, (121, 69, 154), feather=0)
    np.testing.assert_array_equal(mask, expected_mask)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(out[~mask], rgb[~mask])
    np.testing.assert_array_equal(rgb, snapshot)
    assert mask[11, 15] and (bool(mask[11, 67]) == (not contiguous))
    assert mask.dtype == np.bool_ and out.dtype == np.uint8
    assert not np.shares_memory(out, rgb) and not np.array_equal(out, rgb)


@pytest.mark.parametrize("shape", [(1, 1), (31, 1), (1, 43), (12, 37)])
def test_seed_endpoints_single_and_thin_canvases(shape):
    rgb = np.full((*shape, 3), 100, np.uint8)
    rgb[-1, -1] = (210, 80, 13)
    out, mask = recolor_seed(rgb, (1000, 1000), [35, 60, 105], 0)
    assert out.shape == rgb.shape and mask.shape == shape and mask[-1, -1]
    assert np.any(rgb[-1, -1] != out[-1, -1])
    np.testing.assert_array_equal(rgb[~mask], out[~mask])


def test_targeting_seed_rgb_returns_exact_copy_with_selection_not_diff():
    rgb = islands()
    out, mask = recolor_seed(rgb, np.array([150., 500.]), rgb[11, 11], 120)
    assert mask.any() and not np.shares_memory(out, rgb)
    np.testing.assert_array_equal(out, rgb)


def test_too_narrow_global_match_can_be_empty():
    rgb = np.array([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8)
    out, mask = recolor_seed(rgb, (0, 0), "#445566", 0, False)
    assert not mask.any()
    np.testing.assert_array_equal(out, rgb)


def test_glaze_study_keeps_interior_glint_opening_and_shadow():
    picture = Path(__file__).resolve().parents[1] / "examples/stroke-flow/mug.png"
    rgb = np.array(Image.open(picture).convert("RGB"))
    out, mask = recolor_seed(rgb, (440, 520), "#8546A8", 48)
    for x, y in [(260, 255), (121, 307), (300, 300), (425, 245)]:  # body, highlight, dark side, handle
        assert mask[y, x]
    for x, y in [(220, 150), (131, 230), (370, 256), (40, 420), (435, 420)]:  # interior, glint, opening, table, shadow
        assert not mask[y, x]
    assert rgb[255, 260, 0] > rgb[255, 260, 2] and out[255, 260, 2] > out[255, 260, 0]
    np.testing.assert_array_equal(rgb[~mask], out[~mask])
    L0 = change_ops.to_lab(rgb)[..., 0]
    L1 = change_ops.to_lab(out)[..., 0]
    assert np.percentile(np.abs(L0[mask] - L1[mask]), 99) < 1
    assert L1[307, 121] > L1[255, 260] + 20


@pytest.mark.parametrize("host", ["comfy", "codefy"])
def test_host_preserves_non_byte_source_samples_and_exact_mask(host):
    torch = pytest.importorskip("torch")
    rgb = islands()
    # All samples lie between byte levels. A whole-frame byte round-trip
    # would silently change the entire background even on an identity edit.
    source = (torch.from_numpy(rgb).float() + 0.24) / 255
    snapshot = source.clone()
    if host == "comfy":
        from integrations.comfyui_pixelcanvas.photo_node import PixelCanvasRecolorRegion

        def run(target):
            node = PixelCanvasRecolorRegion()
            image, mask = node.recolor(source[None], 150, 500, target, 16, True)
            assert image.shape == (1, *rgb.shape) and mask.shape == (1, *rgb.shape[:2])
            return image[0], mask[0]
    else:
        pytest.importorskip("app.core.node_base", reason="requires CodefyUI backend")
        cls = importlib.import_module("integrations.codefyui-pixelcanvas.nodes.recolor_region").RecolorRegion

        def run(target):
            result = cls().execute({"image": source.permute(2, 0, 1)[None]},
                                   dict(seed_x=150, seed_y=500, target=target, tolerance=16, contiguous=True))
            image, mask = result["image"], result["mask"]
            assert image.shape == (3, *rgb.shape[:2]) and mask.shape == (1, *rgb.shape[:2])
            return image.permute(1, 2, 0), mask[0]

    for target in ("#79459a", "#d35720"):  # second target = sampled seed; exact no-op
        image, mask = run(target)
        expected, selected = recolor_seed(rgb, (150, 500), target, 16)
        assert image.dtype == mask.dtype == torch.float32
        np.testing.assert_array_equal(mask.numpy(), selected)
        np.testing.assert_array_equal(torch.round(image * 255).numpy(), expected)
        unchanged = torch.from_numpy(expected == rgb)
        assert torch.equal(image[unchanged], source[unchanged])
        assert torch.equal(source, snapshot)


@pytest.mark.parametrize("overrides", [
    {"rgb": [[[1, 2, 3]]]}, {"rgb": np.zeros((1, 3), np.uint8)}, {"rgb": np.zeros((3, 5, 4), np.uint8)},
    {"rgb": np.zeros((2, 3, 3), np.float32)}, {"rgb": np.empty((0, 1, 3), np.uint8)},
    {"rgb": np.broadcast_to(np.uint8(1), (1, 4097, 3))}, {"rgb": np.broadcast_to(np.uint8(1), (2049, 2048, 3))},
    {"seed": np.array(0)}, {"seed": "500,500"}, {"seed": (False, 5)}, {"seed": (float("nan"), 5)},
    {"seed": (900, 1001)}, {"seed": (-1, 1000)}, {"seed": (0, 1, 2)},
    {"target": "000000"}, {"target": "#ffeezz"}, {"target": (0, 0, 256)}, {"target": (0, 1, 1.0)},
    {"target": (False, 0, 0)}, {"target": (0, -1, 0)}, {"target": []},
    {"tolerance": float("nan")}, {"tolerance": float("inf")}, {"tolerance": -1}, {"tolerance": 200.01},
    {"tolerance": True}, {"contiguous": "false"}, {"contiguous": 1},
])
def test_invalid_arguments_rejected_before_wand(overrides, monkeypatch):
    args = dict(rgb=islands(), seed=(500, 500), target="#abcdef")
    args.update(overrides)
    monkeypatch.setattr(regions, "wand", lambda *a: pytest.fail("wand called before validation"))
    with pytest.raises(ValueError):
        recolor_seed(**args)
