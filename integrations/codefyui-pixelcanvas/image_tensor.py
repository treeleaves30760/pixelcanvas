"""The tensor boundary shared by the Pixelcanvas CodefyUI nodes."""

import numpy as np
import torch


def _check_size(h, w):
    # Check before device transfer, conversion or materializing a strided view.
    if min(h, w) < 1 or max(h, w) > 4096 or h * w > 4_194_304:
        raise ValueError("Expected 1..4096 pixels per side and at most 4194304 pixels; resize in ImageReader")


def _single_chw(image, channels, expected_hw):
    if not isinstance(image, torch.Tensor) or image.layout != torch.strided:
        raise ValueError("Expected a dense image tensor in C,H,W layout")
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[0] not in channels:
        raise ValueError(f"Expected one C,H,W image with channel count in {channels}; use a batch of one")
    _, h, w = image.shape
    _check_size(h, w)
    if expected_hw is not None and (h, w) != expected_hw:
        raise ValueError("Image must be the size of the document")
    if image.device.type == "meta":
        raise ValueError("Expected pixel data, not a meta tensor")
    return image.detach()


def _normalized_float(image):
    # Preserve float64 threshold ties; promote low-precision inputs for CPU arithmetic.
    image = image.to(device="cpu", dtype=torch.float64 if image.dtype == torch.float64 else torch.float32)
    if not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Expected finite image values in [0,1], not standardized model inputs")
    return image


def to_mask_hw(mask, *, expected_hw):
    """Accept a one-channel IMAGE, without color conversion or byte quantization."""
    mask = _single_chw(mask, (1,), expected_hw)[0]
    if mask.dtype == torch.bool:
        return mask.cpu().numpy()
    if not mask.is_floating_point():
        raise ValueError("Mask needs boolean or normalized float values")
    return _normalized_float(mask).numpy() >= 0.5


def to_rgb_u8(image, *, return_source=False, expected_hw=None):
    """Convert one CHW or singleton BCHW image to contiguous CPU uint8 HWC RGB.

    With return_source, also return the pre-quantization, normalized CPU RGB
    CHW view. Treat it as read-only: it can share storage with the input.
    """
    image = _single_chw(image, (1, 3, 4), expected_hw)
    c, h, w = image.shape
    if image.dtype == torch.uint8:
        image = image.to(device="cpu", dtype=torch.float32) / 255.0
    elif image.is_floating_point():
        image = _normalized_float(image)
    else:
        raise ValueError("Expected a float image in [0,1] or uint8 in [0,255]")
    if c == 4:
        alpha = image[3:4]
        image = image[:3] * alpha + (1.0 - alpha)
    elif c == 1:
        image = image.expand(3, h, w)
    frame = (image.permute(1, 2, 0) * 255).round().to(torch.uint8).contiguous().numpy()
    return (frame, image) if return_source else frame


def from_rgb_u8(rgb):
    """One uint8 HWC RGB array -> contiguous float32 CHW in [0,1]."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB array in H,W,3 layout")
    _check_size(*rgb.shape[:2])
    # Cast allocates writable storage independent of the renderer / PIL buffer.
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)).div_(255.0)
