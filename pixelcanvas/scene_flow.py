"""Bounded, in-memory scene kit drawing. The output is uint8 RGB, ready for trace_paths."""
from __future__ import annotations

import numpy as np

from . import scene3d
from .pose3d import Camera

KITS = scene3d.KITS
TIMES = tuple(scene3d.TIMES)
# horizon (0..1000 from the top), eye height (metres), field of view (degrees), tilt (degrees)
_CAMERAS = {"eye-level": (450, 1.5, 50, 0), "wide": (400, 1.7, 72, 0), "low-angle": (630, 0.8, 63, 8)}
FRAMINGS = tuple(_CAMERAS)
MIN_SIDE, MAX_SIDE = 96, 768
MAX_PIXELS = 768 * 512  # scene3d supersamples both axes and stores per-pixel camera rays


def generate_scene(*, kit: str = "corridor", time: str = "day", framing: str = "eye-level",
                   width: int = 384, height: int = 240) -> np.ndarray:
    """Draw a kit through the chosen pinhole camera; no project, paths, or model involved."""
    for name, value, choices in (("kit", kit, KITS), ("time", time, TIMES), ("framing", framing, FRAMINGS)):
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{name} must be one of: {', '.join(choices)}")
    for name, side in (("width", width), ("height", height)):
        if type(side) is not int or not MIN_SIDE <= side <= MAX_SIDE:
            raise ValueError(f"{name} must be an integer in {MIN_SIDE}..{MAX_SIDE} pixels")
    if width * height > MAX_PIXELS:
        raise ValueError(f"width times height must not exceed {MAX_PIXELS} pixels")

    camera = Camera(width, height, *_CAMERAS[framing])
    scene = scene3d.build_kit(kit, {"time": time})
    rgb, _ = scene3d.render(scene, camera, width, height)
    return rgb
