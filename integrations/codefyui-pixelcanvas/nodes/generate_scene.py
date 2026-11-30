"""An in-memory image source: a Pixelcanvas scene kit seen through a pinhole camera."""
from app.core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

from ..image_tensor import from_rgb_u8


def _engine():
    try:
        from pixelcanvas import scene_flow
    except ImportError as exc:
        raise RuntimeError("Install the matching pixelcanvas checkout in CodefyUI's backend environment") from exc
    return scene_flow


class GenerateScene(BaseNode):
    NODE_NAME = "GenerateScene"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Draw a procedural scene kit on CPU"
    DETAILS = ("Choose a place, light and camera framing. Produces an illustration, not a photograph or a "
               "text-to-image prompt. Wire image to TraceStrokes, Visualize or ImageWriter; no source file required.")

    @classmethod
    def define_inputs(cls):
        return []

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "RGB float32 C,H,W in [0,1].")]

    @classmethod
    def define_params(cls):
        flow = _engine()
        limits = {"min_value": flow.MIN_SIDE, "max_value": flow.MAX_SIDE}
        return [
            ParamDefinition("kit", ParamType.SELECT, "corridor", "The place to draw.", options=list(flow.KITS)),
            ParamDefinition("time", ParamType.SELECT, "day", "Lighting palette.", options=list(flow.TIMES)),
            ParamDefinition("framing", ParamType.SELECT, "eye-level", "Perspective camera preset.",
                            options=list(flow.FRAMINGS)),
            ParamDefinition("width", ParamType.INT, 384, f"Width in pixels; at most {flow.MAX_PIXELS} pixels total.", **limits),
            ParamDefinition("height", ParamType.INT, 240, "Height in pixels.", **limits),
        ]

    def execute(self, inputs, params):
        return {"image": from_rgb_u8(_engine().generate_scene(**params))}
