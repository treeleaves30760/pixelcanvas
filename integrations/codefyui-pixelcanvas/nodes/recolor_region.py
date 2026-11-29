"""A seed-selected color edit with native CodefyUI image ports."""
import torch
from app.core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

from ..image_tensor import from_rgb_u8, to_rgb_u8


class RecolorRegion(BaseNode):
    NODE_NAME = "RecolorRegion"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Change the color of a seed-selected patch while keeping its shading"
    DETAILS = "Pick a point on the glaze, then raise tolerance to include more shades. White in the mask is selected."

    @classmethod
    def define_inputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "One CHW image (or singleton BCHW).")]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "Recolored RGB image, float32 CHW."),
                PortDefinition("mask", DataType.IMAGE, "Binary selection, float32 1,H,W. White = selected.")]

    @classmethod
    def define_params(cls):
        return [ParamDefinition("seed_x", ParamType.INT, 500, "0 = left, 1000 = right.", min_value=0, max_value=1000),
                ParamDefinition("seed_y", ParamType.INT, 500, "0 = top, 1000 = bottom.", min_value=0, max_value=1000),
                ParamDefinition("target", ParamType.STRING, "#8546A8", "Target hue and chroma (#RRGGBB)."),
                ParamDefinition("tolerance", ParamType.FLOAT, 32.0, "Maximum Lab color distance from the seed.",
                                min_value=0.0, max_value=200.0),
                ParamDefinition("contiguous", ParamType.BOOL, True, "Off selects all matches across the image.")]

    def execute(self, inputs, params):
        from pixelcanvas.photo_flow import recolor_seed

        frame, source = to_rgb_u8(inputs["image"], return_source=True)
        rgb, mask = recolor_seed(frame, (params.get("seed_x", 500), params.get("seed_y", 500)),
                                 params.get("target", "#8546A8"), params.get("tolerance", 32.0),
                                 params.get("contiguous", True))
        # Keep the original normalized samples wherever the byte edit is a no-op.
        changed = torch.from_numpy(rgb != frame).permute(2, 0, 1)
        image = torch.where(changed, from_rgb_u8(rgb), source.float()).contiguous()
        return {"image": image, "mask": torch.from_numpy(mask).unsqueeze(0).float()}
