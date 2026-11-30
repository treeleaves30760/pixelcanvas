"""Photo color edits for ComfyUI's native IMAGE and MASK sockets."""
import torch
from pixelcanvas.photo_flow import recolor_seed

from .bridge import image_frames


class PixelCanvasRecolorRegion:
    CATEGORY = "PixelCanvas/photo"
    DESCRIPTION = "Recolor a patch picked by color at the seed. The white mask shows the selection, not a diff."
    FUNCTION = "recolor"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "seed_x": ("INT", {"default": 500, "min": 0, "max": 1000, "tooltip": "0 = left, 1000 = right."}),
            "seed_y": ("INT", {"default": 500, "min": 0, "max": 1000, "tooltip": "0 = top, 1000 = bottom."}),
            "target": ("STRING", {"default": "#8546A8", "tooltip": "RGB hue and chroma target; shading is kept."}),
            "tolerance": ("FLOAT", {"default": 32.0, "min": 0.0, "max": 200.0, "step": 1.0,
                                    "tooltip": "Lab color distance. Raise to include more shades."}),
            "contiguous": ("BOOLEAN", {"default": True, "tooltip": "Off selects matching colors across the frame."}),
        }}

    def recolor(self, image, seed_x, seed_y, target, tolerance, contiguous):
        images = masks = None
        for i, frame in enumerate(image_frames(image)):
            rgb, mask = recolor_seed(frame, (seed_x, seed_y), target, tolerance, contiguous)
            if i == 0:  # dimensions and batch budget validated by image_frames
                images = torch.empty(image.shape, dtype=torch.float32, device="cpu")
                masks = torch.empty(image.shape[:3], dtype=torch.float32, device="cpu")
            edited = torch.from_numpy(rgb).float().div_(255.0)
            if image.is_floating_point():
                # Only edited bytes need to be replaced: don't quantize the
                # caller's background, glints or no-op frames to 8 bits.
                source = image[i].detach().to(device="cpu", dtype=torch.float32)
                torch.where(torch.from_numpy(rgb != frame), edited, source, out=images[i])
            else:
                images[i].copy_(edited)
            masks[i].copy_(torch.from_numpy(mask))
        return images, masks
