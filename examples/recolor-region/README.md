# Swap the glaze on an enamel mug

![Orange and violet glaze side by side with the actual binary wand selection.](comparison.jpg)

Use the [512 px mug](../stroke-flow/mug.png), drawn by pixelcanvas ([how](../stroke-flow/make_source.sh)). Place the seed on the orange body at **x 440, y 520**, set **target `#8546A8`**, **tolerance 48**, and leave **contiguous** on. The glaze turns violet. The highlight and dark side keep their lightness; the cream interior, white glint, opening in the handle and cast shadow stay outside the mask.

### In a node graph

- **ComfyUI** ([ComfyUI-PixelCanvas](https://github.com/treeleaves30760/ComfyUI-PixelCanvas)): Load Image → **Recolor Photo Region · PixelCanvas**. Preview `image`; wire `mask` through **Convert Mask to Image** for a black-and-white preview. The repo ships this edit as the [Recolor a photo region](https://github.com/treeleaves30760/ComfyUI-PixelCanvas/blob/main/example_workflows/Recolor%20a%20photo%20region.json) workflow and the [recolor_region_api.json](https://github.com/treeleaves30760/ComfyUI-PixelCanvas/blob/main/api_prompts/recolor_region_api.json) `/prompt` body, with this mug in `example_inputs/`.
- **CodefyUI** ([codefyui-pixelcanvas](https://github.com/treeleaves30760/codefyui-pixelcanvas)): Open the [Recolor-Region gallery graph](https://github.com/treeleaves30760/codefyui-pixelcanvas/blob/main/examples/Pixelcanvas/Recolor-Region/graph.json). Upload the sample as `mug.png` or choose your own photo in **ImageReader**. Run the graph to see the 96×96 color thumbnail and the original selection mask. Only the color preview passes through **AdaptiveAvgPool2d**; ImageWriter saves the full-resolution edit at `pixelcanvas/region-after.png`.

For another photo, start in a representative midtone and raise tolerance until the mask covers the shades you want. The wand compares **color** in smoothed Lab space to the local seed sample. With contiguous on, it takes the 8-connected patch and closes small pinholes. With it off, matching colors anywhere can be selected. Inspect the mask if the backdrop is close in color: the wand has no notion of a mug.

### In Python

```python
import numpy as np
from PIL import Image
from pixelcanvas.photo_flow import recolor_seed

rgb = np.array(Image.open("examples/stroke-flow/mug.png").convert("RGB"))
image, mask = recolor_seed(rgb, (440, 520), "#8546A8", tolerance=48, contiguous=True)
assert np.array_equal(image[~mask], rgb[~mask])
```

`rgb` is `uint8` H×W×3, with sides 1..4096 and at most 4,194,304 pixels. Seed coordinates use 0..1000 on each axis (1000 is the last pixel); tolerance is a Lab distance in 0..200. Target is `#RRGGBB` or three integer RGB bytes. The target steers hue and chroma rather than painting a flat RGB fill. The bool H×W mask is the **selection**, not the set of changed pixels. Targeting the seed's own RGB returns an unchanged copy and the same selection.

Rebuild the full-frame lossless `region-before.png`, `region-after.png`, `region-mask.png`, and the comparison plate from the repository root:

```sh
python examples/recolor-region/demo.py --out region-demo --comparison examples/recolor-region/comparison.jpg
```
