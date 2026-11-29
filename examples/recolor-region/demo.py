"""Rebuild the enamel glaze study from the shared 512 px JPEG."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pixelcanvas.photo_flow import recolor_seed

SOURCE = Path(__file__).resolve().parents[1] / "stroke-flow" / "mug.jpg"
SEED = (440, 520)
TARGET = "#8546A8"
TOLERANCE = 72


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1
            return ImageFont.load_default()


def proof(panels, count):
    sheet = Image.new("RGB", (1608, 666), "#f5f1e8")
    draw = ImageDraw.Draw(sheet)
    ink, muted = "#212822", "#52605c"

    def label(x, y, text, size, color=ink):
        draw.text((x, y), text, fill=color, font=font(size), anchor="lt")

    draw.rectangle((24, 21, 34, 31), fill=TARGET)
    label(46, 19, "PIXELCANVAS   /   MATERIAL STUDIES", 16)
    label(24, 49, "One mug, two glazes", 53)
    label(1230, 22, "PLATE   02     /     COLOR REGION", 16, muted)
    label(1230, 60, "Tangerine to violet", 26, TARGET)
    draw.line((24, 119, 1583, 119), fill=ink, width=2)
    labels = [("01   /   SOURCE", "Tangerine enamel", "Generated photo reference  /  512 x 512 RGB"),
              ("02   /   RECOLOR", "Violet enamel", "Same light, rim, handle opening and cast shadow"),
              ("03   /   SELECTION", "The wand's patch", "White = selected    /    Black = source RGB retained")]
    for i, (panel, (key, title, caption)) in enumerate(zip(panels, labels)):
        x = 24 + i * 524
        label(x, 138, key, 17, TARGET if i == 1 else muted)
        sheet.paste(panel.crop((0, 88, 512, 444)), (x, 171))
        label(x, 542, title, 30)
        label(x, 585, caption, 17, muted)
    draw.line((24, 619, 1583, 619), fill="#a8b0a5")
    label(24, 637, "SEED  440, 520      /      LAB TOLERANCE  72      /      8-CONNECTED", 16, TARGET)
    label(940, 635, f"{count:,} pixels selected; zero changed outside the mask.", 19)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("region-demo"))
    parser.add_argument("--comparison", type=Path, help="Also export the display plate as a compact JPEG.")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.array(Image.open(SOURCE).convert("RGB"))
    edited, mask = recolor_seed(rgb, SEED, TARGET, TOLERANCE, contiguous=True)
    assert np.array_equal(rgb[~mask], edited[~mask])
    panels = Image.fromarray(rgb), Image.fromarray(edited), Image.fromarray(mask.astype(np.uint8) * 255)
    for name, panel in zip(("before", "after", "mask"), panels):
        panel.save(out / f"region-{name}.png")
    plate = proof(panels, int(mask.sum()))
    plate.save(out / "region-proof.png")
    if args.comparison:
        plate.save(args.comparison, "JPEG", quality=86, optimize=True)
    print(f"{mask.sum():,} selected; {(rgb != edited).any(axis=2).sum():,} changed. Outputs: {out}")


if __name__ == "__main__":
    main()
