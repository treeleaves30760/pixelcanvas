"""Generate and trace a synthetic board label; write evidence to a fresh output directory."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pixelcanvas.stroke_flow import dumps_paths, loads_paths, render_paths, trace_paths
from pixelcanvas.stroke_region import append_paths, trace_region


SIZE = (2048, 896)
WINDOW = (1200, 350, 1392, 434)  # left, top, right, bottom in source pixels
CLOSEUP = (1176, 334, 1408, 450)  # includes the package edge outside the window
PROBE_X = 1320


def board():
    base = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(base)
    ink = (34, 49, 60)
    draw.rounded_rectangle((120, 86, 1928, 810), 40, outline=ink, width=10)
    for x in (180, 1868):
        for y in (146, 750):
            draw.ellipse((x-18, y-18, x+18, y+18), outline=ink, width=6)
    draw.rectangle((704, 244, 1192, 660), outline=ink, width=8)
    draw.ellipse((742, 282, 782, 322), outline=ink, width=6)
    for y in range(310, 611, 60):
        draw.line([(400, y-30), (590, y-30), (620, y), (704, y)], fill=ink, width=6)
    source = base.copy()
    draw = ImageDraw.Draw(source)
    # Seven-segment package code A17-b02. No font or reference assets needed.
    segments = [(0, 0, 9, 0), (9, 0, 9, 8), (9, 8, 9, 16), (0, 16, 9, 16),
                (0, 8, 0, 16), (0, 0, 0, 8), (0, 8, 9, 8)]
    for i, glyph in enumerate(("012456", "12", "012", "6", "23456", "012345", "01346")):
        x, y = 1214 + 16*i, 362
        for n in glyph:
            x0, y0, x1, y1 = segments[int(n)]
            draw.line((x+x0, y+y0, x+x1, y+y1), fill=ink, width=2)
    for y in (395, 399, 403):
        draw.line((1214, y, 1372, y), fill=ink, width=2)
    return base, source


def band_counts(image):
    """Count contiguous dark bands in each column along the middle of the three lines."""
    strip = np.asarray(image.crop((1224, 388, 1363, 413))).mean(axis=2) < 128
    starts = strip & ~np.pad(strip[:-1], ((1, 0), (0, 0)))
    return np.count_nonzero(starts, axis=0)


def comparison(out, panels):
    # Whole canvases on top, the same enlarged source-pixel crop immediately below.
    w, h = 464, 203
    sheet = Image.new("RGB", (w * len(panels), h + 232 + 52), "#e4e9ec")
    draw = ImageDraw.Draw(sheet)
    for i, (title, image) in enumerate(panels):
        x = i*w
        draw.text((x+8, 6), title, fill="black")
        sheet.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, 24))
        counts = band_counts(image)
        draw.text((x+8, 28+h), f"Same area, 2x | 3 dark bands: {sum(counts == 3)}/{len(counts)} columns", fill="black")
        thumb = image.crop(CLOSEUP).resize((w, 232), Image.Resampling.NEAREST)
        sheet.paste(thumb, (x, 52+h))
    sheet.save(out / "comparison.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path, help="new directory outside the source checkout")
    ap.add_argument("--append", action="store_true", help="also append the detail to the saved outline drawing")
    args = ap.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[2]):
        ap.error("choose an output directory outside the checkout")
    if out.exists():
        ap.error("choose a new output directory; existing results are not overwritten")
    out.mkdir(parents=True)

    base_image, source = board()
    base_image.save(out / "base-source.png")
    source.save(out / "source.png")
    panels = [("1. Source | labeled board", source)]

    def save(name, title, doc):
        (out / (name + ".json")).write_text(dumps_paths(doc), encoding="ascii")
        image = Image.fromarray(render_paths(doc))
        image.save(out / (name + ".png"))
        panels.append((title, image))
        counts = band_counts(image)
        print(f"{name}: {len(doc.paths)} paths; {counts[PROBE_X - 1224]} dark bands at x={PROBE_X}; "
              f"3 bands in {sum(counts == 3)}/{len(counts)} columns")

    rgb = np.asarray(source)
    save("whole", "2. Whole-image trace", trace_paths(rgb))
    base = trace_paths(np.asarray(base_image))
    save("base", "3. Existing base | no label", base)
    detail = trace_region(rgb, box=WINDOW)
    save("detail", "4. Window trace alone", detail)
    if args.append:
        base = loads_paths((out / "base.json").read_bytes())
        detail = loads_paths((out / "detail.json").read_bytes())
        merged = append_paths(base, detail, prefix="label_")
        save("merged", "5. Base + window trace", merged)
        saved = loads_paths((out / "merged.json").read_bytes())
        if (saved.paths[:len(base.paths)] != base.paths
                or len(saved.paths) != len(base.paths) + len(detail.paths)):
            raise RuntimeError("saved merge changed the base records or omitted detail paths")
        print(f"Verified {len(base.paths)} unchanged base records in original paint order.")
    comparison(out, panels)
    print(out / "comparison.png")


if __name__ == "__main__":
    main()
