"""Typeset three aligned, unretouched crops of the actual input / renders."""
from PIL import Image, ImageDraw, ImageFont


SHEET = '#f5f1e8'
INK = '#172825'
MUTED = '#4d605a'
BLUE = '#304ea1'
RULE = '#a8b0a5'


def _label(canvas, xy, text, size, color=INK):
    try:
        font = ImageFont.load_default(size=size)  # Scalable face included with Pillow 10.1+.
    except TypeError:
        # Older Pillow supplies a small bitmap face. Scale it, not the pictures.
        font = ImageFont.load_default()
        mask = Image.new('L', (len(text) * 7, 13))
        ImageDraw.Draw(mask).text((0, 0), text, fill=255, font=font)
        mask = mask.resize((max(1, mask.width * size // 11), max(1, mask.height * size // 11)),
                           Image.Resampling.NEAREST)
        canvas.paste(color, xy, mask)
        return
    ImageDraw.Draw(canvas).text(xy, text, font=font, fill=color, anchor='lt')


def comparison(rgb, traced, edited, proof):
    width, height = 1608, 666
    canvas = Image.new('RGB', (width, height), SHEET)
    draw = ImageDraw.Draw(canvas)
    label = lambda x, y, txt, sz, color=INK: _label(canvas, (x, y), txt, sz, color)
    draw.rectangle((24, 21, 34, 31), fill='#cb4e10')
    label(46, 19, 'PIXELCANVAS   /   MATERIAL STUDIES', 16)
    label(24, 50, 'An enamel mug, in strokes', 55)
    label(1251, 22, 'PLATE   01     /     LOCAL EDIT', 16, MUTED)
    label(1251, 59, 'Cobalt on warm paper', 26, BLUE)
    draw.line((24, 119, width - 25, 119), fill=INK, width=2)
    count = len(proof['selected_ids'])
    headings = ['01    SOURCE', '02    TRACE', '03    RESTYLE']
    captions = [('Orange enamel', 'Drawn by pixelcanvas  /  512 x 512 RGB'),
                ('Source-colour contours', f"{proof['trace_paths']} editable paths  /  no picture beneath the ink"),
                ('Cobalt handle', f"{count} warm paths  /  {proof['width_scale']}x diameter  /  same geometry")]
    for i, arr in enumerate((rgb, traced, edited)):
        x = 24 + i * 524
        label(x, 137, headings[i], 18, BLUE if i == 2 else MUTED)
        # Identical 1:1 crops. The four standalone raster outputs are full canvas.
        canvas.paste(Image.fromarray(arr).crop((0, 110, 512, 466)), (x, 171))
        label(x, 543, captions[i][0], 30)
        label(x, 582, captions[i][1], 18, MUTED)
    draw.line((24, 619, width - 25, 619), fill=RULE)
    label(24, 637, 'PRINT CHECK', 15, BLUE)
    label(162, 635, f"{proof['changed_pixels']:,} pixels changed on paper; zero outside the handle window.", 18)
    label(1147, 635, 'RGB + alpha replay verified from saved JSON.', 18, MUTED)
    return canvas
