# Retouch: make a finished or generated picture look less generated

You are here when a finished or generated picture should look less generated (less AI, drawn by a person): over
mode, `pixelcanvas new pic --ref gen.png --mode over`. The picture is retouched on its own pixels, never
regenerated: do not call an image generation or image editing model for it (an `image_gen` tool, gpt-image, a
diffusion or image-edit API), even when the harness offers one; the person wants this picture, by hand. Every
change is a `pixelcanvas` command. Follow the loop in SKILL.md after every command.

## 1. Look first

```bash
pixelcanvas new pic --ref gen.png --mode over
pixelcanvas tells                              # plain ground or a scene; NEXT names the route
pixelcanvas look --show canvas                 # the whole picture with 0-1000 rulers
pixelcanvas look 300,120,800,420 --show canvas # closer: face, hands, signs
```
Write each tell as one line with its box. A zoomed `look` prints `the view shows x0,y0,x1,y1`: its rulers are
picture 0-1000 coordinates, read boxes off them. Areas: a box `x0,y0,x1,y1`, a polygon `"x,y x,y x,y ..."` or a
region name; several in one call are separate areas. `--keep <area>` protects a place (a face, a logo) in any
command here.

## 2. A figure in a scene, a place, a painted picture

The aim: fine texture removed, with faces, eyes and lettering sharp. In that order:
```bash
pixelcanvas deai --amount 0.5           # the whole recipe: flat shapes with crisp borders, lines kept
pixelcanvas look --show both            # face, eyes, hands, lettering
pixelcanvas restore <box>               # where the recipe hurt one; then `calm <box>` if still noisy
```
`deai --amount 0.5` was preferred to the original on figures in a scene and on painted pictures. Then by tell:
`calm <box>` for a material that is still noisy, `lights <area>`, `simplify <busy background box>`, and the table
in section 4; `refocus.md` for a detail hierarchy. Check at full size: `export` prints `retouched N%`. Voted
versions of these pictures changed 32-68%; sessions under 20% were judged unchanged.

`calm all` is the gentle whole-picture step for a picture that only needs speckle taken off: it changes 1-3% of a
scene picture (21% on paper grain) and keeps faces, eyes, lettering and small lights. Fur and paper strokes go waxy
above `--amount 0.6`.

## 3. A figure on a plain ground, a sticker, a flat poster

The original is already clean flat colour: never start with a whole-picture softener (`deai`, `simplify all`,
`calm all`: black turns grey, lines fuzz). `cel --ground` makes the plain ground exactly one colour where it is
plain; soft effects drawn on it (a glow ring, a drop shadow, haze) and white that belongs to the drawing (a letter's
outline, a die-cut sticker border) keep their own pixels, and the report gives the share kept. A sticker sheet takes
one `cel --ground` and one `cel` for the whole sheet. When `cel` reports `finest at ... unsure`, run it again with
`--fine <face box>`. `restore <box>` after `cel --ground` brings the original back with the ground cleaned again.

| Tell | Command | What matters |
|---|---|---|
| Too many hair lines | `calm <hair box> --amount 0.8` | strands go, lock outlines stay; `hairmass` blurred them |
| Fine texture, scratches on plate, satin | `calm <box>` | scrollwork, motifs and seams stay exact |
| A dark dress looks muddy | `cel <cloth area> --strength 0.7` | fold steps stay; `dark steps` in the report |
| Gloss everywhere | `matte <box>` | lowers each highlight to its own material |
| Lettering on the ground | `paintout ... --method smooth`; real words: `text` | |

`calm`, `matte` and `simplify` report `dark end (darkest 5% L*) a -> b`, a `WARNING` when black turns grey: undo.

## 4. The tell -> the command

| What you see | Command | What matters |
|---|---|---|
| Too many stars, sparkles, lit windows, leaf gloss | `lights <area>` | half go, evenly (`--share 0.7` takes more); `--glow` dims halos; shine on objects stays |
| Soft, even outlines | `reink <figure box>` | `--contrast 45` on a plain ground; no ink in an open mouth |
| Zigzag folds | `folds <box inside one garment> --calm --keep 4` | refuses an area of several colours |
| Grime, gravel, window clutter | `simplify <box>` | posterises hard surfaces: `calm` there |
| Fake lettering | `paintout <box inside the sign, short of its edge>` | thin marks get `smooth` by themselves |
| Malformed hand | `hand2d <hand box> --shape grip --facing back --side r` | the NEXT asks: thumb side right? |
| Missing or extra finger | `finger "knuckle x,y ... tip x,y" --width 12` (`--remove`) | |
| A retouch made one spot worse | `restore <area>` (`--step 3`: as after step 3) | soft seam |
| Out of place, crooked | `nudge <box> --by 0,-10`, `straighten "745,0 745,600"`, `clone` | |
| Wrong cast shadow | `unshadow "<polygon a little past the shadow>"` | `--amount 0.6` softens |
| Over-saturated colour | `grade <box> --amount 0.8` | a sky box: chroma 34.2 -> 31.4 |
| A brightness or contrast fix | `adjust <area> --contrast 0.2` | `edge seam` over 12 shows: follow object edges |

`pixelcanvas help <command>` lists every option.

## 5. How to work

- One command at a time. Each prints `VIEW-SPOT:` close-ups of its largest changes with `VIEW-SPOT-REF:` (the
  original there): open both. `look --show step` shows the last step, `look --since 2` all after step 2.
- `undo` what does not visibly help; `restore <area>` brings the original back in one place.
- Finish: `pixelcanvas export final.png`, then `pixelcanvas stage done`.
