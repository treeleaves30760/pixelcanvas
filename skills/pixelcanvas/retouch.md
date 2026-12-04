# Retouch: make a finished or generated picture look less generated

You are here when a finished or generated picture should look less generated (less AI, drawn by a person): over
mode, `pixelcanvas new pic --ref gen.png --mode over`. The picture is retouched on its own pixels, never
regenerated: do not call an image generation or image editing model for it (an `image_gen` tool, gpt-image, a
diffusion or image-edit API), even when the harness offers one; the person wants this picture, by hand. Every
change is a `pixelcanvas` command. The picture keeps its own size up to a 2048 px long side (`export` says when it
reduced a bigger one). Follow the loop in SKILL.md after every command.

## 1. Look first, write the tells down

```bash
pixelcanvas new pic --ref gen.png --mode over
pixelcanvas tells                              # plain ground or a scene, flat area, edges, edge width; NEXT names the route
pixelcanvas look --show canvas                 # the whole picture with 0-1000 rulers
pixelcanvas look 300,120,800,420 --show canvas # closer: face, hands, signs, edges
```
Before changing anything, write each tell as one line with its box: `fake text on the notice 100,140,170,340`.
Read boxes off the whole-picture view; a zoomed view has finer ticks.

## 2. The tell -> the command

| What you see | Command | What matters |
|---|---|---|
| Detail everywhere, figure in a scene | read `refocus.md` (`decompose`, then `refocus`) | |
| Same gloss on skin, hair and cloth | `matte <box>` | `--amount 1`; dims only the sharpest specular streaks |
| Airbrushed figure on a plain ground | `tells`, then `cel` (section 3) | rebuilds the figure as flat shapes under its own lines |
| Airbrushed figure in a scene | `cel "<polygon round the figure>" --keep <face box>` | no plain ground: strength 0.1, patterns kept; flat area 2.4% -> 10.3% (a kimono) |
| Soft, even outlines | `reink <figure box> --contrast 45` | the default 20 also inks blush marks and highlight shapes |
| Wispy, spaghetti strand hair | `hairmass <box inside the hair mass>` | strands merge into locks; flyaways outside the box stay |
| Zigzag folds | `folds <box on the cloth> --calm --keep 4` | raise `--keep` when the cloth goes flat |
| Grime, speckle, noisy gravel | `simplify <box>` (`--keep <figure box>`) | lettering, strands, lashes and rain stay; a `WARNING` -> `--amount 0.25`; a wall or floor: `flatten "<polygon>" --values 3` |
| Fake lettering | `paintout <box inside the sign, short of its edge> --method smooth` | a box touching the sign's frame smears the frame in; real words: `text` |
| Malformed hand | `hand2d <hand box + a little forearm> --shape grip --facing back --angle 90 --side r` | the NEXT asks: thumb side right? try `--side`, `--facing` |
| Missing or extra finger | `finger "knuckle x,y ... tip x,y" --width 12` (`--remove` for an extra one) | colours come from the hand around it |
| Stray speck, broken strand | `paintout "<tight polygon>" --grow 1 --feather 2` | several areas in one call: a repair each; `colour step N at the seam` over 12 shows |
| A retouch that made one spot worse | `restore <area>` (`--step 3`: as after step 3; `--amount 0.5`) | the original back there, soft seam |
| A part out of place, a crooked edge | `nudge <box> --by 0,-10`, `straighten "745,0 745,600" --width 6`, `clone <src box> --to <dst box>` | |
| Wrong cast shadow | `unshadow "<polygon a little past the shadow's edge>"` | round the surface only: a bench inside the polygon smeared; `--amount 0.6` softens |
| Over-saturated colour | `grade <box of the saturated field> --amount 0.8` | a sky box: chroma 34.2 -> 31.4 |

Areas take a box `x0,y0,x1,y1`, a polygon `"x,y x,y x,y ..."` or a region name. `pixelcanvas help <command>` lists
every option.

## 3. What kind of picture it is

- **A figure in a scene** (a girl in a street, a dragon over a valley): `tells` says `a scene (no plain ground)`;
  `refocus.md` gives the hierarchy; then the figure's tells: `reink <figure box> --contrast 45`, `hairmass`, `matte`.
  The face stays as it is.
- **A place with no figure** (a station, a landscape): fake signage -> `paintout ... --method smooth`, gravel and
  foliage noise -> `simplify <box>`, a loud sky -> `grade <sky box>`. Refocus only with the landmark as
  the figure, `--figure "<polygon round it>"`, at the defaults. Dappled shade belongs to the place: `unshadow` over it turned a shaded platform flat and pale.
- **A line-art figure, sticker or cut-out on a plain ground**: `refocus` does not apply (there is no background to
  calm; it roughened the figure with grain and specks), nor does `deai` (its grade turned orange hair muddy).
  ```bash
  pixelcanvas tells                     # plain ground: yes ... flat area 3.2% (anime-cel pictures 36-57%) ...
  pixelcanvas cel                       # the figure as flat shapes under its own lines, the ground one colour
  pixelcanvas look 380,60,660,300 --show both
  ```
  `cel` makes the ground exactly one colour (254,254,254 -> 255,255,255) and removes the light fringe at the outline. It rebuilds the airbrushed gradients between the lines and keeps the rest as it is,
  each share in the report: lettering and marks on the ground, pattern (a plaid skirt), candle glow, small marks on
  the face, laces and chains. Inside the figure the flat area rose 3.2% -> 8.9% (an idol) to 11.9% -> 41.0% (a boy
  in uniform); the edge width stayed 1.0-1.7 px.
  `--strength` 0..1 (default 0.35): 0.1 keeps more as pattern, 0.7 gives bigger shapes. The face guess sets where
  shapes are finest; `--focus x,y` moves it, `--keep <box>` adds an area drawn at the finest level. `tells` after
  `cel` says `exactly flat` and ends in `look`.
- **A poster with lettering**: keep every letter out of every op. Refocus with the focal objects (moon, cabin, boat)
  as the figure at the defaults calmed the sky and kept the title; `fx grain --amount 0.3` puts print grain back. `fx vignette` darkens a paper border.
- **A painterly picture** (palette-knife paint, screen-print grain): the brushwork is the hand-made quality.
  Leave `simplify`, `flatten` and `cel` off it. Refocus at the defaults kept the castle, river and the sun readable.

## 4. How to work

- One region, one command at a time. Each pixel command prints `VIEW-SPOT:` close-ups of its 1-2 largest changes,
  with `VIEW-SPOT-REF:` (the original there): open both. `look --show step` shows what the last step changed,
  `look --since 2` all after step 2; `look 100,100,300,300 600,100,800,300`: one VIEW per box.
- `pixelcanvas undo` anything that does not visibly help. The untouched picture is a valid answer for any area.
- Keep faces and the character's signature colours (hair, eyes, costume) out of whole-picture ops (`grade`, `deai`,
  `simplify` without `--keep`, `fx`): box the op round the area it is for.
- `look <box> --show diff` shows everything changed since the original.
- Finish: `pixelcanvas export final.png`, then `pixelcanvas stage done`.
