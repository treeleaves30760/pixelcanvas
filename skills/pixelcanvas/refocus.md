# Refocus: give a finished picture a detail hierarchy

You are here when a finished or generated picture needs a focal hierarchy (detail everywhere, the AI look) and
`retouch.md` sent you: over mode, `pixelcanvas new pic --ref gen.png --mode over`. Follow the loop in SKILL.md after
every command.

A generated illustration often has detail everywhere, so the eye does not know where to land. `refocus` keeps full
detail where the story is and repaints the rest with fewer, simpler shapes, the way an illustrator would:
```bash
pixelcanvas new pic --ref gen.png --mode over
pixelcanvas decompose                                   # the picture as brush strokes, lines and a residual
pixelcanvas refocus config.json --mask person.png --show   # preview; stores the mask
pixelcanvas refocus config.json                         # render it; later runs (and runs after undo) reuse the mask
pixelcanvas show focus                                  # the focus map in grey: white = full detail
pixelcanvas refocus --show                              # adjust config.json, refocus again (or undo)
pixelcanvas export final.png
```
`person.png` is white on the whole figure (all of the hair to the tips, clothes, shoes) and black elsewhere. With no
mask file, `--figure "x,y x,y x,y ..."` takes a polygon round the figure (0-1000, points following the hair
and limbs) as the mask with a soft edge; `--figure x0,y0,x1,y1` cuts the figure out of its box, a rougher blob with a
halo of kept detail. `--show` tints low detail in the colour its report names (picked against the picture's own
colours) and outlines the level borders; `show focus` is the same map in grey. `config.json` holds 0-1000 boxes read
off the grid of the view:
```json
{"faces": [[607, 98, 722, 172]],
 "hot":   [[675, 212, 860, 318]],
 "props": [[830, 185, 1000, 275], [145, 225, 270, 350]],
 "quiet": [[0, 0, 330, 330]],
 "params": {"body": 0.85, "bg_near": 0.75, "bg_far": 0.65, "hot": 0.9, "prop": 0.85}}
```
- `faces`: one tight box per face, forehead to chin, ear to ear. The head zone grows from it, hair included; its core
  keeps the original pixels.
- `hot`: what the eye lands on next to the face: the acting hands, readable story content (a sign; box a text block
  whole). At most 3, each tight and under 10% of the picture. Never the torso or the whole figure: the face stays the
  clearest area.
- `props`: everything else that belongs to the character, kept like the figure: the whole length of a weapon (several
  small boxes along a diagonal), tails, wings, horns, a mount, signature props, big foreground objects. A small box
  lifts only the object inside it, not the background around it (`--cut off`: the whole box).
- `quiet`: repetitive clutter that competes with the face (pipes, foliage, rubble, a crowd behind the head), pushed
  down to `bg_far`; the figure inside stays. Never the landmark that says where we are or real signage. A `quiet`
  box overrides the lettering keeper: boxed over AI gibberish text, the gibberish is lowered with the rest.
- The figure is kept at `body` without a box; the background falls from `bg_near` beside the figure to `bg_far`;
  `prop` is the level of the `props` boxes.
- No person (a place, a poster): `"faces": []`, the landmark or focal objects as the figure (`--figure` polygon or a
  mask), the sign or title as `hot`. A station, a poster and a painted dragon scene stayed readable at the defaults
  (0.75 / 0.65).

What good looks like: low detail is fewer, bigger flat shapes with smooth anti-aliased borders, never blur and never
stair steps (a distant street is still buildings, windows and trees, as clear shapes); hair keeps the person's
priority to the tips; one clear focal zone (the face and what the character does), a supporting zone, then rest; the
figure never looks pasted on (keep the gap moderate: raise `bg_near` / `bg_far` or lower `body`); key props stay
readable. Lettering (signs, timetables, whole titles to their end letters, rows tilted up to about 14 degrees)
keeps full detail by itself; a `quiet` box overrides it. Small, blurred or steeply tilted lettering (a banner in a
photo-like background) is not found: `focus <its box> --level 1` after the render.

What each level looks like (a dragon over a valley, a sword fighter, a classroom, a station, a poster, a neon street):
from 0.82 up the original pixels (a figure at `body` 0.85 is untouched: no shapes on skin or faces); 0.75 mild flat
shapes; 0.65 moderate; 0.55 strong blocks; 0.45 big silhouettes. Ranges: `body` 0.82-0.95, `prop` 0.82-0.9, `hot`
0.85-1, `bg_near` 0.65-0.8, `bg_far` 0.55-0.75 (at most `bg_near`). Lines are kept only where they match the
original, the sun or a lamp (a small bright disc) stays, and shape borders stay as smooth as the original's at any
picture size (682 px included).
`--tone 12` (the default) keeps the original's own pixels where it is a smooth gradient (a clear sky, glow, bloom);
`--tone 0` paints them as flat shapes too. Only on / off shows: a classroom's clear sky changed 4.5% of its pixels,
a textured sky under 0.05%.
The report measures the lowered area (focus < 0.82): `smoothly graded area 11% -> 14%, flat 0% -> 4%, edge area
63% -> 54%` (a station at the defaults). A `WARNING: ... became soft gradient` line means it reads as out of focus;
`WARNING: shape borders became stair-stepped (border roughness 0.032 -> 0.062)` means it reads as posterised (the
old renderer on a classroom at 0.6 / 0.5; the defaults stay at 0.033). For either: undo, then raise `bg_near` /
`bg_far` or `focus <area> --level 0.75`.
After a refocus, `pixelcanvas focus <box> --level 1` gives that spot the original back on the same map, `fx` grain or
paper staying on top; retouches made after decompose are pinned and stay, and the report counts them:
`pixelcanvas restore <box>` puts the original back there too. A later `refocus` run applies those focus edits again
on its new map and says so (`kept 2 earlier focus edits (...)`); `focus clear` drops them and returns to the
picture as it was decomposed.
