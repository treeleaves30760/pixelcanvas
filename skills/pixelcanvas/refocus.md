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
 "params": {"body": 0.85, "bg_near": 0.6, "bg_far": 0.5, "hot": 0.9, "prop": 0.85}}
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
  down to `bg_far`; the figure inside stays. Never the landmark that says where we are, signage or lettering.
- The figure is kept at `body` without a box; the background falls from `bg_near` beside the figure to `bg_far`;
  `prop` is the level of the `props` boxes.
- No person (a place, a poster): `"faces": []`, the landmark or focal objects as the figure (`--figure` polygon or a
  mask), the sign or title as `hot`. A station kept its fence at `bg_near` 0.7, `bg_far` 0.55; a poster calmed its
  sky at 0.72 / 0.62.

What good looks like: low detail is fewer, bigger flat shapes with crisp anti-aliased borders, never blur (a distant
street is still buildings, windows and trees, as clear shapes); hair keeps the person's priority to the tips; one
clear focal zone (the face and what the character does), a supporting zone, then rest; the figure never looks pasted
on (keep the gap moderate: raise `bg_near` / `bg_far` or lower `body`); key props stay readable. Lettering (signs,
timetables, titles) keeps full detail by itself, in `quiet` boxes too. Ranges: `body` 0.8-0.95, `prop` 0.8-0.9,
`hot` 0.85-1, `bg_near` 0.5-0.75, `bg_far` 0.4-0.7 (at most `bg_near`). 0.6 keeps most background shapes, 0.5 merges
small ones, 0.42 keeps big silhouettes; a readable mid-ground landmark wants `bg_near` 0.68-0.72.
`--tone 12` (the default) keeps the original's smooth gradients (sky, glow, bloom) inside the repainted background;
`--tone 0` paints them as flat shapes too.
The report measures the lowered area: `smoothly graded area 9% -> 8%, flat 0.0% -> 13%, edge area 65% -> 51%` (a
station at the defaults). A `WARNING: ... became soft gradient` line means it reads as out of focus: undo, then raise
`bg_near` / `bg_far` or `focus <soft area> --level 0.8`.
After a refocus, `pixelcanvas focus <box> --level 1` raises one spot on the same map; `focus clear` returns to the
picture as it was decomposed.
