# Refocus: give a finished picture a detail hierarchy

You are here when a finished or generated picture needs a focal hierarchy (detail everywhere, the AI look): over
mode, `pixelcanvas new pic --ref gen.png --mode over`. Follow the loop in SKILL.md after every command.

A generated illustration often has detail everywhere, so the eye does not know where to land. `refocus` keeps full
detail where the story is and repaints the rest with fewer, simpler shapes, the way an illustrator would:
```bash
pixelcanvas new pic --ref gen.png --mode over
pixelcanvas decompose                                   # the picture as brush strokes, lines and a residual
pixelcanvas refocus config.json --mask person.png --show   # preview the focus map: blue = less detail
pixelcanvas refocus config.json --mask person.png       # render it; later runs reuse the stored mask
pixelcanvas refocus --show                              # look, adjust config.json, refocus again (or undo)
pixelcanvas export final.png
```
`person.png` is white on the whole figure (all of the hair to the tips, clothes, shoes) and black elsewhere. With no
mask file, `--figure x0,y0,x1,y1` cuts the figure out of its box. `config.json` holds 0-1000 boxes read off the grid
of the view:
```json
{"faces": [[607, 98, 722, 172]],
 "hot":   [[675, 212, 860, 318]],
 "props": [[830, 185, 1000, 275], [145, 225, 270, 350]],
 "quiet": [[0, 0, 330, 330]],
 "params": {"body": 0.85, "bg_near": 0.6, "bg_far": 0.5, "hot": 0.9}}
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
- The figure is kept at `body` without a box; the background falls from `bg_near` beside the figure to `bg_far`.

What good looks like: low detail removes visual detail without blur (a distant street is still buildings, windows
and trees, as clear shapes); hair keeps the person's priority to the tips; one clear focal zone (the face and what
the character does), a supporting zone, then rest; the figure never looks pasted on (keep the gap moderate: raise
`bg_near` / `bg_far` or lower `body`); text and key props stay readable. Ranges: `body` 0.8-0.95, `prop` 0.8-0.9,
`hot` 0.85-1, `bg_near` 0.5-0.75, `bg_far` 0.4-0.7 (at most `bg_near`). 0.6 keeps most background shapes, 0.5 merges
small ones, 0.42 keeps big silhouettes; a readable mid-ground landmark wants `bg_near` 0.68-0.72.
`--tone 0` keeps the repainted background in its own flat colours; `--tone 12` (the default) matches its colour,
light and glow back to the original.
After a refocus, `pixelcanvas focus <box> --level 1` raises one spot on the same map; `focus clear` returns to the
picture as it was decomposed.
