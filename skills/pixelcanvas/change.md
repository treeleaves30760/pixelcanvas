# "Redraw it, but ...": a picture that differs from its reference

You are here when the request asks for a redraw that differs from its reference. The stages still run as in
`trace.md`; follow the loop in SKILL.md after every command.

When the request asks for something the reference does not have (another colour, a poster, a new setting), state
each change after the regions, before `pixelcanvas stage done`; the plan's NEXT asks for it. A plain copy:
`pixelcanvas change none`. Each change edits the target, the picture the stages trace (the original stays as
`orig.png`). After `pixelcanvas stage done` the change stage makes them: follow NEXT until it says `pixelcanvas stage done`, then
trace as usual. `pixelcanvas look --show changes` shows original and target side by side.

Recolour ("with mint-green hair and a dark red top"):
```bash
pixelcanvas change add recolor hair --to "#8fdcb4"
pixelcanvas change add recolor clothes --to "#7b2635"
pixelcanvas stage done
pixelcanvas recolor hair --to "#8fdcb4"            # NEXT gives each command; stray patches:  pixelcanvas region refine hair --by hue
pixelcanvas recolor clothes --to "#7b2635"
```
Poster ("a minimalist poster titled SLOW SUMMER, navy line art on cream, coral accents"):
```bash
pixelcanvas change add canvas --size 900x1200 --place 186,240,814,930 --color "#f3e9d8"
pixelcanvas change add palette map --to "#1d2a44,#f3e9d8" --accent "jacket=#e8644a"
pixelcanvas change add graphic disc 260,295,860,745 --color "#e97a62"
pixelcanvas change add text "SLOW SUMMER" --box 70,40,930,175 --font display --weight black --color "#1d2a44"
pixelcanvas stage done                             # then NEXT: canvas, palette map, graphic; the lettering comes in finish
```
New setting ("in front of a mountain lake at sunset"). Draw the setting first as a free picture in its own folder
(`pixelcanvas new lake --mode free --size 850x1511 --request "a mountain lake at sunset"`, through to `pixelcanvas export`), or
take a picture file, a gradient or one colour:
```bash
pixelcanvas change add cutout figure --regions face,ear,headwrap,hair,collar,cloak
pixelcanvas change add background --from ../lake/lake.pixelcanvas     # or --from sky.png, --gradient "#f2a65a,#5b5f8f", --color "#88aacc"
pixelcanvas change add light                                     # tint and rim light from the background's light
pixelcanvas stage done
pixelcanvas cutout figure --regions face,ear,headwrap,hair,collar,cloak
pixelcanvas background --from ../lake/lake.pixelcanvas
pixelcanvas light
```
The cut-out report names its three weakest edge spots (boxed in VIEW, close up below). Ground left in the figure:
`pixelcanvas region add stick --box <spot box>`, then the cutout command again with `--minus stick`; a part left out:
`--plus <region>`. A figure standing inside the picture gets a contact shadow: `pixelcanvas shadow figure`.
