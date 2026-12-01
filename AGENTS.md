# AGENTS.md: pixelcanvas for AI coding assistants

pixelcanvas is a command-line paint program you drive. You plan the regions of a picture, then paint it stage by stage
like a painter (sketch, line, flat colour, shade, detail, finish) and look at the canvas after every command. Use
it whenever the user asks to draw, paint, illustrate, sketch, copy or redraw a picture, with or without a reference
image.

**Read [`skills/pixelcanvas/SKILL.md`](skills/pixelcanvas/SKILL.md) before drawing.** It holds the loop, the rules and a table that
names the one file beside it to read for each job: `trace.md` (the todo list, every stage, the hand tools), `change.md`
("Redraw it, but ..."), `refocus.md`, `hand.md`, `free.md` and `new-picture.md`.

## Install

```bash
pip install pixelcanvas            # the pixelcanvas command
pixelcanvas install-skill                # Claude Code: ~/.claude/skills/pixelcanvas
pixelcanvas install-skill --opencode     # opencode: ~/.config/opencode/skills/pixelcanvas
pixelcanvas install-skill --to DIR       # any other skills folder (DIR/pixelcanvas)
```

Tools without skill support: put `skills/pixelcanvas/SKILL.md` in their rules or system prompt, with the mode file the
job needs (`trace.md` for a redraw).

## The loop

1. Run ONE `pixelcanvas ...` command per shell call (or one `pixelcanvas do "...; ..."` batch).
2. Read the report: scores `before -> after`, `WARNING`, worst spots.
3. Open the `VIEW:` file with your file-read tool; open `VIEW-REF:` too when you compare.
4. Say in one sentence what changed and whether it helped.
5. Follow `NEXT:`, or `pixelcanvas undo` when a score fell or the picture looks worse.

Coordinates are 0-1000 on each axis, read off the rulers of the views. Quote colours: `--color "#202020"`.

## Portable line paths

For an editable line drawing in standalone JSON, see [`skills/pixelcanvas/portable-strokes.md`](skills/pixelcanvas/portable-strokes.md). Use `pixelcanvas strokes trace|list|pick|split|edit|render` directly. `list --json` gives the IDs; `--preview` on a list pins them on the drawing. For a point on a visible centerline instead of a path anchor, use `pick --near X,Y --radius PX --json`, inspect the candidates and use an interior `at` with `split` when only part of that path should change. To export original Stroke/Streak geometry from one applied painting step, use `strokes from-step pic.pixelcanvas --step N --geometry-only --out paths.json`; keep output and preview outside the project. These commands never modify the source project.

## Start

```bash
pixelcanvas new pic --ref reference.jpg --mode trace                       # redraw a picture
pixelcanvas new pic --mode free --size 1000x1400 --request "..."         # no reference: then do @steps.txt
pixelcanvas help                                                           # every command
pixelcanvas next                                                           # the next command, always
```

A redraw whose request asks for changes ("with mint-green hair", "as a poster", "in front of a lake") starts with the
request, `pixelcanvas new pic --ref reference.jpg --mode trace --request "..."`. After the regions, state each change and
close the plan; the change stage makes them, and the stages that follow trace the changed picture:

```bash
pixelcanvas change add recolor hair --to "#8fdcb4"       # or: change add canvas | palette map | graphic | cutout | background | light | text
pixelcanvas stage done
pixelcanvas recolor hair --to "#8fdcb4"                  # `pixelcanvas next` names each command
```

A new picture of people in a place: `steps.txt` holds `camera`, `scene <kit>` and one `figure <who> --pose ... --wear
... --hair ... --face ...` line per figure; then `pixelcanvas do @steps.txt`, `render`,
`do "draw all; flat auto; shade all"`, `polish`, `export final.png`, `stage done`. `skills/pixelcanvas/free.md`
and `skills/pixelcanvas/new-picture.md` have the syntax; `pixelcanvas help pose,figure,scene` prints it.

Finish = `pixelcanvas export final.png` and `pixelcanvas stage done` in the finish stage, with every todo line completed.

## In this repository

The code is `pixelcanvas/`, the tests `tests/` (`python -m pytest tests -q`). See
[CLAUDE.md](CLAUDE.md) for the project map and the release steps. The ComfyUI and CodefyUI nodes live in
[ComfyUI-PixelCanvas](https://github.com/treeleaves30760/ComfyUI-PixelCanvas) and
[codefyui-pixelcanvas](https://github.com/treeleaves30760/codefyui-pixelcanvas).
