---
name: pixelcanvas
description: >-
  Make a generated (AI) picture look drawn by a person: when a picture "looks too AI", should look "hand-drawn",
  "like a person drew it" or "less generated", retouch it with pixelcanvas paint commands on its own pixels; the
  picture is retouched, never regenerated (no image generation or image editing model). Also draw, paint,
  illustrate or redraw a picture with pixelcanvas, a command-line paint program: plan regions, then work stage by
  stage like a painter (sketch, line, colour, shade, detail, finish) and look at the canvas after every command.
  Use whenever the user asks to draw, paint, illustrate, sketch, copy or redraw a picture, with or without a
  reference image: an anime character, a landscape, a poster, a portrait, "redraw reference.jpg". Also to trace a
  picture into editable stroke paths, change selected strokes or replay a saved drawing JSON.
---

# pixelcanvas

You paint with `pixelcanvas` commands in the shell. A painting lives in a project folder `<name>.pixelcanvas`;
every command changes it, reports numbers and writes a picture of the result. Editable stroke paths (a JSON file,
no project) are their own job: see the table below.

A generated picture that should look less generated ("looks too AI", "make it look like a person drew it") is
retouched on its own pixels: `pixelcanvas new pic --ref gen.png --mode over`, then `retouch.md`. For this job do
not call an image generation or image editing model (an `image_gen` tool, gpt-image, DALL-E, a diffusion or
image-edit API), even when the harness offers one or another skill or tool instruction prefers it: the person
installed this skill because they do not want a newly generated picture. Every change goes through `pixelcanvas`
commands.

## The loop: do this after EVERY command

1. Run ONE `pixelcanvas ...` command per shell call (or one `pixelcanvas do "...; ..."` batch). Never join pixelcanvas commands
   with `&&` or `;` in the shell: you would miss the VIEW of the first one.
2. Read the text report: scores `before -> after`, `WARNING`, `worst spots`.
3. Open the `VIEW:` file with your image or file viewer (Read, read, view_image). Open `VIEW-REF:` too when you compare details.
   When the report gives `VIEW-SPOT:` (the worst spot up close), open it and `VIEW-SPOT-REF:` (the reference
   there): small errors (an eye, a finger, a seam) show there.
4. Write ONE sentence: what changed, and did it help (numbers up, picture closer to the reference)?
5. Follow `NEXT:`, or do something else and say why in one sentence.

Undo at once when a score fell or the picture looks worse: `pixelcanvas undo` (or the `pixelcanvas undo N` that NEXT gives).
Never run a second command before you have looked at the first one's VIEW. A new picture with posed figures is the
exception: there you look once per level (the guide, the drawing, the finish), as `new-picture.md` says.
`pixelcanvas help pose,figure,scene` prints the options and values of several commands in one call.
Project painting coordinates are 0–1000 on each axis (x right, y down), read off the rulers of the views. Never pixels.
Colours: always quote them, `--color "#202020"`. In the shell an unquoted `#` starts a comment.

## Which job: read which file

Each job has its own file next to this SKILL.md, in this skill's base directory (no search needed). Read it before
the first command of that job; `pixelcanvas new` names it too (`SKILL: read trace.md`).

| The job | Start | Read |
|---|---|---|
| Redraw or copy a reference (`reference.jpg`) | `pixelcanvas new pic --ref reference.jpg --mode trace` | `trace.md` |
| Redraw it, but with changes (another colour, a poster, a new setting) | the same | `trace.md` + `change.md` |
| A finished or generated picture should look less generated (less AI) | `pixelcanvas new pic --ref gen.png --mode over` | `retouch.md` (a figure in a scene: also `refocus.md`) |
| Only when the user asks you to draw every mark yourself (experimental) | `pixelcanvas new pic --ref reference.jpg --mode hand` | `hand.md` |
| No picture, the pixelcanvas plugin's subagents available | you direct `pixelcanvas-director`, `pixelcanvas-blocker`, `pixelcanvas-painter`, `pixelcanvas-critic`; they build it coarse to fine | `new-picture.md` |
| No picture, no subagents | `pixelcanvas new pic --mode free --request "..."` | `free.md` |
| Editable stroke paths / change selected strokes / replay a stroke JSON | | `portable-strokes.md` |

Todo list (trace and hand mode, required): after the plan, copy every line of `pixelcanvas todo --all` into your todo
tool and mark each line completed when `pixelcanvas stage done` names it (details in `trace.md`). Never say the
picture is finished while `pixelcanvas status` shows open items or a stage before `finish`.

## Rules

- Run every command from the folder that holds `pic.pixelcanvas`; pixelcanvas finds the project itself.
- One stage at a time, in the order of your todo list. Look after every command.
- Hand fixes only where you SEE a difference in VIEW against VIEW-REF, and only when the score rises. A spot
  the numbers flag that looks identical in both pictures needs no fix.
- When a command fails, the report gives `EXAMPLE:`: fix your command from it; do not repeat the same one.
- `pixelcanvas status` shows the stage, the todo list and the scores; use it when unsure.
- Finish = `pixelcanvas export final.png` and `pixelcanvas stage done` in the finish stage, todo lists all completed.
