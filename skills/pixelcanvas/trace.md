# Trace mode: redraw or copy a reference picture

You are here when you redraw or copy a reference picture (`pixelcanvas new pic --ref reference.jpg --mode trace`).
Follow the loop in SKILL.md after every command; its Rules apply.

Trace mode works on a working canvas 2x to 4x the picture you export (4x for a small picture, set by its size;
`--scale N` on `pixelcanvas new` overrides): the strokes follow the reference and take their colours from it along
the stroke; you plan the regions, order the work, check each command's effect and decide where to refine.
A request that asks for something the reference does not have (another colour, a poster, a new setting): read
`change.md` too, before the plan stage's `pixelcanvas stage done`.

## Start (trace mode)

```bash
pixelcanvas new pic --ref reference.jpg --mode trace   # makes pic.pixelcanvas, guesses the style, shows the numbered marks
```
Then open VIEW (the numbered marks) and VIEW-REF (the reference). Check the style line:
`cel` = anime with dark outlines · `ink` = black-and-white line art, manga · `paint` = painting, brushwork, no
outlines · `photo` = photograph · `poster` = flat shapes and big lettering. Wrong guess: `pixelcanvas style paint`.

## The todo list (required)

1. Plan the regions (next section), then `pixelcanvas stage done`.
2. Run `pixelcanvas todo --all`. Copy EVERY line it prints into your todo tool (TodoWrite / TaskCreate / todowrite),
   in the same order, with the same words. The plan stage is completed; the next line is in progress.
3. Work through the lines in order. When `pixelcanvas stage done` succeeds, its report says which line to mark
   completed: update your todo tool right then.
4. Add a line to both lists when you find extra work: `pixelcanvas todo add "fix the left eye"`.
5. Never say the picture is finished while `pixelcanvas status` shows open items or a stage before `finish`.

## Plan: regions

A region is a named part you will paint as one unit. Make 4-12 of them.

- Give its own region to: the face (focus 3), each eye if large, hands, hair, each piece of clothing, each big
  object, sky, ground, background. Merge tiny bits into the part they belong to.
- Focus 3 = where the viewer looks first (face, eyes, hands, lettering). Focus 2 = the main subject's other parts.
  Focus 1 = the rest. The detail stage refines focus 3 first, then focus 2, each with a close look.
- Pick mark numbers from the marks VIEW: every number inside the part, nothing outside it.

```bash
pixelcanvas region add hair --marks 4,5,9,13
pixelcanvas region add face --wand 500,550 --focus 3     # click inside a part that has no mark of its own
pixelcanvas region add sword --box 600,100,700,800       # a box around one object; the tool fits its outline
pixelcanvas region add coat --marks 11,12 --minus face   # cut another region out
pixelcanvas region rest background                       # everything not yet in a region
```
- A part has no mark of its own (a white face inside a white background mark): use `--wand x,y` inside it.
- `--box` is for an object that stands out from its surroundings. If the note says it kept a small share of the
  box, use `--wand` or `--box ... --no-refine`.
- After each `region add`, open VIEW: every region is tinted. The new one must cover its part and nothing else.
  Wrong? Run the same `region add <name> ...` again with other marks: it replaces the region.
- Batch the regions in one call when you are sure: `pixelcanvas do "region add hair --marks 4,5; region add bow --marks 1,2"`.

## Stages

Each stage paints on its own layer and has a gate the tool measures per region. `pixelcanvas next` always names
the next command. Every stage after sketch works the same way:

1. Run the stage tool on the whole picture: `pixelcanvas ink all` (the tool's best result; never start region by region).
2. Open VIEW and VIEW-REF. Compare.
3. `pixelcanvas stage done`. If the gate names short regions, fix only those (`NEXT:` gives the command), then
   `pixelcanvas stage done` again.

**sketch** - loose construction lines, one per region: this checks your regions.
```bash
pixelcanvas do "sketch face; sketch hair; sketch bow; sketch background"
```
Right: in VIEW the blue lines follow every silhouette over the faded reference. A region drawn in the wrong
place means the region is wrong: fix it with `region add` (same name), then sketch it again.

**line** (cel, ink, poster) - `pixelcanvas ink all`. Right: clean outlines on every edge the reference draws.
Region short of `lines >= 50`: `pixelcanvas ink hair --detail 0.8`. One missing line: draw it by hand (below).
Extra or doubled lines: `pixelcanvas erase 400,300,460,360 --layer line`.

**flat** (cel, ink, poster) - `pixelcanvas flat all`. Right: every area has its colour, no white gaps.
Gap: `pixelcanvas fill 520,640 --color pick`. Wrong colour in one region: `pixelcanvas flat hair --colors 8`.

**shade** (cel) - `pixelcanvas shade all`, then `pixelcanvas smooth all` once when the todo lists it (a soft-shaded reference: it
blends flat and shade, never the detail layer; paint and photo get it in finish). Right: shadows on the same side and with the same softness as the
reference. Too dark or blotchy: `pixelcanvas undo`, then `pixelcanvas shade all --levels 3 --soft 0.5`.
A flat reference gets almost no shapes here: that is right.

**block-in** (paint, photo) - `pixelcanvas paint all` (big strokes, two passes). Right: every area covered with
the right colour masses; no detail yet.

**forms** (paint, photo) - `pixelcanvas paint all` again (medium strokes). Right: light and shadow sides, main
edges in place. Region short: `pixelcanvas paint lake --size 8 --density 1.5`.

**detail** - the picture is painted in detail levels, coarse to fine: 5 block-in, 4 forms, 3 edges, 2 fine
strokes, 1 hairlines. Levels 2 and 1 are streaks: thin strokes whose colour and width follow the reference.
`pixelcanvas detail all` lays level 2 over the whole picture and lists the regions in the order to refine: focus first,
then the largest remaining difference; it first draws each thin line of the reference as one stroke along its
centre and reports how many and the error on those lines. Then every region, in that order (the todo lists them all):
```bash
pixelcanvas detail face --level 1   # hairlines on the face; the report: how far off it was and is now
pixelcanvas look face               # open VIEW and VIEW-REF; does it still differ?
```
Then the dots, once, after every region is at level 1:
```bash
pixelcanvas dot all                 # soft 1.5 px dots on the texture points a stroke cannot carry (glints, specks)
```
The report gives the number of dots, their share of the canvas, the error before and after, and VIEW / VIEW-REF
of the place the dots changed most: open both. The gate wants every region at level 1 and the dots laid. A long
level or dot command stops after about 40 s and says so; `NEXT:` repeats it and it continues where it stopped.
A hand fix that makes a score fall: `pixelcanvas undo`.
`pixelcanvas retouch <region>` is level 0: it copies the reference's pixels where they still differ, and every report
and export prints the share of the canvas copied. Use it only on a small region you name that still differs after
level 1 (an eye, a letter).

**finish** - compare and deliver.
```bash
pixelcanvas look               # whole canvas + reference
pixelcanvas look face          # the last close look at every focus-3 region (the gate asks for it)
pixelcanvas sharpen            # the finishing sharpen of the delivered picture, fitted to the reference
pixelcanvas export final.png   # then: pixelcanvas stage done
```
`pixelcanvas sharpen` reports the share of pixels it changes, the error before and after, and VIEW / VIEW-REF of the
place it changes most: open both; `pixelcanvas sharpen --off` takes it back. Export delivers with it, and every report
and export prints what the picture is made of: levels, share retouched, share dotted, working scale, delivery.
Glow, grain or paper texture in the reference: `pixelcanvas fx grain`. Lettering: `pixelcanvas text "TITLE" --box 100,50,900,150`.

## Hand tools: when a stage tool cannot fix a spot

Use them for anything the stage tools miss: a missing line, a gap, an eye highlight.
```bash
pixelcanvas stroke "480,590 510,585 540,590" --size 3 --color "#202020"     # a line through the points
pixelcanvas stroke "480,590 510,585 540,590" --size 3 --color pick --snap  # reference colour, pulled onto its edge
pixelcanvas fill 520,640 --color pick                                       # bucket fill inside the line art
pixelcanvas shape ellipse 470,440,500,470 --color "#ffffff"                   # an eye highlight
pixelcanvas erase 400,300,460,360 --layer line                              # remove marks in a box
```
Read the points off the rulers of a close view (`pixelcanvas look 450,550,600,650`) and open its VIEW before the fix.
After the fix open VIEW again. Keep it only when the score line (`before -> after`) rose; otherwise `pixelcanvas undo`.

## When numbers stall or a gate will not pass

1. Do the `NEXT:` command; each retry the tool proposes stronger settings.
2. Look at the spot (`pixelcanvas look <box from worst spots>`) and fix it by hand.
3. After 3 tries, if the picture matches the reference there: `pixelcanvas stage done --because "<what you see>"`.
   Give the real reason ("the reference has no lines on the background"), never just "done".
