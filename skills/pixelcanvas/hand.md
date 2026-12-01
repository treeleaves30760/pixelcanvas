# Hand mode (experimental): draw it yourself, with the reference beside you

You are here only when the user asks you to draw every mark yourself: `pixelcanvas new pic --ref reference.jpg
--mode hand`. Follow the loop in SKILL.md after every command.

Every line, fill and shadow is a mark you place; the reference supplies edges, colours and shadow shapes.
No stage command works on the whole picture at once: one part or area at a time. Follow the stage order `pixelcanvas new` prints.

1. Plan. Say what the picture shows: `pixelcanvas plan subject girl --box 250,80,750,1000`. Parts from the numbered
   reference marks: `pixelcanvas plan part hair --of girl --marks 3,4,9`. `pixelcanvas palette from-ref`, then name what
   you use: `pixelcanvas palette name 2 hair 1 skin 3 line`.
2. Sketch. A head or big shape is enough: `pixelcanvas sketch head girl --box 400,120,600,360`.
3. Line. `pixelcanvas line candidates hair` numbers the reference contours you have not drawn yet; `pixelcanvas line take
   1,4,7` inks the ones that belong (up to 10). Any edge yourself, a few points snapped to the reference:
   `pixelcanvas line "420,300 380,420 400,560" --snap ref`. Close leaks: `pixelcanvas line close all`.
4. Flat. `pixelcanvas flat` numbers the areas; `pixelcanvas flat 1,2,3 --color pick` takes the reference's colour in each.
   An area that holds two colours: `pixelcanvas line candidates a7`, take its border, then flat again.
5. Shade. `pixelcanvas shade face --like ref --levels 2` copies the reference's shadow shapes in that part.
6. Detail. `pixelcanvas detail candidates face`, then `pixelcanvas detail take 2,5`.
7. Finish. `pixelcanvas export final.png --stages stages`, then `pixelcanvas stage done`.

Every report shows your scores against the reference and the worst spots; VIEW is your canvas, VIEW-REF the
reference over the same area; sketch and line views are a lightbox. Any colour can be `pick@x,y`.
Read coordinates off a zoomed lightbox view (your canvas over the faint reference): `pixelcanvas look hair --lightbox`.
A `LEAKS` suggestion: look at the spot first, run it only when you see the gap. Small features that `detail take`
drops (pupils, highlights, a mouth): draw them with `shape`, `stroke`, and clean stray ink with
`erase ... --layer line`.
The todo list and the stall rules of `trace.md` and the loop of SKILL.md apply as in trace mode.
