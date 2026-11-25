# Stroke decomposition: turn a generated picture into editable strokes, then give it a focal hierarchy

Date: 2026-11-25. Status: design for approval.

## Intent and why
The user's pipeline, in their words: Codex makes a good-looking base picture with GPT-Image (it has an "AI flavour");
pixelcanvas turns that picture, coarse to fine like a Fourier decomposition, into thousands of points that can be
edited; then an agent uses pixelcanvas to edit those points locally, or to change the whole picture's style
consistently.

The most important edit is the **focal hierarchy**. AI pictures are detailed everywhere, so a viewer does not know
where to look. A skilled illustrator decides what the point of the picture is, puts a lot of detail there and fills
the rest with low-frequency content. The user is firm that an agent drawing a whole picture from scratch is too hard
(our earlier from-scratch pictures read like a beginner's: odd stroke counts, odd composition).

What we measured so far (output/2026-11-24-genrefine/README.md) supports this:
- Patching individual "AI tells" with procedural ops lost every pairwise test: the original won 14 of 15 runs, with 1 tie.
- The crude whole-background `simplify --keep --focus` was one of the few ops that raised the AI-look score
  (codex about +0.7).
- Every losing op changed pixels it should not have changed.

## Goals
1. **Decompose.** One command turns a picture into three layers that add back up to the original exactly (max error
   at most 1/255 per channel):
   - **line layer**: the line art as polylines, with width and colour per point;
   - **stroke layer**: brush strokes in about 5 levels, coarse to fine; each stroke has a level, a curved path,
     width, colour and opacity;
   - **residual layer**: original minus the rendered strokes and lines (float16), so whatever is left untouched
     stays identical.
2. **Focus map and detail budget.** The agent marks where the detail goes. Rendering keeps everything at full
   focus. Away from the focus:
   - fine stroke levels drop out, so the coarser strokes underneath show (painted, not blurred);
   - the residual fades out;
   - lines get thinner and lighter but stay crisp.
3. **Stroke edits**, local or global:
   - merge, flatten or recolour strokes in a region or colour group (e.g. calm an over-saturated sky consistently);
   - add strokes in focus areas (colours picked from the picture);
   - thin, fade or reweight lines;
   - see each layer on its own (strokes per level, residual, focus, lines).
4. **Agent loop with the lab model.** GIN (Qwen3.8-Flash-Next, lab endpoint, sees images) drives the commands on one
   picture per session, from a short brief. Opus only coordinates and judges.
5. **Measured result.**
   - Pictures: the 4 pictures used before (rooftop, classroom, portrait, studio from `gen/`).
   - Judges: pairwise "which reads more human-made" and "which is better", with codex and Gemini, each in both
     orders, plus ai_look.
   - Success: pairwise AI-look total > 0 and quality total >= 0 over the 16 runs, and the user agrees by eye.

## Non-goals
- Drawing pictures from scratch.
- Fixing anatomy or structure errors (fused fingers, broken fences). GPT-Image local redraw stays the route for that
  (`localedit/` showed it is seamless); this project may call it later but does not build it.
- Photorealism. Learned models inside pixelcanvas itself.

## Anti-goals (failure even if it "works")
- Unedited regions change.
- The non-focal areas look blurred, smeared or airbrushed (a filter look) instead of painted with fewer, bigger strokes.
- Line art goes soft or breaks.
- Pairwise quality drops (the rubric already rates these pictures about 9).

## Constraints
- Windows main machine.
- pixelcanvas stays numpy/scipy/OpenCV/scikit-image. A torch optimiser for refining the stroke fit is allowed as an
  optional script run on bark (RTX 5090; the user has handed it over for now, but keep jobs resumable). It is not a
  learned model and is not a pixelcanvas dependency.
- Work on a new branch `gr/strokes` from `gr/main` in its own worktree; no push; main/iter untouched.
- Lab model slots are shared (GIN: 2 slots): one GIN session at a time, closed when done.
- Pictures are 1536x1024 (or 1024x1536 / 1024x1024).

## Approaches considered (user picked 3)
1. **Coarse-to-fine stroke fit only.** CPU, minutes per picture, painterly when simplified. But fine detail (lashes,
   hair strands, line art) is not reproduced well, so even untouched areas lose quality.
2. **Differentiable 2D Gaussian fit (GaussianImage-style) on GPU.** High fidelity. But simplified areas turn into soft
   airbrush blobs, which is the AI look we are removing, and it depends on bark.
3. **Strokes + residual + line layer (chosen).** The residual guarantees untouched areas stay exact; the separate line
   layer keeps line art crisp at any detail level; dropping fine strokes in non-focal areas gives a painted look.
   Costs: line extraction and more pieces.

## How it is built (decided)
- **Project form.** It lives in an `over`-mode project (`new pic --ref gen.png --mode over`). `decompose` stores the
  layers in the project; editing commands change the stroke/line data, and the picture is re-rendered from it and
  written through the existing `paint` mechanism (`bake_step`), so undo, look, export and `--show diff` keep working.
- **Line layer.** Built from the existing `trace.line_map` and `skeleton_polylines`. Lines are removed from the image
  (inpainted) before strokes are fitted, so strokes do not smear them.
- **Stroke layer.** Fitted greedily, Hertzmann-style, coarse to fine:
  - brush radii are roughly 32, 16, 8, 4, 2 px at 1536 wide;
  - stroke paths follow the image's orientation field (`trace.orientation_field`);
  - each level paints where the error against the target, blurred at that level's scale, exceeds a threshold;
  - an optional bark/torch pass refines stroke colours and positions if the CPU fit leaves too much in the residual.
- **Defocus rendering.** Per pixel, focus F in 0..1, smooth:
  - stroke level k is kept with a weight that falls off as F drops;
  - residual times F;
  - line width times (0.6 + 0.4·F), with line opacity falling off similarly;
  - default F is 1 everywhere, so the first render is the original.
- **Agent.** GIN runs through `alc -p gin-qwen38 opencode run "<brief>"` (or `claude -- -p`) in the project folder,
  reads render images, and runs pixelcanvas commands. The brief lives in `work/genrefine/` and teaches the
  focal-hierarchy rule plus the command list.
- **Order of work, each step checked before the next.**
  - **M1:** decompose + exact reconstruction + layer views.
  - **M2:** focus map + defocus render, judged with a hand-set focus on the 4 pictures. This is the first verdict on
    the representation.
  - **M3:** stroke/line edit commands + the GIN agent loop, judged the same way.
  - **M4 (only if needed):** the bark refinement pass.

## Calls made after the builder check (proposals; the user can overturn them)
- **Source of truth.** After `decompose`, the stroke and line data plus the residual are the picture. The picture
  shown is `render(strokes, lines, focus) + residual`.
  - A pixel command (paintout, clone, nudge, ...) still works. Its result is folded back by recomputing the
    residual inside that command's region: residual = new picture − render. So the repair survives later renders.
  - Undo restores the layer data and the pixels together (they are saved as one history step).
- **Residual under stroke edits.** The residual is split into a high-pass part (texture, finer than the stroke's
  level) and a low-pass part.
  - Recolour keeps the high-pass part, so the texture follows the new colour, and drops the low-pass part.
  - Flatten and merge drop both, faded over the region's feather.
  - Added strokes sit on top of the residual.
  - The goal is that an edit is visible and has no hard edge.
- **Focus map.** A persistent map stored in the project, painted with the existing region selectors (box, polygon,
  wand, marks) plus `--feather` and a level from 0 to 1, with undo.
  - Default 1 everywhere.
  - Stroke edits combine with it; they do not replace it.
- **Gates.**
  - **M2** is judged on renders with a focus I set by hand (the figure, or the judges' `keep`), using the same rule:
    pairwise AI-look > 0 and quality >= 0 over 16 runs. Pass: go to M3.
  - If M2 fails, I look at why. If the strokes reconstruct poorly (too much in the residual, so defocus is mostly a
    fade), go to M4. If the defocused look itself loses, I stop and report to the user before going on.
  - The **final measurement** is on GIN's outputs, alongside the M2 hand-focus result, so the representation and the
    agent are judged separately.
- **Shipping.** Experimental on `gr/strokes` with the brief in `work/genrefine/` until M3 passes. Then the commands
  get help text, a SKILL.md section, a README picture and the over-mode parity, as a separate step.

## Left to the builder
- Exact thresholds, stroke counts per level and the stroke shape/texture model (flat cel-like dab vs. tapered brush);
  pick what reconstructs well and looks painted when isolated.
- Storage format for strokes and lines inside the project (compact, versionable).
- Exact command names and flags, kept in pixelcanvas style (`<cmd> <box|region> --flag`), with `help` text.
- Tests: reconstruction exactness, determinism, focus=1 renders the original, and each edit only touches its region.
