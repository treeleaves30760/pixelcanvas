# Stroke Decomposition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a generated picture into editable layers that add back up to the original exactly: strokes from
coarse to fine, line art, and a residual. On top of them sit a focus map, which drops fine detail away from the focal
area, and stroke and line edits that an agent drives.

**Architecture:**
- The pure numpy modules (`strokes.py`, `strokes_fit.py`, `strokes_edit.py`) hold the data, fitting, rendering and
  edits.
- `cli_strokes.py` stores the decomposition in the over-mode project (`<proj>/strokes/`). Each command re-renders the
  picture and writes it through `over.bake_step`, which snapshots the stroke files, so undo, look and export keep
  working.
- Pixel repairs made after `decompose` become *pins*: exact pixels composited over the render.

**Tech Stack:** Python 3.9+, numpy, scipy, OpenCV (cv2), scikit-image, pytest. GIN (Qwen3.8 via `alc`) is the agent
in Task 7. torch on bark is used only in the optional Task 8, as an outside script.

**Spec:** `docs/superpowers/specs/2026-11-25-stroke-decompose-design.md`

## Global Constraints
- Reconstruction: with focus 1 everywhere and no edits, the exported picture equals the original. Max abs difference
  per channel is at most 1/255 after uint8 rounding.
- pixelcanvas dependencies stay numpy, Pillow, opencv-python-headless, scikit-image, scipy. No torch, no network, no
  ML models in `pixelcanvas/`.
- Pictures are 1536x1024, 1024x1536 or 1024x1024. `decompose` takes at most 5 min on this machine's CPU; a
  full-picture render takes at most 30 s.
- Coordinates the agent sees are 0-1000 (`coords.py`); layers are float32 RGBA, straight alpha, sRGB 0..1.
- Every command prints a report with a `VIEW:` picture and ends in one `NEXT:` line; a failed command prints an
  `EXAMPLE:`.
- English only in code, comments and output.
- Branch `gr/strokes`, worktree `D:/Github/pixelcanvas-programs/wt/gr-strokes`. Commit after every task, with the
  message ending in `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. No push.
- Windows: run Bash in the foreground with a timeout; no `&`, no background shells.
- Python: `D:/Github/pixelcanvas-programs/plugin-lab/.venv/Scripts/python.exe`, with `PYTHONPATH=<worktree>`.
- Tests: `python -m pytest tests -q -n auto` must stay green (1055 tests at the start).

## Review Focus
1. Portrait 1024x1536 pictures. Decompose, focus and edits work with W < H (the test uses a 96x144 picture).
   Owned by Task 1.
2. A picture with no line art and big flat areas. `decompose` finds 0 lines, still reconstructs exactly, and level 0
   covers every pixel, so focus 0 never shows holes. Owned by Tasks 1 and 2.
3. `undo` after `decompose`, `focus`, a stroke edit, and a `paintout` made after decompose. Each restores the picture
   *and* the files under `strokes/`. Owned by Task 4.
4. `decompose` run again after edits. It decomposes the current visible picture (pins included), replaces the old
   stroke data, clears pins and says so. Owned by Task 4.
5. A focus region that touches the picture border, and `focus all --level 0`. No NaN, the picture stays opaque, and
   lines stay crisp (not blurred). Owned by Task 3.

---

### Task 1: Data model, rendering and exact reconstruction (`strokes.py`)

**Files:**
- Create: `pixelcanvas/strokes.py`
- Test: `tests/test_strokes.py`

**Interfaces:**
- Produces:
  - `@dataclass Strokes`: packed arrays
    - `level: int16[n]`, `radius: float32[n]` (px), `rgb: float32[n,3]` (0..1), `alpha: float32[n]`;
    - `start: int32[n]` (offset into `pts`) and `count: int32[n]`;
    - `pts: float32[m,2]` (x, y px).
    - `Strokes.empty()`, `Strokes.concat(a, b)`, `Strokes.take(idx)`, `len()`.
  - `@dataclass Lines`: same packing. Fields: `width: float32[m]` (per point, px), `rgb: float32[n,3]`,
    `alpha: float32[n]`, `start`, `count`, `pts`. Also `Lines.empty()`.
  - `@dataclass Decomp`: `W:int, H:int, n_levels:int, strokes:Strokes, lines:Lines, residual: float16[H,W,3]`.
  - `render_strokes(s: Strokes, W, H, level_w: Optional[float32[L,H,W]] = None, base=None) -> float32[H,W,3]`.
    - Paints strokes in array order (fit order is coarse to fine) with anti-aliased round-capped paths.
    - The effective alpha at a pixel is `alpha * coverage * level_w[level]`. `None` means all weights are 1.
  - `render_lines(l: Lines, W, H, width_mul: Optional[float32[H,W]] = None, alpha_mul=None) -> (rgb float32[H,W,3],
    a float32[H,W])`.
    - Anti-aliased variable-width polylines, sampled per point.
    - Width multipliers are read at each point's position, so lines get thinner, never blurred.
  - `compose(base_rgb, line_rgb, line_a) -> float32[H,W,3]`.
  - `make_residual(original_u8, strokes_rgb_with_lines) -> float16[H,W,3]`.
  - `reconstruct(d: Decomp) -> uint8[H,W,3]`: focus 1, no pins.
  - `save(d, folder: Path)` / `load(folder) -> Decomp`.
    - Files: `strokes.npz` (strokes and lines arrays plus W, H, n_levels) and `residual.npy` (float16).

- [ ] **Step 1: Write failing tests** in `tests/test_strokes.py`:
  - `test_roundtrip_save_load`: save then load gives equal arrays.
  - `test_reconstruct_exact`: on a synthetic 120x80 picture, using hand-made strokes and a line plus
    `make_residual`, `np.abs(reconstruct(d).astype(int) - img).max() <= 1`.
  - `test_reconstruct_portrait`: the same on 96x144.
  - `test_level_weight_zero_hides_fine`: with `level_w[1] = 0`, the level-1 strokes leave no trace (equal to a render
    without them).
  - `test_line_width_mul_keeps_edges_sharp`: with `width_mul=0.5`, the line's half-maximum width halves (within
    1 px), and its edge transition still spans at most 2 px.
- [ ] **Step 2:** Run `python -m pytest tests/test_strokes.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement `pixelcanvas/strokes.py`.
  - Rasterise each stroke only inside its bbox: `cv2.polylines` / `cv2.circle` with `LINE_AA` at 4x subpixel
    `shift`, giving a coverage crop.
  - Do the line rendering the same way, segment by segment, at the mean width of the segment's end points.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Commit `feat(strokes): stroke/line/residual model with exact reconstruction`.

### Task 2: Fitting (`strokes_fit.py`)

**Files:**
- Create: `pixelcanvas/strokes_fit.py`
- Test: `tests/test_strokes_fit.py`

**Interfaces:**
- Consumes: Task 1 (`Strokes`, `Lines`, `Decomp`, `render_*`, `make_residual`); `trace.line_map`,
  `trace.skeleton_polylines`, `trace.orientation_field`.
- Produces:
  - `fit_lines(img_u8) -> (Lines, line_mask bool[H,W])`.
    - Uses `trace.line_map` and `skeleton_polylines` with their width per point.
    - The colour is the median picture colour under the line.
  - `remove_lines(img_u8, line_mask) -> uint8[H,W,3]`: `cv2.inpaint` (Telea), with the mask dilated 1 px.
  - `fit_strokes(img_u8, radii=(32,16,8,4,2), err=(0,10,8,6,5), max_len=8, seed=0) -> Strokes`.
    - Hertzmann layered painting. For each level k with radius r:
      - the target is the image Gaussian-blurred with sigma 0.5·r;
      - grid step r; at each grid cell where the Lab ΔE between the current canvas and the target, averaged over
        the cell, exceeds `err[k]` (level 0 has err 0, so it covers everything), start a stroke at the cell's
        worst pixel;
      - the stroke is a curved path that follows the direction perpendicular to the gradient
        (`orientation_field`) for up to `max_len` steps of length r;
      - the stroke stops when the target colour along the path deviates from the stroke colour by ΔE > `err[k]`;
      - grid cells are visited in seeded random order.
    - Colour = target colour at the start; alpha 1 at level 0, 0.9 at finer levels.
  - `decompose(img_u8, n_levels=5, seed=0) -> (Decomp, stats: dict)`.
    - Order: lines → remove → strokes → residual = img − compose(strokes, lines).
    - `stats` holds: `n_strokes_per_level`, `n_lines`, `psnr_strokes_lines` (dB, the render without residual
      against the original), and `seconds`.

- [ ] **Step 1: Write failing tests.**
  - `test_decompose_exact`: a synthetic 160x120 picture (gradient sky, flat block, dark 2 px outline, noise
    texture): reconstruct matches within 1.
  - `test_level0_covers_all`: render level 0 alone; its coverage is ≥ 0.999 at every pixel.
  - `test_flat_no_lines`: a flat-colour picture gives 0 lines and an exact reconstruction.
  - `test_lines_found`: the outline gives ≥ 1 line whose points lie within 2 px of the drawn outline.
  - `test_deterministic`: the same seed gives identical arrays.
  - `test_psnr_reasonable`: on the synthetic picture, `psnr_strokes_lines >= 24`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3:** Implement as specified. Vectorise the per-level error map; Python loops over strokes are fine.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:** Real-picture check (not a test). Run `decompose` on
  `D:/Github/pixelcanvas-programs/output/2026-11-24-genrefine/gen/rooftop.png`. Print the stats and time it (must be
  ≤ 5 min).
  - Save `render-L0.png`, `render-L0-2.png` and `render-all-nores.png` (all levels and lines, no residual) to
    `D:/Github/pixelcanvas-programs/output/2026-11-25-strokes/m1/`.
  - Look at them: coarse levels must read as painted strokes, not blur.
  - If `psnr_strokes_lines < 27 dB` on rooftop, tune `err` / `max_len` / the radii first, and record the final
    values in the module docstring.
- [ ] **Step 6:** Commit `feat(strokes): line extraction and coarse-to-fine stroke fit`.

### Task 3: Focus map and defocus rendering

**Files:**
- Modify: `pixelcanvas/strokes.py`
- Test: `tests/test_strokes.py`

**Interfaces:**
- Produces:
  - `level_weights(focus: float32[H,W], n_levels, keep=1) -> float32[L,H,W]`.
    - Levels `< keep` have weight 1.
    - Level k ≥ keep has weight `clip((focus - t_k) / 0.25, 0, 1)` with `t_k = (k - keep) / (n_levels - keep)`.
      So focus 1 keeps all levels, and focus 0 keeps only level 0.
  - `render(d: Decomp, focus: Optional[float32[H,W]] = None, pins: Optional[(rgb float32[H,W,3],
    a float32[H,W])] = None) -> float32[H,W,3]`. Steps in order:
    1. strokes with `level_weights`;
    2. plus `residual * focus**1.5`;
    3. clip;
    4. lines with `width_mul = 0.6 + 0.4·focus` and `alpha_mul = 0.5 + 0.5·focus`;
    5. pins over the top.
  - `focus=None` means 1 everywhere, which gives exactly `reconstruct`.

- [ ] **Step 1: Write failing tests.**
  - `test_focus_one_is_original`.
  - `test_focus_zero_opaque_no_nan`, with focus 0 everywhere: no NaN, values in 0..1.
  - `test_focus_border_region`: the focus box touches the edge, with no error.
  - `test_defocus_lowers_highfreq`: on the noise-texture area at focus 0, the Laplacian energy is < 30% of the
    original's, and at focus 1 it is unchanged (within 1%).
  - `test_defocus_not_blur`: at focus 0 the flat block's edge is still a step of ≤ 3 px. A Gaussian blur of sigma 4
    would spread it to more than 8 px.
  - `test_pins_override`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(strokes): focus map and defocus rendering`.

### Task 4: Project integration and commands `decompose`, `focus`, `show`

**Files:**
- Create: `pixelcanvas/cli_strokes.py`
- Modify:
  - `pixelcanvas/over.py`: `bake_step` gains `snapshot: Tuple[str, ...] = ()` (extra project files to snapshot)
    and `on_write: Optional[Callable[[np.ndarray, np.ndarray], None]] = None`. The callback is called inside the
    step with `(out, changed_mask)` before the layer is written.
  - `pixelcanvas/cli.py`: install `cli_strokes` the way `cli_deai` is installed (around line 3458).
- Test: `tests/test_cli_strokes.py`, with fixture and style as in `tests/test_over.py`.

**Interfaces:**
- Consumes: Tasks 1-3; `over.bake_step`, `over._area`, `coords`.
- Produces:
  - Project files under `<proj>/strokes/`:
    - `strokes.npz` and `residual.npy` (Task 1);
    - `focus.npy` (float16 [H,W], absent means 1);
    - `pins.npz` (rgb float16, a float16; absent means none).
  - Helpers:
    - `has_decomp(p) -> bool`;
    - `load_state(p) -> (Decomp, focus, pins)`;
    - `FILES: Tuple[str,...]` (the four relative paths, for snapshots);
    - `rerender(ctx, label, region, mutate: Callable[[Decomp, focus, pins], (Decomp, focus, pins)], extra_lines)`.
      It applies `mutate`, renders, and bakes through `bake_step` with `snapshot=FILES` and an `on_write` that saves
      the new state. Tasks 5 and 7 use this.
  - Pins: `over.bake_step` calls `cli_strokes.pin_after_bake(p, out, w)` when `has_decomp(p)` and the caller is not
    `rerender`. The pin rgb becomes `out` where the feathered change weight w > 0, and the pin alpha becomes
    `max(old, w)`. So a paintout after decompose survives later renders.
  - Commands:
    - `decompose [--levels 5] [--seed 0]`. It decomposes the current visible picture and replaces earlier data and
      pins; when it replaces something, the report says so. The report shows the stats (strokes per level, lines,
      strokes+lines PSNR, seconds). `VIEW` is the strokes+lines render without residual.
    - `focus <area|all> --level 0..1 [--feather px]`. It sets focus inside the area: the feathered weight w gives
      `focus = focus·(1−w) + level·w`, with `--feather` defaulting to `over.auto_feather`. `focus clear` resets it.
      The report states the share of the picture below 0.5.
    - `show strokes|level <k>|residual|lines|focus|pins [area]`. It only writes a VIEW image (residual is amplified
      ×4 around grey, focus as greyscale); no step.
  - Usage examples in `USAGE`; `HELP_LINE`, the way `cli_deai` does it.

- [ ] **Step 1: Write failing tests** (on a 120x80 synthetic picture in an over project):
  - `test_decompose_then_export_equals_original`;
  - `test_focus_changes_only_outside_kept_area`: `focus all --level 0` then `focus 300,200,700,800 --level 1`; the
    pixels well inside the box equal the original within 1;
  - `test_undo_restores_strokes_files`: after `decompose`, `focus` and `undo`, `focus.npy` is gone (or equal to the
    earlier one) and the picture matches;
  - `test_paintout_after_decompose_survives_focus`: paintout a box, then `focus all --level 0.2`; the painted-out
    box still equals the paintout result;
  - `test_redecompose_clears_pins` (the report mentions it);
  - `test_show_writes_view`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new tests, then the full suite with `-n auto`. Expected: all pass.
- [ ] **Step 5:** Commit `feat(strokes): decompose / focus / show commands in over mode`.

### Task 5 (gate M2): hand-focus experiment on 4 pictures

**Files:**
- Create: `work/genrefine/strokes_m2.py` (the coordinator's script, in the main checkout
  `D:/Github/pixelcanvas-programs/work/genrefine/`).
- Output: `D:/Github/pixelcanvas-programs/output/2026-11-25-strokes/m2/`.

- [ ] **Step 1:** Script steps:
  1. For each of rooftop, classroom, portrait and studio in `gen/`, create an over project and run `decompose`.
  2. Set focus: `focus all --level 0.15`, then `focus <focal box> --level 1` (feather 40 px) on the boxes in
     `m2/focus.json`. The coordinator writes that file by eye: the face plus upper body, or the main subject.
  3. Export `<name>.png`.
  4. Write `pairs.json` of the form `[{label, a: gen/<name>.png, b: m2/<name>.png}]` and `jobs.json`.
- [ ] **Step 2:** Run it. Look at each output next to the original. Non-focal areas must look painted, not blurred.
- [ ] **Step 3: Judge.**
  - `python D:/Github/pixelcanvas-programs/work/judge/judge_pair.py --pairs m2/pairs.json --out-dir m2/pair`
  - `judge_aitell.py --jobs m2/jobs.json --out-dir m2/aitell`
- [ ] **Step 4: Gate.** If pairwise AI-look > 0 and quality ≥ 0 over 16 runs, go to Task 6.
  - Else, if Task 2's PSNR was < 27 dB, the strokes explain too little and defocus is mostly a fade: do Task 8 first.
  - Else stop and report to the user.

### Task 6: Stroke and line edits (`strokes_edit.py` + commands)

**Files:**
- Create: `pixelcanvas/strokes_edit.py`
- Modify: `pixelcanvas/cli_strokes.py`
- Test: `tests/test_strokes_edit.py`, plus additions to `tests/test_cli_strokes.py`

**Interfaces:**
- Consumes: Task 1 types; `cli_strokes.rerender`.
- Produces (pure functions; each returns a new `Decomp`):
  - `select(d, mask, levels=None, like_rgb=None, tol=12.0) -> bool[n]`: a stroke is selected when its first point is
    in the mask, optionally limited to some levels, optionally to colours within ΔE `tol` of `like_rgb`.
  - `split_residual(R, sigma=4.0) -> (low, high)`.
  - `recolor(d, sel, region_w, dh=0., ds=1., dl=0.) -> Decomp`: a shift in LCh. The residual inside `region_w`
    keeps `high` and drops `low`.
  - `flatten(d, sel, region_w, tones=3) -> Decomp`: k-means in Lab over the selected strokes' colours; each stroke
    takes its centre; the residual is dropped by `region_w`.
  - `merge(d, sel, region_w, keep_levels) -> Decomp`: removes selected strokes with level ≥ `keep_levels`; the
    residual is dropped by `region_w`.
  - `add(d, pts_px, radius, rgb, level) -> Decomp`: appends at the end (on top).
  - `edit_lines(d, mask, width_mul=1., alpha_mul=1., rgb=None) -> Decomp`.
  - Commands:
    - `strokes <area|all> [--like x,y] [--tol dE] [--levels a-b] --recolor dh,ds,dl | --flatten [--tones n] | --merge <keep_levels>`
    - `addstroke "x,y x,y ..." --width <units> --color pick@x,y|#rrggbb [--level 4]`
    - `lines <area|all> [--weight k] [--fade a] [--color ...]`
    - All go through `rerender`.

- [ ] **Step 1: Write failing tests.**
  - `test_recolor_only_region`: pixels outside the region with its feather are unchanged.
  - `test_flatten_reduces_colours`: the number of distinct stroke colours in the region is ≤ tones.
  - `test_merge_removes_fine`.
  - `test_add_on_top`.
  - `test_lines_fade`.
  - `test_like_selects_colour_group`.
  - CLI: `test_strokes_recolor_undo`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new tests and the full suite. Expected: pass.
- [ ] **Step 5:** Commit `feat(strokes): stroke and line edit commands`.

### Task 7 (final measurement): GIN agent loop

**Files:**
- Create: `work/genrefine/STROKES-AGENT.md` (the brief) and `work/genrefine/run_gin.py`.
- Output: `D:/Github/pixelcanvas-programs/output/2026-11-25-strokes/gin/<name>/`.

- [ ] **Step 1: Write the brief.** At most 1 page:
  - the focal-hierarchy rule, in the user's words;
  - the commands from Tasks 4 and 6 with one example each;
  - the workflow: look → decide on 1 focal area (at most 2) → `focus all --level 0.1–0.3` → focus the focal
    area → per-region stroke edits (calm the background palette, flatten the sky, fade background lines) → add
    strokes only at the focus → `export`;
  - a budget of at most 25 commands.
- [ ] **Step 2: Runner.** `run_gin.py <name>`:
  1. Make the work folder and copy the base picture.
  2. Run `alc -p gin-qwen38 opencode run "<brief + picture name>"` in it, in the foreground, with a 60 min timeout.
     Run only one session at a time.
  3. Check that `/health` on 127.0.0.1:8081 is OK first, and say if it is not.
  4. Save the transcript to `gin/<name>/session.log`.
- [ ] **Step 3:** Smoke test on rooftop. Read the log, then fix the brief or the command errors it hits. Allow at
  most 2 revisions.
- [ ] **Step 4:** Run on all 4 pictures, then judge exactly as in Task 5. Report the GIN result next to the M2
  hand-focus result.

### Task 8 (only if the Task 5 gate sends here): GPU stroke refinement on bark

**Files:**
- Create: `work/genrefine/bark_refine.py`. It is outside `pixelcanvas/` and uses torch.

**Interfaces:**
- Input: a `strokes.npz` and the original PNG.
- Output: a `strokes.npz` in the same format, with optimised `rgb`, `pts` and `radius`. Level and count do not change.
- Method: a differentiable soft-disc rendering of each stroke, as sampled points along its path, with an L2 plus
  Lab loss at full resolution, Adam for 500 steps.
- Remote: `ssh bark` (in the login shell `uv` is on PATH). Copy files with scp. Keep jobs resumable.

- [ ] **Step 1:** Implement it. Refine rooftop and check that `psnr_strokes_lines` rises by ≥ 2 dB.
- [ ] **Step 2:** Re-run Task 5 with the refined strokes (`decompose` gains `--strokes <npz>` to load
  externally refined strokes; the residual is recomputed). Test that loading keeps the reconstruction exact.
- [ ] **Step 3:** Commit.
