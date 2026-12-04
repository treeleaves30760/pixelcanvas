# Changelog

## Unreleased

- `cel --ground` keeps soft effects drawn on the plain ground (a glow ring, a drop shadow, haze) and white that
  belongs to the drawing (a letter's outline, a die-cut sticker border) as their own pixels, and reports the share
  kept; fine marks on the ground stay; the face guess says `finest at ... unsure` when it finds no eye pair (then
  `--fine <face box>`); from `--strength 0.7` dark material (a navy dress) is smoothed too, fold steps kept.
  `rebuild.clean_ground(img, mask)` gives what `cel --ground` writes (restore uses it).
- `pixelcanvas calm [area] [--amount 0.45] [--keep <area>] [--focus x,y]`: thins fine detail (grime, speckle,
  scratches, paper grain, knit, faint strands inside a hair mass) without blur or flat blocks: a weak mark with no
  strong mark near it goes to an edge-aware base, strong marks (lines, seams, chips, trims, fold edges, lock
  outlines) keep their pixels exactly. Lettering, line art, small lights, the eyes, a plain ground and, over the
  whole picture (`calm all`), the faces keep their pixels. Report: fine detail before -> after, strong edges kept
  exactly and their worst contrast loss, edge width (never higher), new hard edges, dark end, with WARNINGs naming a
  box. At 0.45 on mecha armour, a mage robe, fox fur, a paper boat and cafe pastries: fine detail -42% to -80%,
  96-100% of strong edges exact, no new hard edges; on six plain-ground figures 0 ground pixels changed. For hair
  with too many lines `calm <hair box> --amount 0.8` beats `hairmass` (vtuber hair: edge width 1.55 -> 1.52 against
  1.65, all lock outlines kept against 65%).
- `pixelcanvas lights [area] [--share 0.5] [--glow 0.6] [--keep <area>]`: fewer stars, sparkles, lit windows, leaf
  gloss and drips, weakest and smallest first and spread evenly, each filled from its surround; the glow of kept
  lights dimmed. Lettering, eye highlights, designed big stars and objects' shine on a plain ground stay. A novel
  cover: 392 of 848 marks taken out; mid-distance city windows 892 of 1784.
- Several areas in one call are separate areas in every over-mode command (eight numbers are two boxes, never a
  polygon); the report says `N areas`. Every area command takes a box, a polygon or a region name (`adjust` and
  `smooth` included).
- Area edits report the edge seam (the colour step the edit adds across the area's edge) and widen their default
  fade while it shows; a WARNING names the box above 12. `adjust --contrast` pivots on the area's median.
- `look <box>` prints the box the view actually shows (`the view shows 0,0,525,525 (asked 0,0,500,500)`).
- `refocus` run again applies the earlier `focus` edits on its new map and lists them; `focus clear` drops them.
- Lettering: whole titles are kept to their end letters (two letters seen as one shape, a swash letter), tilted
  rows are found; rows of hair strands, jacket folds or shapes wider than tall are no longer taken for lettering
  (false rows on 19 test pictures: classroom face 6.3% -> 0.1% of the picture, a bust 21% -> 6%, a chibi 3.8% ->
  0.4%).
- `hairmass` default `--gloss 0` and the strongest amount of 0.7/0.6/0.5/0.4/0.3 that keeps 65% of the fine
  structure (cafe hair 0.7, mage hair 0.5); when every amount would blur, NEXT names `calm --amount 0.8`.
- `folds --calm` works inside one cloth colour and refuses an area of several; `paintout` picks `smooth` for thin
  marks by itself; `restore` after `cel --ground` cleans the ground again (`rebuild.clean_ground`).
- `matte` lowers a highlight toward its own material's colour inside that material: never on a plain ground, never
  on a white part with its own outline, objects' shine (glass, gems, glaze, rice) kept unless `--objects`.
  `reink --keep <area>`; no ink inside an open mouth; no second line beside an existing outline.
- The dark end (darkest 5% L*) is reported by `calm`, `matte` and `simplify` on a plain-ground figure, with a
  WARNING when black turns grey (rise over 2).
- `deai`: its cel step is the earlier cel engine, kept as `rebuild_v1.py` (frozen at f7447ea), and simplify runs at
  0.5 x amount. Today's `deai --amount 0.5` differs from the voted pictures on 18-31% of the pixels by more than
  6/255 (anime-band-19 19%, anime-snow-16 18%, kids-book-48 31%); it keeps lines crisper. With the current `cel`
  in its place it changed far less (anime-band-19 39% of the pixels against 61% now). Blind votes for the voted
  `deai --amount 0.5`: against the original 5-0 on figures in a scene, 3-0 on painted pictures, 1-1-2 on
  plain-ground figures (wins-losses-both bad); on a plain ground its report now names the other route.
- retouch.md: routes by kind: a figure in a scene or a painted picture starts with `deai --amount 0.5`, then
  `restore` where it hurt a face, eyes, hands or lettering, then `calm`, `lights` and `simplify` by tell, and checks
  the export's `retouched N%` (preferred versions changed 32-68%); `calm all` is the gentle step for speckle only
  (1-3% of a scene picture changed, 21% on paper grain); a plain-ground figure starts
  with `cel --ground` and works by tell, never with a whole-picture softener.

- Over mode, retouching instead of regenerating: the skill's description claims the "looks too AI / like a person
  drew it" job and SKILL.md and `retouch.md` say plainly not to call an image generation or editing model for it,
  even when the harness offers one; a Codex CLI run on a generated bust now drives `pixelcanvas` (`new --mode over`,
  `tells`, `cel`, `look`, `export`) instead of its own image generator.
- `pixelcanvas restore <area> [--feather px] [--amount 0..1] [--step N]` (alias `revert`): the original, or the
  picture as it was after step N, back inside a box, polygon or region with a soft seam; one undoable step.
- Every over-mode pixel command prints `VIEW-SPOT:` / `VIEW-SPOT-REF:` close-ups of its 1-2 largest changes
  (`over.change_spots`). `look --show step` shows what the last step changed, `look --since N` everything after step
  N; `look` with several boxes gives one VIEW per box; `look` takes a polygon. `--show diff` is titled "changed since
  the original".
- `help a,b,c` prints every named command.
- `paintout` with several boxes or polygons makes a separate repair for each; the fill leaves a frame, trim or edge
  on the border out of its sources and keeps it where it reaches into the area; the report gives the colour step at
  the seam and says when it shows (over 12).
- The NEXT after `export` says "changed since the export to ...: export again" once a later step changed the
  picture.
- `tells` on a picture with no plain ground says "a scene (no plain ground)" and points to `retouch.md` section 3
  instead of assuming a figure; the grade and simplify NEXTs no longer assume one either.
- Refocus / focus render: from focus 0.82 up the area is the original's own pixels (a figure at `body` 0.85 is
  untouched, no shapes on skin); flat shapes cross-fade in from 0.82 to 0.72. Shape borders are smoothed at the
  scale of the shapes and anti-aliased, and keep the original's own edge where it is strong, so they stay as smooth
  as the original at any picture size. Structure lines are drawn only where they match the original (a dark hook
  and bar on a station and a dash on a sky are gone); the sun or a lamp (a small bright disc) is kept. Defaults
  `bg_near` 0.75, `bg_far` 0.65 (were 0.6 / 0.5). A `WARNING: shape borders became stair-stepped` names a
  posterised result (border roughness up 1.4x and by 0.05). Big display titles are found as lettering, flower
  clusters less often; a `quiet` box overrides the lettering keeper.
- `fx` grain / paper over a refocused picture are kept as a difference added after every re-render, so `focus
  <spot> --level 1` gives that spot the original back (it changed 0 px before); `focus` reports the pixels inside
  the area that hold pinned retouches and points to `restore`.
- `cel` (over mode) rebuilds the airbrushed gradients of a line-art figure as flat colour shapes under its own
  lines: the dark lines are kept, each shape takes the colour of its own pixels, a border the original does not
  draw is merged away or drawn as a soft blend, finest at the face (`--focus x,y`, `--keep <box>`); `--strength`
  0..1 (default 0.35 on a plain ground, 0.1 with none). Lettering and marks on the ground, pattern (plaid, lace,
  embroidery, emblems), glow, small face marks and thin details keep their own pixels. A plain ground becomes
  exactly one colour (pure white when near white) and the light fringe at the outline goes. The report gives the
  rebuilt and kept shares by kind, and flat area, edge pixels, edge width and distinct colours before -> after.
  `--tiers` and `--force` are gone. New module `rebuild.py`.
- `cel` by default keeps the designed shading: inside each shape the original's lines and drawn steps bound, its
  own pixels are smoothed (noise, micro texture and short scratchy strokes go; blush, soft form shading and hair
  shading stay gradients; long strand lines, trims and creases keep their pixels). The flat TV-cel style is
  `cel --flat`. The report adds new hard edges (where the original had a gradient) and dark steps flattened (folds
  and locks in dark cloth and hair), each with a `WARNING` and a VIEW-SPOT of the worst place; thin detail counts
  only long structures whose own pixels changed. `tells` on an off-white plain ground names `cel --ground` first.
- `cel --keep <area>` now keeps the original pixels there exactly (a 3 px soft seam); the finest-level hint is
  `--fine <area>`; `cel --ground` cleans only the plain ground and its fringe. `cel` keeps dark material (black
  cloth and hair with their folds and trims) and soft transitions (a hair tip fading into skin) as they are, keeps a
  penlight's white core as glow, and draws the original's own line pixels. A region `cel` says the ground was cleaned
  only inside the region. After `cel`, `VIEW-SPOT` / `VIEW-SPOT-REF` crops show the spot that lost the most thin
  detail, with a `WARNING` and its box above 60%. `cel`, `grade`, `matte`, `simplify`, `reink` and `deai` take a
  box, a polygon or a region name. `reink` puts no ink on a light plain ground or on ground seen through gaps in the
  figure. `hairmass` leaves the hair as it was when the locks would come out blurred, and reports the fine structure
  it kept.
- `pixelcanvas tells [region]`: a read-only report: plain ground or not, flat area, edge pixels, tiles with no fine
  detail, edge width and distinct colours against the anime-cel profile; its NEXT names the route (`cel` on a plain
  ground, `refocus.md` for a figure in a scene).
- Lowering detail no longer makes mush: `refocus`, `focus`, `simplify` and `deai` repaint lowered areas as fewer,
  bigger flat shapes with crisp 1-2 px anti-aliased borders (new `lowdetail.py`) instead of blurred colour, soft L0
  ramps and cross-faded stroke levels; the original's smooth gradients (sky, glow) stay. Lettering (rows of glyphs:
  signs, timetables, titles) keeps full detail by default (refocus param `"text": false` turns it off); `simplify`
  also keeps thin marks (hair strands, lashes, earrings, rain) and marks that stand out. `refocus --tone N` now keeps
  the original's smooth gradients instead of blur-matching colour. `simplify` defaults to `--amount 0.4` (was 0.6),
  the `deai` recipe simplifies at 0.35 (was 0.45); `simplify` runs in about a quarter of the time. Their reports
  give `smoothly graded area a% -> b%, flat c% -> d%, edge area e% -> f%` over the changed or lowered area, and a
  `WARNING` naming the fix when the area turned soft (graded share up more than 8 points to over 12%).
- Over mode retouches: `skills/pixelcanvas/retouch.md` is the file `new --mode over` names, with the tell -> command
  table (`matte`, `cel`, `reink`, `hairmass`, `folds --calm`, `simplify`, `flatten`, `paintout`, `hand2d`, `finger`,
  `nudge`, `straighten`, `clone`, `unshadow`, `grade`) and what to do per kind of picture; the picture keeps its own
  size up to a 2048 px long side and `export` says when it reduced one; `refocus --figure` takes a polygon;
  `refocus --show` stores the mask it was given and the stored mask survives `undo`; the `--show` tint is picked
  against the picture's colours, with lines at the level borders; `stage done` in over mode names no todo list.
- `pixelcanvas help` opens with "Coordinates are 0-1000" again; the pixel note stays in `help strokes trace`.
- `strokes` staging files and the rollback backup use `.pixelcanvas-tmp-` / `.pixelcanvas-backup-` prefixes, so a
  folder left by a killed run is easy to recognise and delete.
- The repository now holds the core CLI and the agent plugins (Claude Code, Codex, agy) only. The node packs moved
  to their own repositories, each pinning the core commit it imports: ComfyUI nodes, workflows and the recolor API
  prompt to [ComfyUI-PixelCanvas](https://github.com/treeleaves30760/ComfyUI-PixelCanvas); both CodefyUI packs, merged into one (the paid OpenAI image node stays
  opt-in), to [codefyui-pixelcanvas](https://github.com/treeleaves30760/codefyui-pixelcanvas). The trace-window benchmark moved to its own repository.
  `pixelcanvas install-comfyui` is removed; clone ComfyUI-PixelCanvas into `custom_nodes` instead.
- The skill is split for progressive disclosure: `SKILL.md` keeps the loop, the rules and a job table (about 4.5 KB,
  down from 32 KB); each mode lives in its own file beside it (`trace.md`, `change.md`, `refocus.md`, `hand.md`,
  `free.md`), read only on entering that mode. `pixelcanvas new` prints `SKILL: read <file> (beside SKILL.md)`.
- A whole-canvas view with worst spots also writes `VIEW-SPOT:`, the worst spot up close at the normal view size
  with the 0-1000 rulers, and `VIEW-SPOT-REF:`, the reference there.
- Trace a selected window in source pixels without losing the full drawing's coordinate frame. Inspect or layer the resulting detail paths onto a matching canvas without replacing the existing paths. See the [three-line label example](examples/detail-window/).

- Pick near a line to see possible path IDs and cut positions. Split a portable path into two independently editable records, with interpolated diameter at the joint. The CLI and both workflow hosts can split without retracing or changing the input document. [Cup and tabletop example](examples/split-stroke/).

- Trace a reference, or take Stroke/Streak geometry from an applied project step, into a portable document of editable paths. Inspect stable IDs; recolor, widen, move, hide or remove selected strokes; render on paper, on the source photo or with transparency. Use a binary mask to select whole paths by their anchors, or bend the middle of a path while keeping its endpoints fixed. See [the mug study](examples/stroke-flow/) and the [pinned-cord example](examples/bend-stroke/).
- [ComfyUI custom nodes](https://github.com/treeleaves30760/ComfyUI-PixelCanvas): drag in a workflow to edit linework or change a seed-selected photo region.
- The [CodefyUI pack](https://github.com/treeleaves30760/codefyui-pixelcanvas) brings the same documents to graphs, includes an agent skill, and generates scenes from local kits. Offline editing needs neither a provider key nor network access.
- An opt-in OpenAI image node in the same CodefyUI pack can generate a reference on a credentialed worker. Its example graphs disable paid requests by default.

## 0.8.0 (2026-11-21)

A new picture is a place, figures set up in one line each, and a 2D anime drawing over the 3D guide, in about ten
commands.

### Places
- `scene <kit>` draws a finished background in the camera's perspective, under the figures: corridor, room,
  classroom, bedroom, street, platform, outdoor, field, beach, rooftop, stairs, park, track, studio, sky. `--time day|sunset|night` (night and sunset
  light the figures too), colours per surface (`--wall --trim --floor --sky --ground --sea ...`), doors, windows,
  lamps with light pools, an arch at the corridor's end, contact shadows on its floor. `scene list` shows the kits.
- Blocks for furniture (benches, desks, lamp posts, trees) draw in their own colours and areas.

### Figures
- `figure <who> --pose run --at x,y --wear "blouse:white,skirt:navy:pleated,shoes" --hair "twintails,blunt,pink"
  --face "smile,blue"` poses, dresses, gives hair and a face in one command line; every `pose` option passes
  through.
- 73 pose presets in groups (stand / arms, move, air, sit, low / lying, lean, fight) with modifiers: `--lean
  --twist --bend`, `--look camera|left|...|at:x,y`, `--energy`, `--arm-r raised|hip|crossed|...`, `--leg-l
  kick|tucked|...`, hand anchors `--hand-r-to hip|chest|x,y|<block>`, and `--check` for balance, contact and
  foreshortening. Seated figures clear the seat edge; look-back turns the torso.
- Anime faces: eyes with lash weight, lower lash, crease, iris bands and two catch-lights; 18 expressions (laugh,
  shout, teary, smug, embarrassed, wink, ...) and `--gaze`.
- Hair: clumps that taper to sharp tips, an angel-ring highlight, `buns`, ahoge on request,
  `--accessory hairband,hairpin,bow,ribbon`.
- Hands built in 3D from the wrist and drawn as anime hands: grouped fingers, finger lines, a fold line on a fist;
  shapes `spread`, `flat`, `reach` join fist, open, point, grip, peace, cup.
- Body and clothes: shoulders, hips and knees built from the deltoid and thigh, a jacket over a white shirt with
  collar points and lapels, sleeve seams and cuffs, pleated hems, shoes as one solid with a heel and sole, lighter
  inner lines on dark clothes.

### Light and finish
- Cel shading from one raking light, smoothed per part; the far leg in shadow; a chin shadow on the neck; contact
  shadows under every figure (detached for a jump).
- `polish` is the whole finish in one call: rim light, depth of field by camera distance, `--focus <figure>`,
  `--motion <figure>:<direction>` for a trail, lamp glow, vignette, grain; the focus face never blurs.

### Fewer commands
- `do @steps.txt` runs a file of commands as one batch; `help pose,figure,scene` prints the options and values of
  several commands in a few lines; `pose list`, `dress list`, `block list` and `scene list` run without a project.
- Guessed option names map to the real ones (`--elevation`, `--colour`, `--position`, ...); `hip-r`, `--bangs
  swept`, `--wind left|right|back` and unknown dress styles no longer stop a command.
- A picture without a reference switches to style cel at its first `camera`, `scene`, `pose` or `figure`; after
  `export final.png` one `stage done` closes every stage; a band stays behind the 3D figures.
- The plugin's subagents follow the short path: the director writes `steps.txt`, the blocker runs it in one call,
  the critic checks the guide and the final picture with the judge's criteria, the painter looks once per level.

## 0.7.0 (2026-11-20)

People in a scene are posed on a 3D skeleton first and drawn in 2D over it, and the Claude Code plugin builds a
new picture from the coarsest decision down with four subagents.

### Posed figures in 3D
- `camera` (horizon, eye height, lens, tilt), `block` (box, stairs, cylinder, plane, railing, sizes in metres)
  and `prop` (stick, sword, umbrella, bag, ball, book, cup, held in a hand).
- `pose <who> --preset <name>`: 36 presets (run, sprint, jump, sit-ledge, sit-stairs, kneel, look-back,
  lean-railing, reach-viewer, ...), joint edits in degrees with anatomical limits, `--on <block>`, hands and feet
  that reach a block or a point, `--hand-shape-r fist|open|relaxed|point|grip|peace|cup`, heads or height, yaw.
- `dress <who> <pieces>` (18 garments with colour, length, fit, sleeve, style, trim), `hair3d <who> --style`
  (long, medium, bob, short, spiky, ponytail, twintails, braid, bun; bangs, bows, wind), `face <who>
  --expression` (10 expressions) on the 3D head.

### Drawn in 2D over a guide
- `render` turns the 3D scene into a faded guide that is never exported; a re-pose, re-dress or camera change
  updates it by itself.
- `draw all|<who>|scene [--part hair|face|arm-r|...]` lays anime line art over the guide: a body template by head
  count that keeps the pose's foreshortening, clothes with hems, cuffs and pleats, hair in clumps with pointed
  tips, hands per hand shape, a silhouette line heavier than inner lines, an id on every stroke
  (`line redo`, `line weight`, `line delete`).
- `flat auto` fills each drawn part; `shade all` lays hard-edged cel shadows from the light and a compact contact
  shadow under each figure.
- On a drawn picture `surface auto` leaves cel areas clean, `polish` keeps line colours and edges, and `fx blur`
  blurs each area only with itself.
- `export` of a blockout writes the 3D view; `pose --show joints` is read-only.

### Claude Code plugin
- `/pixelcanvas:draw <request>` and the subagents `pixelcanvas-director` (the brief), `pixelcanvas-blocker` (pose
  and guide), `pixelcanvas-painter` (drawing and finish) and `pixelcanvas-critic` (checks with a command per fix).

## 0.6.0 (2026-11-18)

pixelcanvas is now a command-line paint program an agent drives stage by stage. The old tool, where the
model wrote Python that drew vector art with kits of subject generators, is gone: the studio, the kits (flora,
clay, pictograms, figure, creature, solid, diagram, chart, ui, drafting and the rest), the art media, the JSON spec
mode, the scenes and templates, the `tools/` scripts, the MCP server, the `pixelcanvas` and `pixelcanvas-lite`
skills and the gallery. One name everywhere: the package, the command, the skill and the project folder
(`<name>.pixelcanvas/`) are all `pixelcanvas`, and every command is `pixelcanvas <command>`.

### The paint program

- **A picture is a project folder** (`pic.pixelcanvas/`): the reference, one PNG per layer, regions, an undo history and a
  journal of every command. `pixelcanvas undo` / `redo` restore it byte for byte.
- **Stages like a painter**: plan, sketch, line, flat, shade, detail, finish for cel, ink and poster pictures; plan,
  sketch, block-in, forms, detail, finish for paintings and photographs. Each stage paints on its own layer and has
  a gate pixelcanvas measures per region; `pixelcanvas stage done` moves on when it passes or when the agent gives a reason.
- **A report after every command**: scores `before -> after`, warnings, the worst spots, a `VIEW:` picture of the
  canvas, a `VIEW-REF:` picture of the reference and one `NEXT:` line. `pixelcanvas todo --all` prints the work list.
- **Three modes**: `trace` (stage commands follow the reference; the agent plans regions, orders the work, checks and
  refines), `hand` (the agent places every mark, the reference beside it) and `free` (a text request, no reference).
- **Redraw it, but ...**: `pixelcanvas new pic --ref reference.jpg --request "..."` asks, after the plan, for each change the
  request names (`pixelcanvas change add ...`, or `pixelcanvas change none` for a plain copy) and adds a change stage that makes
  them. A change edits the target, the picture the stages trace and score against; the original stays as
  `orig.png`. `pixelcanvas look --show changes` shows original and target side by side, `pixelcanvas change list` and `drop`
  manage the list, and a change made after tracing has begun marks only the affected regions and stages stale;
  `pixelcanvas undo` restores target and layers exactly. A project without a request, or with `change none`, runs the plain
  redraw unchanged.
  - Recolour: `pixelcanvas recolor hair --to "#8fdcb4"` moves a region to a new colour and keeps its shading, lines and
    highlights; the report gives hue before -> after, shading kept and stray patches of the old hue, and
    `pixelcanvas region refine hair --by hue|lines` snaps the region to a hue band or to the areas its lines enclose.
  - Poster: `pixelcanvas canvas --size 900x1200 --place x0,y0,x1,y1` places the reference in a new canvas (the regions move
    with it), `pixelcanvas palette map --to "dark,...,light" --accent "jacket=#e8644a"` maps the target to a few colours by
    value, `pixelcanvas graphic disc|rect|ring|frame <box> --color` lays a shape on the ground behind the figure, and
    `pixelcanvas change add text ...` letters the title in the finish stage. When the target no longer reads as the project's
    style, the change gate asks for `pixelcanvas style poster`.
  - New setting: `pixelcanvas cutout figure --regions a,b,c` cuts the figure out (it reports ground left inside, figure
    lost and edge width, and boxes the three weakest edge spots), `pixelcanvas background --from lake.pixelcanvas | picture.png |
    --gradient "#a,#b" | --color "#hex"` puts it in front of a new background, `pixelcanvas light` tints the figure toward
    the background's light and adds a rim light, and `pixelcanvas shadow figure` lays a contact shadow on the ground.
  - List options (`--minus`, `--plus`, `--regions`) accept repeats and comma lists.
- **Detail levels**: `pixelcanvas detail all`, then `pixelcanvas detail <region> --level 1` region by region in the ranked order,
  `pixelcanvas dot all`, `pixelcanvas sharpen`. The strokes follow the reference and take their colours from it along the stroke; every
  report prints the share retouched.
- **Drawing from a text request** (`pixelcanvas new pic --mode free --request "..."`): plan subjects and parts with boxes,
  then the same stages with construction tools (`sketch figure`, `face`, `line`, `flat auto`, `shade`, `eye`,
  `hair --flow`, `fold`, `text`, `band`, `surface`). `pixelcanvas polish` is the finish stage's default pass on the fx layer:
  strays painted out, streaks smoothed inside each colour area, line art coloured from the fills it borders, far things
  lighter and cooler under a sky, lights graded toward the light's colour, soft edges for painterly styles; each part
  has a `--no-<part>` switch, and the report gives numbers per part, a `VIEW:` and one `NEXT:`. The todo list is the
  same after a rebuild in the middle of a stage, brush seeds follow the command and its target, and sky, sea and cliffs
  are colour bands in the flat stage.
- **Projects survive being copied or moved**: a missing working-size or delivery-size reference file is rebuilt from
  the other.
- **Hand tools** for what a stage misses: `stroke` (with `--color pick --snap`), `fill`, `shape`, `gradient`,
  `erase`, `smooth`, `adjust`.
- **Export**: `pixelcanvas export final.png --psd --ora --timelapse film.gif --stages dir`.
- **Results**: on a private set of 93 reference pictures the redraw path reaches a judge mean of 9.42 of 10, with
  88 of 93 rated the same quality as the reference. In the redraw path the strokes follow the reference and take
  their colours from it along the stroke, and no picture is retouched pixel by pixel. A Qwen 3.8 Flash class model
  driving the skill in Claude Code or opencode finishes a redraw in about 19-45 minutes and 44-86 commands; its
  sessions now cover 23 anime pictures, with a judge mean of 9.52 and 21 of 23 rated the same quality as the
  reference (the scripted path on the same pictures: 9.48, 22 of 23).

### Install and packaging

- One console script, `pixelcanvas`; `python -m pixelcanvas` runs the same. `pixelcanvas install-skill` copies the skill into
  `~/.claude/skills/pixelcanvas`, `--opencode` for `~/.config/opencode/skills/pixelcanvas`, `--to DIR` for any skills folder;
  `--force` replaces an existing one).
- Dependencies: numpy, Pillow, opencv-python-headless, scikit-image, scipy.
- The wheel carries the skill as `pixelcanvas/skill/SKILL.md`.
- Removed: `pixelcanvas doctor`, `pixelcanvas render` and every other subcommand of the old command, the `fast` and `pixelcanvas` extras, `tools/install_skill.py` and the `Makefile`.

## 0.5.0 (2026-11-14)

A picture is now a living state your agent edits with tools. Until 0.4 the agent wrote a whole scene in one go and
fixed it once or twice; in 0.5 it works in **`pixelcanvas studio`**: one small drawing cell per object, your request
as a checklist, review notes and a revision history, and every command changes one thing, re-renders only that,
checks the picture against the request and prints one `NEXT:` line. Draft in one write, look, write down the weak
points, fix each with the smallest tool, deliver. A later "make the fox bigger" is one more command on the same
picture.

![First draft and delivered picture](https://raw.githubusercontent.com/treeleaves30760/pixelcanvas/v0.5.0/gallery/studio/campfire_fox_before_after.jpg)

### What you can now do

- **Draw in the studio**: `studio new NAME --prompt "REQUEST" --size WxH --out PATH.png` reads the request into a
  numbered checklist (each thing with its count and colour, each place, each quoted text) and writes `draft.py`;
  `studio add --from draft.py` turns its `# %% name` sections into layers and renders them all.
- **Follow one `NEXT:` line**: a failing cell first, then each open item with the command that settles it
  (`copy apple --total 3`, `put apple* in bowl`), then up to three review rounds, then `deliver`.
- **Review by looking**: `studio look` writes one sheet (the picture with a 0.1 grid and layer boxes, every object
  alone); `look L`, `look --zoom X0 Y0 X1 Y1`, and `look --text` for models without vision. `note add "..." "..."`
  records every weak point in one call and NEXT walks through them.
- **Fix with the smallest tool**: `move`, `scale`, `rotate`, `flip`, `fit`, `order`, `put A on|in|left-of|above.. B`,
  `copy --total N --row | --grid`, `recolor`, `crop`, `set L outline= shadow= glow= tint= blur=`, `set scene light=
  grade= paper=`, or rewrite one cell file and `render`; `batch "CMD" "CMD"` runs several with one report and `NAME*`
  names a cell with its copies.
- **Keep the picture safe**: a failing cell keeps its last good render and the report names the line (and `studio api
  NAME` for a wrong argument); `undo`, `redo`, `goto REV` restore code and parameters; `history` shows the request
  score of every revision; `compare REV REV` puts two side by side.
- **Keep the file current**: the `--out` file is rewritten after every command; follow-up requests run on the same
  state with `studio -p NAME ...`, and `set scene prompt="..."` updates the checklist for a changed request.
- **Real layers**: `deliver --layers` writes PSD and ORA with one layer per object; `deliver --scale 2` renders
  larger; `export NAME.py` writes a scene file for `tools/render.py`.
- **Charts, diagrams, drawings and UI** come in as one layer (`add base --scene FILE.py`) with text and stamps on top.
- **Deliver in a real art medium**: `studio set scene medium=render|flat|oil|watercolour|ink|pixel|off` (dials
  `medium_strength`, `medium_mark`, `medium_palette`, `medium_paper`). The layers become per-pixel buffers (local
  colour recorded apart from shading, a relief per shape, normals, depth, emission), one key light lights them (form
  shadow, cast shadows on the floor, contact occlusion), and the medium paints the result as a process of its own: oil
  strokes along the form, watercolour washes with pooled edges on paper, ink contours and hatching that wraps the form,
  a pixel grid in a small palette. `studio new` reads the medium from the request ("a watercolour of", "oil painting",
  "ink drawing", "pixel art", "3D render"); changing it runs no section again. Medium checks keep
  the drawing's value pattern, the requested colours, the contrast of each thing and legible text. `studio stages`
  writes one strip: flat silhouettes, relief clay, lit colour, the medium. New package `pixelcanvas/medium/`, page
  `references/medium.md`.
- **Three looks, then finished**: after the third look the picture is finished for good; a later change does not ask
  for another look, and only a failing section, an open item or an open note brings work back.
- **Every report names the file**: `picture file: <path> (WxH, written now)`; the installed SKILL.md names the
  reference folder (`references: <abs>/`).
- **Calls and options**: a wrong option reports every unknown option of the section at once with the call's signature;
  bare hex colours (`"3a4048"`) work in Python calls; `set` takes multi-word values (`grade=warm night`).
- **Placing**: `put` never shrinks a thing below 0.8 to satisfy a place; places are judged on the solid part of a layer;
  a 3D scene is one section with its named objects measured one by one.

### Tools

- `pixelcanvas studio` (`tools/studio.py`, package `pixelcanvas/studio/`): 34 verbs (`studio help`), a picture folder
  `./art/NAME/` with `picture.json`, `layers/`, `draft.py`, `preview.png`, `look.png`, a render cache and every
  revision in `history/`.
- `studio api NAME ..` prints any drawing call's exact arguments, first doc lines and an example; `studio api WORD`
  lists every call with that word; `studio api` alone prints the short map of shapes, paint options, solids and kits.
- A cell sees `box("L")` and `anchor("L", "mouth")`: a lantern drawn at the fox's mouth follows the fox when it moves.
- SKILL.md is rewritten around the studio loop and its fix table; `references/studio.md` documents every command.
- Built and tuned with a local model (Qwen 3.8 Flash Next) driving the studio through Claude Code and opencode, and
  with Claude models; `docs/INSTALL.md` shows the `opencode.json` entry that lets a local vision model read the
  `look` sheet.
- The MCP server has four studio tools (15 in all): `studio` runs any command and returns the report with the
  preview image, `studio_draft` takes the whole first draft, `studio_layer` redraws one object, `studio_read` returns
  the draft or one cell. An MCP client works in the studio without a shell.
- `install-skill` records `studio.py` as the skill's tool; the `pixelcanvas` command lists `studio`.

### Fixes

- A call that gets the same argument twice explains whether it was passed by position and keyword, or as both
  `color=` and `colour=`.

## 0.4.0 (2026-11-13)

Your agent now draws almost anything you can describe: illustrations, posters, dashboards, architecture diagrams,
floor plans, app screens, 3D product shots and clay characters. It designs the picture, draws it freehand in
Python with the kits as ingredients, checks it against your request and looks at it before handing it over.

First release on PyPI: `pip install pixelcanvas`, or `uvx pixelcanvas doctor` to try it without installing.

![The 0.4 gallery](https://raw.githubusercontent.com/treeleaves30760/pixelcanvas/v0.4.0/gallery/wall.jpg)

### What you can now draw

- **Freehand illustration**: `illustrate.Sketch` places shapes in fractions of the canvas, in nested local frames,
  with blobs, tapered strokes, shading, highlights, outlines, glow, stickers and washes; `cv.draw()` adds a
  supersampled Pillow layer.
- **Lit solids by default**: a photo, a 3D render or a request with no named style gets lit, shaded objects on a
  receding ground (`Sketch.paint(spec=, shadow="ground")`, planar shading of polygon faces), without outlines.
- **Soft-cel and anime**: `Sketch.cel`, `sheen`, `eye`, `blush`, `ink`, `ramp` and `cel_tone`.
- **Posters, cards and type**: poster and card templates, themes, text effects and auto-fitting type in any
  language; 57 one-call backdrops that keep a calm area for the title, and 60 palettes.
- **Charts and dashboards** (`chart`), **diagrams** with automatic layout (`diagram`: flowcharts, architecture,
  trees, sequences, timelines, tables, callouts) and **UI screens** in device frames (`ui`), all also as SVG.
- **Engineering drawings and floor plans** (`drafting`): projected views, sections, dimensions, title blocks, walls,
  doors and plan symbols, saved as PNG, SVG and DXF.
- **3D** (`solid`): numpy ray-marching with prefabs, materials, studio light, perspective and isometric cameras.
- **Clay characters** (`clay`): faces, 22 hair styles, 13 outfits, 15 expressions and 31 poses; 64 animal species in
  15 poses; 33 props.
- **People and animals**: posed, dressed people with hands and faces (`figure`); 54 species with poses, gaits and
  coats (`creature`).
- **Nature and materials**: trees, flowers and plants (`flora`); fire, smoke, water, weather, skies and light
  (`elements`); 80 lit materials (`texture`); 2.5D objects and rooms with one light (`form`).
- **633 pictograms** in six styles (silhouette, duotone, line, shaded, sticker, cutout), also usable as masks.
- **43 art styles**, from oil and watercolour to ukiyo-e and risograph; `styles pick "REQUEST"` chooses one.
- **Text**: a list separator never starts or ends a line, and CJK lookup picks a font that covers the text.

### Tools

- `render SCENE --check` writes a check sheet and a report: image critique, a text audit, the objects drawn and
  where, and the request checked item by item, ending with a FIX block that names what to change.
- The report names a missing thing only when the request clearly asks for it, counts a thing drawn under another
  name, label or comment as present, and ends with "N requested items unconfirmed" or "every requested item is
  confirmed - deliver".
- **Match a reference image** (#5): `match.py REF.png` prints a style sheet (palette with roles, lines, tone bands,
  shadow shifts, highlights, paste-ready constants); `match.py REF.png DRAFT.png` lists the gaps, largest first;
  `render --check --ref REF.png` adds them as a REFERENCE block.
- `kit find "REQUEST"` searches every kit at once and answers with one call per subject.
- `new NAME --prompt "REQUEST"` starts from the matching one of 30 starter templates, filled in for the request.
- Spec mode: `compose --example poster` writes a JSON spec and `compose SPEC.json --check` draws it, in 16 kinds
  from posters to dashboards and 3D scenes. The new **pixelcanvas-lite** skill is built on it, so small local models
  draw finished pictures too.
- `--layers` (PSD / ORA / PNG), `--svg` and `--dxf` on every render; `tools/build_gallery.py` rebuilds the gallery.

### Packaging

- `pip install pixelcanvas`, with a `pixelcanvas` command for every tool: `kit`, `new`, `render`, `compose`, `look`,
  `match`, `styles`, `layers`, `fonts`, `install-skill`, `doctor`, `mcp`.
- `pixelcanvas install-skill` installs both skills for Claude Code, Codex, Cursor, opencode or any Agent Skills
  tool, for one user or one project; `npx skills add treeleaves30760/pixelcanvas` works as before.
- Claude Code plugin: `/plugin marketplace add treeleaves30760/pixelcanvas`, then `/plugin install
  pixelcanvas@pixelcanvas`.
- `pixelcanvas mcp` runs an MCP server with 11 tools and every reference page as a resource, for any MCP client.
- The skill's bootstrap finds or fetches the runtime by itself.
- CI runs the tests on Ubuntu, Windows and macOS with Python 3.9 and 3.13.

## 0.3.0 (2026-11-11)

Editable layers (PSD / ORA / PNG), media stylization, inspection views for vision models, typography and SDF
shapes; the skill installs with `npx skills add`.
