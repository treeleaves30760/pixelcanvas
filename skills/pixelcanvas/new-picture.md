# A new picture, coarse to fine

You direct; subagents draw. The figures are posed, dressed and given hair on a 3D skeleton; `render` turns that into
a faded guide that is never in an exported picture. The picture itself is drawn in 2D over the guide: line art, flat colour, cel
shadows, faces. A problem is fixed at the level that causes it: a wrong pose is posed again, never painted over.

| level | what is decided | owner | shell calls |
|---|---|---|---|
| 1 brief | shot, camera, place, figures, light, palette; `brief.md` + `steps.txt` | `pixelcanvas-director` | 1-2 |
| 2 guide | camera, scene kit, blocks, posed and dressed figures, the guide | `pixelcanvas-blocker` | 4-6 |
| 3-4 picture | 2D drawing, finish, `final.png` | `pixelcanvas-painter` | 4-8 |
| checks | the guide, then the final picture, against the brief | `pixelcanvas-critic` | 1 each |

## The run: subagent calls in order

Every step is one `Agent` call; it returns when the subagent is done. Send a fix as a new `Agent` call to the
owner with the issues word for word: the project folder holds all state, so a fresh subagent picks it up. Never use
`SendMessage` here: it returns at once, and when your turn ends the session ends with the work unfinished.

1. `pixelcanvas-director`: give it the request, the canvas size and the folder. It writes `brief.md` and
   `steps.txt` (camera, `scene`, blocks, `figure` lines) and answers in five lines.
2. `pixelcanvas-blocker`: give it the folder. It runs `steps.txt`, renders, and answers the guide picture's path
   (the `VIEW:` file of `render`).
3. `pixelcanvas-critic`, check `guide`, with that path. Issues tagged `blocker` go to a new `pixelcanvas-blocker`
   call; one round.
4. `pixelcanvas-painter`: give it the folder and the brief's focus. It draws, runs `polish`, exports `final.png`
   and runs `stage done`.
5. `pixelcanvas-critic`, check `final`. On issues: one round, a new call to each owner (a blocker fix is followed
   by a painter call for `draw <who>; flat auto; shade all`, `polish` and export). No third check.

The critic answers `ok` or at most five issues, each with its level, owner and command. You only pass work on: the
subagents run every `pixelcanvas` command that changes the picture. Stop when `final.png` was exported after the
last change and `pixelcanvas status` says FINISHED. You open one picture yourself: `final.png`.

A `pixelcanvas` command can take several minutes. A shell call that runs longer is moved to the background and
answers with an output file; wait for it with one call, `until grep -q "NEXT:" <output file>; do sleep 5; done;
tail -40 <output file>`, then go on.

## Commands a session needs

```bash
pixelcanvas new pic --mode free --size 1000x1400 --request "<request>"
pixelcanvas do @steps.txt              # a file of commands, one per line, run as one batch
pixelcanvas render
pixelcanvas do "draw all; flat auto; shade all"
pixelcanvas polish --focus girl
pixelcanvas export final.png --stages stages
pixelcanvas stage done                 # status FINISHED
pixelcanvas help pose,figure,scene     # options and values of several commands in one call
```

`pixelcanvas scene corridor --time day --wall "#e6dcc4" --floor "#b07a4a" --lamps 4` draws the place from the
camera under the figures. Kits: corridor room classroom bedroom kitchen street platform park track outdoor field
beach rooftop stairs cliff studio sky underwater; every kit takes `--time day|sunset|night`, `--weather
clear|cloudy|rain|snow`, `--light left|right` and a colour per surface; `pixelcanvas scene list` prints each kit's
own options (`park --blossom`, `rooftop --ledge 0.95 --fence none`, `outdoor --far mountains`, `stairs --steps 8`).
The kit lights the figures: sun patches through windows by day, warm rim light at sunset, lamp halos and lamp-lit
shadows at night, wet reflections in rain.

`pixelcanvas figure` sets a whole figure in one line:

```bash
pixelcanvas figure girl --pose run --at 420,900 --heads 6.5 --yaw 30 --set "head: turn 20; arm-l: raise 40" \
  --hand-shape-r fist --wear "blouse:white,skirt:#2c3460:pleated,thigh-highs:black,shoes:brown" \
  --hair "twintails,blunt,#f09ac0,bows:black" --face "smile,#3a78c8"
```

- `--wear`: pieces separated by commas, each `piece[:colour][:style|length|sleeve|fit]`. Pieces: shirt blouse
  blazer jacket hoodie coat skirt dress pants shorts socks thigh-highs shoes boots gloves tie ribbon scarf.
- `--hair`: style (long medium bob short spiky ponytail twintails braid bun buns), bangs (blunt side parted
  none), colour, accessories (hairband hairpin bow ribbon), `bows:<colour>`, `wind:left|right|dx,dy`.
- `--face`: expression (neutral smile open grin laugh shout angry sad crying teary surprised panicked smug
  embarrassed sleepy closed shut wink), eye colour, gaze (center left right up down up-left up-right ...).
- `--wear` sets: `pajamas:<colour>` (loose shirt and pants), `tracksuit:<colour>`; a sailor uniform
  `"sailor:white,ribbon:#c03040,skirt:navy:pleated"`; a boy's uniform `"blazer:navy,shirt:white,tie:#a03040,pants:navy"`.
- `--prop <kind>[:r|l|both]` puts a thing in the hand: stick sword umbrella bag ball book cup bow box phone (also
  the words katana staff spear bat parasol satchel notebook letter mug can gift present smartphone); `--prop none`
  takes a preset's prop away. These presets hold their own prop: `sword-ready sword-high swing jump-strike` a sword
  in both hands, `aim` a drawn bow, `stance-wide` a staff, `carry` a box, `hold-front read` an open book,
  `carry-shoulder hold-side` a bag, `umbrella` an umbrella, `run-cover` a bag over the head.
- Supports: `lean-railing lean-wall lean-elbow` and every `sit-*` preset sit or lean on the kit's own railing,
  bench, bed, steps or ledge when one is near `--at`, else on a block of the right kind put there for them. Name
  it with `--on`: `--on ledge` (rooftop), `--on steps` (stairs), `--on bed` (bedroom), `--on bench` (park,
  platform), or `--on <block>` for your own `block`.
- Every other option is a `pose` option: `--pose <preset>` (`pixelcanvas pose list`: 75 presets in groups; `pose list <word>` describes them),
  `--at x,y` (ground point, 0-1000), `--heads` or `--height`, `--yaw`, `--lean --twist --bend <deg>`, `--look
  camera|left|right|up|down|back|at:x,y`, `--energy 0..1`, `--arm-r/-l raised|forward|back|down|bent|out|hip|
  behind|crossed|face|chin|hair`, `--leg-r/-l forward|back|bent|raised|kick|out|tucked|relaxed`, `--hand-shape-r/-l
  relaxed|fist|open|point|grip|peace|cup|spread|flat|reach`, `--hand-r-to hip|chest|x,y|<block>`, `--foot-r-to
  x,y`, `--on <block>`, `--check`, and `--set "<joint>: <motion> <deg>; ..."` for any joint.

## What makes the picture score

The judges score adherence, structure, linework, colour and light, detail and finish. What raises them:

- **The figures fill the frame.** Always `camera ... --frame <who>:<shot>`. A portrait or "close-up" is `bust` or
  `closeup` (the face is big: eyes, brows and mouth read); two people talking or handing something over are `knee`
  or `cowboy`; a whole-body action (a jump, a kick, a run) is `full`. Canvas: 1000x1250 for one figure,
  1400x1000 for two side by side.
- **One clear action.** Take the preset whose name is the verb (`aim`, `offer`, `read`, `run-cover`, `kick`); give
  it its prop; `--energy 1` for a big move; turn the torso against the hips (`--twist 15`) and the head toward
  what the figure looks at. Two figures that interact face each other (`--yaw 50` and `--yaw -50`, or `--look
  at:x,y`).
- **A readable face.** The expression word from the request (`sleepy`, `surprised`, `embarrassed`, `shout`);
  `--look camera` when the figure addresses the viewer.
- **Time and light.** Every `scene` line gets `--time`; sunset and night give the strongest light (rim, glow,
  halos). The request's weather goes in `--weather`.
- **The finish.** `polish --focus <main figure>`; `--motion <who>:left|right|up|toward` only for a figure that runs,
  jumps or falls.

`steps.txt` for four kinds of picture (the director's agent file has the same):

```bash
# a close-up portrait
camera --horizon 520 --eye-height 1.4 --fov 40 --frame boy:closeup
scene classroom --time sunset
figure boy --pose think --at 500,900 --yaw -20 --look camera --wear "blazer:#232c58,shirt:white,tie:#a03040,pants:#232c58" --hair "short,side,#3a2a20" --face "smug,#6a4a30"
# two people, one hands the other a letter
camera --horizon 450 --eye-height 1.3 --fov 45 --frame girl,boy:cowboy
scene corridor --time sunset
figure girl --pose offer --at 440,880 --yaw 55 --look right --prop letter:both --wear "blouse:white,ribbon:#c03040,skirt:#2c3460:pleated" --hair "long,blunt,#4a2a20" --face "embarrassed,#7a4a30"
figure boy --pose hand-to-hair --at 590,880 --heads 7 --yaw -50 --look left --wear "hoodie:#c08040,pants:#2a3040" --hair "spiky,side,#d0a050" --face "surprised,#4a7a4a"
# an action from a low camera
camera --horizon 780 --eye-height 0.6 --fov 45 --tilt 6 --frame boy:full
scene rooftop --time night
figure boy --pose sword-high --at 500,900 --yaw 40 --twist 20 --energy 1 --wear "jacket:#18181c,pants:#18181c,boots:#2a2020" --hair "spiky,side,#c8ccd8,wind:left" --face "shout,#c04030"
# a quiet scene: sitting, chin on the hand
camera --horizon 400 --eye-height 1.2 --fov 50 --frame girl:full
scene stairs --time sunset
figure girl --pose sit-stairs --on steps --yaw 15 --look camera --arm-r chin --wear "pajamas:#b8d0f0" --hair "twintails,blunt,#f0a0c0" --face "sleepy,#8a5aa0"
```

## What a good brief holds

- **Shot**: framing, camera height and angle, horizon height on the canvas, lens (wide 35 / normal 50 / long 85).
- **Each figure**: the action in one verb phrase, the preset, its prop and the joint edits, yaw, ground point,
  height, contact, hand shapes, clothes, hair, expression, eye colour: the `figure` line says all of it.
- **Scene**: one `scene <kit>` line for the place with its time and weather, blocks only for what a figure touches
  or stands behind that the kit does not have.
- **Light** (direction, key and fill colours), **palette** (5-8 named colours), **focus**.
