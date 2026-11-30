# Without a reference picture

You are here when there is no reference picture and the pixelcanvas plugin's subagents are not available (with
them, read `new-picture.md`): free mode, `pixelcanvas new pic --mode free --request "..."`. Follow the loop in
SKILL.md after every command.

People in a scene, the short path (each line one shell call; `steps.txt` holds the camera, `scene <kit>`, block and figure lines):
```bash
pixelcanvas new pic --mode free --size 1000x1400 --request "a schoolgirl runs down a corridor"
pixelcanvas do @steps.txt          # camera, scene corridor ..., figure girl --pose run --at 420,900 --wear ... --hair ... --face ...
pixelcanvas render                 # the guide; look
pixelcanvas do "draw all; flat auto; shade all"     # look
pixelcanvas polish --focus girl   # look
pixelcanvas export final.png --stages stages
pixelcanvas stage done             # closes every stage: status FINISHED
```
`pixelcanvas scene corridor|room|classroom|bedroom|kitchen|street|platform|outdoor|field|beach|rooftop|stairs|park|track|cliff|studio|sky|underwater --time day|sunset|night --weather clear|rain|snow`
draws the place from the camera under the figures, lit by one key light: by day the sun falls through the windows in
patches on the floor and the furniture; `shade all` casts each figure's shadow along that light (from the nearest lamp at
night) onto the floor, walls and furniture, darkest where the shoes touch; `polish` adds the ground's and the sky's
bounce light in the figures' shadows, a rim at sunset and night, lamp halos, and in rain the wet street mirroring the
lamps and the figures. `pixelcanvas figure <who>` poses, dresses, gives hair and a face in one line: `new-picture.md`
has its syntax, the props and supports, and what makes the picture score. The steps of a close-up portrait:
```bash
camera --horizon 520 --eye-height 1.4 --fov 40 --frame boy:closeup
scene classroom --time sunset
figure boy --pose think --at 500,900 --yaw -20 --look camera --wear "blazer:#232c58,shirt:white,tie:#a03040,pants:#232c58" --hair "short,side,#3a2a20" --face "smug,#6a4a30"
```
`--frame <who>:full|knee|cowboy|medium|bust|closeup` fills the picture with the figures; `--prop` puts a sword, bow,
book, cup, bag, box, umbrella or phone in the hand (`aim`, `read`, `carry`, `sword-ready` bring their own);
`sit-*` and `lean-*` presets sit or lean on the kit's bench, bed, steps, ledge or railing (`--on ledge`).

Free mode draws from a text request. You say what the picture is, the tool builds it stage by stage, on a working canvas 3x the
picture you export (coordinates stay 0-1000; `--scale 1|2|3` on `pixelcanvas new` sets it). Follow `NEXT:`. When
`stage done` refuses, run the command on its `NEXT:` line: every refused line names the place and the fix.
```bash
pixelcanvas new pic --size 1000x1200 --request "a chibi fox mage holding a staff"
```
1. **plan** - one box per subject, parts with boxes (focus 3 for face, eyes, hands, title), light, palette:
   `pixelcanvas plan subject fox --box 170,60,760,960` · `pixelcanvas plan part head --of fox --box 200,90,720,500 --focus 3`
   · `pixelcanvas plan light top-left` · `pixelcanvas palette make --base "#e8803a"`, look, `pixelcanvas palette pick 2`,
   `pixelcanvas palette set robe "#4a3c86"`. Scenes back to front, sky first; a farther thing drawn later still goes
   behind nearer ones; change the order with `pixelcanvas plan order sky,mountains,lake,pines`.
2. **sketch** - people in a scene: set the camera, pose each figure in 3D, add the blocks they touch. The tool does
   the perspective, foreshortening and overlap; you give intent:
   `pixelcanvas camera --horizon 760 --eye-height 0.7` (low angle; the report says how tall a person is at each
   ground y) · `pixelcanvas camera --frame girl:cowboy` fills the picture with her at that crop (full, knee, cowboy,
   medium, bust, closeup; `girl,boy:full` for two), resolved again after every pose · `pixelcanvas block wall box --at 780,870 --size 3.5,0.4,1.0` (also `stairs --steps 6`,
   `cylinder` for a pole or tree, `plane`, `railing`; sizes in metres) ·
   `pixelcanvas pose girl --preset run --at 330,990 --yaw 65` (`--at` = where she touches the ground; yaw 0 faces
   you, 90 faces right; `pixelcanvas pose list` shows run, sprint, jump, leap, sit-ledge, sit-stairs, kneel,
   reach-viewer, look-back, lean-railing, walk-together ...) · `pixelcanvas pose boy --preset sit-ledge --on wall` ·
   change joints in degrees: `pixelcanvas pose girl --set "arm-r: raise 120, forward 30; elbow-r: 90; head: turn
   -30"` (-r / -l = the figure's own right / left; `--show joints` names them in the view) · reach with
   `--hand-r railing` or `--hand-l 620,540` · props: `pixelcanvas prop sword --kind sword --hand both`.
   Hands: `--hand-shape-r fist|open|relaxed|point|grip|peace|cup` (a run makes fists, a held prop is gripped).
   Read the report: what touches the ground, balance, hidden limbs, the figure's box. Dress and do the hair on the
   3D figure, so they follow every pose: `pixelcanvas dress girl blouse,skirt,thigh-highs,shoes --color navy`
   (`pixelcanvas dress list`: shirt, blouse, sailor, blazer, jacket, hoodie, coat, skirt, dress, pants, shorts,
   socks, thigh-highs, shoes, boots, gloves, tie, ribbon, scarf; one piece takes `--length short|knee|long`, `--fit`,
   `--sleeve`, `--style pleated|flared|open|closed`, `--trim gold`; a sailor uniform:
   `--wear "sailor:white,ribbon:#c03040,skirt:navy:pleated"` (square flap collar with stripes, the bow at its V);
   a boy's uniform: `--wear "blazer:navy,shirt:white,tie:#a03040,pants:navy"` (lapels, collar points, the tie
   in the V; same-colour jacket and trousers are kept apart by value)) · `pixelcanvas hair3d girl --style twintails
   --bangs blunt --color pink --bows black` (long, medium, bob, short, spiky, ponytail, twintails, braid, bun; a run
   trails the hair, `--wind 0.6,-0.2` blows it). The 3D scene is a pose model to draw over, never the picture:
   the line stage starts with `pixelcanvas render`, the guide (faded under the drawing in every view, left out of
   every export); `pose`, `dress`, `hair3d`, `camera`, `block` and `prop` update it by themselves, so re-pose freely.
   `pixelcanvas form girl` saves light, core and cast shadow of the forms. A flat mannequin is still
   there: `pixelcanvas sketch figure fox --pose stand|walk|hold|wave|sit|bust` (`--heads 2.5` for chibi), drawn with
   `wear`, `locks` and `hand` in the line stage.
   Then `pixelcanvas sketch head fox` (a posed figure gives it the head's turn); `pixelcanvas face <head id>` lays brows, nose and mouth (an animal
   gets a muzzle with `--kind animal`). Animals: `pixelcanvas sketch ellipse 320,500,660,710` for the body and
   `pixelcanvas sketch head cat`; a dressed animal (a fox mage in a robe) stands on a mannequin. Things:
   `pixelcanvas sketch curve "x,y x,y ..."`. Landscapes: `pixelcanvas sketch horizon 560`.
3. **line** (cel, ink) - posed figures: `pixelcanvas render` (the guide), then `pixelcanvas draw all` draws every
   figure and block again in 2D over it, the way an anime illustrator draws over a pose model: anime contours (slim
   neck, narrow shoulders, a waist, arms and legs tapering to thin wrists and ankles, small hands and feet),
   clothes with hems, cuffs, an open V, pleats and folds at bent joints, hair as pointed locks with strand lines,
   the face (big eyes, iris, pupil, shine, mouth) on the head's face frame, blocks as flat faces with perspective
   lines. The guide says where a limb goes and what is in front; the stroke is 2D line art: line records with ids
   (the report lists them per part). Redo one part: `pixelcanvas draw girl --part hair` (hair, face, head, torso,
   arm-r, arm-l, hand-r, hand-l, leg-r, leg-l, foot-r, foot-l, clothes, props); one stroke: `pixelcanvas line redo
   L42 "x,y x,y x,y"`, `pixelcanvas line weight L42 1.3`, `pixelcanvas line delete L42`. The expression:
   `pixelcanvas face girl --expression crying` (neutral, smile, open, grin, angry, sad, crying, surprised,
   panicked, sleepy; `--eyes blue`) draws the face again. After a re-pose, NEXT says `pixelcanvas draw <who>`.
   Lines by hand: 3-8 points per line: `pixelcanvas line "330,190 300,280 305,350"`; the tool smooths, tapers
   and joins ends. Eyes: `pixelcanvas line eye eye-l,eye-r`. Leaks: `pixelcanvas line gaps`, then all closes in ONE
   command: `pixelcanvas line close G1,G3` (ids renumber after a close). Sky, sea and cliffs need no lines.
4. **flat** - `pixelcanvas flat auto` (a figure drawn over the guide gets each part's colour on exactly its shape;
   recolour a piece for good with `pixelcanvas dress girl skirt --color "#3a2c60"`, then `draw` and `flat auto`),
   look at the numbered VIEW, fix one area: `pixelcanvas flat 8 --color fur --part paw`;
   the area under a point: `pixelcanvas flat 500,700 --color robe`; background showing inside a figure:
   `pixelcanvas flat hole 230,640`. Sky, sea and cliffs are colour bands: `pixelcanvas band sea "0,700 1000,700" --below
   --color sea`.
5. **shade** - figures drawn over the guide: `pixelcanvas shade all` (or `shade girl`): cel shadows as clean
   hard-edged shapes from the light, two tones (three on hair), a highlight band on the hair, short cast shadows
   under the bangs and the chin, longer ones from arms and skirts, the figures' shadows on the floor. Otherwise
   `pixelcanvas shade all --soft 0.3`, cast shadows `pixelcanvas shadow --from hair --onto face`, `pixelcanvas rim hair`.
6. **detail** - `pixelcanvas eye eye-l,eye-r --color iris` · `pixelcanvas hair hair --flow "x,y x,y x,y"` ·
   `pixelcanvas fold "x,y x,y x,y" --region robe` · `pixelcanvas blush face` ·
   `pixelcanvas scatter robe --kind star --count 14` · `pixelcanvas text "BLUE NOTE" --box 60,50,940,240 --color "#f1e3c3"`.
   Then `pixelcanvas surface auto` and look at the view; change one area with `pixelcanvas surface coat --material
   cloth-rough`. If the gate says detail is short, run the command it prints: it asks for detail where the
   viewer looks and holds a picture that turned busy; plain skies, water and flat styles stay plain. For anime
   and cel pictures the surface keeps the flats clean: a few cel-shadow shapes, grouped hair light, no texture.
7. **finish** - `pixelcanvas look`, fix, `pixelcanvas polish` (one light over the picture, far things lighter and cooler,
   line art coloured from its fills, soft edges in painterly styles, strays out; leave a part out with
   `--no-grade`, `--no-depth`, `--no-lines`, `--no-soften`, `--no-strays`, `--no-clean`), look, then
   `pixelcanvas export final.png --stages stages`, `pixelcanvas stage done`.

Painterly (`paint` style): block-in with bands, `pixelcanvas band sky "0,560 1000,560" --above --color sky`,
`pixelcanvas band pines "x,y x,y ..." --closed --color pines --rough 0.15`. A plain band is a placeholder: draw the
trees over it, `pixelcanvas band pines "100,900 150,600" --tiers 5 --color pines` (a band named `pines-2` belongs to
`pines` in the depth order); move a band with
`--shift dx,dy`; a sunset or night sky: `--color sky --color2 sky-low`. Forms `pixelcanvas paint pines --dir 80`;
detail `pixelcanvas haze --amount 0.4`, `pixelcanvas rim`, `pixelcanvas scatter`. Poster style: flat shapes with
`band ... --closed`, then `text`; no outlines.
