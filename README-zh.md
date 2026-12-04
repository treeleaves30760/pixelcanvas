# pixelcanvas

**pixelcanvas 是一個由 AI agent 操作的命令列繪圖程式。給它一張參考圖，agent 就像畫家一樣重畫：先規劃畫面的區域，再分階段作畫
（草稿、線稿、平塗、陰影、細節、完稿）。每個指令之後，pixelcanvas 用數字回報改變了什麼，並輸出一張結果圖；agent 打開它、判斷，然後
繼續或復原。也可以要求「重畫，但是……」（薄荷綠的頭髮、做成海報、人物身後換成湖泊），或只用文字描述一張圖。給它一張 AI 生成圖，它會重新安排主次：故事所在處保留完整細節，其他地方用更少、更清楚的形狀。**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![Agent Skill](https://img.shields.io/badge/Agent%20Skill-SKILL.md-8A2BE2)

[English](README.md) · [ComfyUI 節點與範本](https://github.com/treeleaves30760/ComfyUI-PixelCanvas) · [CodefyUI 節點與 agent skill](https://github.com/treeleaves30760/codefyui-pixelcanvas)

**只改幾筆，不必重畫。** 給 agent 一張已經生成的底圖，先描成可保存的筆畫 JSON，再讓它依 ID、區域或遮罩改色、改寬、移動，或固定兩端拉動中段。在[橘杯範例](examples/stroke-flow/)（杯子由 pixelcanvas 依[自己的指令](examples/stroke-flow/make_source.sh)畫成）中，只有杯把上的 3 筆暖色線改成鈷藍並加粗，其餘 63 筆不變。想改圖上的釉色而非線條，請看[區域換色範例](examples/recolor-region/)。

若桌沿和杯身被描成**同一筆**，不用刪整筆，也不用手寫 JSON。先用 `pixelcanvas strokes pick drawing.json --near 500,500 --radius 8 --json` 找附近的線和分段位置，再用 `strokes split` 取一個新的 ID 給後半段；只改或隱藏這個 ID 即可。`--near` 是各軸 0–1000 的座標，`--radius` 是來源像素。交叉點可能有多筆候選，請先檢查。[可重做的分段範例](examples/split-stroke/)。

大圖整張描線時，細線可能擠成一條。若知道細節在哪裡，用 `strokes trace 圖片.png --window-px 左,上,右,下 --out 局部.json` 對該區重新描線；座標是**原圖像素**，右、下界不包含。結果已在原圖位置。先看圖，再用 `strokes append` 疊回同尺寸的筆畫稿。這不是 OCR，也不會自動刪除舊線；紙紋可能被誤描。[放大比較三條細線](examples/detail-window/)。

這些工作流要用含有 `pixelcanvas help strokes` 的版本；公開的 `0.8.0` 沒有這些指令。在 shell 中，請從 checkout 根目錄用執行 CLI 的 Python 跑 `python -m pip install .`。節點圖版本在各自的 repo：[ComfyUI-PixelCanvas](https://github.com/treeleaves30760/ComfyUI-PixelCanvas) 與 [codefyui-pixelcanvas](https://github.com/treeleaves30760/codefyui-pixelcanvas)，兩者都在 `requirements` 或安裝說明中釘選所需的 pixelcanvas core 版本。載入既有圖片與編輯筆畫不需要金鑰。詳見[筆畫指令與單位](skills/pixelcanvas/portable-strokes.md)。

## 一眼看懂

**讓生成圖有主次。** AI 生成的插圖每一處都一樣銳利，視線不知道該落在哪裡。`refocus` 讓臉和角色的動作保留完整細節，
其餘部分用更少、更清楚的形狀重畫，就像插畫師會做的那樣。

![生成圖、焦點圖、refocus 之後；背景近看](docs/images/refocus-neon.jpg)

```bash
pixelcanvas new pic --ref gen.png --mode over
pixelcanvas decompose
pixelcanvas refocus config.json --mask person.png --show     # 焦點圖：藍色 = 簡化
pixelcanvas refocus config.json --mask person.png
```

**每個指令都用數字和圖片回答。** 報告為這一步打分、框出最差的位置，並把最差的一處放大、和參考圖並排（`VIEW-SPOT`），
agent 因此看得到整張圖裡看不出的缺口（例如少了花莖）。

![一份報告、整張畫面、最差位置的特寫](docs/images/agent-loop.jpg)

**編輯筆觸，而不是像素。** `pixelcanvas strokes` 把圖描成有編號的路徑，agent 可以選取、改色、彎曲、重播，
在 shell、[ComfyUI](https://github.com/treeleaves30760/ComfyUI-PixelCanvas) 或 [CodefyUI](https://github.com/treeleaves30760/codefyui-pixelcanvas) 中都能用。

![原圖、描出的路徑、改了把手](examples/stroke-flow/comparison.jpg)

**用文字描述畫一張圖。** 場景套件、當作隱藏參考的 3D 姿勢人物、在上面畫的 2D 動漫線稿：
[作品集與步驟](#依文字需求作畫)。

| | |
|---|---|
| ![corridor](docs/images/corridor.png) | ![field](docs/images/field.png) |

pixelcanvas 是一個 Python 套件，只有一個指令 `pixelcanvas`，並附帶 Agent Skill（[`skills/pixelcanvas/SKILL.md`](skills/pixelcanvas/SKILL.md)）。
它可在 Claude Code、opencode，或任何有 shell 並能開啟圖檔的 agent 中執行，搭配雲端模型或小型本地模型皆可。
依賴 numpy、Pillow、OpenCV、scikit-image 與 SciPy；不需要影像生成模型、GPU 或網路。

## 成果

在一組 93 張的私有參考圖（動漫、風景、宣傳圖）上，重畫流程的評審平均分數為 9.42 / 10，其中 88 張被評審評為與參考圖
同等品質。在重畫流程中，筆觸沿著參考圖下筆，並沿筆觸從參考圖取色，沒有任何一張圖是逐像素修補而成。小型開放權重模型
（Qwen 3.8 Flash 等級）在 Claude Code 或 opencode 中操作這個 skill，約 19-45 分鐘、44-86 個指令完成一張重畫；它的
作畫紀錄現已涵蓋 23 張動漫圖，評審平均分數為 9.52，其中 23 張中有 21 張被評為與參考圖同等品質（腳本流程在同樣的圖上：
9.48，23 張中 22 張）。

## 安裝

```bash
pip install pixelcanvas                  # pixelcanvas 指令
pixelcanvas install-skill                # skill -> ~/.claude/skills/pixelcanvas
pixelcanvas install-skill --opencode     # 或 -> ~/.config/opencode/skills/pixelcanvas
```

接著對 agent 說：*「用 pixelcanvas 重畫 reference.jpg」*、*「把 reference.jpg 重畫成極簡海報」* 或 *「畫一座夕陽下的山中湖泊」*。
其他安裝方式（Claude Code plugin、`npx skills`、clone）：[docs/INSTALL.md](docs/INSTALL.md)。

## 運作方式

圖存在一個專案資料夾 `pic.pixelcanvas/` 中：參考圖、每個圖層一張 PNG、區域、復原紀錄，以及每個指令的日誌。每個指令都會
修改它並印出報告：分數 `before -> after`、警告、差異最大的位置、畫布的 `VIEW:` 圖、同一範圍參考圖的 `VIEW-REF:` 圖，
以及一行 `NEXT:` 指出下一個指令。

agent 依循一個迴圈：執行一個指令，讀報告，打開 `VIEW`，用一句話說明是否有幫助，然後照 `NEXT:` 做，或 `pixelcanvas undo`。
座標在兩軸上都是 0-1000，從視圖的尺規讀取。

每個階段畫在自己的圖層上，並有一道 pixelcanvas 逐區域量測的關卡。`pixelcanvas stage done` 只在關卡通過時前進，或在 agent 給出
理由時（`--because "..."`）前進。`pixelcanvas todo --all` 印出完整的工作清單；agent 把它抄進自己的待辦工具，逐行勾選。

### 三種模式

| 模式 | 開始 | 誰下筆 |
|---|---|---|
| trace | `pixelcanvas new pic --ref reference.jpg --mode trace` | 階段指令沿著參考圖下筆並從參考圖取色；agent 規劃區域、安排順序、檢查每個指令，並決定在哪裡細修 |
| hand | `pixelcanvas new pic --ref reference.jpg --mode hand` | agent 一筆一筆畫，參考圖放在旁邊（實驗性） |
| free | `pixelcanvas new pic --mode free --request "..."` | agent 依文字需求，用構圖工具作畫；先規劃主體與部件，再走同樣的階段 |

## 一次重畫，逐個指令

skill 教的 trace 模式流程，以一張有深色輪廓線的動漫圖（風格 `cel`）為例。每次 shell 呼叫只執行一個指令，每次之後都看
`VIEW`：

```bash
pixelcanvas new pic --ref reference.jpg --mode trace      # 猜測風格，顯示編號標記
pixelcanvas region add hair --marks 4,5,9,13              # 用編號標記定義區域……
pixelcanvas region add face --wand 500,550 --focus 3      # ……或在部件內點一下
pixelcanvas region rest background
pixelcanvas stage done                                    # 規劃完成
pixelcanvas todo --all                                    # 依序列出工作清單
pixelcanvas do "sketch face; sketch hair; sketch background"
pixelcanvas stage done
pixelcanvas ink all                                       # 線稿
pixelcanvas stage done
pixelcanvas flat all                                      # 平塗
pixelcanvas stage done
pixelcanvas shade all
pixelcanvas stage done
pixelcanvas detail all                                    # 全圖細筆觸，並排出區域順序
pixelcanvas detail face --level 1                         # 依排序逐區域畫細線
pixelcanvas look face
pixelcanvas dot all                                       # 在反光與細點上點柔和的點
pixelcanvas stage done
pixelcanvas look
pixelcanvas sharpen                                       # 依參考圖調整的完稿銳化
pixelcanvas export final.png
pixelcanvas stage done
```

繪畫或照片改走 block-in 與 forms（`pixelcanvas paint all`），取代線稿、平塗與陰影。`pixelcanvas next` 永遠會指出下一個指令。
階段工具漏掉的地方，用手繪工具修正：

```bash
pixelcanvas stroke "480,590 510,585 540,590" --size 3 --color pick --snap   # 參考圖的顏色，吸附到它的邊緣
pixelcanvas fill 520,640 --color pick                                       # 在線稿內油漆桶填色
pixelcanvas shape ellipse 470,440,500,470 --color "#ffffff"                 # 眼睛高光
pixelcanvas erase 400,300,460,360 --layer line                              # 擦除一個框內的筆跡
```

## 重畫，但是……

需求可以要求參考圖沒有的東西：換一個顏色、做成海報、換一個場景。建立專案時帶上需求，照常規劃區域，並在
`pixelcanvas stage done` 之前逐項說明改動（`pixelcanvas change add ...`；單純複製用 `pixelcanvas change none`）。改動會修改「目標圖」，也就是
後續階段描摹並用來評分的圖；原圖保留為 `orig.png`。規劃完成後，改動階段負責做出這些改動，之後的階段描摹目標圖。
`pixelcanvas look --show changes` 並排顯示原圖與目標圖；全程由 `pixelcanvas next` 指出下一個指令。

換色（*「薄荷綠的頭髮與暗紅色上衣」*），區域為 `hair`、`face`、`clothes`、`background`：

```bash
pixelcanvas new pic --ref reference.jpg --mode trace --request "redraw it with mint-green hair and a dark red top"
pixelcanvas change add recolor hair --to "#8fdcb4"
pixelcanvas change add recolor clothes --to "#7b2635"
pixelcanvas stage done
pixelcanvas recolor hair --to "#8fdcb4"            # 保留陰影、線條與高光；回報色相 before -> after
pixelcanvas recolor clothes --to "#7b2635"
pixelcanvas region refine hair --by hue            # 仍有舊顏色的零星色塊時
```

海報（*「極簡海報，標題 SLOW SUMMER，奶油底色上的海軍藍線稿，珊瑚色點綴」*）：

```bash
pixelcanvas change add canvas --size 900x1200 --place 186,240,814,930 --color "#f3e9d8"
pixelcanvas change add palette map --to "#1d2a44,#f3e9d8" --accent "clothes=#e8644a"
pixelcanvas change add graphic disc 260,295,860,745 --color "#e97a62"
pixelcanvas change add text "SLOW SUMMER" --box 70,40,930,175 --font display --weight black --color "#1d2a44"
pixelcanvas stage done
pixelcanvas canvas --size 900x1200 --place 186,240,814,930 --color "#f3e9d8"
pixelcanvas palette map --to "#1d2a44,#f3e9d8" --accent "clothes=#e8644a"
pixelcanvas graphic disc 260,295,860,745 --color "#e97a62"
pixelcanvas style poster                           # 目標圖看起來像海報時，改動關卡會要求這一步
```

新場景（*「站在夕陽下的山中湖泊前」*）：背景可以是另一個 pixelcanvas 專案、一張圖檔、一個漸層或單一顏色。

```bash
pixelcanvas change add cutout figure --regions face,hair,clothes
pixelcanvas change add background --gradient "#f2a65a,#5b5f8f"     # 或 --from lake.pixelcanvas、--from sky.png、--color "#88aacc"
pixelcanvas change add light
pixelcanvas stage done
pixelcanvas cutout figure --regions face,hair,clothes   # 回報人物內殘留的底色，並框出三個最弱的邊緣位置
pixelcanvas background --gradient "#f2a65a,#5b5f8f"
pixelcanvas light                                       # 把人物染向背景的光色，並加上輪廓光
pixelcanvas shadow figure                               # 人物站在畫面內時加上接觸陰影
```

## 依文字需求作畫

沒有參考圖時，人物與場景的圖由粗到細建立。`scene` 套件從鏡頭畫出場景；每個人物用一行 `figure` 在 3D 骨架上擺姿勢、穿衣、
做髮型與表情；`render` 把人物變成淡淡的參考層（永遠不會匯出）；圖本身在參考層上以 2D 畫出：動畫線稿、平塗、賽璐珞陰影、
臉，最後用 `polish` 完稿。

```bash
pixelcanvas new pic --mode free --size 1000x834 --request "two children in a school corridor"
pixelcanvas do @steps.txt                          # camera, scene, figures (below)
pixelcanvas render                                 # the 3D guide
pixelcanvas do "draw all; flat auto; shade all"    # 2D line art, flat colour, cel shadows over the guide
pixelcanvas polish --focus boy --motion boy:toward     # rim light, depth of field, motion trail, glow, vignette
pixelcanvas export final.png --stages stages
pixelcanvas stage done                             # status FINISHED
```

下面每張圖都由 pixelcanvas 以這組指令畫成，只有 `steps.txt` 與 `polish` 的選項不同。

| | |
|---|---|
| ![corridor](docs/images/corridor.png) | ![platform](docs/images/platform.png) |
| ![field](docs/images/field.png) | ![classroom](docs/images/classroom.png) |

走廊的 `steps.txt`（`polish --focus boy --motion boy:toward`）：
```text
camera --horizon 400 --eye-height 1.1
scene corridor --time day --wall "#e6dcc4" --trim "#8a5a3a" --floor "#b07a4a" --lamps 4 --arch
figure boy --pose run-toward --at 600,960 --heads 5.5 --yaw 10 --wear "jacket:#232c58,shorts:#232c58,socks:#1c2340,shoes:#4a2c20" --hair "short,side,#1c1c24" --face "crying,#3a3a3a"
figure girl --pose float --at 300,600 --heads 5.5 --yaw 0 --wear "jacket:#232c58,skirt:#232c58:pleated,socks:white,shoes:#4a2c20" --hair "twintails,blunt,#f09ac0,bows:black" --face "smug,#b04080"
```

夜晚的月台（`polish --focus girl`）：
```text
camera --horizon 420 --eye-height 1.4 --fov 50
scene platform --time night --lamps 4
figure girl --pose umbrella --at 380,900 --heads 6.5 --yaw 25 --look camera --wear "coat:#3a4a6a:knee,thigh-highs:black,boots:#2a2020" --hair "long,blunt,#2a2a3a,hairband,bows:#c04060" --face "smile,#6a8ad0"
figure boy --pose hands-behind --at 700,860 --heads 6.5 --yaw -30 --look left --wear "hoodie:#c08040,pants:#2a3040,shoes:white" --hair "spiky,side,#d0a050" --face "embarrassed,#4a7a4a"
```

夕陽下的原野（`polish --focus girl --motion girl:up`）：
```text
camera --horizon 600 --eye-height 0.8 --fov 50 --tilt 8
scene field --time sunset
figure girl --pose jump --at 500,900 --heads 6 --yaw 15 --look up --energy 1 --wear "dress:#f0f0f8,shoes:#a04040" --hair "ponytail,side,#e8a040,ribbon,bows:#d04050,wind:left" --face "laugh,#3a8a5a"
```

教室（`polish --focus girl`）：
```text
camera --horizon 430 --eye-height 1.3 --fov 50
scene classroom --time day
figure girl --pose wave --at 330,880 --heads 6.5 --yaw 20 --look camera --wear "blouse:white,ribbon:#c03040,skirt:#2c3460:pleated,socks:white,shoes:#4a2c20" --hair "bob,blunt,#3a2a2a,hairpin,bows:#e0c040" --face "grin,#8a5030"
figure boy --pose arms-crossed --at 680,860 --heads 6.5 --yaw -25 --look left --wear "blazer:#2c3460,shirt:white,pants:#2c3460,shoes:#2a2020" --hair "medium,parted,#4a3020" --face "smug,#305080"
```

- `scene list`：corridor、room、classroom、bedroom、street、platform、outdoor、field、beach、rooftop、stairs、park、track、studio、sky，可加
  `--time day|sunset|night` 與各個表面的顏色。
- `figure <who>`：`--wear` 衣物 `piece[:顏色][:款式]`，`--hair` 髮型、瀏海、顏色與飾品，`--face` 表情（18 種）、眼睛顏色與視線；
  其餘選項都是 `pose` 的選項：73 個預設姿勢（`pixelcanvas pose list`）、`--lean --twist --bend`、`--look`、`--arm-r`、
  `--leg-l`、`--hand-shape-r`、`--hand-r-to`、`--check`。
- 重新擺姿勢時參考層會自動更新；`pixelcanvas draw girl --part arm-r` 只重畫一個部件；
  `pixelcanvas help pose,figure,scene` 一次列出多個指令的選項與值。

沒有人物的圖，用方框規劃，再用構圖工具逐階段畫（`plan subject`、`sketch`、`line`、`flat auto`、`shade`、`band`、`eye`、
`hair --flow`、`fold`、`text`、`polish`）。

### Claude Code 外掛

外掛提供 `/pixelcanvas:draw <需求>` 與四個子代理，從最粗的決定往細處畫一張新圖：`pixelcanvas-director` 寫出企劃與
`steps.txt`（鏡頭、場景、人物），`pixelcanvas-blocker` 用一次 `do @steps.txt` 執行並產生參考層，`pixelcanvas-painter`
作畫並完稿，`pixelcanvas-critic` 依評審的標準檢查參考層與完稿，並為每個問題指出負責者與指令。兩個人物的圖約需十個
pixelcanvas 指令。

## 指令

`pixelcanvas help`：

```text
pixelcanvas: a paint program. Coordinates are 0-1000 on each axis (x right, y down).
after each command: read the report, open VIEW (the canvas) and, to compare, VIEW-REF (the reference)
setup:   new [--mode hand|trace|over|free]  style  mode hand  status  next  todo [--all]  stage  undo [n]  redo
look:    look [region|box] [--show both|canvas|ref|diff|marks|layers] [--grid]   marks   pick   palette   score
regions: region add <name> --marks 3,4 | --box x0,y0,x1,y1 | --poly "x,y ..." | --wand x,y  [--focus 1-3]; region rest background; region focus <name> 3; region list; region remove <name>
stages:  sketch  ink  flat  shade  paint [--size N]  airbrush  detail [--level 2|1]  dot  retouch <region>   (each takes a region, default all; no options = the engine's own settings for the style)
hand:    stroke  fill  shape  gradient  erase  smooth  adjust   (act on the stage's layer or --layer)
changes: change add <kind> ...  change list  change drop <n>  change none   (state what the request changes from the reference; kinds: canvas recolor palette graphic cutout background light shadow text shape)
         recolor <region> --to "#hex"   region refine <region> --by lines|hue   canvas --size WxH --place x0,y0,x1,y1 [--color "#hex"]   palette map --to "dark,...,light" [--accent "region=#hex"]   graphic disc|rect|ring|frame <box> --color "#hex"
         cutout <subject> --regions a,b,c   background --from <pixelcanvas project|picture> | --gradient "#a,#b" | --color "#hex"   light [--tint "#hex"] [--rim left|right]   shadow <subject>
over:    new pic --ref gen.png --mode over (retouch the picture itself; the draw tools below work on it at 0-1000 coordinates, colours pick@x,y; every pixel command reads the whole visible picture and writes the one edit layer paint, the original stays on paper for look --show ref|diff)   paintout <box|region|"x,y x,y x,y ..."> [--from <box>] [--method patch|smooth|texture|telea|ns]   smooth|adjust <region> [--feather px]   clone <src box> --to <x,y|box|"4 corners"> [--flip h] [--keep all|dark|light|detail]   nudge <box> --by dx,dy [--rotate deg] [--scale s]   straighten "x0,y0 x1,y1" [--width units]
free:    no reference: plan  palette make|pick|set  sketch figure|head|ellipse|box|curve  line  band  face  eye  hair  locks  blush  hand  wear  fold  crease  tufts  mark  pattern  scatter  surface  highlight  rim  shadow --from <part> --onto <part>  reflect  wet  haze  atmosphere  glow  cloud  ground  foliage  window  linestyle
scene:   camera --horizon <y> --eye-height <m>   scene corridor|room|classroom|street|platform|outdoor|field|beach|rooftop|stairs|... [--time day|sunset|night]   figure <who> --pose <preset> --at x,y --wear "blouse,skirt:navy" --hair "twintails,pink" --face "smile,blue"   (scene list, pose list)
3D:      camera --horizon <y> --eye-height <m>   pose <subject> --preset run --at x,y --yaw <deg> --set "arm-r: raise 90; knee-l: 60" [--on <block>] [--hand-r <block|x,y>]   pose list   block <name> box|stairs|cylinder|plane|railing --at x,y --size w,d,h   prop <name> --kind sword --hand r   form <subject>   dress <subject> blouse,skirt,shoes --color navy   dress list   hair3d <subject> --style long|twintails|... --bangs blunt --color pink   render (the 3D guide)   draw <subject>|all|scene [--part hair|face|arm-r|...]   shade <subject>|all (cel shadows)   face <subject> --expression crying
retouch: (a finished picture, e.g. an image model's) tells [region]   cel [region] [--strength] [--focus x,y]   grade [--amount]   simplify [region] [--amount] [--focus x,y]   matte <region>   reink <region> [--weight]   deai --figure <box> --focus <x,y> (all of them); each: --feather px (soft region edge, default 8% of its short side)
strokes (over mode): decompose [--levels 5]   focus <area|all> --level 0..1 [--feather px] | focus clear   refocus <config.json> [--mask m.png] [--show]   show strokes|level <k>|residual|lines|focus|pins [area]
repaint: (over mode) flatten <area> [--values N]   unshadow <area>   castshadow <area> [--from x,y]   hairmass <area>   folds <area> --calm   hand2d <box> --shape --facing --angle --side   finger "knuckle .. tip" --width [--remove]
finish:  polish (one finishing pass over a drawn picture; --no-<part> leaves a part out)   check (the clean-up audit: slivers, holes, strays, open ends, doubled contours, boxed on a VIEW)   sharpen (the finishing sharpen, fitted to the reference)   fx <glow|grain|blur|vignette|paper|sharpen|levels> [region] [--amount 0..1]   text "<string>" --box x0,y0,x1,y1 [--font --color --align --outline px,#hex --vertical --fit]   fonts
other:   layer  export <file.png> [--psd] [--ora] [--timelapse film.gif|film.mp4] [--stages dir]   do "<cmd>; <cmd>" | do @steps.txt   help [command,command]   install-skill [--opencode | --to DIR] [--force]
NEXT: pixelcanvas next
```

任何指令後加 `--help` 會印出它的選項與範例。`pixelcanvas export final.png --psd --ora` 另外輸出可在 Photoshop、Krita 或 GIMP
開啟的圖層；`--timelapse film.gif` 重播日誌；`--stages dir` 為每個階段存一張圖。

## 開發

```bash
git clone https://github.com/treeleaves30760/pixelcanvas
cd pixelcanvas
pip install -e ".[test]"
python -m pytest tests -q
```

程式碼在 `pixelcanvas/`，測試在 `tests/`，skill 在 `skills/pixelcanvas/SKILL.md`。
[CLAUDE.md](CLAUDE.md) 有專案地圖與發布步驟；[CHANGELOG.md](CHANGELOG.md) 是版本紀錄。
0.6.0 版以 pixelcanvas 取代了舊的「用程式碼畫圖」工具。

## 授權

MIT
