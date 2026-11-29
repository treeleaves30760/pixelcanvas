# Give a taut cord some slack

| Taut | One local bend |
| --- | --- |
| ![Straight copper cord held by two pins](taut.png) | ![The same cord dips in the middle, with its ends still on the pins](slack.png) |

The copper cord is one editable path (`cord`), painted between the posts and their pin heads. Bend it without moving either post or repainting the cord. From this directory with the checkout's CLI:

```bash
pixelcanvas strokes render taut.json --out taut.png
pixelcanvas strokes edit taut.json --ids cord --bend 0,375 --at .5 --radius .5 --out slack.json --preview slack.png
```

`--at .5` targets the halfway point along the cord; `--radius .5` eases the pull to zero at each end. The CLI delta is in **1000 units per canvas axis**, so 375 on this 112-pixel-high drawing moves `(128,34)` to `(128,76)`. Compare [`taut.json`](taut.json) with [`slack.json`](slack.json): the ends remain `(24,34)` and `(232,34)`, the original diameters are retained, and all six other paths are unchanged and in the same paint order. Each PNG is rendered from the paths on white, without a raster background. To replay the result, only `slack.json` is needed.
