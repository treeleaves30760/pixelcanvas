# Generate Scene: from a night corridor to an ink study

Open [Night Corridor: from scene to ink study](../examples/Pixelcanvas/Generate-Scene/graph.json) in CodefyUI with the Pixelcanvas pack enabled, select **CPU**, and run it. Open `output/pixelcanvas/night-corridor-ink.png` under the host data directory to see the traced architecture in petrol blue on cream. Compare **01 / Night corridor** and **02 / Ink study** in the Execution Log. Each preview branch uses stock `AdaptiveAvgPool2d` to sample a 96 × 60 thumbnail for `Visualize`. `TraceStrokes` and `ImageWriter` use the full image (288 × 180 in this example), not the thumbnail.

```text
Start → GenerateScene.image → TraceStrokes.document → EditStrokes.document → RenderStrokes.image → ImageWriter

GenerateScene.image → AdaptiveAvgPool2d → Visualize (scene thumbnail)
RenderStrokes.image → AdaptiveAvgPool2d → Visualize (ink thumbnail)
```

`pixelcanvas:GenerateScene` takes **no data input**. It draws an illustration from a structured kit, not a photograph or an arbitrary text prompt. Generation runs entirely in memory with Pixelcanvas's `scene3d.build_kit`, `pose3d.Camera` and `scene3d.render`. The host gets one CPU float32 RGB image in C,H,W order, ready for preview, tracing, or saving. No reference file, project folder, weights, API key, or network connection is needed to run the installed graph.

| Control | Choices |
| --- | --- |
| `kit` | `corridor`, `room`, `classroom`, `bedroom`, `street`, `platform`, `outdoor`, `field`, `beach`, `rooftop`, `stairs`, `park`, `track`, `studio`, `sky`, `underwater`, `kitchen`, `cliff` |
| `time` | `day`, `sunset`, `night` |
| `framing` | `eye-level` for straight verticals; `wide` for a broader field of view; `low-angle` for a lower eye and upward tilt |
| `width`, `height` | Integers, 96–768 pixels per side, at most 393,216 pixels total. Default size: 384 × 240. |

**Try a different shot.** Keep the graph wiring and choose `platform / night / eye-level` for a row of lamps beside the tracks, or `classroom / day / wide` for desks and a blackboard. To save the full-color scene instead of the drawing, connect `GenerateScene.image` directly to `ImageWriter.image`. To keep the generated colors under the edited outlines, connect it to `RenderStrokes.background`.
