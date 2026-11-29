"""CodefyUI ports for the in-memory pixelcanvas.stroke_flow API."""

import json

from app.core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition

from ..image_tensor import from_rgb_u8, to_mask_hw, to_rgb_u8


def _engine():
    try:
        from pixelcanvas import stroke_flow
    except ImportError as exc:
        raise RuntimeError("Install the matching local pixelcanvas checkout into CodefyUI's backend environment "
                           "(see Pixelcanvas Strokes README), then restart CodefyUI") from exc
    return stroke_flow


def _port_document():
    return PortDefinition("document", DataType.STRING, "Portable pixelcanvas.stroke-paths JSON (not a filename).")


def _selection_params():
    return [
        ParamDefinition("selection", ParamType.SELECT, "all", "Paths to affect.", options=["all", "ids", "box"]),
        ParamDefinition("ids", ParamType.STRING, "", "Comma-separated IDs from InspectStrokes.",
                        visible_when={"selection": "ids"}),
        ParamDefinition("box", ParamType.STRING, "0,0,128,128", "x0,y0,x1,y1 in source pixels, right/bottom excluded.",
                        visible_when={"selection": "box"}),
    ]


def _selection(params):
    mode = params.get("selection", "all")
    if mode == "all":
        return {}
    if mode == "ids":
        text = params.get("ids", "")
        if not isinstance(text, str) or not text.strip() or len(text) > 4096 * 65:
            raise ValueError("Enter comma-separated path IDs from InspectStrokes")
        return {"ids": [s.strip() for s in text.split(",")]}
    if mode == "box":
        text = params.get("box", "")
        if isinstance(text, str) and len(text) <= 128:
            parts = text.split(",")
            if len(parts) == 4:
                try:
                    return {"box": tuple(float(x) for x in parts)}
                except ValueError:
                    pass
        raise ValueError("Enter a pixel box as x0,y0,x1,y1")
    raise ValueError("Selection must be all, ids or box")


class TraceStrokes(BaseNode):
    NODE_NAME = "TraceStrokes"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Trace an image to portable stroke JSON"
    DETAILS = "Wire ImageReader.image here. A grayscale channel is repeated; RGBA is flattened onto white."

    @classmethod
    def define_inputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "One CHW image (or singleton BCHW).")]

    @classmethod
    def define_outputs(cls):
        return [_port_document()]

    @classmethod
    def define_params(cls):
        return [ParamDefinition("max_paths", ParamType.INT, 1000, "Maximum number of paths to keep.",
                                min_value=1, max_value=4096)]

    def execute(self, inputs, params):
        flow = _engine()
        doc = flow.trace_paths(to_rgb_u8(inputs["image"]), max_paths=params.get("max_paths", 1000))
        return {"document": flow.dumps_paths(doc)}


class InspectStrokes(BaseNode):
    NODE_NAME = "InspectStrokes"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "List selected path IDs and bounding boxes"
    DETAILS = "Inspect the report for stable IDs, centerline bounds in pixels and widths. Hidden paths are listed too."

    @classmethod
    def define_inputs(cls):
        return [_port_document()]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("report", DataType.STRING, "Paged JSON summary in paint order.")]

    @classmethod
    def define_params(cls):
        return _selection_params() + [
            ParamDefinition("offset", ParamType.INT, 0, "Skip this many selected paths.", min_value=0, max_value=4096),
            ParamDefinition("limit", ParamType.INT, 10, "Paths per report.", min_value=1, max_value=100),
        ]

    def execute(self, inputs, params):
        flow = _engine()
        doc = flow.loads_paths(inputs["document"])
        selected = flow.select_paths(doc, **_selection(params))
        start, limit = params.get("offset", 0), params.get("limit", 10)
        if type(start) is not int or not 0 <= start <= 4096 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Use integer offset (0..4096) and limit (1..100)")
        page = set(selected[start:start + limit])
        paths = []
        for path in doc.paths:
            if path.id in page:
                xs, ys = zip(*path.points)
                paths.append({"id": path.id, "color": "#%02x%02x%02x" % path.color, "hidden": path.hidden,
                              "points": len(path.points), "anchor_px": [round(float(a), 3) for a in flow.path_anchor(path)],
                              "bounds_px": [min(xs), min(ys), max(xs), max(ys)],
                              "width_range_px": [min(path.widths), max(path.widths)]})
        report = {"width": doc.width, "height": doc.height, "total": len(doc.paths), "selected": len(selected),
                  "offset": start, "paths": paths}
        return {"report": json.dumps(report, separators=(",", ":"), allow_nan=False)}


class EditStrokes(BaseNode):
    NODE_NAME = "EditStrokes"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Edit selected paths without changing the original"
    DETAILS = "A box or mask tests each path's halfway-along-the-line anchor. Bend moves its middle but pins its ends."

    @classmethod
    def define_inputs(cls):
        return [_port_document(), PortDefinition("mask", DataType.IMAGE,
                "Optional one-channel mask at document size. Values >= 0.5 narrow the selection.", optional=True)]

    @classmethod
    def define_outputs(cls):
        return [_port_document()]

    @classmethod
    def define_params(cls):
        return _selection_params() + [
            ParamDefinition("operation", ParamType.SELECT, "recolor", "Apply one change to the selection.",
                            options=["recolor", "resize widths", "translate", "hide", "show", "delete", "bend"]),
            ParamDefinition("color", ParamType.STRING, "#ab3657", "Stroke color (#rrggbb).",
                            visible_when={"operation": "recolor"}),
            ParamDefinition("width_scale", ParamType.FLOAT, 1.5, "Multiplier for each vertex diameter.",
                            visible_when={"operation": "resize widths"}),
            ParamDefinition("dx", ParamType.FLOAT, 0.0, "Pixels right.", visible_when={"operation": ["translate", "bend"]}),
            ParamDefinition("dy", ParamType.FLOAT, 0.0, "Pixels down.", visible_when={"operation": ["translate", "bend"]}),
        ]

    def execute(self, inputs, params):
        flow = _engine()
        doc = flow.loads_paths(inputs["document"])
        args = _selection(params)
        op = params.get("operation", "recolor")
        if inputs.get("mask") is not None or op == "bend":
            from pixelcanvas.stroke_sculpt import bend_paths, select_mask

            ids = flow.select_paths(doc, **args)
            if inputs.get("mask") is not None:
                mask = to_mask_hw(inputs["mask"], expected_hw=(doc.height, doc.width))
                allowed = set(select_mask(doc, mask))
                ids = tuple(i for i in ids if i in allowed)
            if op == "bend":
                bent = bend_paths(doc, ids=ids, delta=(params.get("dx", 0.0), params.get("dy", 0.0)))
                return {"document": flow.dumps_paths(bent)}
            args = {"ids": ids}
        if op == "recolor":
            args["color"] = params.get("color", "#ab3657")
            if not isinstance(args["color"], str):
                raise ValueError("Stroke color must be #rrggbb")
        elif op == "resize widths":
            args["width_scale"] = params.get("width_scale", 1.5)
        elif op == "translate":
            args["translate"] = (params.get("dx", 0.0), params.get("dy", 0.0))
        elif op in ("hide", "show"):
            args["hidden"] = op == "hide"
        elif op == "delete":
            args["delete"] = True
        else:
            raise ValueError("Unknown stroke edit operation")
        return {"document": flow.dumps_paths(flow.edit_paths(doc, **args))}


class PickStroke(BaseNode):
    NODE_NAME = "PickStroke"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Find up to eight visible stroke centerlines near a source pixel"
    DETAILS = "Review the JSON candidates before splitting. The at output is zero on a miss or an ineligible closest hit."

    @classmethod
    def define_inputs(cls):
        return [_port_document()]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("report", DataType.STRING, "JSON array of hits, nearest first; topmost first on ties."),
                PortDefinition("path_id", DataType.STRING, "Closest ID, or empty on a miss."),
                PortDefinition("at", DataType.SCALAR, "Closest hit's arc fraction if eligible to split; zero otherwise.")]

    @classmethod
    def define_params(cls):
        return [ParamDefinition("x", ParamType.FLOAT, 0.0, "Source pixel x."),
                ParamDefinition("y", ParamType.FLOAT, 0.0, "Source pixel y."),
                ParamDefinition("radius", ParamType.FLOAT, 4.0, "Centerline search radius in pixels.", min_value=0.0)]

    def execute(self, inputs, params):
        flow = _engine()
        from pixelcanvas.stroke_pick import nearest_paths

        doc = flow.loads_paths(inputs["document"])
        hits = nearest_paths(doc, point=(params.get("x", 0.0), params.get("y", 0.0)), radius=params.get("radius", 4.0))
        return {"report": json.dumps(hits, separators=(",", ":"), allow_nan=False),
                "path_id": hits[0]["id"] if hits else "", "at": hits[0]["at"] if hits and hits[0]["can_split"] else 0.0}


class SplitStroke(BaseNode):
    NODE_NAME = "SplitStroke"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Split one stroke into two separately editable paths"
    DETAILS = "The first piece keeps its ID. Wire a reviewed PickStroke ID and fraction or enter them below."

    @classmethod
    def define_inputs(cls):
        return [_port_document(), PortDefinition("path_id", DataType.STRING, "Overrides the path_id parameter.", optional=True),
                PortDefinition("at", DataType.SCALAR, "Overrides the at parameter.", optional=True)]

    @classmethod
    def define_outputs(cls):
        return [_port_document()]

    @classmethod
    def define_params(cls):
        return [
            ParamDefinition("path_id", ParamType.STRING, "p0001", "One path ID from InspectStrokes."),
            ParamDefinition("new_id", ParamType.STRING, "tail", "An unused ID for the second piece."),
            ParamDefinition("at", ParamType.FLOAT, 0.5, "Fraction of stroke length, strictly between 0 and 1.",
                            min_value=0.0, max_value=1.0),
        ]

    def execute(self, inputs, params):
        flow = _engine()
        from pixelcanvas.stroke_sculpt import split_path

        doc = flow.loads_paths(inputs["document"])
        path_id = inputs.get("path_id", params.get("path_id", "p0001"))
        at = inputs.get("at", params.get("at", 0.5))
        result = split_path(doc, path_id=path_id, new_id=params.get("new_id", "tail"), at=at)
        return {"document": flow.dumps_paths(result)}


class RenderStrokes(BaseNode):
    NODE_NAME = "RenderStrokes"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Paint visible paths onto a color or image"
    DETAILS = "Wire ImageReader.image to the optional background port to overlay edited strokes at their original size."

    @classmethod
    def define_inputs(cls):
        return [_port_document(), PortDefinition("background", DataType.IMAGE, "Optional same-size image.", optional=True)]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "RGB float32 C,H,W in [0,1] for ImageWriter or Visualize.")]

    @classmethod
    def define_params(cls):
        return [ParamDefinition("paper", ParamType.STRING, "#ffffff", "Background color if no background is wired.")]

    def execute(self, inputs, params):
        flow = _engine()
        doc = flow.loads_paths(inputs["document"])
        bg = inputs.get("background")
        if bg is not None:
            bg = to_rgb_u8(bg, expected_hw=(doc.height, doc.width))
        else:
            bg = params.get("paper", "#ffffff")
            if not isinstance(bg, str):
                raise ValueError("Paper color must be #rrggbb")
        rgb = flow.render_paths(doc, background=bg)
        return {"image": from_rgb_u8(rgb)}
