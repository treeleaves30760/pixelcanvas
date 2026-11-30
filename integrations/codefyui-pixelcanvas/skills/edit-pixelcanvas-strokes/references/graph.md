# From an image to a repeatable edit

| Use | Node | Keep |
| --- | --- | --- |
| Extract colored centerlines from an image | `pixelcanvas:TraceStrokes` | The original image and the unedited document |
| Find candidate IDs | `pixelcanvas:InspectStrokes` | A short report for a region or selection |
| Find visible centerlines near a point and their fraction along the path | `pixelcanvas:PickStroke` | Candidate report. The closest hit is not an object label; at an endpoint there's nothing to split. |
| Cut one path into separately editable pieces | `pixelcanvas:SplitStroke` | Original prefix ID plus a fresh suffix ID; `at` is a fraction of path length, not a pixel coordinate |
| Change only those paths | `pixelcanvas:EditStrokes` | The new document on a separate branch |
| Draw the result | `pixelcanvas:RenderStrokes` | A rendered IMAGE for preview or output |

The image ports use CodefyUI's RGB image tensor. The document ports use a JSON string: ordering, IDs, path coordinates, widths and colors travel with it. Pass it directly between nodes instead of copying arrays of points into chat. IDs identify paths in **that document**, not semantic objects across different traces. A stable workflow saves the document or fixes the source image and trace settings.

To edit ink associated with a photo region, connect the same source to `RecolorRegion` and `TraceStrokes`. Wire `RecolorRegion.mask` into `EditStrokes.mask` and `TraceStrokes.document` into `EditStrokes.document`, as in the **Re-ink only the mug's glaze lines** gallery graph. The mask is a full-size one-channel image, not a small preview and not the recolored RGB image. A value at least 0.5 at the halfway anchor selects a whole path; an active ID or box selection narrows this further. A path crossing the mask is not necessarily selected. To pull the centre of a chosen path rather than translate the entire line, choose `bend` and set `dx`, `dy` in canvas pixels; check that both endpoints stayed put.

Document geometry uses image pixels with x right, y down and origin at the top left. A selection box tests the point halfway along a path's length; it does not clip the path at the edge of the box. Moving a selected rim is not moving the cup in the underlying photo. Check the live node descriptions for the units of each control. The original PixelCanvas project CLI also has normalized 0–1000 coordinates; don't copy those numbers blindly into a pixel-valued port.
