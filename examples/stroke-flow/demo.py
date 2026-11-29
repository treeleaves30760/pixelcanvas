"""Trace mug.jpg, change just the warm handle marks, and verify the saved result."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pixelcanvas.stroke_flow import (
    dumps_paths, edit_paths, loads_paths, render_paths, select_paths, trace_paths,
)
from plate import comparison


HERE = Path(__file__).resolve().parent
PAPER = (255, 250, 237)
COBALT = '#304EA1'
WIDTH = 1.8
# Coordinates for this 512px input. The CLI uses 0..1000 instead: 690,360,870,680.
ANCHOR_BOX = (353.28, 184.32, 445.44, 348.16)
# A separate test window around the handle, including the ends of strokes and AA.
HANDLE_WINDOW = (340, 180, 447, 358)


def verify(ok, message):
    if not ok:
        raise AssertionError(message)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    source = HERE / 'mug.jpg'
    with Image.open(source) as image:
        rgb = np.array(image.convert('RGB'))
    doc = trace_paths(rgb)
    candidates = select_paths(doc, box=ANCHOR_BOX)
    # The turquoise table edge is visible THROUGH the handle. Do not ink it blue.
    ids = tuple(p.id for p in doc.paths if p.id in candidates and p.color[0] > max(p.color[1:]))
    verify(0 < len(ids) < len(candidates) < len(doc.paths), 'expected warm and cool paths in handle box')
    restyled = edit_paths(doc, ids=ids, color=COBALT, width_scale=WIDTH)
    verify(len(doc.paths) == len(restyled.paths), 'path count changed')
    for before, after in zip(doc.paths, restyled.paths):
        if before.id in ids:
            verify((before.id, before.points, before.hidden) == (after.id, after.points, after.hidden),
                   'path order, geometry or visibility changed')
            verify(after.color == tuple(bytes.fromhex(COBALT[1:])), 'wrong colour')
            np.testing.assert_allclose(after.widths, np.array(before.widths) * WIDTH, rtol=1e-6, atol=0)
        else:
            verify(before == after, 'unselected record changed')

    (out / 'traced.json').write_text(dumps_paths(doc), encoding='utf-8')
    saved = out / 'cobalt.json'
    saved.write_text(dumps_paths(restyled), encoding='utf-8')
    replay = loads_paths(saved.read_bytes())
    verify(dumps_paths(replay) == saved.read_text(encoding='utf-8'), 'saved JSON was not canonical')
    verify(dumps_paths(trace_paths(rgb)) == dumps_paths(doc), 'second trace changed in this environment')
    trace = render_paths(doc, background=PAPER)
    edit = render_paths(restyled, background=PAPER)
    layer = render_paths(replay, background=None)
    np.testing.assert_array_equal(edit, render_paths(replay, background=PAPER))
    np.testing.assert_array_equal(layer, render_paths(restyled, background=None))
    verify(layer.shape == rgb.shape[:2] + (4,) and 0 < np.count_nonzero(layer[..., 3]) < layer[..., 3].size,
           'expected a partially covered transparent ink layer')

    changed = np.any(trace != edit, axis=2)
    x0, y0, x1, y1 = HANDLE_WINDOW
    inside = changed[y0:y1, x0:x1]
    n = int(changed.sum())
    outside = n - int(inside.sum())
    verify(outside == 0 and n > 400, 'edit leaked outside the handle or was not visible')
    excluded = [p.id for p in doc.paths if p.id not in ids]
    # Independently render just the paths we promised to keep. Equal even INSIDE the test window.
    def keep(d):
        return render_paths(edit_paths(d, ids=ids, hidden=True), background=None)

    np.testing.assert_array_equal(keep(doc), keep(replay))
    accent_doc = edit_paths(replay, ids=excluded, hidden=True)
    accent = render_paths(accent_doc, background=None)
    on_photo = render_paths(accent_doc, background=rgb)
    photo_diff = np.any(rgb != on_photo, axis=2)
    verify(photo_diff.sum() == photo_diff[y0:y1, x0:x1].sum() > 0, 'accent leaked outside the handle')

    y, x = np.nonzero(changed)
    proof = dict(
        input='mug.jpg', input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        canvas_px=[doc.width, doc.height], trace_paths=len(doc.paths),
        trace_points=sum(len(p.points) for p in doc.paths), anchor_box_px=ANCHOR_BOX,
        box_matches=len(candidates), selection='half-arclength anchor in box AND source R > max(G, B)',
        selected_ids=ids, color=COBALT, width_scale=WIDTH, unchanged_paths=len(excluded),
        handle_test_window_px=HANDLE_WINDOW, changed_pixels=n, changed_outside_window=outside,
        changed_bbox_xyxy_exclusive=[int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
        unselected_only_rgba_equal=True, repeated_trace_json_equal=True, replay_rgb_equal=True,
        replay_rgba_equal=True, cobalt_json_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
    )
    for filename, arr in [('trace.png', trace), ('cobalt.png', edit), ('overlay.png', layer),
                          ('accent.png', accent), ('on-photo.png', on_photo)]:
        Image.fromarray(arr).save(out / filename, optimize=True)
    plate = comparison(rgb, trace, edit, proof)
    plate.save(out / 'comparison.png', optimize=True)
    plate.save(out / 'comparison.jpg', quality=91, subsampling=0, optimize=True)
    (out / 'proof.json').write_text(json.dumps(proof, indent=2) + '\n', encoding='utf-8')
    print(f"{len(ids)}/{len(doc.paths)} paths restyled; {n:,} changed pixels, all inside the handle window.\n"
          'Unselected strokes, repeated trace and both saved-JSON renders verified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'generated', help='directory for regenerated files')
    main(parser.parse_args().out)
