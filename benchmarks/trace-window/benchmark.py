"""Explicit-window trace benchmark (CPU). See README.md and PROTOCOL.md for the design."""
import os

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import argparse
import csv
from contextlib import ExitStack
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from fixtures import FAMILIES, PAD, SEEDS, SIZES, make
from metrics import centres, dist, score

HERE = Path(__file__).resolve().parent
METHODS = ('global', 'reference', 'region')
COLUMNS = ('family seed side method box pred_px target_px fp15 fn15 p15 r15 p0 r0 p3 r3 iou '
           'paint_extra paint_missing edge_fp edge_fn edge_area interior_fp interior_area neg_fp '
           'neg_area spill spill_unmatched gaps_inked gaps_n dots_hit dots_n paths points bytes '
           'overlap_painted_global_region seconds json_sha256').split()


def emit(row):
    """Stable, compact cells; blank = undefined, never a perfect control score."""
    return {k: (','.join(map(str, row[k])) if k == 'box' else
                format(row[k], '.7f') if isinstance(row[k], float) else row[k]) for k in COLUMNS}


def read_engine(checkout, allow_drift):
    if checkout:
        sys.path.insert(0, str(checkout.resolve()))
    import pixelcanvas.stroke_flow as flow
    import pixelcanvas.stroke_region as api

    engine = Path(api.__file__).resolve().parent
    if checkout and engine.parent != checkout.resolve():
        raise SystemExit('Wrong Python package: --engine must point to a PixelCanvas checkout root.')
    reference = json.loads((HERE / 'reference-meta.json').read_text())
    changed = []
    for name, expected in reference['sources'].items():
        # git may check text out with CRLF on Windows; our pinned hashes describe LF source.
        actual = hashlib.sha256((engine/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if actual != expected:
            changed.append(name)
    if changed and not allow_drift:
        raise SystemExit('Engine differs from reference (' + ', '.join(changed) +
                         '). Use the documented pin or explicitly use --allow-engine-drift.')
    if changed:
        print('Exploratory run: changed source bytes in', ', '.join(changed))
    return flow, api


def run(engine, api, method, sc):
    if method == 'global':
        return engine.trace_paths(sc.rgb, max_paths=1000)
    if method == 'region':
        return api.trace_region(sc.rgb, box=sc.box, max_paths=1000)
    x, y, right, bottom = sc.box
    crop = engine.trace_paths(sc.rgb[y:bottom, x:right], max_paths=1000)
    paths = [dataclasses.replace(p, points=[(x+px, y+py) for px, py in p.points]) for p in crop.paths]
    return engine.StrokeDocument(sc.rgb.shape[1], sc.rgb.shape[0], paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, help='PixelCanvas checkout root; default: package installed in this Python')
    parser.add_argument('--out', type=Path, required=True, help='new output CSV (never overwritten)')
    parser.add_argument('--allow-engine-drift', action='store_true', help='explicitly compare a changed engine version')
    parser.add_argument('--append-out', type=Path, help='optional new CSV: actual global + region append composition')
    args = parser.parse_args()
    engine, api = read_engine(args.engine, args.allow_engine_drift)
    cv2.setNumThreads(1)
    warmup = make(1536, 111, 'wires')
    for method in METHODS:
        run(engine, api, method, warmup)
    del warmup
    deltas = {k: [] for k in ('glyphs', 'wires')}
    precisions = {k: [] for k in deltas}
    identity = blank_empty = count = 0
    with ExitStack() as stack:
        f = stack.enter_context(args.out.open('x', encoding='utf-8', newline=''))
        app_writer = None
        if args.append_out:
            app_file = stack.enter_context(args.append_out.open('x', encoding='utf-8', newline=''))
            app_writer = csv.writer(app_file)
            app_writer.writerow(['family', 'seed', 'side', 'paint_extra', 'paint_missing', 'iou'])
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for family in FAMILIES:
            for seed in SEEDS:
                for side in SIZES:
                    scene = make(side, seed, family)
                    x, y, right, bottom = scene.box
                    dtruth = dist(scene.centres)
                    rows, layers, in_box = {}, {}, {}
                    for j in range(len(METHODS)):
                        method = METHODS[(count+j) % len(METHODS)]
                        start = time.perf_counter()
                        doc = run(engine, api, method, scene)
                        seconds = time.perf_counter() - start
                        if (doc.width, doc.height) != (side, side):
                            raise ValueError('Wrong canvas dimensions')
                        if app_writer and method != 'reference':
                            layers[method] = doc
                        text = engine.dumps_paths(doc).encode('utf-8')
                        pred = centres(doc, scene.box)
                        pixels = engine.render_paths(doc, background=None)
                        alpha = pixels[y-PAD:bottom+PAD, x-PAD:right+PAD, 3] >= 128
                        del pixels
                        if method != 'reference':
                            in_box[method] = alpha[PAD:-PAD, PAD:-PAD]
                        rows[method] = dict(family=family, seed=seed, side=side, method=method,
                                            box=scene.box, paths=len(doc.paths),
                                            points=sum(len(p.points) for p in doc.paths), bytes=len(text),
                                            seconds=seconds, json_sha256=hashlib.sha256(text).hexdigest(),
                                            **score(scene, pred, alpha, dtruth))
                    overlap = int((in_box['global'] & in_box['region']).sum())
                    for method in METHODS:
                        rows[method]['overlap_painted_global_region'] = overlap
                        writer.writerow(emit(rows[method]))
                    ref, loc, base = (rows[k] for k in ('reference', 'region', 'global'))
                    identity += int(ref['json_sha256'] == loc['json_sha256'])
                    if family == 'blank':
                        blank_empty += int(loc['pred_px'] == 0)
                    if family in deltas:
                        deltas[family].append(loc['r15'] - base['r15'])
                        precisions[family].append(loc['p15'] or 0.0)
                    if app_writer:
                        both = api.append_paths(layers['global'], layers['region'], prefix='roi_')
                        painted = engine.render_paths(both, background=None)[y:bottom, x:right, 3] >= 128
                        truth = scene.footprint[PAD:-PAD, PAD:-PAD]
                        union = int((painted | truth).sum())
                        app_writer.writerow([family, seed, side, int((painted & ~truth).sum()),
                                             int((~painted & truth).sum()),
                                             format((painted & truth).sum()/union, '.7f') if union else None])
                    count += 1
            print(f'{family}: {count}/96 paired cases complete', flush=True)
    print(f'Reference / region identical documents on this run: {identity}/96; clean blank: {blank_empty}/16')
    for family, values in deltas.items():
        print(f'{family}: recall gain={np.mean(values):.3f}, wins={sum(v>0 for v in values)}/16, '
              f'local precision={np.mean(precisions[family]):.3f}')


if __name__ == '__main__':
    main()
