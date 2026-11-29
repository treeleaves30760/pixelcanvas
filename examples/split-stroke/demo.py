"""Run the cup / ledge example through the installed pixelcanvas CLI and check the result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def demo(out):
    out.mkdir(parents=True, exist_ok=True)
    source = HERE / 'input.json'
    original_bytes = source.read_bytes()
    src = os.path.relpath(source, out)

    def strokes(*args):
        subprocess.run([sys.executable, '-m', 'pixelcanvas', 'strokes', *args], cwd=out, check=True)

    strokes('split', src, '--id', 'wall-and-ledge', '--new-id', 'ledge', '--at', '.5', '--out', 'split.json')
    split_bytes = (out / 'split.json').read_bytes()
    strokes('edit', 'split.json', '--ids', 'ledge', '--color', '#D26A39', '--width-scale', '2', '--out', 'amber.json')
    for name, drawing in [('before', src), ('split', 'split.json'), ('amber', 'amber.json')]:
        strokes('render', drawing, '--background', '#FFFAEF', '--out', name + '.png')
    check(source.read_bytes() == original_bytes and (out / 'split.json').read_bytes() == split_bytes,
          'an input file changed')

    old = json.loads(original_bytes)['paths']
    split = json.loads(split_bytes)['paths']
    edit = json.loads((out / 'amber.json').read_bytes())['paths']
    i = next(i for i, p in enumerate(old) if p['id'] == 'wall-and-ledge')
    head, tail = split[i:i + 2]
    check(split[:i] + split[i+2:] == old[:i] + old[i+1:], 'split changed another record or paint order')
    for fragment, section, name in [(head, slice(None, 5), 'wall-and-ledge'), (tail, slice(4, None), 'ledge')]:
        check(fragment == dict(old[i], id=name, points=old[i]['points'][section], widths=old[i]['widths'][section]),
              'wrong fragment, cut point or inherited style')
    check(edit == split[:i+1] + [dict(tail, color=[210,106,57], widths=[2*w for w in tail['widths']])] + split[i+2:],
          'restyle must change only the new tail')

    def pixels(name):
        with Image.open(out / (name + '.png')) as im:
            return np.array(im.convert('RGB'))

    before, plain, amber = (pixels(name) for name in ('before', 'split', 'amber'))
    changed = np.any(plain != amber, axis=2)
    # Exclude the join and both end caps: real change on the tabletop, not just an AA seam.
    interior = int(changed[144:159, 190:257].sum())
    outside = int(changed.sum() - changed[143:160, 172:272].sum())
    check(interior > 200 and outside == 0, 'no useful local edit, or pixels changed outside the ledge')
    print(f'Source and split JSON kept. {len(old)-1} unrelated records unchanged.\n'
          f'Split alone: {np.any(before != plain, axis=2).sum()} pixels differ from input.\n'
          f'Tail restyle vs split: {changed.sum()} changed pixels; {interior} inside the ledge, {outside} outside its window.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='directory for generated JSON and PNG files')
    demo(parser.parse_args().out)
