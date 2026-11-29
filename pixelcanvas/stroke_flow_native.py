"""Read literal stroke trajectories from one applied project's paint step, without replaying it.

Native v1 JSON stores working-pixel coordinates, not normalized tool coordinates. This bridge
reads only local history metadata, journal metadata and the step's fixed-name gzip JSON ops file.
It never loads a raster, mask, cache, executable object, journal-supplied filename or redo snapshot.
"""
from __future__ import annotations

import base64
import os
import stat
import zlib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import stroke_flow_doc as schema

MAX_STEP = 999_999
MAX_COMPRESSED = 8 << 20
MAX_DECOMPRESSED = 16 << 20
MAX_METADATA = 4 << 20
MAX_NATIVE_OPS = 8192
_OTHER = {"fill", "blend", "retouch", "spray"}


def _read(root, names, cap):
    """Fixed local regular files only; never request more than cap+1 bytes from the OS."""
    flags = os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0)
    if os.open in os.supports_dir_fd and hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'):
        # Pin directory descriptors: a renamed directory or symlink cannot redirect a child lookup.
        flags |= os.O_NOFOLLOW
        with ExitStack() as stack:
            parent = os.open(root, flags | os.O_DIRECTORY)
            stack.callback(os.close, parent)
            for name in names[:-1]:
                parent = os.open(name, flags | os.O_DIRECTORY, dir_fd=parent)
                stack.callback(os.close, parent)
            fd = os.open(names[-1], flags, dir_fd=parent)
    else:
        p = root
        for component in (root, *(root.joinpath(*names[:i]) for i in range(1, len(names) + 1))):
            s = component.lstat()
            if stat.S_ISLNK(s.st_mode) or getattr(s, 'st_file_attributes', 0) & 0x400:
                raise ValueError("native step inputs must not be symbolic links or reparse points")
            p = component
        if not p.is_file():
            raise ValueError("native step input must be a regular file")
        fd = os.open(p, flags)
    with os.fdopen(fd, 'rb') as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > cap:
            raise ValueError("native step input must be a bounded regular file")
        b = f.read(cap + 1)
    if len(b) > cap:
        raise ValueError("native step file exceeds byte limit")
    return b


def _json(data):
    import json
    # Native arrays normally use base64. Bound structural overhead even if a file contains
    # thousands of lists/objects instead. Never import the native ops replay deserializer.
    if (data.count(b'{') + data.count(b'[') > 100_000 or data.count(b',') > 600_000):
        raise ValueError("native step JSON exceeds structure limit")
    try:
        val = json.loads(data.decode('utf-8'), object_pairs_hook=schema._object,
                         parse_int=schema._json_int, parse_float=schema._json_float, parse_constant=schema._json_float)
    except RecursionError as exc:
        raise ValueError("native step JSON nesting too deep") from exc
    if not isinstance(val, dict):
        raise ValueError("expected a native step JSON object")
    return val


def _unzip(b):
    try:
        decoder = zlib.decompressobj(wbits=31)
        data = decoder.decompress(b, MAX_DECOMPRESSED + 1)
    except zlib.error as exc:
        raise ValueError("invalid gzip step file") from exc
    if len(data) > MAX_DECOMPRESSED:
        raise ValueError("native step exceeds decompressed byte limit")
    if not decoder.eof or decoder.unused_data:
        raise ValueError("truncated or trailing gzip step data")
    return data


def _applied(root, step):
    data = _json(_read(root, ('history', 'stack.json'), MAX_METADATA))
    counter = schema._int(data.get('counter'), 0, MAX_STEP, 'history counter')
    def ids(key):
        seq = schema._seq(data.get(key), 0, 100_000, key)
        return [schema._int(i, 1, counter, 'history step') for i in seq]
    done, undone = ids('applied'), ids('undone')
    if len(set(done + undone)) != len(done) + len(undone):
        raise ValueError("duplicate or conflicting native step history")
    if step not in done:
        raise ValueError(f"step {step} is not applied")


def _journal_ops(root, step):
    # abort_step rolls back the counter but does not remove the archive: a reused number
    # might now refer to a non-paint transaction. Confirm the committed journal record.
    data = _read(root, ('journal.jsonl',), MAX_METADATA)
    if data.count(b'\n') > 100_000:
        raise ValueError("native journal exceeds entry limit")
    entry = None
    for line in data.splitlines():
        item = _json(line)
        if type(item.get('step')) is int and item['step'] == step:
            entry = item
    if entry is None or entry.get('ops') != f'ops/{step:04d}.json.gz':
        raise ValueError(f"step {step} has no matching committed native ops archive")
    return schema._int(entry.get('n_ops'), 0, MAX_NATIVE_OPS, 'journal op count')


def _canvas(root, step):
    state = _json(_read(root, ('history', str(step), 'before', 'state.json'), MAX_METADATA))
    schema._int(state.get('version'), 1, 1, 'state version')
    # OpenCV's native canvas dimensions are signed ints. We do not allocate this
    # working raster; only the delivered dimensions are subject to the portable pixel cap.
    max_side = int(np.iinfo(np.int32).max)
    w = schema._int(state.get('width'), 1, max_side, 'working width')
    h = schema._int(state.get('height'), 1, max_side, 'working height')
    scale = schema._int(state.get('work_scale', 1), 1, min(w, h), 'work_scale')
    deliver = state.get('deliver', [round(w / scale), round(h / scale)])
    dw, dh = schema._size(*schema._seq(deliver, 2, 2, 'deliver'))
    if w != dw * scale or h != dh * scale:
        raise ValueError("working canvas and delivered size do not agree with work_scale")
    return dw, dh, scale


def _array(raw, dtype, cols, rows, limit, name):
    """A little-endian native array, or the ops API's explicit JSON list form. Check shape
    before constructing arrays; in particular never expand an untrusted n/counts vector."""
    dt = np.dtype(dtype)
    limit = min(limit, rows) if rows is not None else limit
    if isinstance(raw, str):
        max_bytes = limit * cols * dt.itemsize
        if len(raw) > 4 * ((max_bytes + 2) // 3):
            raise ValueError(f"{name} exceeds native array budget")
        b = base64.b64decode(raw, validate=True)
        stride = dt.itemsize * cols
        if len(b) > max_bytes or len(b) % stride:
            raise ValueError(f"invalid {name} byte length")
        a = np.frombuffer(b, dt).reshape(-1, cols)
    else:
        flat = cols == 1 or (isinstance(raw, list) and raw and not isinstance(raw[0], list))
        stride = cols if flat else 1
        seq = schema._seq(raw, 1, limit * stride, name)
        if len(seq) % stride or (rows is not None and len(seq) != rows * stride):
            raise ValueError(f"invalid {name} row count")
        def scalar(v):
            if dt.kind in 'iu':
                lim = np.iinfo(dt)
                return schema._int(v, int(lim.min), int(lim.max), name)
            return schema._number(v, -1e30, 1e30, name)
        if flat:
            vals = [scalar(v) for v in seq]
        else:
            vals = [[scalar(v) for v in schema._seq(row, cols, cols, name)] for row in seq]
        a = np.asarray(vals, dt).reshape(-1, cols)
    if len(a) < 1 or (rows is not None and len(a) != rows) or not np.isfinite(a).all():
        raise ValueError(f"invalid or nonfinite {name}")
    return a if cols != 1 else a[:, 0]


def _widths(raw, n):
    if type(raw) in (int, float):
        w = schema._number(raw, 0, 1e30, 'width')
        return np.full(n, w, np.float64)
    widths = _array(raw, '<f4', 1, None, n, 'widths').astype(np.float64)
    if len(widths) not in (1, n):
        raise ValueError("invalid width count")
    return np.broadcast_to(widths, (n,))


def _pigments(raw, n):
    if isinstance(raw, list) and len(raw) == 3 and type(raw[0]) in (int, float):
        return np.asarray([schema._number(v, 0, 255, 'color') for v in raw])
    return _array(raw, 'u1', 3, n, n, 'station colors')


def _convert(ops, step, scale):
    included, omitted = Counter(), Counter()
    paths = []
    points = 0
    station = erase = translucent = 0
    brushes = Counter()
    for i, d in enumerate(ops, start=1):
        kind = d.get('op') if isinstance(d, dict) else None
        if not isinstance(kind, str) or kind not in _OTHER | {'stroke', 'streak'}:
            raise ValueError("unsupported native op encoding (expected a v1 op tag)")
        if kind in _OTHER:
            omitted[kind] += 1
            continue  # Do not decode masks, dabs, retouch sizes, or other non-path payloads.
        included[kind] += 1
        packed = kind == 'streak'
        point_limit = schema.MAX_POINTS - points
        if not packed:
            point_limit = min(point_limit, schema.MAX_PATH_POINTS)
        pts = _array(d.get('pts'), '<f4', 2, None, point_limit, 'points').astype(np.float64) / scale
        points += len(pts)
        if packed:
            counts = _array(d.get('n'), '<i4', 1, None, schema.MAX_PATHS - len(paths), 'station counts')
            if (counts < 2).any() or (counts > schema.MAX_PATH_POINTS).any() or int(counts.sum(dtype=np.int64)) != len(pts):
                raise ValueError("invalid packed streak station counts")
        else:
            counts = [len(pts)]
        if len(paths) + len(counts) > schema.MAX_PATHS:
            raise ValueError("too many native paths")
        widths = _widths(d.get('w', 2.0), len(pts)) / scale
        colors = _pigments(d.get('c', None if packed else [0, 0, 0]), len(pts))
        if packed and 'w' not in d:
            raise ValueError("streak is missing station widths")
        if not packed:
            preset = d.get('b', 'pen')
            if not isinstance(preset, str) or not 0 < len(preset) <= 32 or not preset.isascii() or not preset.isalnum():
                raise ValueError("invalid native brush name")
            if preset != 'liner':
                brushes[preset] += 1
            translucent += schema._number(d.get('o', 1), 0, 1, 'opacity') < 1
            flag = d.get('e', 0)
            erase += schema._int(int(flag) if type(flag) is bool else flag, 0, 1, 'erase')
        j = 0
        for k, n in enumerate(counts, 1):
            sl = slice(j, j + int(n))
            ident = f'n{step}-o{i}' + (f'-s{k}' if packed else '')
            col = colors
            if colors.ndim == 2:
                col = np.median(colors[sl], axis=0)
                station += 1
            color = tuple(int(v) for v in np.rint(col))
            paths.append(schema.StrokePath(ident, pts[sl].tolist(), widths[sl].tolist(), color))
            j = sl.stop
    if not paths:
        other = ', '.join(f'{kind}: {count}' for kind, count in sorted(omitted.items())) or 'empty ops list'
        raise ValueError(f"step has no stroke or streak geometry ({other})")
    notes = ["Geometry only: literal centers and diameters, with one rounded RGB pigment per path.",
             "Clipping, alpha lock, layer composition, brush texture/taper, opacity and erase effects are not replayed."]
    if brushes:
        summary = ', '.join(f'{kind}: {n}' for kind, n in sorted(brushes.items()))
        notes.append(f"Native brush presets rendered with a liner instead: {summary}.")
    if translucent:
        notes.append(f"{translucent} strokes with reduced opacity are represented as opaque paths.")
    if station:
        notes.append(f"{station} paths use the per-channel median of their station colors.")
    if erase:
        notes.append(f"{erase} eraser trajectories are shown as positive liner strokes.")
    if omitted:
        notes.append("Non-path operations were omitted; the result is not a rendering of the painted layer.")
    return paths, dict(step=step, work_scale=scale, native_ops=len(ops), paths=len(paths), points=points,
                       included=dict(included), omitted=dict(omitted), notes=notes)


def from_step(project, step: int, *, geometry_only=False):
    """Extract one applied step as (immutable StrokeDocument, JSON-ready conversion report).

    Explicit geometry_only=True opts in to positive, opaque liner geometry rather than the
    original clipped/composited layer. IDs encode the native one-based op and packed-stroke
    ordinal. Exported (x, y) coordinates and stroke diameters are in delivered pixels:
    each native point and width is divided by the work scale in the step's own before-state.
    Invalid, missing or oversized step data raises ValueError. No project files are written.
    """
    if geometry_only is not True:
        raise ValueError("native steps require explicit --geometry-only; painted-layer parity is not available")
    step = schema._int(step, 1, MAX_STEP, 'step')
    if not isinstance(project, (str, os.PathLike)):
        raise ValueError("expected a .pixelcanvas project directory")
    root = Path(project)
    if root.suffix != '.pixelcanvas' or root.is_symlink() or not root.is_dir():
        raise ValueError("expected a local .pixelcanvas project directory (not a symlink)")
    try:
        _applied(root, step)
        expected = _journal_ops(root, step)
        w, h, scale = _canvas(root, step)
        payload = _json(_unzip(_read(root, ('ops', f'{step:04d}.json.gz'), MAX_COMPRESSED)))
        if payload.get('filter') is not None:
            raise ValueError("pixel-filter step has no portable stroke trajectories")
        ops = schema._seq(payload.get('ops'), 0, MAX_NATIVE_OPS, 'native ops')
        if len(ops) != expected:
            raise ValueError("native archive op count disagrees with the committed step")
        paths, report = _convert(ops, step, scale)
        return schema.StrokeDocument(w, h, paths), report
    except OSError as exc:
        raise ValueError(f"cannot read native step: {exc.strerror}") from exc
