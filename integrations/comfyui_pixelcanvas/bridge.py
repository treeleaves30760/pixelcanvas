"""Transport one opaque document batch through ordinary (non-list) Comfy sockets."""
from __future__ import annotations

import re

import numpy as np
import torch
from pixelcanvas.stroke_flow import MAX_JSON_BYTES, MAX_SIDE, dumps_paths, loads_paths

DOCUMENT = "PIXELCANVAS_DOCUMENT"
MAX_BATCH = 8
MAX_BATCH_PIXELS = 4_194_304
MAX_TEXT_BYTES = 16 * 1024 * 1024


def _dimensions(batch, height, width):
    if not 1 <= batch <= MAX_BATCH:
        raise ValueError(f"PixelCanvas needs 1..{MAX_BATCH} frames per batch")
    if min(height, width) < 1 or max(height, width) > MAX_SIDE or batch * height * width > MAX_BATCH_PIXELS:
        raise ValueError(f"PixelCanvas canvas limit: sides 1..{MAX_SIDE}, at most {MAX_BATCH_PIXELS} pixels per batch")


_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _check_tensor(value, name, shape_ok, layout, extra_dtype):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided or not shape_ok(value.shape):
        raise ValueError(f"PixelCanvas {name} must be a strided tensor {layout}")
    if value.device.type == "meta":
        raise ValueError(f"PixelCanvas {name} must contain pixel data, not a meta tensor")
    if value.dtype not in (*_FLOAT_DTYPES, extra_dtype):
        alternative = "a uint8" if extra_dtype == torch.uint8 else "a boolean"
        raise ValueError(f"PixelCanvas {name} needs a normalized float or {alternative} tensor")


def _normalized(tile, name):
    dtype = torch.float32 if tile.dtype == torch.bfloat16 else tile.dtype
    values = tile.to(device="cpu", dtype=dtype).numpy()
    if not (values.min() >= 0 and values.max() <= 1):
        raise ValueError(f"PixelCanvas floating {name} values must be finite and in [0, 1]")
    return values


def mask_frames(mask, expected_bhw):
    """Pair a BHW mask with equal-size documents; never resize or repeat a frame."""
    _check_tensor(mask, "MASK", lambda shape: tuple(shape) == expected_bhw,
                  "[batch, height, width] matching the documents exactly", torch.bool)
    _dimensions(*mask.shape)
    for frame in mask.detach():
        yield frame.cpu().numpy() if frame.dtype == torch.bool else _normalized(frame, "MASK") >= 0.5


def image_frames(image):
    """Yield CPU HWC RGB uint8 frames in input order, with no mutation or implicit resize."""
    _check_tensor(image, "IMAGE", lambda shape: len(shape) == 4 and shape[-1] == 3,
                  "[batch, height, width, 3] in RGB order", torch.uint8)
    _dimensions(*image.shape[:3])
    for frame in image.detach():
        if frame.dtype == torch.uint8:
            # The trace receives owned memory even for a contiguous CPU tensor.
            yield frame.cpu().contiguous().numpy().copy()
        else:
            # Quantize in strips: retain float64 accuracy without a frame-sized float64 copy.
            out = np.empty(tuple(frame.shape), np.uint8)
            for y in range(0, frame.shape[0], 32):
                values = _normalized(frame[y:y + 32], "IMAGE")
                scaled = np.multiply(values, 255.0, dtype=np.float64)
                np.rint(scaled, out=scaled)
                out[y:y + 32] = scaled
            yield out


def decode_batch(documents):
    if not isinstance(documents, tuple) or not 1 <= len(documents) <= MAX_BATCH:
        raise ValueError("Expected a PixelCanvas document batch; use Trace or Import")
    if any(not isinstance(s, str) for s in documents) or sum(map(len, documents)) > MAX_TEXT_BYTES:
        raise ValueError("Invalid or oversized PixelCanvas document batch")
    docs = tuple(loads_paths(s) for s in documents)
    _dimensions(len(docs), docs[0].height, docs[0].width)
    if any((d.height, d.width) != (docs[0].height, docs[0].width) for d in docs):
        raise ValueError("All documents in a Comfy IMAGE batch must have the same canvas dimensions")
    return docs


def encode_batch(docs):
    strings = tuple(dumps_paths(doc) for doc in docs)
    # Canonical dumps are ASCII. Account for the optional JSON array delimiters.
    if sum(map(len, strings)) + len(strings) + 1 > MAX_TEXT_BYTES:
        raise ValueError("PixelCanvas batch exceeds the 16 MiB portable text limit; use fewer frames")
    return strings


def portable_text(documents):
    return documents[0] if len(documents) == 1 else "[" + ",".join(documents) + "]"


_WS = re.compile(r"[ \t\r\n]*")
_BOUNDARIES = re.compile(r'"|\\.|[{}]', re.DOTALL)


def _array_elements(text, opening):
    """Slice original object texts so core size/structure checks precede every JSON parse."""
    elements = []
    pos = opening + 1
    while True:
        start = _WS.match(text, pos).end()
        if len(elements) >= MAX_BATCH or text[start:start + 1] != "{":
            raise ValueError(f"A JSON batch needs 1..{MAX_BATCH} document objects")
        depth, quoted = 0, False
        for match in _BOUNDARIES.finditer(text, start, start + MAX_JSON_BYTES):
            token = match[0]
            if token == '"':
                quoted = not quoted
            elif not quoted and token == "{":
                depth += 1
            elif not quoted and token == "}":
                depth -= 1
                if depth == 0:
                    end = match.end()
                    break
        else:
            raise ValueError("Oversized or unterminated document in JSON batch")
        elements.append(text[start:end])
        pos = _WS.match(text, end).end()
        delimiter = text[pos:pos + 1]
        if delimiter == "]" and _WS.match(text, pos + 1).end() == len(text):
            return tuple(elements)
        if delimiter != ",":
            raise ValueError("Expected ',' or ']' after the document in the JSON batch")
        pos += 1


def import_text(text):
    if not isinstance(text, str) or len(text) > MAX_TEXT_BYTES or len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError("Expected at most 16 MiB of PixelCanvas JSON text")
    start = _WS.match(text).end()
    strings = _array_elements(text, start) if text[start:start + 1] == "[" else (text,)
    return encode_batch(decode_batch(strings))
