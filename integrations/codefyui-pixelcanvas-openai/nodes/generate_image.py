"""An explicitly paid, worker-side OpenAI Images node. No I/O at import time."""

import base64
import http.client
import io
import json
import os
from queue import SimpleQueue
import re
import ssl
import time

import numpy as np
from PIL import Image
import torch

from app.core.node_base import BaseNode, DataType, ParamDefinition, ParamType, PortDefinition


_KEY_ENV = "PIXELCANVAS_OPENAI_IMAGE_KEY"
_DEFAULT_MODEL = "gpt-image-2.5-flare"
_SIDE = 1024
_MAX_PNG = 6 * 1024 * 1024
_MAX_BODY = 4 * ((_MAX_PNG + 2) // 3) + 64 * 1024
_TIMEOUT = 180


# CodefyUI retries with fresh instances and shallow copies of the run context.
# A queue lends the claims table to one worker thread at a time. Nothing holds
# the queue while doing I/O. Only bounded run/node IDs are kept, never keys,
# prompts, or images. No eviction: an unknown outcome still consumes budget.
_CLAIMS = SimpleQueue()
_CLAIMS.put(set())


class ImageRequestError(ValueError):
    """Only fixed, user-facing messages; never include upstream bodies or secrets."""


def _request_params(inputs, params):
    if params.get("allow_paid_request") is not True:
        raise ImageRequestError("Paid image generation is off. Review the prompt and enable allow_paid_request.")
    prompt = inputs.get("prompt", params.get("prompt", ""))
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 8192 or not prompt.strip():
        raise ImageRequestError("Supply a nonblank prompt of at most 8192 characters.")
    model = params.get("model", _DEFAULT_MODEL)
    if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", model):
        raise ImageRequestError("Enter an OpenAI image model ID, not an endpoint or URL.")
    return {"prompt": prompt, "model": model, "n": 1, "size": "1024x1024", "output_format": "png", "quality": "low"}


def _claim(context):
    budget = os.getenv("PIXELCANVAS_OPENAI_MAX_CALLS", "8")
    if not re.fullmatch(r"[1-9][0-9]{0,2}", budget) or int(budget) > 256:
        raise ImageRequestError("Set the worker's PIXELCANVAS_OPENAI_MAX_CALLS to an integer from 1 to 256.")
    if context is None or not all(isinstance(s, str) and 0 < len(s) <= 512
                                  for s in (context.execution_id, context.current_node_id)):
        raise ImageRequestError("Image generation requires an identified CodefyUI execution context.")
    identity = (context.execution_id, context.current_node_id)
    claims = _CLAIMS.get()
    try:
        if context.should_stop():
            raise ImageRequestError("Run stopped before image generation.")
        if identity in claims:
            raise ImageRequestError("Image generation was already attempted by this node in this run; not resending.")
        if len(claims) >= int(budget):
            raise ImageRequestError("Worker image request budget exhausted. Check usage before resetting the worker.")
        claims.add(identity)
    finally:
        _CLAIMS.put(claims)


def _read_body(response, deadline):
    if response.status != 200:
        raise ImageRequestError(f"OpenAI Images returned HTTP {response.status}.")
    content_type = response.getheader("Content-Type", "").partition(";")[0].strip().lower()
    encoding = response.getheader("Content-Encoding", "identity").strip().lower()
    if content_type != "application/json" or encoding != "identity":
        raise ImageRequestError("Expected an uncompressed OpenAI Images JSON response.")
    length = response.getheader("Content-Length")
    if length is not None and (not re.fullmatch(r"[0-9]{1,10}", length) or int(length) > _MAX_BODY):
        raise ImageRequestError("Invalid or oversized OpenAI Images response length.")
    body = bytearray()
    while len(body) <= _MAX_BODY:
        if time.monotonic() >= deadline:
            raise ImageRequestError("OpenAI Images timed out.")
        chunk = response.read1(min(64 * 1024, _MAX_BODY + 1 - len(body)))
        if time.monotonic() >= deadline:
            raise ImageRequestError("OpenAI Images timed out.")
        if not chunk:
            if length is not None and len(body) != int(length):
                raise ImageRequestError("Incomplete OpenAI Images response.")
            return body
        body.extend(chunk)
    raise ImageRequestError("OpenAI Images response exceeds the byte limit.")


def _generate(body, key):
    # http.client connects directly and does not follow redirects. Set the TLS
    # context explicitly: no HTTP proxy, alternate base URL, or TLS key log.
    conn = None
    deadline = time.monotonic() + _TIMEOUT
    try:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        tls.load_default_certs()
        conn = http.client.HTTPSConnection("api.openai.com", port=443, timeout=_TIMEOUT, context=tls)
        conn.set_debuglevel(0)
        conn.request("POST", "/v1/images/generations", json.dumps(body).encode("utf-8"), headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        })
        with conn.getresponse() as response:
            return _read_body(response, deadline)
    except (OSError, http.client.HTTPException):
        raise ImageRequestError("OpenAI Images connection failed.") from None
    finally:
        if conn is not None:
            conn.close()


def _decode_image(body):
    try:
        result = json.loads(body)
        rows = result["data"]
        if not isinstance(rows, list) or len(rows) != 1:
            raise ValueError
        encoded = rows[0]["b64_json"]
        if not isinstance(encoded, str) or not 0 < len(encoded) <= 4 * ((_MAX_PNG + 2) // 3):
            raise ValueError
        png = base64.b64decode(encoded, validate=True)
        if len(png) > _MAX_PNG:
            raise ValueError
        # Reject wrong dimensions before asking the PNG decoder to allocate.
        if png[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or png[16:24] != _SIDE.to_bytes(4, "big") * 2:
            raise ValueError
        with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
            if image.size != (_SIDE, _SIDE) or image.is_animated:
                raise ValueError
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    except (ValueError, KeyError, TypeError, OSError, SyntaxError, RecursionError, Image.DecompressionBombError):
        raise ImageRequestError("Expected one inline 1024x1024 PNG in data[0].b64_json.") from None
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().to(torch.float32).div_(255)


class GenerateImageNode(BaseNode):
    NODE_NAME = "GenerateImage"
    CATEGORY = "Pixelcanvas"
    DESCRIPTION = "Generate one image using the worker's OpenAI account (paid)"
    DETAILS = "Enable allow_paid_request only on a trusted worker. Each execution sends the prompt to OpenAI."
    cacheable = False

    @classmethod
    def define_inputs(cls):
        return [PortDefinition("prompt", DataType.STRING, "Optional prompt replacing the prompt parameter.", optional=True)]

    @classmethod
    def define_outputs(cls):
        return [PortDefinition("image", DataType.IMAGE, "RGB float32 tensor, (3, 1024, 1024) in [0, 1].")]

    @classmethod
    def define_params(cls):
        return [
            ParamDefinition("prompt", ParamType.STRING, "", "What to generate. Connected prompt input takes precedence."),
            ParamDefinition("model", ParamType.STRING, _DEFAULT_MODEL, "An Images API model your account can use for PNG generation."),
            ParamDefinition("allow_paid_request", ParamType.BOOL, False, "Permit one potentially billable request each execution."),
        ]

    def execute(self, inputs, params, progress_callback=None, *, context=None):
        body = _request_params(inputs, params)
        key = os.getenv(_KEY_ENV, "")
        if not re.fullmatch(r"[!-~]{1,512}", key):
            raise ImageRequestError("Configure PIXELCANVAS_OPENAI_IMAGE_KEY on the execution worker, not in the graph.")
        _claim(context)
        return {"image": _decode_image(_generate(body, key))}
