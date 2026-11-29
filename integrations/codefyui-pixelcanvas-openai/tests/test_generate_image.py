"""Offline wire-contract tests. All node executions have fake environment and transport."""

import base64
import io
import json
import os
import ssl
import struct
from queue import SimpleQueue
from unittest.mock import MagicMock, call, patch
import zlib

import numpy as np
import pytest
import torch
from PIL import Image
from app.config import settings
from app.core.execution_context import ExecutionContext
from app.core.graph_engine import execute_graph, validate_graph
from app.core.node_base import DataType
from app.core.node_registry import registry
from app.nodes.control.start_node import StartNode
from app.nodes.io.image_writer_node import ImageWriterNode

from nodes import generate_image as gen


# Synthetic PNG: every row starts with the PNG filter byte 0, then RGB pixels.
# Generate it here so the provider fixture isn't confused with a live model run.
def _png(width=1024, height=1024, rows=None):
    def chunk(kind, data):
        return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data))

    if rows is None:
        rows = (b"\0" + b"\x11\x7f\xff" * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!2I5B", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def _envelope(png):
    return json.dumps({"created": 1713833628, "data": [{"b64_json": base64.b64encode(png).decode("ascii")}],
                       "usage": {"total_tokens": 100}}).encode()


@pytest.fixture(autouse=True)
def wire():
    # Replace the module reference, not os.environ: no snapshot of real keys.
    claims = SimpleQueue()
    claims.put(set())
    with (patch.object(gen, "os") as env, patch.object(gen.http.client, "HTTPSConnection") as dial,
          patch.object(gen, "_CLAIMS", claims)):
        env.getenv.side_effect = {"PIXELCANVAS_OPENAI_IMAGE_KEY": "unit-test-not-a-credential"}.get
        yield env, dial


def _reply(dial, body=b"", *, status=200, headers=None):
    headers = {"Content-Type": "application/json; charset=utf-8", **(headers or {})}
    response = MagicMock()
    response.status = status
    response.getheader.side_effect = headers.get
    response.read1.side_effect = io.BytesIO(body).read1
    dial.return_value.getresponse.return_value.__enter__.return_value = response
    return response


VALID = {"prompt": "An indigo teapot", "model": "model-chosen-by-user", "allow_paid_request": True}


def _execute(inputs, params):
    return gen.GenerateImageNode().execute(inputs, params, context=ExecutionContext(current_node_id="generate"))


def test_wire_and_tensor(wire):
    env, dial = wire
    payload = _envelope(_png())
    _reply(dial, payload, headers={"Content-Length": str(len(payload))})
    result = _execute({"prompt": "A red teapot"}, VALID)
    assert env.getenv.call_args_list == [call("PIXELCANVAS_OPENAI_IMAGE_KEY", ""), call("PIXELCANVAS_OPENAI_MAX_CALLS", "8")]
    assert dial.call_count == 1
    args, kw = dial.call_args
    assert args == ("api.openai.com",) and kw["port"] == 443 and 0 < kw["timeout"] <= 180
    assert kw["context"].check_hostname and kw["context"].verify_mode == ssl.CERT_REQUIRED
    conn = dial.return_value
    (method, path, body), options = conn.request.call_args
    assert (method, path) == ("POST", "/v1/images/generations")
    assert options["headers"]["Authorization"] == "Bearer unit-test-not-a-credential"
    assert json.loads(body) == {"n": 1, "model": "model-chosen-by-user", "prompt": "A red teapot",
                                "size": "1024x1024", "quality": "low", "output_format": "png"}
    conn.close.assert_called_once()
    assert set(result) == {"image"}
    tensor = result["image"]
    assert tensor.shape == (3, 1024, 1024) and tensor.dtype == torch.float32 and tensor.is_contiguous()
    torch.testing.assert_close(tensor[:, 0, 0], torch.tensor([17, 127, 255]) / 255.0)
    output, = gen.GenerateImageNode.define_outputs()
    assert (output.name, output.data_type) == ("image", DataType.IMAGE)
    params = {p.name: p.default for p in gen.GenerateImageNode.define_params()}
    assert set(params) == {"prompt", "model", "allow_paid_request"} and params["allow_paid_request"] is False
    assert params["model"] == "gpt-image-2.5-flare"
    assert not gen.GenerateImageNode.cacheable


@pytest.mark.parametrize("bad", [{"allow_paid_request": False}, {"allow_paid_request": "true"},
                                  {"model": "https://not-a-model.invalid"}, {"prompt": " "}, {"prompt": "x" * 8193}])
def test_refusal_before_env_or_network(wire, bad):
    env, dial = wire
    with pytest.raises(gen.ImageRequestError):
        _execute({}, {**VALID, **bad})
    env.getenv.assert_not_called()
    dial.assert_not_called()


def test_worker_without_dedicated_key(wire):
    env, dial = wire
    env.getenv.side_effect = {}.get
    with pytest.raises(gen.ImageRequestError, match="execution worker"):
        _execute({}, VALID)
    env.getenv.assert_called_once_with("PIXELCANVAS_OPENAI_IMAGE_KEY", "")
    dial.assert_not_called()


@pytest.mark.parametrize("status", [301, 307, 401, 429, 500])
def test_http_failure_no_redirect_retry_or_secret_in_error(wire, status):
    _, dial = wire
    response = _reply(dial, b"sensitive provider response", status=status, headers={"Location": "https://elsewhere.invalid"})
    with pytest.raises(gen.ImageRequestError, match=f"HTTP {status}") as caught:
        _execute({}, VALID)
    assert "sensitive" not in str(caught.value) and "unit-test-not" not in str(caught.value)
    response.read1.assert_not_called()
    assert dial.call_count == dial.return_value.request.call_count == 1
    dial.return_value.close.assert_called_once()


@pytest.mark.parametrize("headers", [{"Content-Length": "9999999999"}, {"Content-Encoding": "gzip"},
                                     {"Content-Type": "text/html"}, {"Content-Length": "-1"}])
def test_header_refusal_before_body_read(wire, headers):
    _, dial = wire
    response = _reply(dial, headers=headers)
    with pytest.raises(gen.ImageRequestError):
        _execute({}, VALID)
    response.read1.assert_not_called()


def test_bounded_read_without_length(wire):
    _, dial = wire
    response = _reply(dial, b"x" * 30)
    with patch.object(gen, "_MAX_BODY", 12), pytest.raises(gen.ImageRequestError, match="byte limit"):
        _execute({}, VALID)
    response.read1.assert_called_once_with(13)


@pytest.mark.parametrize("payload", [b"{", b'{"data":[]}', b'{"data":[{"url":"https://elsewhere.invalid/file"}]}',
                                     b'{"data":[{"b64_json":"not-base64!"}]}', _envelope(_png(8, 8)),
                                     _envelope(b"not a PNG"), _envelope(_png()[:25])])
def test_only_inline_square_png(wire, payload):
    _, dial = wire
    _reply(dial, payload)
    with pytest.raises(gen.ImageRequestError, match="inline"):
        _execute({}, VALID)
    assert dial.call_count == dial.return_value.request.call_count == 1


def test_declared_length_requires_complete_body(wire):
    _, dial = wire
    _reply(dial, b"x", headers={"Content-Length": "99"})
    with pytest.raises(gen.ImageRequestError, match="Incomplete"):
        _execute({}, VALID)


def test_exact_limit_response_is_accepted(wire):
    _, dial = wire
    payload = _envelope(_png())
    _reply(dial, payload)
    with patch.object(gen, "_MAX_BODY", len(payload)):
        assert _execute({}, VALID)["image"].shape == (3, 1024, 1024)


@pytest.mark.parametrize("clock", [[0, 181], [0, 1, 181]])
def test_slow_headers_or_eof_closes_without_retry(wire, clock):
    _, dial = wire
    _reply(dial)
    with patch.object(gen, "time") as timer, pytest.raises(gen.ImageRequestError, match="timed out"):
        timer.monotonic.side_effect = clock
        _execute({}, VALID)
    assert dial.call_count == dial.return_value.request.call_count == 1
    dial.return_value.close.assert_called_once()


def test_setup_error_does_not_echo_provider_configuration(wire):
    _, dial = wire
    with patch.object(gen, "ssl") as tls, pytest.raises(gen.ImageRequestError, match="connection failed") as caught:
        tls.SSLContext.return_value.load_default_certs.side_effect = OSError("sensitive TLS detail")
        _execute({}, VALID)
    assert "sensitive" not in str(caught.value)
    dial.assert_not_called()


def test_no_identity_or_cancelled_run_never_sends(wire):
    _, dial = wire
    stopped = ExecutionContext(current_node_id="a")
    stopped.cancel()
    for context in [None, ExecutionContext(), stopped]:
        with pytest.raises(gen.ImageRequestError):
            gen.GenerateImageNode().execute({}, VALID, context=context)
    dial.assert_not_called()


@pytest.mark.asyncio
async def test_real_engine_image_writer_roundtrip(wire, tmp_path, pytestconfig):
    _, dial = wire
    _reply(dial, _envelope(_png()))
    example = pytestconfig.rootpath / "examples" / "PixelCanvas" / "Generate-One-Image" / "graph.json"
    graph = json.loads(example.read_text(encoding="utf-8"))
    source, = [n for n in graph["nodes"] if n["type"] == "pixelcanvas-openai:GenerateImage"]
    assert source["data"]["params"]["allow_paid_request"] is False
    source["data"]["params"]["allow_paid_request"] = True
    classes = {source["type"]: gen.GenerateImageNode, "Start": StartNode, "ImageWriter": ImageWriterNode}
    with patch.dict(registry._nodes, classes), patch.object(settings, "MODELS_DIR", tmp_path / "models"):
        results = await execute_graph(graph["nodes"], graph["edges"], context=ExecutionContext())
    saved = tmp_path / "output" / "pixelcanvas-generated.png"
    assert results["write"]["path"] == str(saved)
    with Image.open(saved) as png:
        assert png.size == (1024, 1024) and png.getpixel((511, 725)) == (17, 127, 255)
    dial.return_value.request.assert_called_once()


def _tile_fixture():
    # A lit ceramic tile on a table: directional light, cast shadow, painted sun and banded hills.
    y, x = np.ogrid[:1024, :1024]
    shadow = np.exp(-(((x - 545) / 360) ** 4 + ((y - 585) / 346) ** 4))
    light = (1 - x / 2000 - y / 3200) * 26
    rgb = np.array([166, 148, 127]) + (light - 61 * shadow)[..., None]
    tile = (abs(x - 512) < 330) & (abs(y - 512) < 325)
    rgb[tile] = (np.array([210, 196, 164]) + light[..., None])[tile]
    rgb[(x - 442) ** 2 + (y - 402) ** 2 < 104 ** 2] = [190, 94, 48]
    hills = tile & (y > 582 + 70 * np.cos(x / 100))
    rgb[hills] = [51, 94, 101]
    rgb[hills & ((x + 2 * y) % 104 < 9)] = [218, 192, 134]
    return rgb.astype(np.uint8)


@pytest.mark.skipif(os.getenv("PIXELCANVAS_TEST_BOTH_PACKS") != "1", reason="requires both normally installed packs")
@pytest.mark.asyncio
async def test_installed_generate_then_ink(wire, tmp_path, pytestconfig):
    from app.core.runtime import initialize_runtime
    from pixelcanvas.stroke_flow import loads_paths

    initialize_runtime()
    from cdui_plugins.pixelcanvas_openai.nodes import generate_image as installed

    env, dial = wire
    original = _tile_fixture()
    rows = b"".join(b"\0" + row.tobytes() for row in original)
    _reply(dial, _envelope(_png(rows=rows)))
    example = pytestconfig.rootpath / "examples" / "PixelCanvas" / "Generate-Then-Ink" / "graph.json"
    graph = json.loads(example.read_text(encoding="utf-8"))
    nodes, edges = graph["nodes"], graph["edges"]
    assert not validate_graph(nodes, edges)
    source, = [n for n in nodes if n["type"] == "pixelcanvas-openai:GenerateImage"]
    assert source["data"]["params"]["allow_paid_request"] is False
    source["data"]["params"]["allow_paid_request"] = True  # in-memory only, mocked worker and HTTPS
    assert installed.http.client.HTTPSConnection is dial
    with patch.object(installed, "os", env), patch.object(settings, "MODELS_DIR", tmp_path / "models"):
        results = await execute_graph(nodes, edges, context=ExecutionContext(device="cpu"))
    dial.return_value.request.assert_called_once()
    assert dial.return_value.request.call_args.args[:2] == ("POST", "/v1/images/generations")
    before = loads_paths(results["trace"]["document"]).paths
    after = loads_paths(results["edit"]["document"]).paths
    assert before and [p.id for p in before] == [p.id for p in after]
    assert any(p.color != q.color for p, q in zip(before, after)) and all(p.color == (34, 71, 180) for p in after)
    with Image.open(results["source"]["path"]) as src, Image.open(results["ink"]["path"]) as ink:
        assert src.format == ink.format == "PNG" and results["source"]["path"] != results["ink"]["path"]
        np.testing.assert_array_equal(src, original)
        changed = np.count_nonzero(np.any(np.asarray(ink) != original, axis=2))
        assert 0 < changed < original.shape[0] * original.shape[1]
        print(f"Generate then ink: 1 mock POST, {len(before)} paths, {changed} changed RGB pixels.")


@pytest.mark.asyncio
async def test_real_engine_retry_twice_only_one_post_per_node_per_run(wire):
    env, dial = wire
    name = "pixelcanvas-openai:GenerateImage"
    nodes = [{"id": "start", "type": "Start", "data": {"params": {}}}]
    edges = []
    for node_id in ("a", "b"):
        nodes.append({"id": node_id, "type": name, "data": {"params": VALID}})
        edges.append({"id": node_id, "source": "start", "sourceHandle": "trigger", "target": node_id, "type": "trigger"})
    dial.return_value.request.side_effect = TimeoutError("synthetic timeout after POST")
    statuses = {}

    async def record(node_id, status, data):
        statuses[node_id] = (status, data)

    with patch.dict(registry._nodes, {name: gen.GenerateImageNode, "Start": StartNode}):
        for run in (1, 2):
            await execute_graph(nodes, edges, on_progress=record, context=ExecutionContext(), error_mode="retry", max_retries=2)
            for node_id in ("a", "b"):
                status, data = statuses[node_id]
                assert status == "error" and "already attempted" in data["error"]
            key_reads = env.getenv.call_args_list.count(call("PIXELCANVAS_OPENAI_IMAGE_KEY", ""))
            assert key_reads == 6 * run  # 3 actual host invocations per node
            assert dial.return_value.request.call_count == 2 * run  # 1 POST per node in each run


@pytest.mark.parametrize("bad_limit", ["0", "257", "NaN", "-1", "9999999"])
def test_operator_budget_is_bounded(wire, bad_limit):
    env, dial = wire
    env.getenv.side_effect = {gen._KEY_ENV: "dummy", "PIXELCANVAS_OPENAI_MAX_CALLS": bad_limit}.get
    with pytest.raises(gen.ImageRequestError, match="1 to 256"):
        _execute({}, VALID)
    dial.assert_not_called()


def test_failed_request_consumes_worker_budget_across_runs(wire):
    env, dial = wire
    env.getenv.side_effect = {gen._KEY_ENV: "dummy", "PIXELCANVAS_OPENAI_MAX_CALLS": "1"}.get
    _reply(dial, status=429)
    with pytest.raises(gen.ImageRequestError, match="HTTP 429"):
        _execute({}, VALID)
    with pytest.raises(gen.ImageRequestError, match="budget exhausted"):
        _execute({}, VALID)
    dial.return_value.request.assert_called_once()


def test_transport_error_is_sanitized(wire):
    _, dial = wire
    dial.return_value.request.side_effect = OSError("sensitive connection detail")
    with pytest.raises(gen.ImageRequestError, match="connection failed") as caught:
        _execute({}, VALID)
    assert "sensitive" not in str(caught.value)
    dial.return_value.close.assert_called_once()
