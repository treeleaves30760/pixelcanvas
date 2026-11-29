"""Exercise the published wire example and schema against the v1 reader/writer."""
import json
import re
from importlib.resources import files
from pathlib import Path

import pytest

from pixelcanvas import stroke_flow_doc as core
from pixelcanvas.stroke_flow import path_anchor, render_paths


@pytest.fixture
def example():
    doc = Path(__file__).resolve().parents[1] / "docs" / "STROKE-FORMAT.md"
    flag_section = doc.read_text(encoding="utf-8").split("`flag.json`", 1)[1]
    return re.search(r"^```json\n(.*?)\n```$", flag_section, re.M | re.S)[1]


@pytest.fixture
def schema():
    resource = files("pixelcanvas").joinpath("stroke_paths.v1.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def test_documented_example_round_trips_and_paints(example):
    doc = core.loads_paths(example)
    canonical = core.dumps_paths(doc)
    assert core.loads_paths(canonical) == doc
    assert json.loads(canonical) == json.loads(example)
    pole, pennant = doc.paths
    assert (pole.id, pennant.id) == ("pole", "pennant")
    assert path_anchor(pennant) == (15.5, 4.5)
    image = render_paths(doc)
    assert image.shape == (24, 32, 3)
    assert tuple(image[12, 6]) == pole.color
    assert tuple(image[4, 6]) == pennant.color


def test_schema_tracks_writer_fields_and_core_bounds(example, schema):
    data = json.loads(core.dumps_paths(core.loads_paths(example)))
    defs = schema["$defs"]
    for obj, rule in [(data, schema), (data["paths"][0], defs["path"])]:
        assert set(obj) == set(rule["required"]) == set(rule["properties"])
        assert rule["additionalProperties"] is False
    assert schema["properties"]["format"]["const"] == core.FORMAT
    assert defs["side"]["maximum"] == core.MAX_SIDE
    assert schema["properties"]["paths"]["maxItems"] == core.MAX_PATHS
    path = defs["path"]["properties"]
    assert path["points"]["maxItems"] == path["widths"]["maxItems"] == core.MAX_PATH_POINTS
    assert defs["point"]["items"]["minimum"] == -core.MAX_COORD
    assert defs["point"]["items"]["maximum"] == core.MAX_COORD
    assert path["widths"]["items"]["maximum"] == core.MAX_WIDTH


def test_draft_2020_12_contract(example, schema):
    validator_cls = getattr(pytest.importorskip("jsonschema"), "Draft202012Validator", None)
    if validator_cls is None:
        pytest.skip("installed jsonschema does not support Draft 2020-12")
    validator_cls.check_schema(schema)
    validator = validator_cls(schema)
    data = json.loads(example)
    validator.validate(data)
    path = data["paths"][0]
    for change in ({"extra": 0}, {"hidden": 1}, {"widths": [0]}, {"points": [[0]]},
                   {"points": [[0, 16385]]}, {"color": [256, 0, 0]}, {"id": "pole\n"}):
        invalid = dict(data, paths=[dict(path, **change)])
        assert not validator.is_valid(invalid)
        with pytest.raises(ValueError):
            core.loads_paths(json.dumps(invalid))

    # Canonical output is stricter than reader compatibility.
    shorthand = dict(data, paths=[dict(path, color="#aA00Ff")])
    assert not validator.is_valid(shorthand)
    canonical = json.loads(core.dumps_paths(core.loads_paths(json.dumps(shorthand))))
    assert canonical["paths"][0]["color"] == [170, 0, 255]
    validator.validate(canonical)

    # These meet structural constraints; consumers still need the core checks.
    for other in (dict(data, paths=[path, path]), dict(data, paths=[dict(path, widths=[1])]),
                  dict(data, width=4096, height=4096), dict(data, version=1.0)):
        validator.validate(other)
        with pytest.raises(ValueError):
            core.loads_paths(json.dumps(other))
