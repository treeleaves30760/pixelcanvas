"""Coverage of the pose presets: props a pose implies, supports it needs, kit anchors, two-piece outfits."""
import numpy as np
import pytest

from pixelcanvas import pose3d as P3
from pixelcanvas.cli_figure import figure_cmds, wear_cmds
from pixelcanvas.scene3d import build_kit

CAM = P3.Camera(1000, 1000, horizon=450, eye=1.3, fov=50)


def solve(pk, yaw=30):
    return P3.solve_figure({"preset": pk, "at": [500, 900], "yaw": yaw}, CAM, {}, {})


@pytest.mark.parametrize("pk", sorted(P3.PRESET_PROPS))
def test_preset_props_draw(pk):
    kind, hand = P3.PRESETS[pk]["prop"]
    assert kind in P3.PROP_KINDS
    r = solve(pk)
    prims = P3.prop_prims(kind, hand, None, r["body"], r["J"], r["F"], "x")
    assert prims
    # the thing is held: some piece of it lies within reach of a hand
    hands = [r["J"]["hand-r"], r["J"]["hand-l"]]
    near = min(float(np.linalg.norm(np.asarray(p["c"]) - h)) for p in prims for h in hands)
    assert near < 0.6


def test_figure_adds_the_presets_prop():
    cmds = figure_cmds(["boy", "--pose", "sword-ready", "--at", "500,900"])
    assert "prop boy-sword --kind sword --hand both --of boy" in cmds
    assert any(c.startswith("prop girl-bow --kind bow --hand l") for c in figure_cmds(["girl", "--pose", "aim"]))
    assert "prop g-sword --kind sword --hand r --of g" in figure_cmds(["g", "--pose", "kneel", "--prop", "katana"])


def test_pajamas_are_two_loose_pieces():
    cmds = wear_cmds("g", "pajamas:#b8d0f0,socks:white")
    assert cmds[0].startswith("dress g shirt") and "--fit loose" in cmds[0]
    assert cmds[1].startswith("dress g pants") and "--fit loose" in cmds[1]


def test_hug_knees_hands_on_the_shins():
    r = solve("hug-knees", 60)
    J = r["J"]
    for s in "rl":
        sh = J[f"knee-{s}"] + 0.3 * (J[f"ankle-{s}"] - J[f"knee-{s}"])
        assert float(np.linalg.norm(J[f"hand-{s}"] - sh)) < 0.2
    # the legs do not cross: each knee stays on its own side
    R = r["F"]["pelvis"][:, 0]
    assert float((J["knee-r"] - J["pelvis"]) @ R) > 0 > float((J["knee-l"] - J["pelvis"]) @ R)


def test_peace_sign_hand_beside_the_face():
    r = solve("peace-sign", 0)
    J = r["J"]
    d = float(np.linalg.norm(J["hand-r"] - J["head"]))
    assert 0.08 < d < 0.4


def test_sprint_support_leg_under_the_body():
    r = solve("sprint", -70)
    c = P3.com(r["body"], r["J"])
    feet = [r["J"][k] for k in ("foot-l", "heel-l")]
    assert min(float(np.hypot(c[0] - f[0], c[2] - f[2])) for f in feet) < 0.6


def test_kits_offer_anchors():
    names = {k: {a["name"] for a in build_kit(k, {}).anchors} for k in ("stairs", "bedroom", "park", "rooftop")}
    assert "steps" in names["stairs"] and "bed" in names["bedroom"] and "bench" in names["park"]
    assert "ledge" in names["rooftop"]
