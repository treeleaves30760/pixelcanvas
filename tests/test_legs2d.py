"""Legs and feet in 2D: shoes on their own sole, a bent knee's kneecap, the umbrella's crook and the bag's handle."""
import numpy as np

from pixelcanvas import anime2d as A2
from pixelcanvas import pose3d as P3


def _parts(look, preset="stand", subj="girl", held=None):
    cam = P3.Camera(400, 500, horizon=420, eye=1.2)
    spec = {"preset": preset, "at": [500, 930], "yaw": 20}
    res = P3.solve_figure(spec, cam, {}, {})
    parts = A2.figure_parts({"rig": spec}, res["body"], res["J"], res["F"], look, subj, held=held, eye=cam.C,
                            cam=cam)
    return {pt["name"]: pt for pt in parts}, res


def test_a_shoe_stands_on_a_sole_with_a_toe_seam():
    parts, res = _parts({"garments": {"shoes": {}}})
    for s in "rl":
        sole, shoe = parts[f"sole-{s}"], parts[f"foot-{s}"]
        assert sole["mat"] == "sole" and shoe["mat"] == "shoes"
        assert len(shoe["details"]) >= 2                          # the toe-box seam, the heel counter
        # the sole: a slab (cut above and below) a little wider than the upper
        ups = [pr for pr in shoe["prims"] if pr["t"] == "ell"]
        for a, b in zip(sole["prims"], ups):
            assert "above" in a["clip"] and "below" in a["clip"]
            assert np.linalg.norm(np.asarray(a["A"])[:, 0]) > np.linalg.norm(np.asarray(b["A"])[:, 0])
    bare, _ = _parts({"garments": {"socks": {}}})
    assert "sole-r" not in bare


def test_a_bent_bare_knee_has_a_kneecap_and_trousers_cover_it():
    parts, _ = _parts({"garments": {"shorts": {}}}, preset="run")
    th = parts["thigh-r"]                                         # the raised knee is bent past MERGE_BEND
    assert th.get("mask_poly") and any(pr["t"] == "ell" for pr in th["prims"])
    assert any(d.get("nrm") is not None for d in th["details"])  # the patella's U
    parts, _ = _parts({"garments": {"pants": {}}}, preset="run", subj="boy")
    assert not parts["thigh-r"].get("mask_poly")


def test_the_umbrella_has_a_crook_and_the_bag_a_handle():
    parts, _ = _parts({"garments": {}}, preset="umbrella",
                      held=[{"type": "umbrella", "hand": "r", "name": "umbrella", "id": "umbrella"}])
    assert "umbrella-handle" in parts and len(parts["umbrella-handle"]["prims"]) >= 4
    parts, _ = _parts({"garments": {}}, preset="run-cover",
                      held=[{"type": "bag", "hand": "both", "name": "bag", "id": "bag"}])
    bag = next(pt for n, pt in parts.items() if n.startswith("bag") and not n.endswith("handle"))
    assert len(bag["details"]) >= 4                               # flap, clasp, the side seam
    assert any(n.endswith("-handle") for n in parts)
