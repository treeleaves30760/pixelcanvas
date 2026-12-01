"""Garments drawn over the 3D pose: a sailor collar, a hoodie's details, a tie and a ribbon tied at the collar,
lapels, a boxy jacket, same-colour jacket and trousers kept apart by value."""
import numpy as np

from pixelcanvas import anime2d as A2
from pixelcanvas import figure3d as F3
from pixelcanvas import pose3d as P3
from pixelcanvas.cli_figure import wear_cmds


def _parts(look, subj="girl", yaw=20):
    cam = P3.Camera(400, 500, horizon=420, eye=1.2)
    spec = {"preset": "stand", "at": [500, 930], "yaw": yaw}
    res = P3.solve_figure(spec, cam, {}, {})
    parts = A2.figure_parts({"rig": spec}, res["body"], res["J"], res["F"], look, subj, eye=cam.C, cam=cam)
    return {pt["name"]: pt for pt in parts}


def test_sailor_is_a_piece_with_a_flap_collar_stripes_and_the_bow_at_its_v():
    assert F3.garment_key("sailor") == "sailor" and F3.garment_key("seifuku") == "sailor"
    assert wear_cmds("girl", "sailor:white,ribbon:red")[0] == "dress girl sailor --color white"
    front = _parts({"garments": {"sailor": {}, "ribbon": {}, "skirt": {}}})
    assert front["sailor-collar-r"]["mat"] == "sailor-collar" and front["sailor-collar-r"]["decal"]
    assert any(n.startswith("sailor-stripe-r") for n in front)
    assert "sailor-flap" not in front                                 # the back flap shows from behind only
    assert {"ribbon-loop-r", "ribbon-loop-l", "ribbon-knot", "ribbon-tail-r"} <= set(front)
    # the bow sits on the chest at the collar's V, not beside the trunk
    knot = np.asarray(front["ribbon-knot"]["flat3"]).mean(0)
    trunk = np.mean([c for c, _ in front["sailor"]["rings"]], 0)
    assert abs(knot[0] - trunk[0]) < 0.08
    back = _parts({"garments": {"sailor": {}, "ribbon": {}}}, yaw=180)
    assert "sailor-flap" in back and "sailor-collar-r" not in back and "ribbon-knot" not in back


def test_a_hoodie_has_hood_strings_pocket_and_ribbed_bands():
    parts = _parts({"garments": {"hoodie": {}, "pants": {}}}, subj="boy")
    for n in ("hood", "hoodie-hem", "hoodie-cuff-r"):
        assert n in parts, n
    assert len(parts["hoodie-hem"]["details"]) >= 8                    # rib lines


def test_a_blazer_has_lapels_collar_points_a_tie_in_the_v_and_a_boxy_cut():
    parts = _parts({"garments": {"blazer": {}, "shirt": {}, "tie": {}, "pants": {}}}, subj="boy")
    assert parts["blazer-lapel-r"]["decal"] == ["blazer"] and parts["blazer-lapel-r"]["dl"] > 0
    assert "shirt-collar-r" in parts
    assert "blazer-v" in parts["tie"]["decal"] and "tie-knot" in parts
    # boxy: the blazer is wider than the bare trunk at the waist by more than its ease
    r_bl = parts["blazer"]["rings"]
    r_to = parts["torso"]["rings"]
    w_bl = max(np.ptp(P[:, 0]) for _, P in r_bl[len(r_bl) * 2 // 3:])
    w_to = min(np.ptp(P[:, 0]) for _, P in r_to[len(r_to) // 2:len(r_to) * 3 // 4])
    assert w_bl > w_to * 1.15
