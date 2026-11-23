"""Form: clothes folds at tension points, pleat-by-pleat skirt shading, the trunk's own light, anime limb widths."""
import numpy as np

from pixelcanvas import anime2d as A2
from pixelcanvas import draw_figure2d as DF
from pixelcanvas import pose3d as P3


def _parts(look, preset="stand", subj="girl"):
    cam = P3.Camera(400, 500, horizon=420, eye=1.2)
    spec = {"preset": preset, "at": [500, 930], "yaw": 20}
    res = P3.solve_figure(spec, cam, {}, {})
    parts = A2.figure_parts({"rig": spec}, res["body"], res["J"], res["F"], look, subj, eye=cam.C, cam=cam)
    return {pt["name"]: pt for pt in parts}, res


def _kinds(pt):
    return [d.get("fold") for d in pt["details"]]


def test_a_tucked_blouse_has_armpit_pull_folds_and_waist_bunching_and_the_skirt_pleats():
    parts, _ = _parts({"garments": {"blouse": {}, "skirt": {}}})
    assert _kinds(parts["blouse"]).count("fold") >= 4 + 4           # two per armpit, four over the waistband
    assert _kinds(parts["skirt"]).count("pleat") >= 8
    sl = parts["blouse-sleeve-r"]
    assert _kinds(sl).count("fold") >= 2                            # the armpit folds on the sleeve


def test_a_dress_and_straight_trousers_get_drape_and_knee_folds():
    parts, _ = _parts({"garments": {"dress": {}}})
    assert _kinds(parts["skirt"]).count("fold") >= 0 and _kinds(parts["skirt"]).count("drape") >= 5
    parts, _ = _parts({"garments": {"shirt": {}, "pants": {}}}, subj="boy")
    assert _kinds(parts["pants-r"]).count("fold") >= 3              # the knee zigzag, the ankle break


def test_anime_leg_widths():
    _, res = _parts({})
    h = res["body"].h
    for male in (False, True):
        L = A2.Limbs(res["J"], res["F"], h, res["body"].k, male)
        k = res["body"].k
        top, knee, calf = (2 * L.radius("leg", "r", u) / (h * k) for u in (0.0, 1.0, 1.3))
        assert 0.42 <= top <= 0.48 and 0.25 <= knee <= 0.31 and 0.29 <= calf <= 0.36
    assert A2.Limbs(res["J"], res["F"], h, k, True).radius("leg", "r", 1.3) > L.radius("leg", "r", 1.3) - 1e-9


def test_a_pleated_skirt_is_shaded_pleat_by_pleat_with_drop_shadows():
    H, W = 120, 200
    lab = np.full((H, W), -1, np.int32)
    lab[10:110, 20:180] = 0
    # the light from the left: lam falls smoothly left to right, the plain terminator at x = 100
    lam = np.tile(np.linspace(1.0, -1.0, W, dtype=np.float32), (H, 1))
    folds = [{"k": 0, "kind": "pleat", "pts": [[x, 12.0], [x, 108.0]]} for x in (50, 80, 110, 140)]
    mp = {"s": 1.0, "table": [{"subj": "g"}], "folds": folds}
    sh, lit = DF._fold_shadows(mp, lab, lam, 0.0, np.array([-1.0, 0.0]), {"g": 100.0})
    m = sh[0]
    # the panel 80..110 holds the plain terminator: shaded or lit as a whole, the edge runs down a pleat line
    row = m[60]
    assert row[95] == row[105]
    assert row[150] and not row[30]
    # each pleat line casts a drop shadow on its side away from the light, wider at the hem than at the top
    assert m[100, 53] and not m[15, 55]
    assert 0 in lit and lit[0][60, 30]
