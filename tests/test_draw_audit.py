"""`pixelcanvas check`: the clean-up audit of a drawn picture (slivers, holes, fragments, strays, open ends, doubled
contours, accessories that do not read), and the drawing fixes it measures: no doubled contours from the stroke
pass, speed lines never darker than their ground and never alone."""
from __future__ import annotations

import cv2
import numpy as np

from pixelcanvas import draw_audit as A
from pixelcanvas import draw_finish as DF
from pixelcanvas import draw_figure2d as D2

from .test_draw_wear import draw, ok  # noqa: F401  (draw is a fixture)


def _line(img, a, b, w=3):
    cv2.line(img, a, b, 1, w)


def test_slivers_and_holes_inside_a_figure():
    F = np.zeros((300, 300), bool)
    F[50:250, 80:220] = True
    F[180:184, 100:115] = False                     # a small enclosed hole
    F[50:120, 148:151] = False                      # a slit from the top edge down into the figure
    found = A._slivers_holes(F, 200.0, 2.0, 1.0, "girl")
    kinds = sorted(x["kind"] for x in found)
    assert kinds == ["hole", "sliver"]
    # a big opening (an arm against the waist) is not an artefact
    G = np.zeros((300, 300), bool)
    G[30:280, 50:250] = True
    G[80:200, 100:200] = False
    assert not A._slivers_holes(G, 250.0, 2.0, 1.0, "girl")


def test_fragments_doubles_and_open_ends():
    F = np.zeros((300, 300), bool)
    F[50:250, 80:220] = True
    F[20:24, 20:24] = True                          # a crumb floating off the figure
    assert [x["kind"] for x in A._fragments(F, {}, 200.0, 2.0, 1.0, "boy")] == ["fragment"]
    L = np.zeros((200, 200), np.uint8)
    _line(L, (20, 50), (180, 50))
    _line(L, (20, 58), (180, 58))                   # a second contour a hair beside the first
    assert [x["kind"] for x in A._doubles(L > 0, 3.0, 1.0)] == ["double"]
    M = np.zeros((200, 200), np.uint8)
    _line(M, (20, 100), (95, 100))
    _line(M, (103, 100), (180, 100))                # an outline broken by a small gap
    assert [x["kind"] for x in A._open_ends(M > 0, 3.0, 1.0)] == ["open end"]
    N = np.zeros((200, 200), np.uint8)
    _line(N, (20, 100), (180, 100))
    assert not A._open_ends(N > 0, 3.0, 1.0) and not A._doubles(N > 0, 3.0, 1.0)


def test_a_cross_shaped_accessory_does_not_read_a_clip_does():
    X = np.zeros((200, 200), np.uint8)
    _line(X, (60, 60), (140, 140), 12)
    _line(X, (60, 140), (140, 60), 12)
    found = A._accessories({"hairpin": X > 0}, 200.0, 3.0, 1.0, "girl")
    assert found and "cross" in found[0]["what"]
    C = np.zeros((200, 200), np.uint8)
    _line(C, (60, 60), (140, 110), 16)
    assert not A._accessories({"hairpin": C > 0}, 200.0, 3.0, 1.0, "girl")


def test_strays_off_the_figure():
    paint = np.zeros((300, 300), bool)
    paint[100:200, 100:200] = True
    L = np.zeros((300, 300), np.uint8)
    cv2.rectangle(L, (100, 100), (200, 200), 1, 3)
    _line(L, (200, 150), (290, 290))                # a line running off into the background
    found = A._strays(L > 0, paint, 3.0, 1.0, 300.0)
    assert [x["kind"] for x in found] == ["stray"]


def test_speed_lines_are_never_darker_than_their_ground():
    img = np.full((40, 40, 3), 0.8, np.float32)           # a light floor
    lines = np.zeros((40, 40), np.float32)
    lines[20, :] = 1.0
    out = DF._line_ink(img, lines, 0.8)
    assert (out[20] >= img[20] - 1e-6).all() and out[20].mean() > img[20].mean()


def test_drop_doubles_cuts_a_detail_line_hugging_an_outline():
    S = 1000.0
    P = np.stack([np.linspace(100, 900, 400), np.full(400, 500.0)], 1)
    out_line = {"pts": P, "closed": False, "cls": 1, "k": 0, "part": {"group": "torso"}, "ends": ("free", "free")}
    hug = {"pts": P[50:350] + [0, 2.0], "closed": False, "detail": True, "k": 1, "part": {"group": "torso"}}
    cross = {"pts": np.stack([np.full(200, 500.0), np.linspace(300, 700, 200)], 1), "closed": False,
             "detail": True, "k": 2, "part": {"group": "torso"}}
    res = D2.drop_doubles([out_line, hug, cross], 1000, 1000, S, 2.0)
    assert res[0] is out_line
    assert not any(r.get("k") == 1 for r in res)            # the hugging line is cut away
    assert any(r.get("k") == 2 for r in res)                # a line crossing the outline stays


def _drawn_scene(run):
    ok(run("new", "w", "--size", "300x400", "--request", "a girl runs in a corridor"))
    ok(run("style", "cel"))
    ok(run("camera", "--horizon", "430", "--eye-height", "1.0"))
    ok(run("pose", "girl", "--preset", "run", "--at", "500,960", "--yaw", "15"))
    ok(run("dress", "girl", "blouse,skirt", "--color", "navy"))
    ok(run("hair3d", "girl", "--style", "long", "--color", "pink", "--accessory", "hairpin"))
    ok(run("render"))
    ok(run("draw", "all"))
    ok(run("flat", "auto"))
    ok(run("shade", "all"))


def test_check_command_and_polish_report_the_audit(draw):
    _drawn_scene(draw)
    out = ok(draw("polish"))
    assert "check: " in out
    out = ok(draw("check"))
    assert "check: " in out and "VIEW: " in out and "NEXT: " in out
    code, out = draw("check", "--kind", "blobs")
    assert code != 0 and "unknown kind" in out
