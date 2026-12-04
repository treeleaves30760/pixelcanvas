"""`calm`: thin the fine detail of a surface (grime, speckle, paper grain, crunchy texture) without blur and without
flat blocks.

The picture (L*a*b*) is split into an edge-aware base and the detail above it. The base is a 5 px median (thin
lines up to 2 px wide and specks go; every step between two areas, a highlight shape, a shadow shape, a panel
border, stays where it is at its own width; a linear gradient stays exact) followed by a bilateral filter at half the
threshold (the grain left over). A mark whose detail is weaker than the threshold is dropped (the pixel takes the
base); a strong mark (a line, a seam, a chip, a trim, a fold edge, a lock outline) with its fainter connected
continuation (hysteresis: no line breaks off where its contrast dips) and the pixels right beside it keep the
original pixels exactly; specks of a few pixels go even when strong; smooth shading equals its base. The threshold scales with
``amount`` and with the local lightness (a seam in dark armour is a smaller L* step than one on white), and drops
toward ``focus``.

Kept as they are (original pixels): ``keep``, a plain ground (``rebuild.ground``), lettering (``lowdetail.text_mask``), long dark line art
(``deai.line_mask``, as simplify keeps it).

``calm`` is pure: float32 RGB 0..1 in, float32 RGB 0..1 out, plus the strong-mark mask for the report; ``report``
holds the measures the command prints.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_AMOUNT = 0.45
# the removal threshold in L*a*b* units at amount 1 (on a light surface; down to 40% of it on a dark one)
THRESHOLD = 20.0
# the base after its median: a bilateral filter, spatial sigma (px), passes, range (share of the threshold)
BASE_SIGMA = 2.0
BASE_PASSES = 2
BASE_RANGE = 0.5
# a strong edge for the report: a colour step of at least this many dE across 3 px
STRONG_EDGE = 20.0
# a strong mark keeps its connected continuation down to this share of the threshold
HYSTERESIS = 0.5
# weight of a*b* (squared) against L* in the strength of a mark
CHROMA = 1.0
# line art kept as it is: long dark lines this many L* units darker than both sides (deai.line_mask)
LINE_ART = 12.0
# a strong mark of at most this many pixels and this side (px) is a speck of grain, not a chip
SPECK_AREA = 5
SPECK_SIDE = 3
# a small bright light kept as it is: this many L* above its surroundings and at least this light
GLINT_STEP = 20.0
GLINT_L = 65.0
# WARNING: a tile of strong edges lost more than this share of its contrast (blur)
CONTRAST_LOSS_WARN = 0.12
# WARNING: the fine detail dropped by less than this share (almost nothing changed)
LITTLE_WARN = 0.10


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(np.clip(rgb, 0, 1), np.float32), cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def _bbox(m: np.ndarray, pad: int, H: int, W: int) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(m)
    return (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(W, int(xs.max()) + 1 + pad),
            min(H, int(ys.max()) + 1 + pad))


def _grow(seed: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """The connected pieces of ``cand | seed`` that hold a seed pixel (hysteresis)."""
    n, cc = cv2.connectedComponents((cand | seed).astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(cc[seed])] = True
    hit[0] = False
    return hit[cc]


def glints(img: np.ndarray) -> np.ndarray:
    """bool [H,W]: small bright marks (a star, a catchlight, a lamp, a snowflake, a specular dot on glass, a gem, a
    glaze, rice): the marks ``lights.find`` finds, each grown by 2 px plus a quarter of its diameter (its glow).
    Without ``lights.find``: at least GLINT_STEP L* above a grey opening of L* with a disc of 0.6% of the picture's
    short side, and at least GLINT_L light, grown by 2 px."""
    H, W = img.shape[:2]
    try:
        from . import lights
        f = lights.find(img)
    except Exception:  # noqa: BLE001 - the light finder is missing or failed: the top-hat below
        f = None
    if f is None:
        L = _lab(img)[..., 0]
        r = max(3, int(round(0.006 * min(L.shape))))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        th = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, se)
        m = (th > GLINT_STEP) & (L > GLINT_L)
        return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lab = np.asarray(f["labels"])
    out = np.zeros((H, W), bool)
    for k, mk in enumerate(f["marks"]):
        r = 2 + int(round(0.25 * float(mk.get("d", 0))))
        x0, y0, x1, y1 = [int(v) for v in mk["box"]]
        ya, yb, xa, xb = max(0, y0 - r), min(H, y1 + r + 1), max(0, x0 - r), min(W, x1 + r + 1)
        sub = (lab[ya:yb, xa:xb] == k + 1).astype(np.uint8)
        out[ya:yb, xa:xb] |= cv2.dilate(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return out


def face(img: np.ndarray) -> np.ndarray:
    """bool [H,W]: the face ``lights.face_zone`` finds (skin, eyes, mouth); all False without a face."""
    try:
        from . import lights
        return np.asarray(lights.face_zone(img, _lab(img)), bool)
    except Exception:  # noqa: BLE001 - no face guess: nothing extra kept
        return np.zeros(img.shape[:2], bool)


def eyes(img: np.ndarray, face_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """bool [H,W]: the eyes of the face ``lights.face_zone`` finds (dark blobs at least 30 L* under the face's skin
    inside its hull), each grown by half its radius; all False without a face."""
    H, W = img.shape[:2]
    out = np.zeros((H, W), bool)
    face = globals()["face"](img) if face_mask is None else face_mask
    if not face.any():
        return out
    lab = _lab(img)
    L = lab[..., 0]
    skin = face & (L > 60)
    if skin.sum() < 20:
        return out
    dark = face & (L < float(np.median(L[skin])) - 30)
    n, cc, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        a = int(st[i, cv2.CC_STAT_AREA])
        if a >= 0.002 * face.sum():
            rr = max(2, int(0.5 * np.sqrt(a / np.pi)))
            out |= cv2.dilate((cc == i).astype(np.uint8), cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))) > 0
    return out


def keepers(img: np.ndarray, keep_lines: bool = True, keep_text: bool = True,
            info: Optional[dict] = None, keep_face: bool = False) -> np.ndarray:
    """bool [H,W]: what calm never touches: a plain ground (``rebuild.ground``, grown by 1 px over the silhouette's
    first fringe pixel: no write on the ground, no halo), long dark line art, lettering, small bright lights
    (``glints``: stars, catchlights, lamps, the shine on glass, gems, glaze, rice) and the eyes (``eyes``); with
    ``keep_face`` the whole face (``face``: skin, freckles, mouth)."""
    from . import deai, lowdetail, rebuild
    H, W = img.shape[:2]
    k = np.zeros((H, W), bool)
    g = rebuild.ground(img)
    if g["found"]:
        k |= cv2.dilate(np.asarray(g["mask"], np.uint8), np.ones((3, 3), np.uint8)) > 0
    lines = 0
    rows = 0
    if keep_lines:
        lm = deai.line_mask(img, LINE_ART, min_len=0.03)
        lines = int(lm.sum())
        k |= cv2.dilate(lm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if keep_text:
        ti: dict = {}
        tm = lowdetail.text_mask(img, info=ti)
        rows = int(ti.get("rows", 0))
        k |= tm
    gl = glints(img)
    k |= gl
    fc = face(img)
    ey = eyes(img, fc)
    k |= ey
    face_px = 0
    if keep_face:
        k |= fc
        face_px = int(fc.sum())
    if info is not None:
        info.update(line_px=lines, text_rows=rows, ground=float(g["share"]) if g["found"] else 0.0,
                    glint_px=int(gl.sum()), eye_px=int(ey.sum()), face_px=face_px)
    return k


def calm(img: np.ndarray, mask: Optional[np.ndarray] = None, amount: float = DEFAULT_AMOUNT,
         focus: Optional[Tuple[float, float]] = None, keep: Optional[np.ndarray] = None,
         keep_lines: bool = True, keep_text: bool = True, keep_face: Optional[bool] = None,
         info: Optional[dict] = None) -> Tuple[np.ndarray, List[str]]:
    """Thin the weak fine detail inside ``mask`` (bool [H,W], default everything). ``amount`` 0..1 sets the
    threshold (THRESHOLD * amount L*a*b* units, relative to the local lightness); ``focus`` (x, y 0..1) lowers it
    toward the focal point (deai.focus_weight: a quarter at the point); ``keep`` (bool [H,W]) stays exact.
    ``info`` gets ``strong`` (bool [H,W]: pixels kept whole as strong marks), ``weak`` (bool [H,W]: pixels with no
    strong mark near), ``protected`` (bool [H,W]: keep + lettering + line art), ``line_px``, ``text_rows``."""
    from . import deai
    img = np.clip(np.asarray(img, np.float32)[..., :3], 0, 1)
    H, W = img.shape[:2]
    m = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    amount = float(np.clip(amount, 0, 1))
    out = img.copy()
    inf: dict = {}
    prot = keepers(img, keep_lines, keep_text, inf, keep_face=(mask is None) if keep_face is None else keep_face)
    if keep is not None:
        prot |= np.asarray(keep, bool)
    strong_full = np.zeros((H, W), bool)
    weak_full = np.zeros((H, W), bool)
    if amount > 0 and m.any():
        pad = int(4 * BASE_SIGMA * BASE_PASSES + 4)
        x0, y0, x1, y1 = _bbox(m, pad, H, W)
        c = img[y0:y1, x0:x1]
        lab = _lab(c)
        fw = deai.focus_weight((H, W), focus)[y0:y1, x0:x1]
        Lloc = cv2.GaussianBlur(lab[..., 0], (0, 0), 4.0)
        t = (THRESHOLD * amount * fw * np.clip(Lloc / 60.0, 0.4, 1.0)).astype(np.float32)
        tr = float(THRESHOLD * amount)
        # the base: a 5 px median (thin lines up to 2 px and specks go, every step between two areas stays where it
        # is, a linear gradient stays exact), then a bilateral filter at half the threshold (the grain left over)
        base = np.stack([cv2.medianBlur(np.ascontiguousarray(lab[..., i]), 5) for i in range(3)], -1)
        d = int(2 * round(2 * BASE_SIGMA) + 1)
        for _ in range(BASE_PASSES):
            base = cv2.bilateralFilter(base, d, tr * BASE_RANGE, BASE_SIGMA)
        det = lab - base
        mag = np.sqrt(det[..., 0] ** 2 + CHROMA * (det[..., 1] ** 2 + det[..., 2] ** 2))
        k3 = np.ones((3, 3), np.uint8)
        step = cv2.dilate(base[..., 0], k3) - cv2.erode(base[..., 0], k3)
        # a strong mark: detail above the threshold, or a step in the base (a seam, a border) well above it
        strong = (mag > t) | (step > 1.5 * t)
        # a speck (a few pixels, no extent) is grain, not a chip: it goes too (the median base holds no speck)
        n, cc, st, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), connectivity=8)
        small = (st[:, cv2.CC_STAT_AREA] <= SPECK_AREA) & (np.maximum(st[:, 2], st[:, 3]) <= SPECK_SIDE)
        small[0] = False
        speck = small[cc]
        strong &= ~speck
        # a mark is kept or dropped whole: a strong mark keeps its fainter continuation (a line that fades, a
        # strand's tail), so no line breaks off where its contrast dips
        strong = _grow(strong, (mag > HYSTERESIS * t) | (step > 1.5 * HYSTERESIS * t))
        strong = cv2.dilate(strong.astype(np.uint8), k3) > 0
        mc = m[y0:y1, x0:x1]
        pc = prot[y0:y1, x0:x1]
        hold = strong | pc | ~mc
        w = cv2.GaussianBlur(hold.astype(np.float32), (0, 0), 0.8)
        w = np.where(hold, 1.0, w).astype(np.float32)
        res = _rgb(base * (1 - w[..., None]) + lab * w[..., None])
        exact = hold | (np.abs(res - c).max(-1) < 0.5 / 255)
        res[exact] = c[exact]
        out[y0:y1, x0:x1] = res
        strong_full[y0:y1, x0:x1] = strong & mc
        weak_full[y0:y1, x0:x1] = ~strong & ~pc & mc
    if info is not None:
        info.update(inf, strong=strong_full, weak=weak_full, protected=prot & m)
    note = (f"calm: fine detail with no strong mark near it thinned (amount {amount:g}"
            f"{'' if focus is None else ', focus %.0f,%.0f' % (focus[0] * 1000, focus[1] * 1000)}"
            f"{', %d row(s) of lettering kept' % inf['text_rows'] if inf.get('text_rows') else ''})")
    return out.astype(np.float32), [note]


# ------------------------------------------------------------------------------------------------ measures

def fine_energy(rgb: np.ndarray, area: np.ndarray) -> float:
    """Mean |L* - L* blurred at 1 px| over ``area``: the finest band's energy (speckle, grain)."""
    L = _lab(np.asarray(rgb, np.float32))[..., 0]
    a = np.asarray(area, bool)
    if not a.any():
        return 0.0
    return float(np.mean(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.0))[a]))


def _step(lab: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    r = np.stack([cv2.dilate(lab[..., c], k) - cv2.erode(lab[..., c], k) for c in range(3)], -1)
    return np.sqrt((r ** 2).sum(-1))


def strong_edges(before: np.ndarray, after: np.ndarray, area: np.ndarray) -> Dict[str, object]:
    """Strong edges of ``before`` (a colour step of STRONG_EDGE dE across 3 px, after a light blur, in pieces of at
    least 2% of the long side: seams, outlines, lines, not specks or motif dots) inside ``area``:
    the share whose pixels stayed exactly (within 1/255), and per tile (4% of the long side) the share of their
    contrast lost; the worst tile (loss, px box)."""
    b = np.asarray(before, np.float32)[..., :3]
    a = np.asarray(after, np.float32)[..., :3]
    H, W = b.shape[:2]
    sb = _step(cv2.GaussianBlur(_lab(b), (0, 0), 0.7))
    sa = _step(cv2.GaussianBlur(_lab(a), (0, 0), 0.7))
    e = (sb > STRONG_EDGE) & np.asarray(area, bool)
    # edges of some length (a seam, a line, a rim, a chip's outline), not specks of grain
    n, cc, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    big = st[:, cv2.CC_STAT_AREA] >= max(12, int(0.02 * max(H, W)))
    big[0] = False
    e = big[cc]
    out: Dict[str, object] = {"n": int(e.sum()), "whole": 1.0, "worst": 0.0, "box": None}
    if e.sum() < 20:
        return out
    same = np.abs(a - b).max(-1) <= 1.0 / 255
    out["whole"] = float(same[e].mean())
    S = float(max(H, W))
    t = max(8, int(round(0.04 * S)))
    ef = e.astype(np.float32)
    cb = cv2.boxFilter(sb * ef, -1, (t, t), normalize=False)
    ca = cv2.boxFilter(np.minimum(sa, sb) * ef, -1, (t, t), normalize=False)
    n = cv2.boxFilter(ef, -1, (t, t), normalize=False)
    ok = n >= 0.5 * t
    loss = np.where(ok, 1.0 - ca / np.maximum(cb, 1e-3), 0.0)
    if ok.any() and loss.max() > 0:
        y, x = np.unravel_index(int(np.argmax(loss)), loss.shape)
        h = t // 2 + t // 4
        out["worst"] = float(loss[y, x])
        out["box"] = (max(0, x - h), max(0, y - h), min(W, x + h), min(H, y + h))
    return out


def report(before: np.ndarray, after: np.ndarray, area: np.ndarray, weak: np.ndarray) -> Dict[str, object]:
    """The measures of a calm step inside ``area`` (bool [H,W]): fine detail in the weak-neighbourhood pixels before
    / after, strong edges kept whole and their worst contrast loss, edge width before / after
    (``rebuild.edge_width``), new hard edges (``rebuild.new_hard_edges``)."""
    from . import rebuild
    area = np.asarray(area, bool)
    wk = np.asarray(weak, bool) & area
    r: Dict[str, object] = {"fine_before": fine_energy(before, wk), "fine_after": fine_energy(after, wk),
                            "weak_share": float(wk.sum()) / max(1, int(area.sum()))}
    r["edges"] = strong_edges(before, after, area)
    r["ew_before"] = rebuild.edge_width(before, area)
    r["ew_after"] = rebuild.edge_width(after, area)
    r["hard"] = rebuild.new_hard_edges(before, after, area)
    return r
