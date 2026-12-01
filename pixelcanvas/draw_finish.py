"""``pixelcanvas polish``: the finishing pass of a picture drawn from a request, run in the finish stage.

Six parts, each reported in numbers and each one switchable (``--no-<part>``):

  strays   specks on the line layer that no line draws, and line ends that run on past a crossing, are painted out
  clean    streaks and patches inside each colour area are smoothed toward the area's own colour; edges stay
  lines    line art takes a dark shade of the colour it borders (coloured line art) instead of plain black
  depth    atmospheric perspective: farther subjects (plan order) lighter and cooler, toward the sky colour
  grade    one light over the whole picture: lights lean toward the light's colour, darks toward its cool
           complement
  soften   soft edges between colour areas for painterly and soft styles (cel and ink keep their crisp edges)

The result is stored on the ``fx`` layer as an ordinary RGBA layer that reproduces the pass over the layers below
(as ``pixelcanvas fx`` does), so it is one undoable step, shows in layered exports and the time-lapse.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import coords
from . import draw_core as dc
from .coords import UsageError

WARM_WHITE = (255, 242, 222)
PARTS = ("strays", "clean", "lines", "depth", "grade", "soften")
# the picture-level finish of figures drawn over the 3D guide (on by default there; elsewhere when asked)
FX_PARTS = ("rim", "dof", "motion", "glow", "vignette", "tone", "grain")
USAGE = {"polish": "pixelcanvas polish   [--no-strays --no-clean --no-lines --no-depth --no-grade --no-soften "
                   "--no-rim --no-dof --no-glow --no-vignette --no-tone]   [--clean 0-1 --grade 0-1 --depth 0-1 "
                   "--soften 0-1 --rim 0-1 --dof 0-1 --glow 0-1 --vignette 0-1 --tone 0-1 --grain 0-1]   [--focus <figure>] "
                   "[--motion <figure>[:left|right|up|down|<deg>|toward|away] --motion-amount 0-1]"}


# ============================================================================================ colour helpers

def _lab(rgb01: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(rgb01, np.float32), cv2.COLOR_RGB2Lab)


def _rgb(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(np.ascontiguousarray(lab, np.float32), cv2.COLOR_Lab2RGB), 0, 1)


def _smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _lch_of(rgb255) -> Tuple[float, float, float]:
    return dc.rgb_to_lch(tuple(float(v) for v in rgb255))


# ============================================================================================ the parts

def strays_mask(p, line_a: np.ndarray) -> Tuple[np.ndarray, int]:
    """Specks: small bits of the line layer that no line record draws (left over from cuts, deletes and stray
    clicks). A record's own short marks (a nose dot, a lash tip) are never touched; scatter and detail marks are
    meant and stay."""
    from .draw_line import record_path
    s = dc.work_scale(p)
    m = (line_a > 0.25).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if k <= 1:
        return np.zeros((p.H, p.W), bool), 0
    drawn = np.zeros((p.H, p.W), np.uint8)
    for r in dc.dstate(p)["lines"]:
        P = record_path(p, r)
        if len(P) >= 1:
            cv2.polylines(drawn, [np.round(P).astype(np.int32).reshape(-1, 1, 2)], bool(r.get("closed")), 1,
                          max(3, int(4 * s)))
    lim_area = int((6 * s) ** 2)                     # under about 6 x 6 delivered pixels
    ids = []
    for i in range(1, k):
        if st[i, cv2.CC_STAT_AREA] >= lim_area:
            continue
        x, y, w, h = st[i, :4]
        if (drawn[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i]).any():
            continue
        ids.append(i)
    out = np.isin(lab, ids) if ids else np.zeros((p.H, p.W), bool)
    if out.any():
        out = cv2.dilate(out.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, s)) > 0
    return out, len(ids)


def _fill_colour_under(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The picture with ``mask`` painted from its surroundings (what a line or speck lies on)."""
    u8 = np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)
    H, W = mask.shape
    f = 4 if max(H, W) > 1600 else 2 if max(H, W) > 800 else 1
    if f > 1:
        small = cv2.resize(u8, (W // f, H // f), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(mask.astype(np.float32), (W // f, H // f), interpolation=cv2.INTER_AREA) > 0.0
        sm = cv2.dilate(sm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        inp = cv2.inpaint(small, sm.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        big = cv2.resize(inp, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        big = cv2.inpaint(u8, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return big.astype(np.float32) / 255.0


def coloured_lines(img: np.ndarray, line_a: np.ndarray, strength: float) -> Tuple[np.ndarray, float]:
    """Line pixels take a dark shade of the colour beside them: the hue of the fill, about a quarter of its
    lightness, a little less chroma. Returns (picture, share of the canvas recoloured)."""
    a = np.clip(line_a, 0, 1)
    on = a > 0.2
    if not on.any():
        return img, 0.0
    under = _fill_colour_under(img, cv2.dilate(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    lab = _lab(under)
    L = lab[..., 0]
    lab[..., 0] = np.clip(0.24 * L, 5.0, 22.0)
    lab[..., 1:] *= 0.85
    col = _rgb(lab)
    cur = _lab(img)[..., 0]
    # only where the line is dark already (an inked line, not a light rim or a white catch-light)
    w = strength * a * _smooth(-cur, -55.0, -25.0)
    out = img * (1 - w[..., None]) + col * w[..., None]
    return out, float((w > 0.05).mean())


def depth_weights(p) -> Dict[str, float]:
    """subject -> how far it is (0 nearest .. 1 farthest) from the plan's depth order, in a picture with open air
    (a sky): the sky and a backdrop that fills the frame are not hazed (they are the air itself). Indoors and for a
    figure with what it holds there is no air to see through: nothing."""
    from .draw_checks import depth_order
    from .workflow_draw import is_ground
    d = dc.dstate(p)
    if not (any("sky" in s for s in d["subjects"]) or any("sky" in n for n in d["parts"])):
        return {}
    order = [s for s in depth_order(p) if s in d["subjects"]]
    keep = []
    for s in order:
        b = d["subjects"][s]["box"]
        full = (b[2] - b[0]) * (b[3] - b[1]) >= 0.8e6
        if any(w in s for w in ("sky", "background", "backdrop", "wall")) or (full and is_ground(s)) or full:
            continue
        keep.append(s)
    if len(keep) < 2:
        return {}
    n = len(keep) - 1
    return {s: 1.0 - i / n for i, s in enumerate(keep)}


def subject_mask(p, s: str) -> np.ndarray:
    from .draw_checks import region_subject
    m = np.zeros((p.H, p.W), bool)
    for n in p.state.get("regions", {}):
        if n == s or region_subject(p, n) == s:
            try:
                m |= p.region_mask(n)
            except Exception:  # noqa: BLE001
                continue
    return m


def haze_colour(p, img: np.ndarray) -> Tuple[int, int, int]:
    """The air: the sky swatch near the horizon (or the picture's top), a little lighter, greyer and cooler."""
    sw = dc.dstate(p)["palette"]["swatches"]
    base = None
    for n in ("sky-low", "sky", "background"):
        if n in sw:
            base = dc.from_hex(sw[n])
            break
    if base is None:
        top = img[: max(1, img.shape[0] // 6)].reshape(-1, 3)
        base = tuple(float(v) for v in np.median(top, 0) * 255)
    L, C, h = _lch_of(base)
    from .draw_scene import _toward
    return dc.lch_to_rgb(min(92.0, L + 10.0), 0.75 * C, _toward(h, 250.0, 0.1))


def light_colour(p, img_u8: np.ndarray) -> Tuple[int, int, int]:
    """The light's colour: a sun, lamp or light swatch (or the sky low by the sun), else a warm white."""
    d = dc.dstate(p)
    kl = d.get("key_light") or {}
    if kl.get("key"):
        return tuple(int(v) for v in kl["key"])     # the scene's key light (shade all set it from the kit)
    sw = d["palette"]["swatches"]
    for n in ("light", "sun", "lamp", "glow", "sky-low"):
        if n in sw:
            return dc.from_hex(sw[n])
    return WARM_WHITE           # no sun or lamp in the picture: a plain warm light (a backdrop or a blue sky is
    #                             not the light's colour)


def grade(img: np.ndarray, light_rgb, amount: float) -> np.ndarray:
    """Split toning toward one light: the lights lean toward its colour, the darks toward its cool complement."""
    lab = _lab(img)
    L = lab[..., 0]
    Ll, Cl, hl = _lch_of(light_rgb)
    lt = np.array(_lab(np.array([[np.asarray(light_rgb, np.float32) / 255.0]]))[0, 0])
    from .draw_scene import _toward
    cool = dc.lch_to_rgb(30.0, 22.0, _toward((hl + 180.0) % 360, 255.0, 0.6))
    ct = np.array(_lab(np.array([[np.asarray(cool, np.float32) / 255.0]]))[0, 0])
    # a tint, not a mix: the light's own colour direction is added to the lights and the shadow's to the darks,
    # so saturated colours keep their chroma and a white light changes almost nothing
    w_hi = amount * 0.35 * _smooth(L, 40.0, 92.0)
    w_lo = amount * 0.3 * _smooth(-L, -45.0, -8.0)
    for c in (1, 2):
        lab[..., c] = lab[..., c] + lt[c] * w_hi + ct[c] * w_lo
    # the lights lift a touch toward the light, the darks sink a touch
    lab[..., 0] = L + amount * (1.5 * _smooth(L, 60.0, 95.0) - 1.5 * _smooth(-L, -40.0, -5.0))
    return _rgb(lab)


def soften(img: np.ndarray, protect: np.ndarray, S: float, amount: float) -> Tuple[np.ndarray, float]:
    """Soft edges between colour areas (not on lines, lettering or the lit rims the protect mask holds)."""
    g = cv2.cvtColor(np.clip(img * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(g, 18, 48) > 0
    e &= ~protect
    if not e.any():
        return img, 0.0
    r = max(1.0, 0.0018 * S)
    wmap = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 1.5 * r)
    wmap = np.clip(wmap / max(1e-6, float(np.quantile(wmap[e], 0.5))), 0, 1) * amount * 0.85
    wmap[protect] = 0.0
    blur = cv2.GaussianBlur(img, (0, 0), r)
    out = img * (1 - wmap[..., None]) + blur * wmap[..., None]
    return out, float((wmap > 0.1).mean())


def spur_mask(p, line_a: np.ndarray) -> Tuple[np.ndarray, int]:
    """Line ends that run on past a crossing: from a free end back to the first junction, when that run is
    shorter than a short dash (an outline that overshoots the line it meets). The pixels of those runs, widened
    to the line's width, and how many."""
    from skimage.morphology import skeletonize
    s = dc.work_scale(p)
    m = line_a > 0.4
    if not m.any():
        return np.zeros_like(m), 0
    sk = skeletonize(m)
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    nb = np.rint(cv2.filter2D(sk.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)).astype(int)
    ends = np.argwhere(sk & (nb == 1))
    junction = sk & (nb >= 3)
    lim = max(6, int(0.012 * max(p.W, p.H)))
    width = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    out = np.zeros(m.shape, np.uint8)
    n = 0
    H, W = m.shape
    for y, x in ends:
        path = [(int(y), int(x))]
        seen = {path[0]}
        cy, cx = path[0]
        hit = False
        for _ in range(lim):
            nxt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = cy + dy, cx + dx
                    if (dy or dx) and 0 <= yy < H and 0 <= xx < W and sk[yy, xx] and (yy, xx) not in seen:
                        if nxt is None or junction[yy, xx]:
                            nxt = (yy, xx)
            if nxt is None:
                break
            if junction[nxt]:
                hit = True
                break
            path.append(nxt)
            seen.add(nxt)
            cy, cx = nxt
        if not hit or len(path) < 2 * s:
            continue
        # the run up to (not into) the junction, as wide as the line there
        r = int(max(1.0, 1.4 * float(np.median([width[q] for q in path]))))
        keep = path[: max(1, len(path) - r)]
        for (py, px) in keep:
            cv2.circle(out, (int(px), int(py)), r, 1, -1)
        n += 1
    return (out > 0) & m, n


def clean(p, img: np.ndarray, protect: np.ndarray, amount: float) -> Tuple[np.ndarray, int]:
    """Streaks and patches inside each colour area are smoothed toward the area's own local colour (the colour is
    averaged inside the area only, so area edges stay where they are); lines, eyes and lettering are kept."""
    from .workflow_draw import is_text
    S = float(max(p.W, p.H))
    sig = max(2.0, 0.006 * S)
    out = img.copy()
    n = 0
    # a scene kit's surfaces are painted clean already: smoothing them smears their detail (flowers, windows,
    # chalk) into a filter-like blur
    regs = [r for r, v in p.state.get("regions", {}).items() if not is_text(r) and
            not r.startswith(("eye", "iris", "pupil")) and (v or {}).get("how") != "scene"]
    for r in regs:
        try:
            m = p.region_mask(r) & ~protect
        except Exception:  # noqa: BLE001
            continue
        if m.sum() < 400:
            continue
        ys, xs = np.nonzero(m)
        pad = int(3 * sig) + 2
        y0, y1 = max(0, ys.min() - pad), min(p.H, ys.max() + 1 + pad)
        x0, x1 = max(0, xs.min() - pad), min(p.W, xs.max() + 1 + pad)
        mm = m[y0:y1, x0:x1].astype(np.float32)
        sub = out[y0:y1, x0:x1]
        num = cv2.GaussianBlur(sub * mm[..., None], (0, 0), sig)
        den = cv2.GaussianBlur(mm, (0, 0), sig)[..., None]
        local = num / np.maximum(den, 1e-4)
        w = amount * mm[..., None]
        out[y0:y1, x0:x1] = sub * (1 - w) + local * w
        n += 1
    return out, n


# ============================================================================================ figures drawn over the 3D guide

def figure_maps(p) -> Optional[dict]:
    """The drawn figures' maps at canvas size: part labels, depth, the table, a mask per figure and the face of
    each figure (its head, widened a little): the face of the focus figure is never blurred or smeared."""
    try:
        from .draw_figure2d import drawn, load_maps
    except Exception:  # noqa: BLE001
        return None
    if not drawn(p):
        return None
    mp = load_maps(p)
    if mp is None:
        return None
    tb = mp["table"]
    lab = cv2.resize(mp["lab"].astype(np.int32), (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    z = cv2.resize(mp["z"].astype(np.float32), (p.W, p.H), interpolation=cv2.INTER_NEAREST)
    S = float(max(p.W, p.H))
    subjects = sorted({t["subj"] for t in tb if not t.get("block") and not str(t["subj"]).startswith("@")})
    figs: Dict[str, np.ndarray] = {}
    faces: Dict[str, np.ndarray] = {}
    for subj in subjects:
        ks = [k for k, t in enumerate(tb) if t["subj"] == subj and not t.get("block")]
        figs[subj] = np.isin(lab, ks)
        fm = np.isin(lab, [k for k, t in enumerate(tb) if t["subj"] == subj and t["group"] == "head"])
        if fm.any():
            fm = cv2.dilate(fm.astype(np.uint8), dc.disk(max(2.0, 0.01 * S))) > 0
        faces[subj] = fm
    if not figs:
        return None
    nrm = cv2.resize(mp["nrm"].astype(np.float32), (p.W, p.H), interpolation=cv2.INTER_LINEAR)
    return {"lab": lab, "z": z, "table": tb, "figs": figs, "faces": faces, "nrm": nrm}


def focus_figure(fm: Optional[dict], name: Optional[str]) -> Optional[str]:
    """The named figure, else the largest one on the canvas."""
    if not fm or not fm["figs"]:
        return None
    if name and name in fm["figs"]:
        return name
    return max(fm["figs"], key=lambda s_: int(fm["figs"][s_].sum()))


def _masked_blur(img: np.ndarray, src: np.ndarray, sig: float) -> np.ndarray:
    """``img`` blurred from the pixels in ``src`` only (no colour from outside ``src`` bleeds in)."""
    sf = src.astype(np.float32)
    w = cv2.GaussianBlur(sf, (0, 0), sig)
    num = cv2.GaussianBlur(img * sf[..., None], (0, 0), sig)
    return np.where(w[..., None] > 1e-3, num / np.maximum(w[..., None], 1e-3), img)


def background_depth(p, shape) -> np.ndarray:
    """Camera depth of every pixel of the background: the ground plane below the horizon, a scene kit's ceiling and
    side walls where it has them, a far constant elsewhere (the sky, a plain backdrop)."""
    from . import draw_pose as DP
    H, W = shape
    far = 60.0
    try:
        cam = DP.camera_of(p).resized(W, H)
    except Exception:  # noqa: BLE001
        return np.full(shape, far, np.float32)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    d = cam.rays(uu, vv)
    best = np.full(shape, far, np.float32)

    def plane(axis: int, val: float):
        comp = d[..., axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - cam.C[axis]) / comp
        ok_ = np.isfinite(t) & (t > 0.05)
        np.minimum(best, np.where(ok_, t, far).astype(np.float32), out=best)
    plane(1, 0.0)
    try:
        from .scene3d import depth_map         # any scene kit: its own surfaces' depth
        zk = depth_map(p, shape, far)
        if zk is not None:
            return zk
    except Exception:  # noqa: BLE001
        pass
    try:
        from .scene3d import scene_rec
        rec = scene_rec(p) or {}
    except Exception:  # noqa: BLE001
        rec = {}
    kit = str(rec.get("kit") or "")
    o = rec.get("opts") or {}
    if kit in ("corridor", "room", "classroom"):
        plane(1, float(o.get("height") or 3.0))
        w = float(o.get("width") or (3.2 if kit == "corridor" else 8.0))
        plane(0, -w / 2.0)
        plane(0, w / 2.0)
    return np.minimum(best, far)


def _pm_blur(img: np.ndarray, m: np.ndarray, sig: float) -> Tuple[np.ndarray, np.ndarray]:
    """Premultiplied blur of the pixels in ``m``: (colour, alpha); no colour from outside ``m`` enters."""
    mf = m.astype(np.float32)
    a = cv2.GaussianBlur(mf, (0, 0), sig)
    c = cv2.GaussianBlur(img * mf[..., None], (0, 0), sig)
    return c / np.maximum(a[..., None], 1e-4), a


def _fill_from(img: np.ndarray, src: np.ndarray, sig0: float) -> np.ndarray:
    """``img`` with every pixel outside ``src`` filled from the nearest ``src`` pixels (premultiplied blurs of
    growing size, each used where the smaller ones did not reach): no pixel is left without colour (a pixel far
    from ``src`` would otherwise divide nothing by nearly nothing and turn black)."""
    out = img.copy()
    done = src.copy()
    sig = sig0
    for _ in range(8):
        if done.all():
            break
        c, a = _pm_blur(img, src, sig)
        put = ~done & (a > 0.02)
        out[put] = c[put]
        done |= put
        sig *= 3.0
    return out


def depth_of_field(p, img: np.ndarray, fm: dict, focus: str, amount: float) -> Tuple[np.ndarray, float]:
    """Shallow focus by camera distance, in layers: the background (scene kit or plain ground) blurs by its own
    depth, each other figure blurs as one unit by its depth (premultiplied by its mask, so no background colour
    bleeds into it), the focus figure and anything at its depth stay sharp."""
    S = float(max(p.W, p.H))
    fmask = fm["figs"][focus]
    if not fmask.any():
        return img, 0.0
    zf = float(np.median(fm["z"][fmask]))
    # modest and depth-graded: shapes stay readable (depth comes mostly from the air: background_air)
    sig_max = max(0.6, amount * 0.0012 * S)
    lw = dc.disk(max(1.5, 0.006 * S))
    figs_d = {k_: cv2.dilate(m.astype(np.uint8), lw) > 0 for k_, m in fm["figs"].items()}
    anyfig = np.zeros_like(fmask)
    for m in figs_d.values():
        anyfig |= m
    drawn_bg = (fm["lab"] >= 0) & ~anyfig
    zb = background_depth(p, fmask.shape)
    zb = np.where(drawn_bg & (fm["z"] < 1e3), fm["z"], zb)

    def sig_of(z):
        # nearer than the focus (foreground flowers, grass) stays nearly crisp: the eye reads it as detail
        near = np.where(np.asarray(z) < zf, 0.25, 1.0)
        return np.clip(np.abs(z - zf) / np.maximum(z, 1e-3) / 0.6, 0.0, 1.0) * sig_max * near
    bg = ~anyfig
    sb = sig_of(zb)
    out = img.copy()
    prev = 0.0
    for frac in (0.33, 0.66, 1.0):
        sig = max(0.5, frac * sig_max)
        c, a = _pm_blur(img, bg, sig)
        t = np.clip((sb - prev) / max(frac * sig_max - prev, 1e-3), 0, 1) * bg
        out = out * (1 - t[..., None]) + c * t[..., None]
        prev = frac * sig_max
    # background pixels hidden behind figures: filled from the blurred background so a blurred figure has no hole
    base = np.where(anyfig[..., None], _fill_from(out, bg, max(2.0, sig_max)), out)
    order = sorted(fm["figs"], key=lambda k_: -float(np.median(fm["z"][fm["figs"][k_]])) if fm["figs"][k_].any() else 0)
    for k_ in order:
        m = figs_d[k_]
        if k_ == focus or not m.any():
            continue
        zk = float(np.median(fm["z"][fm["figs"][k_]]))
        # a figure in the picture stays crisp: the shallow focus is for the place, never over a face
        sk = 0.0
        if sk < 0.6:
            base = np.where(m[..., None], img, base)
            continue
        c, a = _pm_blur(img, m, sk)
        base = base * (1 - a[..., None]) + c * a[..., None]
    # the air reaches right up to the figure's painted edge and its outline (a ring left out reads as a halo)
    keep_f = fmask.copy()
    if fm.get("line_a") is not None:
        keep_f |= (cv2.dilate((fm["line_a"] > 0.1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & figs_d[focus]
    base = background_air(base, ~keep_f, zb, zf, amount)
    base = paste_figure(base, img, fmask, fm.get("line_a"), S)
    return base, float((sb > 0.5).mean())


def background_air(img: np.ndarray, bg: np.ndarray, zb: np.ndarray, zf: float, amount: float) -> np.ndarray:
    """Depth by value and colour, not by blur: behind the focus the background's value range is compressed toward
    its own mean and its saturation lowered, more the farther (up to about a sixth), so the figure keeps the
    strongest contrast and colour in the picture."""
    if not bg.any():
        return img
    w = np.clip((zb - zf) / np.maximum(zb, 1e-3) / 0.7, 0.0, 1.0) * bg
    w = 0.35 + 0.65 * w
    w = w * bg * float(np.clip(amount / 0.6, 0.0, 1.5))
    lab = _lab(np.clip(img, 0, 1))
    Lm = float(np.median(lab[..., 0][bg]))
    k = cv2.GaussianBlur((0.16 * w).astype(np.float32), (0, 0), 3.0)[..., None]   # a smooth weight: no seams
    lab[..., 0] = lab[..., 0] + (Lm - lab[..., 0]) * k[..., 0]
    lab[..., 1:] = lab[..., 1:] * (1 - 0.8 * k)
    return np.clip(_rgb(lab), 0, 1)


def paste_figure(out: np.ndarray, img: np.ndarray, fmask: np.ndarray, line_a: Optional[np.ndarray], S: float):
    """The crisp figure back over a blurred picture: its shape plus its own outline (the line art touching it),
    the paste mask eroded a pixel and feathered inward, so no light or dark fringe is left round it."""
    P = fmask.copy()
    if line_a is not None:
        near = cv2.dilate(fmask.astype(np.uint8), dc.disk(max(2.0, 0.008 * S))) > 0
        # the outline with its soft edge and a pixel more: a fine line at the edge survives the feathering
        P |= (cv2.dilate((line_a > 0.1).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & near
    k3 = np.ones((3, 3), np.uint8)
    inner = cv2.erode(P.astype(np.uint8), k3) > 0
    a = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 0.8)
    a = np.maximum(a * P, cv2.erode(inner.astype(np.uint8), k3).astype(np.float32))
    return out * (1 - a[..., None]) + img * a[..., None]


def figure_fringe(p, fm: dict, line_a: Optional[np.ndarray]) -> np.ndarray:
    """Colour of a figure that spills outside its own outline (a fill a few pixels wider than the line art): the
    pixels of the figure's shape next to the background that have the figure's line on their inner side (walking
    inward from the pixel meets the line within a few pixels). Where the outline breaks (a light break on the lit
    edge) nothing is taken: the fill itself is the edge there."""
    out = np.zeros((p.H, p.W), bool)
    if line_a is None:
        return out
    S = float(max(p.W, p.H))
    L = line_a > 0.4
    r = max(2.0, 0.003 * S)
    for subj, F in fm["figs"].items():
        if not F.any():
            continue
        bgd = cv2.distanceTransform(F.astype(np.uint8), cv2.DIST_L2, 3)
        cand = F & ~L & (bgd <= r)
        if not cand.any():
            continue
        # the inward direction: up the distance to the background
        sm = cv2.GaussianBlur(np.minimum(bgd, 3 * r).astype(np.float32), (0, 0), 1.5)
        gy, gx = np.gradient(sm)
        ys, xs = np.nonzero(cand)
        g = np.stack([gx[ys, xs], gy[ys, xs]], 1)
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        hit = np.zeros(len(ys), bool)
        # the line met must be the outline itself (at the shape's edge), not a strand or fold line further in
        Le = L & (bgd <= 1.5 * r)
        for t in np.arange(1.0, r + 1.0, 1.0):
            qx = np.clip(np.round(xs + g[:, 0] * t).astype(int), 0, p.W - 1)
            qy = np.clip(np.round(ys + g[:, 1] * t).astype(int), 0, p.H - 1)
            hit |= Le[qy, qx]
        out[ys[hit], xs[hit]] = True
    return out


def _dir_vec(spec: str, fallback: np.ndarray) -> np.ndarray:
    s_ = (spec or "").strip().lower()
    words = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
    if s_ in words:
        return np.array(words[s_])
    try:
        a = np.radians(float(s_))
        return np.array([np.cos(a), -np.sin(a)])
    except ValueError:
        return fallback


def motion_direction(p, subj: str):
    """Which way a figure moves on the canvas: where its toes point (heel to toe, both feet); 'toward' when they
    point at the viewer (little sideways component), else right."""
    from . import draw_pose as DP
    for el in DP.figures(p):
        if el["subject"] != subj:
            continue
        try:
            j = el["j2d"]
            v = sum(np.asarray(j[f"foot-{s_}"], float) - np.asarray(j[f"heel-{s_}"], float) for s_ in "rl")
            if abs(v[0]) < 0.6 * abs(v[1]):
                return "toward"
            v = np.array([v[0], 0.12 * v[1]])
            if np.linalg.norm(v) > 1e-6:
                return v / np.linalg.norm(v)
        except Exception:  # noqa: BLE001
            pass
    return np.array([1.0, 0.0])


def _wedge(canvas: np.ndarray, a, b, w: float) -> None:
    """A tapered speed line from ``a`` (width ``w``) to a point at ``b``."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n < 2:
        return
    nn = np.array([-d[1], d[0]]) / n * (w / 2.0)
    mid = a + d * 0.35
    poly = np.array([a, mid + nn, b, mid - nn], np.float32)        # tapered at both ends
    cv2.fillPoly(canvas, [np.round(poly * 4).astype(np.int32)], 1.0, lineType=cv2.LINE_AA, shift=2)


def _line_ink(img: np.ndarray, lines: np.ndarray, alpha: float) -> np.ndarray:
    """Speed lines: always lighter than their ground (a streak of light). A darker streak on a light floor or wall
    reads as a scratch across the picture, not as speed; on a light ground the line is a little stronger instead."""
    lum = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    light = 1.0 - (1.0 - img) * 0.25
    k = np.clip(1.0 + 0.6 * (lum - 0.5), 1.0, 1.3)[..., None]       # light grounds: a stronger stroke
    w = np.clip(np.clip(lines, 0, 1)[..., None] * alpha * k, 0, 1)
    return img * (1 - w) + light * w


def motion_blur(p, img: np.ndarray, fm: dict, subj: str, d, amount: float) -> Tuple[np.ndarray, float, str]:
    """Speed round one figure; the figure itself stays exactly as drawn. Toward or away from the viewer: a radial
    zoom blur of the background centred on the figure plus a few radial speed lines at the frame's edges.
    Sideways: a directional blur of the background and a few thin speed lines trailing behind the figure. The blur
    fades to nothing at the figure's silhouette. Returns (picture, share changed, mode)."""
    S = float(max(p.W, p.H))
    H, W = img.shape[:2]
    fmask = fm["figs"][subj]
    if not fmask.any():
        return img, 0.0, "none"
    F = cv2.dilate(fmask.astype(np.uint8), dc.disk(max(1.5, 0.007 * S))) > 0
    # the other figures are not background: they stay as drawn, and no speed line crosses them
    others = np.zeros_like(fmask)
    for k_, m_ in fm["figs"].items():
        if k_ != subj:
            others |= m_
    if others.any():
        F |= cv2.dilate(others.astype(np.uint8), dc.disk(max(1.5, 0.007 * S))) > 0
    keep_out = cv2.dilate(F.astype(np.uint8), dc.disk(0.02 * S)) > 0
    bg = ~F
    dist = cv2.distanceTransform(bg.astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.clip(dist / (0.08 * S), 0, 1)
    ys, xs = np.nonzero(fmask)
    c = np.array([xs.mean(), ys.mean()])
    lines = np.zeros((H, W), np.float32)
    rng = np.random.default_rng(11)
    radial = isinstance(d, str)
    if radial:
        n = 10
        acc = np.zeros_like(img)
        wacc = np.zeros((H, W), np.float32)
        bf = bg.astype(np.float32)
        for k in range(n):
            sc = 1.0 + 0.025 * amount * k / (n - 1)
            M = np.float32([[sc, 0, (1 - sc) * c[0]], [0, sc, (1 - sc) * c[1]]])
            Mi = cv2.invertAffineTransform(M)
            acc += cv2.warpAffine(img * bf[..., None], Mi, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            wacc += cv2.warpAffine(bf, Mi, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        zoom = acc / np.maximum(wacc[..., None], 1e-4)
        w = fade * min(1.0, 1.2 * amount)
        out = img * (1 - w[..., None]) + zoom * w[..., None]
        # radial speed lines in the frame's outer band, pointing at the figure
        R = float(np.hypot(W, H)) / 2.0
        n_l = 0
        for ang in np.sort(rng.uniform(0, 2 * np.pi, 40)):
            u = np.array([np.cos(ang), np.sin(ang)])
            if abs(u[1]) > 0.55:
                continue                     # from the sides only: lines on the floor read as scratches
            # from the frame edge inward
            t_edge = min([t for t in ((W - c[0]) / u[0] if u[0] > 1e-6 else 1e9, -c[0] / u[0] if u[0] < -1e-6 else 1e9,
                                      (H - c[1]) / u[1] if u[1] > 1e-6 else 1e9, -c[1] / u[1] if u[1] < -1e-6 else 1e9)])
            a_ = c + u * t_edge
            a_ = c + u * t_edge * 1.02
            b_ = c + u * t_edge * rng.uniform(0.5, 0.66)
            one = np.zeros((H, W), np.float32)
            _wedge(one, a_, b_, max(2.0, rng.uniform(0.004, 0.007) * S))
            if (one > 0.1)[keep_out].any() or n_l >= 12:
                continue                     # a line never crosses a figure: it frames them
            lines = np.maximum(lines, one)
            n_l += 1
        if n_l < 3:
            lines[:] = 0.0                   # one or two lines alone read as strays, not as speed
        mode = "toward the viewer: radial zoom blur of the background, radial speed lines at the edges"
    else:
        d = np.asarray(d, float)
        L = max(3, int(amount * 0.03 * S))
        from_k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
        for t in np.linspace(-L, L, 4 * L + 1):
            from_k[int(round(L + d[1] * t)), int(round(L + d[0] * t))] = 1.0
        from_k /= from_k.sum()
        bf = bg.astype(np.float32)
        cc = cv2.filter2D(img * bf[..., None], -1, from_k, borderType=cv2.BORDER_REFLECT)
        aa = cv2.filter2D(bf, -1, from_k, borderType=cv2.BORDER_REFLECT)
        pan = cc / np.maximum(aa[..., None], 1e-4)
        # a jump (up or down): a light pan only, no streaks; the painted background stays readable
        w = fade * min(1.0, 1.2 * amount) * (0.3 if abs(d[1]) > abs(d[0]) else 1.0)
        out = img * (1 - w[..., None]) + pan * w[..., None]
        # thin lines trailing behind the figure, clear of its silhouette
        back = -d
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        gap = 0.02 * S
        vertical = abs(back[1]) > abs(back[0])
        a0, a1 = (x0, x1) if vertical else (y0, y1)
        for t_ in np.linspace(a0 + 0.2 * (a1 - a0), a1 - 0.15 * (a1 - a0), 4) + rng.uniform(-0.03, 0.03, 4) * S:
            if vertical:                     # up or down: lines trail from the figure's lower (upper) edge
                xx = int(np.clip(t_, 0, W - 1))
                col = np.nonzero(fmask[:, xx])[0]
                if len(col) == 0:
                    continue
                yy_ = col.max() if back[1] > 0 else col.min()
                if (yy_ - y0 if back[1] > 0 else y1 - yy_) < 0.6 * (y1 - y0):
                    continue                 # that column ends at a lock of hair or a hand: a line there dangles
                st = np.array([xx, yy_], float) + back * gap
            else:
                yy = int(np.clip(t_, 0, H - 1))
                row = np.nonzero(fmask[yy])[0]
                if len(row) == 0:
                    continue
                x_edge = row.min() if back[0] < 0 else row.max()
                if (x1 - x_edge if back[0] < 0 else x_edge - x0) < 0.6 * (x1 - x0):
                    continue                 # that row ends inside the figure's width: a line there dangles
                st = np.array([x_edge, yy], float) + back * gap
            ln = rng.uniform(0.2, 0.32) * S * (0.5 + amount)
            one = np.zeros((H, W), np.float32)
            _wedge(one, st + back * ln, st, max(1.2, rng.uniform(0.0025, 0.004) * S))
            if others.any() and (one > 0.1)[cv2.dilate(others.astype(np.uint8), dc.disk(0.02 * S)) > 0].any():
                continue
            lines = np.maximum(lines, one)
        n_kept = cv2.connectedComponents((lines > 0.1).astype(np.uint8))[0] - 1
        if vertical:
            n_kept = 0                       # streaks hanging under a jump read as scratches in the sky and grass
        if n_kept < 3:
            lines[:] = 0.0                   # one or two lines alone read as strays, not as speed
        mode = "sideways: background blurred along the motion" + (
            ", speed lines trailing behind" if n_kept >= 3 else "")
    lines *= ~(cv2.dilate(F.astype(np.uint8), dc.disk(0.01 * S)) > 0)
    out = _line_ink(out, lines, 0.55 + 0.3 * amount)
    out = paste_figure(out, img, fmask, fm.get("line_a"), S)
    for k_, m_ in fm["figs"].items():
        if k_ != subj and m_.any():
            out = paste_figure(out, img, m_, fm.get("line_a"), S)
    return out, float((np.abs(out - img).sum(-1) > 0.03).mean()), mode


def rim_light(p, img: np.ndarray, fm: dict, light_rgb, amount: float,
              keep: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """A thin bright rim inside each figure's outline on the side that faces the plan light (not on the face)."""
    S = float(max(p.W, p.H))
    lv = dc.light_vec(dc.dstate(p))
    d2 = np.array([lv[0], lv[1]], float)
    if np.linalg.norm(d2) < 1e-3:
        return img, 0.0
    d2 /= np.linalg.norm(d2)
    w_px = max(2.0, 0.0065 * S)         # past the outline's own width: the rim lies just inside the line
    if str((dc.dstate(p).get("key_light") or {}).get("time", "day")) in ("sunset", "night"):
        w_px = max(3.0, 0.0095 * S)     # a low sun or a lamp: a clear band of light along the lit edge
    tot = np.zeros(img.shape[:2], bool)
    lit_line = np.zeros(img.shape[:2], bool)
    col = np.asarray(light_rgb, np.float32) / 255.0
    for subj, m in fm["figs"].items():
        if not m.any():
            continue
        M = np.float32([[1, 0, -d2[0] * w_px], [0, 1, -d2[1] * w_px]])
        sh = cv2.warpAffine(m.astype(np.uint8), M, (p.W, p.H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        rim = m & ~sh & ~fm["faces"].get(subj, np.zeros_like(m))
        rim = cv2.morphologyEx(rim.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        tot |= rim
        if keep is not None:
            # the outline on the lit side: the line art there (just outside and inside the edge)
            md = cv2.dilate(m.astype(np.uint8), dc.disk(max(2.0, 0.004 * S))) > 0
            shd = cv2.warpAffine(md.astype(np.uint8), M, (p.W, p.H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            lit_line |= md & ~shd & keep
    if not tot.any():
        return img, 0.0
    if lit_line.any():
        # colour trace: the line facing the light takes a warmer, lighter tone of the light (the ink catches it)
        t = lit_line.astype(np.float32) * 0.3 * amount
        mix = img * 0.7 + col[None, None, :] * 0.3
        img = img * (1 - t[..., None]) + mix * t[..., None]
    if keep is not None:
        tot &= ~keep                         # the line art keeps its colour
    wmap = cv2.GaussianBlur(tot.astype(np.float32), (0, 0), 0.6) * 0.55 * amount
    if keep is not None:
        wmap[keep] = 0.0
    scr = 1.0 - (1.0 - img) * (1.0 - col[None, None, :] * 0.8)
    lum = img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722
    dk = np.clip((0.3 - lum) / 0.2, 0, 1)[..., None]
    if str((dc.dstate(p).get("key_light") or {}).get("time", "day")) == "day":
        # on black hair and dark cloth by day: a thin cool blue-grey edge, not a grey halo
        cool = img + (np.array([0.42, 0.5, 0.66], np.float32) - img) * 0.45
    else:
        # a sunset or a lamp: the warm light catches dark cloth and hair too (a clear warm edge)
        cool = img + (col[None, None, :] * 0.85 - img) * 0.5
    scr = scr * (1 - dk) + cool * dk
    return img * (1 - wmap[..., None]) + scr * wmap[..., None], float(tot.mean())


GLOW_KEYS = ("lamp", "light", "sun", "moon", "window", "glow", "fire", "lantern", "neon", "candle")


def lamp_glow(p, img: np.ndarray, amount: float) -> Tuple[np.ndarray, List[str]]:
    """Bloom round lamps and light sources: the areas named lamp / light / sun / moon / window / glow / fire ..."""
    src = np.zeros((p.H, p.W), bool)
    names = []
    for n in p.state.get("regions", {}):
        if any(k in n for k in GLOW_KEYS) and not n.startswith("sky"):
            try:
                m = p.region_mask(n)
            except Exception:  # noqa: BLE001
                continue
            if m.any() and m.mean() < 0.25:
                src |= m
                names.append(n)
    if not src.any():
        return img, []
    S = float(max(p.W, p.H))
    bright = img * src[..., None]
    g = 0.6 * cv2.GaussianBlur(bright, (0, 0), 0.015 * S) + 0.4 * cv2.GaussianBlur(bright, (0, 0), 0.04 * S)
    return 1.0 - (1.0 - img) * (1.0 - np.clip(g * 1.3 * amount, 0, 1)), names


def _scene_colours(p, fm: dict):
    """(ground colour, sky or room colour) round the figures, from the scene kit's paper; None without a kit."""
    try:
        from .scene3d import scene_rec, floor_mask, _opts_time, DEFAULTS, _rgb
    except Exception:  # noqa: BLE001
        return None
    rec = scene_rec(p)
    if rec is None:
        return None
    fl = floor_mask(p)
    pap = p.layer("paper", create=False)
    if fl is None or pap is None:
        return None
    anyf = np.zeros((p.H, p.W), bool)
    for m in fm["figs"].values():
        anyf |= m
    ys, xs = np.nonzero(anyf)
    if not len(ys):
        return None
    near = np.zeros_like(anyf)
    S = float(max(p.W, p.H))
    near[max(0, int(ys.max() - 0.15 * S)):, max(0, int(xs.min() - 0.1 * S)):int(xs.max() + 0.1 * S)] = True
    sel = fl[0] & near & ~anyf
    if sel.sum() < 50:
        sel = fl[0] & ~anyf
    if not sel.any():
        return None
    ground = np.median(pap[..., :3][sel], 0) * 255.0
    o = rec.get("opts") or {}
    tint = np.asarray(_opts_time(o)[2], float)
    indoor = rec.get("kit") in ("corridor", "room", "classroom", "bedroom", "kitchen", "stairs", "studio")
    if indoor:
        sky = _rgb(o.get("wall") or DEFAULTS["wall"])
    else:
        sky = np.asarray(_opts_time(o)[0], float) * 0.5 + np.asarray(_opts_time(o)[1], float) * 0.5
    if str(o.get("time") or "day") != "day":
        ground = ground * tint            # the paper holds day colours under the time's light
    return ground, sky, str(o.get("time") or "day"), o


def _surroundings(p, img: np.ndarray, fm: dict, line_a) -> Tuple[np.ndarray, List[str]]:
    """The place's light on the figures: the ground's and the sky's colour bounced into their shadows; in a wet
    street at night, the figures mirrored in the ground."""
    from . import envlight as EL
    sc = _scene_colours(p, fm)
    if sc is None:
        return img, []
    ground, sky, t, o = sc
    out = []
    sh = p.layer("shade", create=False)
    keep = line_a > 0.15 if line_a is not None else None
    img, share = EL.bounce(img, fm["figs"], sh[..., 3] if sh is not None else None, fm.get("nrm"), ground, sky,
                           1.0 if t == "day" else 0.8, keep=keep)
    if share > 0:
        out.append(f"bounce: the ground {coords.hex_colour(tuple(int(v) for v in ground))} and the "
                   f"surroundings {coords.hex_colour(tuple(int(v) for v in sky))} lift the "
                   f"figures' shadows ({share * 100:.1f}% of the canvas)")
    if str(o.get("weather") or "") == "rain" or o.get("wet"):
        from . import draw_pose as DP
        from .scene3d import floor_mask
        fl = floor_mask(p)
        if fl is not None:
            foot = {}
            for el in DP.figures(p):
                m = fm["figs"].get(el["subject"])
                if m is None or not m.any():
                    continue
                J = {k: np.asarray(v, float) for k, v in el["j3d"].items()}
                cam = DP.camera_of(p)
                low = min((J[f"heel-{s_}"] for s_ in "rl"), key=lambda v: v[1])
                q, _ = cam.project(np.array([[low[0], 0.0, low[2]]]))
                foot[el["subject"]] = int(np.clip(q[0, 1], 0, p.H - 1))
            img, sh2 = EL.wet_figure_reflection(img, fm["figs"], fl[0], foot, 1.0, float(max(p.W, p.H)))
            if sh2 > 0:
                out.append(f"wet: the figures mirrored in the wet ground ({sh2 * 100:.1f}% of the canvas)")
    return img, out


def _night_halos(p, img: np.ndarray, amount: float) -> Tuple[np.ndarray, List[str]]:
    """At night: a soft halo round every lamp of the scene (wider in rain)."""
    try:
        from .scene3d import scene_rec, DEFAULTS, _rgb
    except Exception:  # noqa: BLE001
        return img, []
    rec = scene_rec(p)
    if rec is None or str(rec["opts"].get("time") or "day") != "night":
        return img, []
    if "lamp" not in p.state.get("regions", {}):
        return img, []
    try:
        m = p.region_mask("lamp")
    except Exception:  # noqa: BLE001
        return img, []
    if not m.any():
        return img, []
    from . import envlight as EL
    wet = str(rec["opts"].get("weather") or "") == "rain"
    rgb = _rgb(rec["opts"].get("lamp") or DEFAULTS["lamp"])
    img = EL.lamp_halos(img, m, rgb, min(1.0, 1.4 * amount), wet)
    return img, [f"halo: a soft halo round the lamps{' in the wet air' if wet else ''}"]


# ============================================================================================ the final tone

INDOOR_KITS = ("corridor", "room", "classroom", "bedroom", "stairs", "kitchen", "studio")
# per time of day: the black floor (L*: the darkest ink and cloth never go below it), the white the lights reach
# (L* of the brightest 0.5%), the saturation knee and ceiling (HSV) and how far planes recede
TONE = {"day": {"floor": 9.5, "white": 97.0, "knee": 0.50, "cap": 0.78},
        "sunset": {"floor": 9.0, "white": 95.0, "knee": 0.50, "cap": 0.78},
        "night": {"floor": 7.0, "white": 94.0, "knee": 0.46, "cap": 0.74}}


def _scene_kit(p) -> Tuple[str, str]:
    """The scene kit's name and its time of day ('' and the key light's time without a kit)."""
    try:
        from .scene3d import scene_rec
        rec = scene_rec(p) or {}
    except Exception:  # noqa: BLE001
        rec = {}
    t = str((rec.get("opts") or {}).get("time") or (dc.dstate(p).get("key_light") or {}).get("time") or "day")
    return str(rec.get("kit") or ""), (t if t in TONE else "day")


def _ab_of(rgb255) -> np.ndarray:
    return np.array(_lab(np.array([[np.asarray(rgb255, np.float32) / 255.0]]))[0, 0])


def tone(p, img: np.ndarray, fm: Optional[dict], amount: float) -> Tuple[np.ndarray, List[str]]:
    """The last grade, as an illustrator sets the values of a finished picture by its light:

    - depth: far planes recede (indoors and at night darker and duller, outdoors by day toward the air);
    - one dark: the darkest tones (ink, black cloth, deep shade) of the figures and the place take one shared dark
      colour, the place's own colour deepened (warm in a warm room, blue-violet at night), never pure black: the
      black floor is lifted to a soft toe;
    - colour: saturation peaks are compressed softly (large areas most; small accents keep their punch);
    - lights: the brightest tones (lamps, lit windows, rims, highlights) reach near white, so even a night picture
      has its full value range."""
    out: List[str] = []
    kit, t = _scene_kit(p)
    cfg = TONE[t]
    H, W = img.shape[:2]
    S = float(max(H, W))
    anyfig = np.zeros((H, W), bool)
    if fm is not None:
        for m_ in fm["figs"].values():
            anyfig |= m_
    lab = _lab(np.clip(img, 0, 1))
    L = lab[..., 0]
    # ---- depth falloff of the place
    indoor = kit in INDOOR_KITS
    if kit:
        try:
            zb = background_depth(p, (H, W))
        except Exception:  # noqa: BLE001
            zb = None
        if zb is not None:
            bg = ~cv2.dilate(anyfig.astype(np.uint8), dc.disk(max(1.5, 0.003 * S))).astype(bool)
            zf = float(np.median(fm["z"][anyfig])) if (fm is not None and anyfig.any()) else float(np.median(zb))
            zf = float(np.clip(zf, 1.0, 30.0))
            far = np.clip(np.log(np.maximum(zb, 0.1) / (1.4 * zf)) / np.log(5.0), 0, 1)
            far = cv2.GaussianBlur((far * bg).astype(np.float32), (0, 0), max(1.0, 0.004 * S))
            k = amount * far
            if indoor or t == "night":
                # less light reaches the far end: darker, duller (lamps and bright windows keep their light)
                keep = _smooth(L, 80.0, 95.0) if t == "night" else 0.0
                dk = (0.24 if t == "night" else 0.28) * k * (1 - keep)
                lab[..., 0] = L * (1 - dk)
                lab[..., 1:] *= (1 - 0.3 * k)[..., None]
                how = "darker and duller"
            else:
                hz = _lab(np.asarray(haze_colour(p, img), np.float32)[None, None] / 255.0)[0, 0]
                w = 0.12 * k
                lab = lab * (1 - w[..., None]) + hz[None, None, :] * w[..., None]
                how = "lighter and hazier"
            out.append(f"tone: far planes recede {how} ({float((far > 0.3).mean()) * 100:.0f}% of the canvas far)")
            L = lab[..., 0]
    # ---- one shared dark: the place's colour deepened
    mid = (L > 25) & (L < 80) & ~anyfig
    if mid.sum() < 0.05 * L.size:
        mid = (L > 20) & (L < 85)
    env = lab[mid].mean(0) if mid.any() else np.array([50.0, 0.0, 0.0])
    eab = env[1:].copy()
    ec = float(np.hypot(*eab))
    if t == "night":
        kl = dc.dstate(p).get("key_light") or {}
        amb = float(kl.get("amb", 266.0))
        # the night's dark: blue-violet, never a saturated navy
        drgb = dc.lch_to_rgb(18.0, 9.0, amb)
        dab = _ab_of(drgb)[1:]
        dab = 0.6 * dab + 0.4 * (eab / max(ec, 1e-3)) * min(ec, 12.0)
    else:
        dab = (eab / max(ec, 1e-3)) * float(np.clip(0.6 * ec, 5.0, 14.0))
        if t == "sunset":
            dab = 0.7 * dab + 0.3 * _ab_of(dc.lch_to_rgb(20.0, 10.0, 330.0))[1:]
    wd = 1.0 - _smooth(L, 4.0, 38.0)
    kd = 0.4 * amount * wd
    if anyfig.any():
        # the figures' shade (not only their darkest tones) leans toward the place's light: one temperature for
        # figure and room, no cold cut-out on a warm floor
        kd = kd + 0.18 * amount * anyfig * (1.0 - _smooth(L, 45.0, 75.0)) * (1.0 - wd)
    lab[..., 1] = lab[..., 1] * (1 - kd) + dab[0] * kd
    lab[..., 2] = lab[..., 2] * (1 - kd) + dab[1] * kd
    floor = cfg["floor"] * amount
    # a washed-out picture (no dark below the floor's band): its darks are set down first, mids kept
    p1, p50 = (float(v) for v in np.percentile(L, (1.0, 50.0)))
    deep = 0.0
    if p1 > 2.2 * cfg["floor"] and p50 > p1 + 10.0:
        deep = (p1 - 1.6 * cfg["floor"]) * amount
        L = L - deep * (1.0 - _smooth(L, p1, p50))
    if t == "night":
        # the night's middle tones a little lifted: the figures read in the lamp light, the black stays black
        L = L + 5.0 * amount * np.exp(-((L - 34.0) / 16.0) ** 2)
    knee = 3.2 * max(floor, 1e-3)
    u = np.clip(1.0 - L / knee, 0, 1)
    lab[..., 0] = L + floor * u * u
    out.append(f"tone: one dark for figures and place, Lab a/b {dab[0]:+.0f}/{dab[1]:+.0f} ({t}), black floor "
               f"L* {floor:.1f}" + (f", darks set down {deep:.0f} L*" if deep > 0 else ""))
    L = lab[..., 0]
    # ---- lights reach near white
    p90, p995 = (float(v) for v in np.percentile(L, (90.0, 99.5)))
    white = cfg["white"]
    if p995 < white - 5.0 and amount > 0:
        # only a picture with no near-white at all (a night, a dim room): its lights, rims and highlights rise;
        # a day picture's skin and sky are left as they are
        lift = (white - p995) * amount
        w = _smooth(L, min(max(p90, p995 - 22.0), p995 - 2.0), p995)
        if anyfig.any():
            # the place's lights (lamps, windows, wet reflections) rise fully; on a figure only a touch (its
            # skin is often among the brightest tones of a night picture and must not bleach)
            w = w * (1.0 - 0.8 * cv2.GaussianBlur(anyfig.astype(np.float32), (0, 0), max(1.0, 0.002 * S)))
        lab[..., 0] = L + lift * w
        lab[..., 1:] *= (1 - 0.35 * w * min(1.0, lift / 20.0))[..., None]      # the hot core whitens
        out.append(f"tone: lights lifted to white (top 0.5% L* {p995:.0f} -> {p995 + lift:.0f})")
    rgb = _rgb(lab)
    # ---- saturation peaks compressed softly (large areas fully, small accents half)
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    sat = np.where(mx > 1e-4, (mx - mn) / np.maximum(mx, 1e-4), 0.0)
    k0, cap = cfg["knee"], cfg["cap"]
    span = cap - k0
    s2 = np.where(sat > k0, k0 + span * np.tanh((sat - k0) / span), sat)
    hi = (sat > k0).astype(np.float32)
    dens = cv2.GaussianBlur(hi, (0, 0), max(2.0, 0.02 * S))
    wa = amount * (0.5 + 0.5 * _smooth(dens, 0.1, 0.45))
    s2 = sat + (s2 - sat) * wa
    r = np.where(sat > 1e-4, s2 / np.maximum(sat, 1e-4), 1.0)
    rgb = mx[..., None] - (mx[..., None] - rgb) * r[..., None]
    out.append(f"tone: saturation peaks compressed (99th percentile {np.percentile(sat, 99) * 100:.0f}% -> "
               f"{np.percentile(s2, 99) * 100:.0f}%)")
    return np.clip(rgb, 0, 1), out


# ============================================================================================ command

def soft_style(p) -> bool:
    from .draw_surface import style_mode
    return style_mode(p) in ("paint", "soft")


def cmd_polish(ctx, args: List[str]):
    from . import cli, compose, fx
    from .cli import Spec, parse
    p = ctx.project
    u = USAGE["polish"]
    flags = {f"no-{k}": "flag" for k in PARTS + FX_PARTS}
    a = parse(args, Spec(u, [], dict(flags, grade="value", depth="value", soften="value", lines="value",
                                     clean="value", rim="value", dof="value", glow="value", vignette="value",
                                     grain="value", tone="value", focus="value", motion="value",
                                     **{"motion-amount": "value"}),
                         alias={"no-haze": "no-depth", "no-air": "no-depth", "no-colour": "no-lines",
                                "no-color": "no-lines", "no-specks": "no-strays", "no-soft": "no-soften",
                                "no-smooth": "no-clean", "no-bloom": "no-glow", "no-focus": "no-dof",
                                "bloom": "glow", "blur": "dof", "speed": "motion", "rim-light": "rim",
                                "haze": "depth"}))
    on = {k: not a.get(f"no-{k}") for k in PARTS}
    if not any(on.values()) and not any(a.get(k) for k in ("rim", "dof", "glow", "vignette", "grain", "motion")):
        raise UsageError("every part is off: leave at least one of " + ", ".join(PARTS), u)
    from . import draw_render
    # a rendered cel picture: its areas stay as rendered (no smoothing, no softening, its line colours kept),
    # the grade and the air are light
    rm = draw_render.render_mask(p) if draw_render.keeps_clean(p) else None
    light_amt = 0.3 if rm is not None and rm.any() else 0.6
    amt_grade = cli._num(a, "grade", light_amt, 0.0, 1.0, ctx.notes, u)
    amt_depth = cli._num(a, "depth", light_amt, 0.0, 1.0, ctx.notes, u)
    amt_lines = cli._num(a, "lines", 0.6, 0.0, 1.0, ctx.notes, u)
    amt_clean = cli._num(a, "clean", 0.5, 0.0, 1.0, ctx.notes, u)
    soft_default = 0.6 if soft_style(p) else 0.0
    amt_soft = cli._num(a, "soften", soft_default, 0.0, 1.0, ctx.notes, u)
    fm = figure_maps(p)
    if fm is not None:
        la_ = p.layer("line", create=False)
        fm["line_a"] = la_[..., 3] if la_ is not None else None
        # each figure's shape is what is painted of it: its fills and its lines (the label map can run a few
        # pixels past the drawn outline; a rim or a paste there would put a halo on the background)
        fl_ = p.layer("flat", create=False)
        if fl_ is not None and (fl_[..., 3] > 0.5).any():
            painted = fl_[..., 3] > 0.5
            for ln_ in ("shade", "paint"):
                l2_ = p.layer(ln_, create=False)
                if l2_ is not None:
                    painted |= l2_[..., 3] > 0.5
            if la_ is not None:
                painted |= la_[..., 3] > 0.1
            from scipy import ndimage as ndi
            S_ = float(max(p.W, p.H))
            for k_ in fm["figs"]:
                m_ = fm["figs"][k_]
                # small pockets the label map leaves open inside a figure (between locks of hair) but the fills
                # cover: part of the figure (no rim light round each)
                holes = ndi.binary_fill_holes(m_) & ~m_
                if holes.any():
                    lab_h, n_h = ndi.label(holes)
                    sz = np.bincount(lab_h.ravel())
                    small = np.flatnonzero(sz < (0.03 * S_) ** 2)
                    m_ = m_ | (np.isin(lab_h, small[small > 0]) & painted)
                fm["figs"][k_] = m_ & painted
    fig_default = 1.0 if fm is not None else 0.0
    # the rim by the scene's light: strong against a low sun or a lamp at night, light by day
    t_key = str((dc.dstate(p).get("key_light") or {}).get("time", "day"))
    amt_rim = cli._num(a, "rim", {"sunset": 0.75, "night": 0.6}.get(t_key, 0.35) * fig_default, 0.0, 1.0,
                       ctx.notes, u)
    # shallow focus when asked for (--focus <figure> or --dof): a picture is sharp throughout by default
    amt_dof = cli._num(a, "dof", 0.6 * fig_default if a.get("focus") else 0.0, 0.0, 1.0, ctx.notes, u)
    amt_glow = cli._num(a, "glow", 0.5, 0.0, 1.0, ctx.notes, u)
    amt_vig = cli._num(a, "vignette", 0.08 * fig_default, 0.0, 1.0, ctx.notes, u)
    amt_grain = cli._num(a, "grain", 0.0, 0.0, 1.0, ctx.notes, u)
    amt_tone = cli._num(a, "tone", 1.0 * fig_default, 0.0, 1.0, ctx.notes, u)
    amt_motion = cli._num(a, "motion-amount", 0.45, 0.0, 1.0, ctx.notes, u)
    for k in FX_PARTS:
        on[k] = not a.get(f"no-{k}")
    below = p.composite("score", upto="fx")                     # the picture under the fx layer
    cur = np.array(p.composite("score", upto="text"), np.float32)
    img = cur[..., :3].copy()
    S = float(max(p.W, p.H))
    lines_out: List[str] = []
    line_arr = p.layer("line", create=False)
    line_a = line_arr[..., 3] if line_arr is not None and p.layer_entry("line").get("visible", True) else None
    text_arr = p.layer("text", create=False)
    protect = np.zeros((p.H, p.W), bool)
    if line_a is not None:
        protect |= line_a > 0.15
    if text_arr is not None:
        protect |= text_arr[..., 3] > 0.1
    if rm is not None and rm.any():
        protect |= rm
        lines_out.append(f"render: {rm.mean() * 100:.0f}% of the canvas is the 3D render: kept clean (no smoothing, "
                         "softening or line recolouring there; light grade and air)")

    if on["strays"] and line_a is not None:
        sm, n = strays_mask(p, line_a)
        sp, n2 = spur_mask(p, line_a)
        sm = sm | sp
        if rm is not None:
            sm &= ~rm                      # the render's own lines (tears, lashes) are not strays
        if n or n2:
            filled = _fill_colour_under(img, sm)
            img = np.where(sm[..., None], filled, img)
            line_a = np.where(sm, 0.0, line_a).astype(np.float32)
            protect &= ~sm
        lines_out.append(f"strays: {n} specks and {n2} line ends past a crossing painted out")
        if fm is not None:
            fr = figure_fringe(p, fm, line_a)
            if fr.any():
                pap = p.layer("paper", create=False)
                if pap is not None:
                    img[fr] = pap[..., :3][fr]
                    for k_ in fm["figs"]:
                        fm["figs"][k_] = fm["figs"][k_] & ~fr
                    lines_out.append(f"fringe: {int(fr.sum())} px of colour outside the figures' outlines painted "
                                     "back to the background")
    elif on["strays"]:
        lines_out.append("strays: no line art, nothing to clean")
    if on["clean"] and amt_clean > 0:
        prot_c = protect
        if fm is not None and fm.get("figs"):
            # figures drawn over the guide are flat cel shapes already: their hard shadow edges, the hair's ring
            # and the occlusion tones stay crisp (a blur here turned them into soft grey gradients)
            prot_c = protect.copy()
            for m_ in fm["figs"].values():
                prot_c |= m_
        img, nr = clean(p, img, prot_c, amt_clean)
        lines_out.append(f"clean: streaks and patches smoothed inside {nr} colour areas (amount {amt_clean:g}; "
                         "edges, lines and lettering kept)")
    if on["lines"] and line_a is not None and amt_lines > 0:
        la = line_a if rm is None else np.where(rm, 0.0, line_a)
        if fm is not None and fm.get("figs"):
            # the drawn figures' lines are inked in their fills' colours already (draw): left as drawn
            anyf = np.zeros(la.shape, bool)
            for m_ in fm["figs"].values():
                anyf |= m_
            anyf = cv2.dilate(anyf.astype(np.uint8), dc.disk(max(2.0, 0.006 * max(p.W, p.H)))) > 0
            la = np.where(anyf, 0.0, la)
        img, share = coloured_lines(img, la, amt_lines)
        lines_out.append(f"lines: line art coloured from the fills it borders ({share * 100:.1f}% of the canvas), "
                         f"strength {amt_lines:g}")
    elif on["lines"]:
        lines_out.append("lines: no line art to colour")
    if on["depth"] and amt_depth > 0:
        far = depth_weights(p)
        if far:
            hc = np.asarray(haze_colour(p, img), np.float32) / 255.0
            parts_txt = []
            for s, t in sorted(far.items(), key=lambda kv: -kv[1]):
                if t <= 0.01:
                    continue
                m = subject_mask(p, s)
                if not m.any():
                    continue
                w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, 0.0015 * S)) * (0.32 * amt_depth * t)
                img = img * (1 - w[..., None]) + hc * w[..., None]
                parts_txt.append(f"{s} {0.32 * amt_depth * t:.2f}")
            lines_out.append(f"depth: toward the air {coords.hex_colour(tuple(int(v * 255) for v in hc))}, far to near: "
                             + (", ".join(parts_txt) if parts_txt else "nothing far enough"))
        else:
            lines_out.append("depth: no open air between the things in this picture: nothing to set back")
    if on["grade"] and amt_grade > 0:
        lc = light_colour(p, np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
        before = img
        img = grade(img, lc, amt_grade)
        dE = float(np.abs(_lab(img) - _lab(before)).sum(-1).mean())
        lines_out.append(f"grade: lights toward the light {coords.hex_colour(tuple(int(v) for v in lc))}, darks "
                         f"toward its cool complement, amount {amt_grade:g} (mean change {dE:.1f} Lab)")
    if on["soften"]:
        if amt_soft > 0:
            img, share = soften(img, protect, S, amt_soft)
            lines_out.append(f"soften: soft edges between colour areas on {share * 100:.1f}% of the canvas "
                             f"(amount {amt_soft:g})")
        else:
            lines_out.append("soften: crisp edges kept (cel and ink style; --soften 0.4 to soften them)")
    # ---- the picture-level finish
    focus = focus_figure(fm, a.get("focus")) if fm is not None else None
    if a.get("focus") and fm is not None and a["focus"] not in fm["figs"]:
        ctx.notes.append(f"--focus {a['focus']}: no drawn figure of that name; focus on {focus}")
    if on["rim"] and fm is not None and amt_rim > 0:
        lc = light_colour(p, np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
        img, share = rim_light(p, img, fm, lc, amt_rim, keep=line_a > 0.15 if line_a is not None else None)
        lines_out.append(f"rim: a light rim on the lit side of {len(fm['figs'])} figure(s) ({share * 100:.2f}% of the "
                         f"canvas, amount {amt_rim:g})")
    if on["rim"] and fm is not None:
        img, msg = _surroundings(p, img, fm, line_a)
        lines_out += msg
    if on["glow"] and amt_glow > 0:
        img, names = lamp_glow(p, img, amt_glow)
        if names:
            lines_out.append(f"glow: bloom round {', '.join(names[:6])} (amount {amt_glow:g})")
        img, msg = _night_halos(p, img, amt_glow)
        lines_out += msg
    sharp = img.copy()                       # the picture before any blur: the focus face is taken from it
    motion = str(a.get("motion") or "")
    if motion and on["motion"]:
        who, _, dspec = motion.partition(":")
        if fm is None or who not in fm["figs"]:
            raise UsageError(f"--motion names a drawn figure ({', '.join(sorted(fm['figs'])) if fm else 'none drawn'})",
                             "pixelcanvas polish --motion girl:right")
        ds = dspec.strip().lower()
        dvec = "toward" if ds in ("toward", "towards", "away", "in", "out", "viewer", "zoom") else \
            _dir_vec(dspec, motion_direction(p, who)) if ds else motion_direction(p, who)
        img, share, mode = motion_blur(p, img, fm, who, dvec, amt_motion)
        lines_out.append(f"motion: {who} moves {mode} ({share * 100:.1f}% of the canvas, amount {amt_motion:g}; "
                         f"the figure itself untouched)")
    if on["dof"] and fm is not None and focus and amt_dof > 0:
        img, share = depth_of_field(p, img, fm, focus, amt_dof)
        lines_out.append(f"dof: focus on {focus}; by camera distance {share * 100:.0f}% of the canvas softens "
                         f"(amount {amt_dof:g}; --focus <figure> to choose, --dof 0 for all sharp)")
    if fm is not None and focus:
        fk = fm["faces"].get(focus)
        if fk is not None and fk.any():
            img[fk] = sharp[fk]              # nothing blurs or smears the focus figure's face
    if on["vignette"] and amt_vig > 0:
        img = fx.apply_effect("vignette", img, amt_vig)
        lines_out.append(f"vignette: corners darkened a little (amount {amt_vig:g})")
    if on["tone"] and amt_tone > 0:
        img, msg = tone(p, img, fm, amt_tone)
        lines_out += msg
    if on["grain"] and amt_grain > 0:
        img = fx.apply_effect("grain", img, amt_grain, seed=7)
        lines_out.append(f"grain: fine film grain (amount {amt_grain:g})")
    target = cur.copy()
    target[..., :3] = np.clip(img, 0, 1)
    layer = fx.to_fx_layer(np.asarray(below, np.float32), target)

    def make(arr: np.ndarray) -> np.ndarray:
        ent = p.layer_entry("fx")
        ent.update({"mode": "normal", "opacity": 1.0, "visible": True, "clip": False, "alpha_lock": False})
        return layer

    def tick(_ops):
        d = dc.dstate(p)
        d["polished"] = {k: bool(v) for k, v in on.items()}
        from . import workflow_draw
        workflow_draw.refresh(p)
    region = cli.resolve_region(p, None, ctx.notes, u)
    off = [k for k in PARTS + FX_PARTS if not on[k]]
    label = "polish" + (" " + " ".join(f"--no-{k}" for k in off) if off else "")
    rep = cli.paint_step(ctx, label=label, layer="fx", build=lambda: [], clip=None, area_px=(0, 0, p.W, p.H),
                         region=region, pixel_fn=make, extra_lines=lines_out, key_metric="overall", on_apply=tick)
    missing = [ln for ln in lines_out if ln not in rep.lines]
    for k, ln in enumerate(missing):
        rep.lines.insert(1 + k, ln)
    try:                                    # the clean-up audit of the finished picture
        from . import draw_audit
        if draw_audit.applies(p):
            res = draw_audit.audit(p)
            rep.lines.insert(1, draw_audit.summary_line(res) + ("   (pixelcanvas check boxes each one)"
                                                                if draw_audit.total(res) else ""))
    except Exception:  # noqa: BLE001 - an audit never breaks the polish
        pass
    rep.lines.append("each part can be left out: " + " ".join(f"--no-{k}" for k in PARTS + FX_PARTS) + ";  undo with  "
                     "pixelcanvas undo")
    return rep


COMMANDS = {"polish": cmd_polish}
