"""Refocus: a detail hierarchy for a decomposed picture (pure functions; no disk, no ML).

A config names the faces, the hot spots (acting hands, readable text), the props that belong to the character and
the quiet areas (busy background competing with the face), as 0-1000 boxes. With a person mask they give a focus map:
the figure at ``body``, background falling from ``bg_near`` beside the figure to ``bg_far`` far away, a band around
the silhouette, hot and prop objects lifted, quiet boxes pushed down to ``bg_far`` and a head zone with a hard core
at ``face``. The picture is then repainted from its stroke decomposition (``strokes.Decomp``):

- strokes with per-level gates (level k fades in over [gate_k, gate_k + 0.2] of focus); long structure lines kept
  almost everywhere, short lines fading with focus^2; the residual (texture) weighted by focus^res_pow;
- low focus repainted as flat shapes of the original (``lowdetail.shapes``): fewer, bigger shapes as focus falls
  (``shape_size`` at the ``l0_at`` focus knots), each filled with the original's mean colour, borders along the
  original's edges and anti-aliased over 1-2 px; no blur and no tone-match blur (they read as out of focus);
- the original's own smooth gradients (sky, glow, bloom) kept as they are (``tone`` > 0);
- lettering (rows of glyph-like strokes, ``lowdetail.text_mask``) kept at full detail, inside quiet boxes too;
- structure lines drawn back over the repainted background, longer ones only as focus falls;
- small bright points (lights, sparks, glints) of the original stamped back where focus < 0.8 (``glints``);
- the original pixels where focus >= ``exact`` (the face core keeps its full contrast).

``box_cut`` lifts only the object inside a hot / prop box (grabCut seeded by the rectangle), not the background
that shares the rectangle; boxes over ``cut_max`` of the picture (a horse, a big foreground object) keep the whole
rectangle.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from . import strokes

# the tuned defaults (experiment variant P: N + tone match + glints + subject only + face core)
DEFAULTS: Dict[str, object] = dict(
    face=1.0, hot=0.9, body=0.85, prop=0.85, bg_near=0.75, bg_far=0.65,
    L=0.25,                     # background falloff length, share of the short side
    sigma=0.006,                # final smoothing of the focus map, share of the short side
    face_grow=1.6,              # head zone = face box ellipse grown by this factor
    head_feather=0.025,         # head zone edge width, share of the short side
    gates=[0.0, 0.2, 0.55, 0.8],  # focus at which stroke levels 1.. start to fade in (ramp 0.2)
    band=0.02,                  # silhouette band kept at body focus, share of the short side
    res_pow=2.0,                # residual weight = focus ** res_pow
    long_line=0.04,             # lines at least this long (share of the short side) are structure
    shape_size=[2.5, 4.5, 7.0, 10.0],     # size of the flat shapes at each l0_at focus (per mille of the short side)
    l0_at=[0.78, 0.66, 0.54, 0.42],       # focus at which each shape size applies (shapes take over below 0.82)
    l0_lambdas=[0.006, 0.02, 0.05, 0.1],  # (configs of older versions; unused)
    crisp=0.8,                  # (configs of older versions; unused)
    tone=12.0,                  # the original's smooth gradients (sky, glow, bloom) kept, faded in over N per mille / 4
    text=True,                  # lettering (rows of glyphs) kept at full detail, inside quiet boxes too
    glints=True,                # small bright points of the original stamped back into the background
    lines_over=0.75,            # opacity of structure lines over the repainted background
    exact=0.95,                 # focus from which the original pixels are used
    face_core=True,             # after the map's smoothing each face ellipse stays at ``face`` (small faces stay exact)
    tone_edge=False,            # (configs of older versions; unused)
    subject_only=True,          # only mask parts touching a face or prop box are the figure (passers-by = background)
    box_cut=True,               # hot / prop boxes lift only the object inside them
    cut_max=0.03,               # ... when the box is at most this share of the picture (a big box is mostly object)
)
BOX_KEYS = ("faces", "hot", "props", "quiet")
TUNABLE = ("face", "hot", "body", "prop", "bg_near", "bg_far", "L", "sigma", "face_grow", "head_feather", "band",
           "res_pow", "long_line", "lines_over", "exact")
# lines kept over the repainted background: (min length share of the short side, focus from, focus to)
LINE_BANDS = ((0.04, 0.62, 0.9), (0.07, 0.5, 0.62), (0.12, 0.0, 0.5))


def merged_params(params: Optional[dict] = None) -> dict:
    v = dict(DEFAULTS)
    v.update(params or {})
    return v


# ------------------------------------------------------------------------------------------------ masks
def box_px(b: Sequence[float], W: int, H: int) -> Tuple[float, float, float, float]:
    """0-1000 box -> float pixel box."""
    return b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000


def ellipse_mask(b, W: int, H: int, grow: float) -> np.ndarray:
    """1 inside 0.75 of the grown ellipse of box ``b`` (0-1000), fading to 0 at 1.25."""
    x0, y0, x1, y1 = box_px(b, W, H)
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip((1.25 - r) / 0.5, 0, 1)


def rect_mask(b, W: int, H: int) -> np.ndarray:
    """Hard 0/1 float32 mask of box ``b`` (0-1000)."""
    x0, y0, x1, y1 = box_px(b, W, H)
    m = np.zeros((H, W), np.float32)
    m[int(y0):int(y1), int(x0):int(x1)] = 1
    return m


def box_object_mask(img: np.ndarray, box: Sequence[float], feather: float = 0.0, lo: float = 0.15,
                    hi: float = 0.9, iters: int = 5, info: Optional[dict] = None) -> np.ndarray:
    """The object inside pixel box ``box`` (x0, y0, x1, y1) of ``img`` (uint8 or 0..1 RGB [H,W,3]) as a float32
    [H,W] mask: grabCut seeded with the rectangle (outside = background, inside = probable object). When the cut
    holds less than ``lo`` or more than ``hi`` of the box the plain rectangle is used. ``feather`` = Gaussian sigma
    in px (0 = hard). ``info`` gets ``share`` (the cut's share of the box, None without a cut) and ``cut``
    (True when the cut was used)."""
    import cv2
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(np.asarray(a, np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    H, W = a.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    out = np.zeros((H, W), np.float32)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return out
    out[y0:y1, x0:x1] = 1
    pad = max(8, int(0.15 * max(x1 - x0, y1 - y0)))
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    crop = np.ascontiguousarray(a[cy0:cy1, cx0:cx1, :3][..., ::-1])          # BGR for OpenCV
    s = min(1.0, 400.0 / max(crop.shape[:2]))                               # grabCut at <= 400 px
    if s < 1:
        crop = cv2.resize(crop, (max(2, round(crop.shape[1] * s)), max(2, round(crop.shape[0] * s))),
                          interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape[:2]
    bx0, by0 = int((x0 - cx0) * s), int((y0 - cy0) * s)
    bx1, by1 = max(bx0 + 1, int(round((x1 - cx0) * s))), max(by0 + 1, int(round((y1 - cy0) * s)))
    gm = np.full((ch, cw), cv2.GC_BGD, np.uint8)
    gm[by0:by1, bx0:bx1] = cv2.GC_PR_FGD
    if not (gm == cv2.GC_BGD).any():            # box covers the whole picture: its rim is the background guess
        gm[[0, -1], :] = cv2.GC_PR_BGD
        gm[:, [0, -1]] = cv2.GC_PR_BGD
    try:
        cv2.setRNGSeed(0)
        cv2.grabCut(crop, gm, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), iters,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        cut = None
    else:
        fg = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if s < 1:
            fg = cv2.resize(fg, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_NEAREST)
        cut = np.zeros((H, W), np.float32)
        cut[cy0:cy1, cx0:cx1] = fg
        cut *= out                                  # never outside the box
        share = float(cut[y0:y1, x0:x1].mean())
        if info is not None:
            info["share"] = share
        if not lo <= share <= hi:
            cut = None
    if info is not None:
        info.setdefault("share", None)
        info["cut"] = cut is not None
    m = out if cut is None else cut
    return ndimage.gaussian_filter(m, feather) if feather > 0 else m


def _lift_mask(b, W, H, feather, img, cut: float, log: Optional[list], kind: str) -> np.ndarray:
    """Feathered lift mask of box ``b``; ``cut`` = the largest box (share of the picture) cut to its object
    (0 = never)."""
    small = (b[2] - b[0]) * (b[3] - b[1]) / 1e6 <= cut
    if cut and not small and log is not None:
        log.append((kind, list(b), False, None))
    if cut and small and img is not None:
        info: dict = {}
        m = box_object_mask(img, box_px(b, W, H), feather, info=info)
        if log is not None:
            log.append((kind, list(b), info["cut"], info["share"]))
        return m
    return ndimage.gaussian_filter(rect_mask(b, W, H), feather)


def subject_mask(person: np.ndarray, boxes) -> np.ndarray:
    """The person mask cut down to its connected parts that touch one of ``boxes`` (0-1000; the faces and props):
    other people (passers-by, a crowd) become background."""
    H, W = person.shape
    lab, k = ndimage.label(person > 0.5)
    keep = np.zeros(k + 1, bool)
    for b in boxes:
        x0, y0, x1, y1 = (int(c) for c in box_px(b, W, H))
        keep[np.unique(lab[max(0, y0):y1, max(0, x0):x1])] = True
    keep[0] = False
    return person * ndimage.binary_dilation(keep[lab], iterations=3)


def focus_map(person: np.ndarray, config: dict, params: Optional[dict] = None,
              img: Optional[np.ndarray] = None, log: Optional[list] = None) -> np.ndarray:
    """Focus [H,W] in 0..1 from a person mask (float 0..1 [H,W]) and a config {faces, hot, props, quiet} of
    0-1000 boxes. ``img`` (RGB, the picture at mask size) is needed for ``box_cut``; ``log`` collects one
    (kind, box, cut used, cut share) per hot / prop box."""
    v = merged_params(params)
    person = np.asarray(person, np.float32)
    H, W = person.shape
    short = min(W, H)
    cut = float(v.get("cut_max", 1.0)) if v.get("box_cut") and img is not None else 0.0
    if v.get("subject_only") and config.get("faces"):
        person = subject_mask(person, list(config["faces"]) + list(config.get("props", []) or []))
    dist = ndimage.distance_transform_edt(person < 0.5)
    bg = v["bg_far"] + (v["bg_near"] - v["bg_far"]) * np.exp(-dist / (v["L"] * short))
    f = np.maximum(bg, person * v["body"] + (1 - person) * bg)
    if v.get("band"):
        near = np.clip(1 - (dist - v["band"] * short) / (v["band"] * short), 0, 1)   # 1 inside band, 0 at 2x
        f = np.maximum(f, v["body"] * near)
    for b in config.get("hot", []):
        f = np.maximum(f, v["hot"] * _lift_mask(b, W, H, 0.02 * short, img, cut, log, "hot"))
    quiet = np.zeros((H, W), np.float32)
    for b in config.get("quiet", []):           # busy background: down to bg_far, the figure kept
        quiet = np.maximum(quiet, ndimage.gaussian_filter(rect_mask(b, W, H), 0.02 * short) * (1 - person))
    f = f * (1 - quiet) + np.minimum(f, v["bg_far"]) * quiet
    for b in config.get("props", []):
        f = np.maximum(f, v.get("prop", v["body"]) * _lift_mask(b, W, H, 0.015 * short, img, cut, log, "props"))
    for b in config.get("faces", []):
        e = ellipse_mask(b, W, H, v["face_grow"])
        if v.get("head_feather"):              # head zone: hard core, clear edge of fixed width
            e = ndimage.gaussian_filter((e > 0.5).astype(np.float32), v["head_feather"] * short)
        f = np.maximum(f, v["face"] * e)
    f = ndimage.gaussian_filter(f, v["sigma"] * short)
    if v.get("face_core"):                     # smoothing must not pull a small face below ``face``
        for b in config.get("faces", []):
            f = np.maximum(f, v["face"] * (ellipse_mask(b, W, H, 1.0) > 0.5))
    return np.clip(f, 0, 1)


# ------------------------------------------------------------------------------------------------ rendering
def line_lengths(lines: strokes.Lines) -> np.ndarray:
    L = lines
    return np.array([np.linalg.norm(np.diff(L.pts[L.start[i]:L.start[i] + L.count[i]], axis=0), axis=1).sum()
                     if L.count[i] > 1 else 0.0 for i in range(len(L))])


def render_strokes_focus(d: strokes.Decomp, f: np.ndarray, params: Optional[dict] = None,
                         lengths: Optional[np.ndarray] = None) -> np.ndarray:
    """Strokes with per-level gates, long lines kept, short lines fading with focus^2, residual * focus^res_pow."""
    v = merged_params(params)
    lw = np.ones((d.n_levels,) + f.shape, np.float32)
    for k, g in enumerate(v["gates"], start=1):
        if k < d.n_levels:
            lw[k] = np.clip((f - g) / 0.2, 0, 1)
    base = strokes.render_strokes(d.strokes, d.W, d.H, level_w=lw)
    ln = line_lengths(d.lines) if lengths is None else lengths
    long_ = ln >= v["long_line"] * min(d.W, d.H)
    r1, a1 = strokes.render_lines(d.lines.take(np.where(long_)[0]), d.W, d.H, width_mul=0.8 + 0.2 * f,
                                  alpha_mul=0.85 + 0.15 * f)
    r2, a2 = strokes.render_lines(d.lines.take(np.where(~long_)[0]), d.W, d.H, width_mul=0.6 + 0.4 * f,
                                  alpha_mul=f ** 2)
    out = strokes.compose(strokes.compose(base, r2, a2), r1, a1)
    return np.clip(out + d.residual.astype(np.float32) * (f ** v["res_pow"])[..., None], 0, 1)


def l0_smooth(I: np.ndarray, lam: float, kappa: float = 2.0, beta_max: float = 1e5) -> np.ndarray:
    """L0 gradient minimisation (Xu et al. 2011) of float RGB ``I`` [H,W,3]: piecewise-flat colour regions, edges
    stay where they are. Larger ``lam`` = fewer, bigger regions."""
    H, W, _ = I.shape
    fx = np.zeros((H, W)); fx[0, 0], fx[0, -1] = -1, 1
    fy = np.zeros((H, W)); fy[0, 0], fy[-1, 0] = -1, 1
    den = np.abs(np.fft.rfft2(fx)) ** 2 + np.abs(np.fft.rfft2(fy)) ** 2
    FI = np.fft.rfft2(I, axes=(0, 1))
    S, beta = I.astype(np.float64), 2 * lam
    while beta < beta_max:
        h = np.roll(S, -1, 1) - S
        v = np.roll(S, -1, 0) - S
        t = (h ** 2 + v ** 2).sum(-1) < lam / beta
        h[t], v[t] = 0, 0
        div = (np.roll(h, 1, 1) - h) + (np.roll(v, 1, 0) - v)
        S = np.fft.irfft2((FI + beta * np.fft.rfft2(div, axes=(0, 1))) / (1 + beta * den)[..., None], s=(H, W),
                          axes=(0, 1))
        beta *= kappa
    return np.clip(S, 0, 1).astype(np.float32)


def l0_layers(orig: np.ndarray, lambdas: Sequence[float], crisp: float = 0.0) -> List[np.ndarray]:
    """One L0-smoothed copy of ``orig`` (float RGB) per lambda; ``crisp`` > 0 sharpens their outlines (unsharp,
    sigma 1.5): the layers hold no texture, so only the shape edges get crisper."""
    import cv2
    layers = [l0_smooth(orig, lam) for lam in lambdas]
    if crisp:
        layers = [np.clip(x + crisp * (x - cv2.GaussianBlur(x, (0, 0), 1.5)), 0, 1) for x in layers]
    return layers


def blend_by_focus(img: np.ndarray, layers: Sequence[np.ndarray], f: np.ndarray, at: Sequence[float]) -> np.ndarray:
    """Piecewise-linear mix: focus >= at[0] + 0.12 -> ``img``; then layers[0] .. layers[-1] as focus falls through
    ``at`` (the last layer below at[-1])."""
    knots = [at[0] + 0.12] + list(at)
    stack = [img] + list(layers)
    n = len(stack)
    out = np.zeros_like(img)
    wsum = np.zeros(f.shape + (1,), np.float32)
    for i, layer in enumerate(stack):
        up = 1.0 if i == 0 else np.clip((knots[i - 1] - f) / (knots[i - 1] - knots[i]), 0, 1)
        dn = 1.0 if i == n - 1 else np.clip((f - knots[i + 1]) / (knots[i] - knots[i + 1]), 0, 1)
        w = np.minimum(up, dn) * np.ones_like(f)
        if i == n - 1 and i > 0:
            w = np.maximum(w, (f <= knots[-1]).astype(np.float32))
        out += layer * w[..., None]
        wsum += w[..., None]
    return out / np.maximum(wsum, 1e-6)


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al. guided filter per channel: guide ``I`` [H,W,3], source ``p`` [H,W,3], box radius ``r``."""
    import cv2
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))  # noqa: E731
    out = np.empty_like(p)
    for c in range(3):
        g, q = I[..., c], p[..., c]
        mI, mp = box(g), box(q)
        a = (box(g * q) - mI * mp) / (box(g * g) - mI * mI + eps)
        b = mp - a * mI
        out[..., c] = box(a) * g + box(b)
    return out


def tone_match(out: np.ndarray, orig: np.ndarray, f: np.ndarray, tone: float, edge: bool = False) -> np.ndarray:
    """Add the Gaussian-blurred (sigma = tone per mille of the short side) difference ``orig - out``, weighted by
    clip((0.95 - f) / 0.15): colour and light come back, the simplified shapes stay. ``edge``: smooth the difference
    with a guided filter (guide = ``out``) instead, so the correction stops at shape edges."""
    import cv2
    if edge:
        r = max(2, int(tone * min(f.shape) / 1000))
        diff = guided_filter(out.astype(np.float32), (orig - out).astype(np.float32), r, 1e-3)
    else:
        diff = cv2.GaussianBlur(orig - out, (0, 0), tone * min(f.shape) / 1000)
    return np.clip(out + diff * np.clip((0.95 - f) / 0.15, 0, 1)[..., None], 0, 1)


def glint_mask(orig: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Small bright points (lights, sparks, glints) where focus < 0.8: white tophat of luminance (7 px ellipse)."""
    import cv2
    g = (orig @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)
    th = g - cv2.morphologyEx(g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m = np.clip((th - 0.12) / 0.1, 0, 1) * (g > 0.55)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8) * (f < 0.8)


def light_sources(orig: np.ndarray, n: int = 3) -> np.ndarray:
    """[H,W] 0..1: up to ``n`` light sources (a sun, a moon, a lamp: a bright, round blob 1-3% of the short side
    across, much brighter than its surroundings), each as a disc twice its size with a soft edge. Lowering detail
    keeps them: a flat shape would melt a sun into its glow."""
    import cv2
    g = np.asarray(orig, np.float32)[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    H, W = g.shape
    S = min(H, W)
    found = []
    for s in (0.01, 0.017, 0.028):
        sg = s * S
        blur = cv2.GaussianBlur(g, (0, 0), sg)
        dog = blur - cv2.GaussianBlur(g, (0, 0), sg * 2.5)
        k = int(sg * 3) | 1
        peak = (dog >= cv2.dilate(dog, np.ones((k, k), np.uint8))) & (dog > 0.08) & (blur > 0.85)
        ys, xs = np.nonzero(peak)
        for y, x in zip(ys, xs):
            if 2 * sg <= x < W - 2 * sg and 2 * sg <= y < H - 2 * sg:
                found.append((float(dog[y, x]), int(x), int(y), sg))
    m = np.zeros((H, W), np.float32)
    taken: List[Tuple[int, int, float]] = []
    for v, x, y, sg in sorted(found, reverse=True):
        if len(taken) >= n:
            break
        if any((x - tx) ** 2 + (y - ty) ** 2 < (2 * max(sg, ts)) ** 2 for tx, ty, ts in taken):
            continue
        taken.append((x, y, sg))
        cv2.circle(m, (x, y), int(round(2 * sg)), 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), max(1.0, 0.004 * S)) if taken else m


def structure_lines(d: strokes.Decomp, f: np.ndarray, opacity: float, lengths: Optional[np.ndarray] = None):
    """Structure lines over the repainted background: lower focus keeps only longer lines (``LINE_BANDS``), none
    from focus 0.9 up. -> (rgb, a)."""
    ln = line_lengths(d.lines) if lengths is None else lengths
    short = min(d.W, d.H)
    lr = np.zeros((d.H, d.W, 3), np.float32)
    la = np.zeros(f.shape, np.float32)
    for thr, lo, hi in LINE_BANDS:
        sel = np.where(ln >= thr * short)[0]
        if len(sel) == 0:
            continue
        band = ((f >= lo) & (f < hi)).astype(np.float32)
        r_, a_ = strokes.render_lines(d.lines.take(sel), d.W, d.H, width_mul=0.8 + 0.2 * f,
                                      alpha_mul=opacity * band * np.clip((0.9 - f) / 0.2, 0, 1))
        lr = lr * (1 - a_[..., None]) + r_ * a_[..., None]
        la = la + a_ * (1 - la)
    return lr, la


def line_agreement(lr: np.ndarray, src: np.ndarray, near: float = 5.0, far: float = 12.0) -> np.ndarray:
    """[H,W] 0..1: how far a decomposed line's colour agrees with the original under it (1 within ``near``
    L*a*b* units, 0 beyond ``far``). A line the decomposition fitted wider or darker than the picture draws it (the
    residual corrected it there) is not drawn where the original has no such mark: lowering detail never adds a
    dark hook or bar."""
    import cv2
    a = cv2.cvtColor(np.ascontiguousarray(np.clip(lr, 0, 1), np.float32), cv2.COLOR_RGB2Lab)
    b = cv2.cvtColor(np.ascontiguousarray(np.clip(src, 0, 1), np.float32), cv2.COLOR_RGB2Lab)
    de = np.sqrt(((a - b) ** 2).sum(-1))
    return np.clip((far - de) / (far - near), 0, 1).astype(np.float32)


def fit_source(orig: np.ndarray, W: int, H: int) -> np.ndarray:
    """The source picture as float32 RGB 0..1 at the decomposition size (area resampling)."""
    import cv2
    a = np.asarray(orig)
    if a.dtype != np.uint8:
        a = np.clip(np.asarray(a, np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    a = np.ascontiguousarray(a[..., :3])
    if a.shape[:2] != (H, W):
        a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    return a.astype(np.float32) / 255


def fit_mask(mask: np.ndarray, W: int, H: int) -> np.ndarray:
    """A person mask (uint8 0..255 or float 0..1, [h,w] or [h,w,c]) as float32 0..1 [H,W]."""
    from PIL import Image
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 3] if m.shape[2] == 4 else m[..., :3].mean(-1)
    if m.dtype != np.uint8:
        m = np.clip(np.asarray(m, np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    im = Image.fromarray(m, "L")
    if im.size != (W, H):
        im = im.resize((W, H))
    return np.asarray(im, np.float32) / 255


def shape_cell(f: np.ndarray, v: dict) -> np.ndarray:
    """Shape size in px [H,W] for focus ``f``: ``shape_size`` (per mille of the short side) at the ``l0_at`` knots,
    linear between them, the first size above the first knot and the last below the last."""
    at = np.asarray(v["l0_at"], np.float32)
    sz = np.asarray(v.get("shape_size", DEFAULTS["shape_size"]), np.float32)
    n = min(len(at), len(sz))
    o = np.argsort(at[:n])
    return np.interp(f, at[:n][o], sz[:n][o]).astype(np.float32) * min(f.shape) / 1000.0


def text_protect(src: np.ndarray, f: np.ndarray, v: dict, info: Optional[dict] = None):
    """Focus with lettering (``lowdetail.text_mask``) raised to ``exact`` (feathered 2 px) when ``v["text"]``, except
    inside the config's quiet boxes (``v["quiet_boxes"]``): lettering simplified turns into garbage. ``info`` gets ``rows`` (rows of text found), ``kept``
    and ``lowered`` (rows left below ``exact``: with text off)."""
    from . import lowdetail
    import cv2
    ti: dict = {}
    tm = lowdetail.text_mask(src, info=ti)
    H, W = f.shape
    for b in v.get("quiet_boxes") or []:
        # a quiet box overrides the lettering keeper (fake lettering on notices and boards is calmed there)
        x0, y0, x1, y1 = (int(round(t)) for t in box_px(b, W, H))
        tm[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    ti["boxes"] = [bx for bx in ti.get("boxes", []) if tm[bx[1]:bx[3], bx[0]:bx[2]].any()]
    ti["rows"] = len(ti["boxes"])
    if v.get("text") and tm.any():
        k = cv2.GaussianBlur(tm.astype(np.float32), (0, 0), 2.0)
        f = np.maximum(f, np.minimum(1.0, v["exact"] + 0.01) * np.clip(k * 2, 0, 1)).astype(np.float32)
    low = sum(1 for (x0, y0, x1, y1) in ti.get("boxes", []) if float(f[y0:y1, x0:x1].mean()) < v["exact"])
    if info is not None:
        info.update(rows=ti.get("rows", 0), kept=ti.get("rows", 0) - low, lowered=low)
    return f


def render(d: strokes.Decomp, orig: np.ndarray, f: np.ndarray, params: Optional[dict] = None,
           info: Optional[dict] = None) -> np.ndarray:
    """The refocused picture float32 RGB 0..1 [H,W,3] for focus map ``f`` [H,W]; ``orig`` = the source picture
    (any size, resized to the decomposition); lettering is kept (``text_protect``) when ``text`` is on. ``info``
    gets ``shapes`` and ``kept_smooth`` (lowdetail.shapes) and ``text`` (text_protect's info)."""
    from . import lowdetail
    v = merged_params(params)
    f = np.asarray(f, np.float32)
    src = fit_source(orig, d.W, d.H)
    if v.get("text") and float(f.min()) < v["exact"]:
        f = text_protect(src, f, v, None if info is None else info.setdefault("text", {}))
    ln = line_lengths(d.lines)
    # from l0_at[0] + 0.04 up the picture is the original (a figure at body 0.85 looks as it is); below it the
    # flat shapes take over within 0.1
    img = src.copy()
    top = float(v["l0_at"][0]) + 0.04
    w = np.clip((top - f) / 0.1, 0, 1)
    if w.any():
        sh = lowdetail.shapes(src, shape_cell(f, v), keep_smooth=bool(v["tone"]),
                              feather=max(1.0, float(v["tone"]) * min(f.shape) / 4000.0), info=info)
        img = img * (1 - w[..., None]) + sh * w[..., None]
    if v["glints"]:
        gm = np.maximum(glint_mask(src, f), light_sources(src) * (f < 0.95))[..., None]
        img = img * (1 - gm) + src * gm
    if v["lines_over"]:
        lr, la = structure_lines(d, f, v["lines_over"], ln)
        img = strokes.compose(img, lr, la * line_agreement(lr, src))
    return np.clip(img, 0, 1).astype(np.float32)


def refocus(d: strokes.Decomp, orig: np.ndarray, person: np.ndarray, config: dict,
            params: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Config + person mask -> (picture float32 RGB [H,W,3], focus [H,W]). ``config["params"]`` overrides the
    defaults; ``params`` overrides both."""
    v = merged_params(config.get("params"))
    v.update(params or {})
    v["quiet_boxes"] = list(config.get("quiet") or [])
    src = fit_source(orig, d.W, d.H)
    f = focus_map(fit_mask(person, d.W, d.H), config, v, src if v.get("box_cut") else None)
    f = text_protect(src, f, v) if v.get("text") else f
    return render(d, src, f, v), f


def tint_focus(img: np.ndarray, f: np.ndarray, strength: float = 0.6, colour=(40, 80, 255)) -> np.ndarray:
    """``img`` (float RGB 0..1) tinted with ``colour`` (RGB 0..255) where focus is low (focus 1 = untinted)."""
    t = (1 - np.clip(np.asarray(f, np.float32), 0, 1))[..., None] * strength
    return np.asarray(img, np.float32) * (1 - t) + np.array(colour, np.float32) / 255 * t


# tint candidates for the focus view: name, RGB, hue in degrees
TINTS = (("blue", (40, 80, 255), 226.0), ("orange", (255, 140, 0), 33.0), ("green", (0, 220, 70), 139.0),
         ("magenta", (240, 0, 200), 310.0))
LEVEL_BORDERS = (0.55, 0.8, 0.95)      # the bucket borders the refocus report counts (far / near / figure / exact)


def tint_against(img: np.ndarray) -> Tuple[str, Tuple[int, int, int]]:
    """The tint (name, RGB) whose hue is farthest from the picture's coloured pixels: each candidate's score is the
    saturation-weighted share of pixels within 60 degrees of its hue; the lowest wins (blue on a neutral picture)."""
    import cv2
    a = np.clip(np.asarray(img, np.float32), 0, 1)
    a = a[::max(1, a.shape[0] // 256), ::max(1, a.shape[1] // 256)]
    hsv = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2HSV)          # H in degrees for float input
    hue, w = hsv[..., 0].ravel(), (hsv[..., 1] * hsv[..., 2]).ravel()
    best, best_score = TINTS[0], None
    for t in TINTS:
        d = np.abs(hue - t[2]) % 360.0
        d = np.minimum(d, 360.0 - d)
        score = float(np.sum(w * (d < 60))) / max(float(np.sum(w)), 1e-6)
        if best_score is None or score < best_score - 0.02:
            best, best_score = t, score
    return best[0], best[1]


def focus_overlay(img: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, str]:
    """The focus map over the picture, readable on any palette: low focus tinted with the hue farthest from the
    picture's own colours, and the level borders (LEVEL_BORDERS) drawn as a white line with a black core.
    -> (float RGB 0..1, the tint's name)."""
    import cv2
    a = np.clip(np.asarray(img, np.float32), 0, 1)
    ff = np.clip(np.asarray(f, np.float32), 0, 1)
    name, rgb = tint_against(a)
    out = tint_focus(a, ff, 0.7, rgb)
    H, W = ff.shape
    k = max(1, int(round(min(H, W) / 500)))
    edge = np.zeros((H, W), bool)
    for lv in LEVEL_BORDERS:
        m = (ff >= lv).astype(np.uint8)
        edge |= cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    e8 = edge.astype(np.uint8)
    halo = cv2.dilate(e8, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    core = cv2.dilate(e8, np.ones((k, k), np.uint8)) > 0 if k > 1 else edge
    out[halo] = 1.0
    out[core] = 0.0
    return out, name


def check_config(cfg) -> List[str]:
    """Problems with a config dict (empty = fine)."""
    out = []
    if not isinstance(cfg, dict):
        return ["the config must be a JSON object {faces, hot, props, quiet, params}"]
    for k in cfg:
        if k not in BOX_KEYS + ("params",):
            out.append(f"unknown key {k!r} (keys: {', '.join(BOX_KEYS)}, params)")
    for k in BOX_KEYS:
        for b in cfg.get(k, []) or []:
            if not (isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b)):
                out.append(f"{k}: {b!r} is not a box [x0, y0, x1, y1]")
            elif not (b[2] > b[0] and b[3] > b[1]):
                out.append(f"{k}: {list(b)} needs x1 > x0 and y1 > y0")
    pr = cfg.get("params", {}) or {}
    if not isinstance(pr, dict):
        out.append("params must be an object")
    else:
        for k, val in pr.items():
            if k not in DEFAULTS:
                out.append(f"params: unknown {k!r} (known: {', '.join(TUNABLE)}, gates, shape_size, l0_at, tone, "
                           "text, glints, subject_only, face_core, box_cut, cut_max)")
        v = merged_params(pr)
        if isinstance(v["bg_far"], (int, float)) and isinstance(v["bg_near"], (int, float))                 and v["bg_far"] > v["bg_near"]:
            out.append("params: bg_far must be <= bg_near")
    return out
