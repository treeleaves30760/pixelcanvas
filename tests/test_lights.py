"""`pixelcanvas lights`: fewer small bright marks (stars, glitter, lit windows), weakest first and spread evenly, each
filled from its surroundings; the glow round the rest scaled by --glow; lettering, a designed star, a plain ground and
--keep left exactly as they are."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from pixelcanvas import cli, lights, lowdetail, workflow
from pixelcanvas.project import Project

W = H = 320
STAR = (slice(40, 101), slice(220, 281))          # rows, cols of the designed star with its rays
KEEP_PX = (slice(192, 320), slice(0, 96))         # --keep 0,600,300,1000
KEEP = "0,600,300,1000"


def field(seed: int = 0):
    """A textured night sky (no plain ground) with ~170 small stars and their glow, one big four-ray star and a row of
    lettering. Returns (uint8 picture, star centres)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([0.08 + 0.10 * x / W, 0.07 + 0.06 * y / H, 0.22 + 0.10 * y / H], -1)
    img = img + cv2.GaussianBlur(rng.normal(0, 0.06, (H, W)).astype(np.float32), (0, 0), 1.5)[..., None]
    dots = []
    for _ in range(400):
        cx, cy = rng.uniform(8, W - 8), rng.uniform(8, H - 8)
        if (200 < cx < 300 and 20 < cy < 120) or (30 < cy < 60 and cx < 180):
            continue
        if any((cx - a) ** 2 + (cy - b) ** 2 < 144 for a, b in dots):
            continue
        r, a = rng.uniform(0.8, 1.8), rng.uniform(0.45, 0.9)
        dots.append((cx, cy))
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        add = np.exp(-d2 / (2 * r * r)) * a + np.exp(-d2 / (2 * (3 * r) ** 2)) * 0.12 * a
        img = img + add[..., None] * np.array([0.9, 0.95, 1.0], np.float32)
    sx, sy = 250, 70
    star = (np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 72.0)
            + np.exp(-((y - sy) ** 2) / 2.0) * np.exp(-np.abs(x - sx) / 22)
            + np.exp(-((x - sx) ** 2) / 2.0) * np.exp(-np.abs(y - sy) / 22))
    img = img + np.clip(star, 0, 1)[..., None] * np.array([1.0, 0.9, 0.7], np.float32)
    u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    cv2.putText(u8, "NIGHT SKY", (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 250), 2, cv2.LINE_AA)
    return u8, dots


@pytest.fixture
def run(tmp_path, monkeypatch):
    from pixelcanvas import cli_draw
    saved_cmds = dict(cli.COMMANDS)
    saved_usage = dict(cli.USAGE)
    names = ("next_action", "check_gate", "build_todo", "plan_lines", "gate_words")
    saved_wf = {n: getattr(workflow, n) for n in names}
    cli_draw.install()
    monkeypatch.chdir(tmp_path)

    def go(*argv, ok=True):
        code, text = cli.run([str(a) for a in argv])
        if ok:
            assert code == 0, text
        assert "NEXT:" in text, text
        return text
    yield go
    cli.COMMANDS.clear()
    cli.COMMANDS.update(saved_cmds)
    cli.USAGE.clear()
    cli.USAGE.update(saved_usage)
    for n, f in saved_wf.items():
        setattr(workflow, n, f)
    if hasattr(workflow, "_draw_patched"):
        del workflow._draw_patched


def start(run, tmp_path, img):
    Image.fromarray(img).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png", "--mode", "over")


def pic():
    return Project.find("pic.pixelcanvas").composite_u8("score").astype(int)


# ------------------------------------------------------------------------------------------------ the op


def test_share_taken_out_spread_evenly_and_filled_from_the_surround():
    u8, dots = field()
    img = u8.astype(np.float32) / 255
    out, info = lights.lights(img, share=0.5)
    free = info["found"] - info["protected_n"]
    assert free > 60
    assert abs(info["removed"] / free - 0.5) <= 0.06
    sp = info["spread"]
    assert sp["bald"] == 0 and sp["p10"] >= 0.3 and sp["p90"] <= 0.7
    # each fill is close to what surrounds it: no bright ghost, no dark disc
    L0, L1 = lights._lab(img)[..., 0], lights._lab(out)[..., 0]
    labels = info["labels"]
    diffs = []
    for k, st in enumerate(info["status"]):
        if st != "removed":
            continue
        own = labels == k + 1
        d = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
        ring = (d > 7) & (d <= 10) & (labels == 0)
        diffs.append(float(L1[own].mean() - np.median(L0[ring])))
    assert len(diffs) == info["removed"]
    assert np.abs(np.median(diffs)) < 2.0 and max(np.abs(diffs)) < 8.0
    assert max(s for s, _ in info["seams"]) <= lights.SEAM_WARN
    # the removed stars are gone: their peak is at the level of the sky
    gone = [k for k, st in enumerate(info["status"]) if st == "removed"]
    for k in gone[:20]:
        own = labels == k + 1
        assert L1[own].max() < L0[own].max() - 10


def test_star_lettering_and_keep_stay_exact():
    u8, _ = field()
    img = u8.astype(np.float32) / 255
    keep = np.zeros((H, W), bool)
    keep[KEEP_PX] = True
    out, info = lights.lights(img, keep=keep, share=0.8, glow=0.3)
    assert info["removed"] > 50
    assert np.array_equal(out[STAR], img[STAR])                       # the designed star with its rays and glow
    text = lowdetail.text_mask(img)
    assert text.sum() > 500 and np.array_equal(out[text], img[text])  # lettering
    assert np.array_equal(out[keep], img[keep])                        # --keep
    assert info["protected"].get("keep area", 0) >= 3


def test_glow_scales_the_halo_of_the_lights_kept():
    u8, _ = field()
    img = u8.astype(np.float32) / 255
    same, info1 = lights.lights(img, share=0.0, glow=1.0)
    assert info1["removed"] == 0 and np.array_equal(same, img)
    dim, info = lights.lights(img, share=0.0, glow=0.2)
    hb, ha = info["halo"]
    assert hb > 0.5 and ha < 0.6 * hb
    labels = info["labels"]
    # the cores stay, the glow round them goes down
    core = labels > 0
    assert np.abs(dim[core] - img[core]).max() < 0.02
    near = (cv2.dilate(core.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~core
    assert (img[near] - dim[near]).mean() > 0.002


def test_a_plain_ground_is_never_written_on():
    img = np.full((200, 200, 3), 0.1, np.float32)
    rng = np.random.default_rng(1)
    for _ in range(40):
        cx, cy = rng.integers(10, 190, 2)
        img[cy - 1:cy + 2, cx - 1:cx + 2] = 0.95
    out, info = lights.lights(img, share=0.5)
    assert info["ground"] and np.array_equal(out, img)
    # objects on a plain ground: their lights are their own shine (glass, gems, glaze), all kept with no area named
    assert info["removed"] == 0 and info["protected_n"] == info["found"] > 30


def test_nothing_found_returns_the_picture():
    img = np.full((120, 120, 3), 0.4, np.float32)
    out, info = lights.lights(img)
    assert info["found"] == 0 and info["status"] == [] and np.array_equal(out, img)


# ------------------------------------------------------------------------------------------------ the command


def test_lights_command_reports_and_undoes(run, tmp_path):
    u8, _ = field()
    start(run, tmp_path, u8)
    before = pic()
    out = run("lights", "--share", "0.5", "--glow", "0.6", "--keep", KEEP)
    assert "found" in out and "taken out" in out and "asked 50%" in out
    assert "spread:" in out and "glow round the lights kept" in out and "fills:" in out
    assert "VIEW:" in out and out.count("NEXT:") == 1 and "pixelcanvas look" in out
    now = pic()
    assert np.abs(now - before).max() > 30
    assert np.abs(now[KEEP_PX] - before[KEEP_PX]).max() <= 1
    assert np.abs(now[STAR] - before[STAR]).max() <= 1
    run("undo")
    assert np.abs(pic() - before).max() <= 1


def test_lights_polygon_and_region_areas(run, tmp_path):
    u8, _ = field()
    start(run, tmp_path, u8)
    before = pic()
    out = run("lights", "0,500 1000,500 1000,1000 0,1000", "--share", "0.6")
    assert "polygon" in out and "taken out" in out
    now = pic()
    assert np.abs(now[:140] - before[:140]).max() <= 1             # above the polygon (and its feather)
    assert np.abs(now[170:] - before[170:]).max() > 30
    run("undo")
    run("region", "add", "sky", "--box", "0,0,500,500")
    out = run("lights", "sky", "--share", "0.6")
    assert "sky" in out and "taken out" in out
    now = pic()
    assert np.abs(now[190:, :] - before[190:, :]).max() <= 1
    assert np.abs(now[:150, :150] - before[:150, :150]).max() > 30


def test_lights_bad_input_prints_an_example(run, tmp_path):
    u8, _ = field()
    Image.fromarray(u8).save(tmp_path / "gen.png")
    run("new", "pic", "--ref", "gen.png")                          # not over mode
    code, text = cli.run(["lights"])
    assert code != 0 and "ERROR" in text and "EXAMPLE" in text and "over" in text
    import shutil
    shutil.rmtree(tmp_path / "pic.pixelcanvas")
    start(run, tmp_path, u8)
    for bad in (["--share", "lots"], ["--glow", "dim"], ["--strength", "3"], ["nowhere"], ["--keep", "nowhere"]):
        code, text = cli.run(["lights", *bad])
        assert code != 0 and "ERROR" in text and "EXAMPLE" in text, (bad, text)
    # out of range: clamped, with a note (lenient parsing)
    out = run("lights", "--share", "2")
    assert "share 1" in out and "note" in out


def test_help_lists_lights(run):
    out = run("help")
    assert "lights [area]" in out
    out = run("help", "lights")
    assert "--share" in out and "--glow" in out
