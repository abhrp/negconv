"""Tests run on simulated scans (tests/filmsim.py), so no real negatives are needed.

    pip install -e ".[dev]"
    pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
import filmsim as fs  # noqa: E402

from negconv import analysis as an  # noqa: E402
from negconv import contact, dust, io  # noqa: E402
from negconv import orient  # noqa: E402
from negconv import pipeline as pl  # noqa: E402
from negconv.cli import main  # noqa: E402
from negconv.naming import RollNumbers, film_slug, match_frame  # noqa: E402
from negconv.progress import ProgressBar  # noqa: E402
from negconv.profiles import find_profile, load_profiles, resolve  # noqa: E402
from negconv.tags import srgb_profile  # noqa: E402

skimage_data = pytest.importorskip("skimage.data")
PHOTOS = [skimage_data.coffee, skimage_data.chelsea, skimage_data.rocket]
H, W = 600, 900


def _scan(photo=None, stock=fs.COLOR_NEG, ev=0.0, push=0.0, checker=True, seed=0, tint=(1, 1, 1)):
    scene, boxes = fs.scene_from_photo(photo, H, W, tint=tint, checker=checker)
    img, fbox, base = fs.scan(fs.expose(scene, stock, ev, push), fs.film_base(stock, push),
                              rng=np.random.default_rng(seed))
    return img, fbox, base, boxes


def _write_roll(folder: Path, stock=fs.COLOR_NEG, ev=0.0, push=0.0, checker_first=True):
    folder.mkdir(parents=True, exist_ok=True)
    fbox = boxes = None
    for i, photo in enumerate(PHOTOS):
        img, fbox, _, b = _scan(photo(), stock, ev, push, checker=(i == 0 and checker_first), seed=i)
        if i == 0:
            boxes = b
        fs.write_scan(folder / f"frame{i + 1:02d}.tif", img)
    return fbox, boxes


def _picture(out: Path, number: int, ext: str = "tiff") -> Path:
    """The finished picture with this number in the roll."""
    (path,) = out.glob(f"*_{number:02d}.{ext}")
    return path


def _patch_means(out, fbox, boxes, idx, margin=5):
    vals = []
    for i in idx:
        y0, y1, x0, x1 = boxes[i]
        sl = out[fbox[0] + y0 + margin: fbox[0] + y1 - margin, fbox[2] + x0 + margin: fbox[2] + x1 - margin]
        vals.append(sl.reshape(-1, sl.shape[-1] if sl.ndim == 3 else 1).mean(axis=0))
    return np.array(vals)


# ----------------------------------------------------------------------------- analysis

def test_base_estimate_and_film_class():
    img, _, true_base, _ = _scan(PHOTOS[0]())
    est = an.estimate_base(img)
    assert np.allclose(est.rgb, true_base, rtol=0.02)
    assert an.classify_film(est.rgb) == "color"

    img, _, true_base, _ = _scan(PHOTOS[1](), stock=fs.BW_NEG)
    est = an.estimate_base(img)
    assert np.allclose(est.rgb, true_base, rtol=0.02)
    assert an.classify_film(est.rgb) == "bw"


def test_frame_detection_finds_the_picture():
    img, fbox, _, _ = _scan(PHOTOS[2]())
    d = an.to_density(img, an.estimate_base(img).rgb)
    t, b, l, r = an.detect_frame(d).box
    h, w = img.shape[:2]
    true = (fbox[0] / h, fbox[1] / h, fbox[2] / w, fbox[3] / w)
    # inside the true frame, and not more than 3 % short on any side
    assert true[0] <= t <= true[0] + 0.03
    assert true[1] - 0.03 <= b <= true[1]
    assert true[2] <= l <= true[2] + 0.03
    assert true[3] - 0.03 <= r <= true[3]


def _holder_roll(folder: Path, brightest_base: float = 1.15):
    """Pushed B&W in a masking holder, over-exposed so the clear film clips.

    The layout that produced half-frame crops on a real Tri-X roll. Frames:
      1  deep shadow (thin, but denser than clear film) across the left 30 %
      2  normal
      3  pure black (zone 0: as thin as clear film) across the left 22 %
      4  normal
      5  blank
    Frames 1, 2, 4 must be found on their own; 3 and 5 can only come from the roll.
    """
    folder.mkdir(parents=True, exist_ok=True)
    dark = {0: (0.30, 0.008), 2: (0.22, 0.0005)}
    for i in range(5):
        scene, _ = fs.scene_from_photo(PHOTOS[i % 3](), H, W, checker=False)
        if i in dark:
            width, value = dark[i]
            scene[int(0.03 * H): int(0.97 * H), : int(width * W)] = value
        if i == 4:
            scene[:] = 0.0
        img, fbox, _ = fs.scan(fs.expose(scene, fs.BW_NEG, ev=-1.0, push=1.0), fs.film_base(fs.BW_NEG, 1.0),
                               rng=np.random.default_rng(i), brightest_base=brightest_base, layout="holder")
        fs.write_scan(folder / f"frame{i + 1:02d}.tif", img)
    h, w = img.shape[:2]
    return (fbox[0] / h, fbox[1] / h, fbox[2] / w, fbox[3] / w)


def _box_ok(box, true, tol=0.03):
    t, b, l, r = box
    return (true[0] <= t <= true[0] + tol and true[1] - tol <= b <= true[1]
            and true[2] <= l <= true[2] + tol and true[3] - tol <= r <= true[3])


def test_frame_detection_with_clipped_border_and_black_shadows(tmp_path):
    true = _holder_roll(tmp_path / "roll")
    files = sorted((tmp_path / "roll").glob("*.tif"))
    for f in (files[0], files[1], files[3]):
        img = tifffile.imread(f).astype(np.float32) / 65535.0
        det = an.find_frame(img, an.estimate_base(img).rgb)
        assert det.reliable and _box_ok(det.box, true), (f.name, det)


def test_roll_fixes_crops_and_handles_clipped_base(tmp_path):
    true = _holder_roll(tmp_path / "roll")
    reports = pl.convert_roll(sorted((tmp_path / "roll").glob("*.tif")), tmp_path / "out",
                              pl.Settings(film="trix400", push=1), log=lambda s: None)
    for rep in reports:
        assert _box_ok(rep.box, true), (rep.file, rep.box, true)
        assert rep.base_method == "clipped"
        assert any("clipped in the scans" in n for n in rep.notes)
    assert [r.box_source for r in reports] == ["detected", "detected", "roll", "detected", "roll"]
    assert (tmp_path / "out" / "frames_check.jpg").is_file()


def test_reconcile_snaps_outliers_to_the_roll():
    good = an.FrameDetection((0.10, 0.82, 0.14, 0.86), (True,) * 4)
    half = an.FrameDetection((0.10, 0.82, 0.48, 0.86), (True,) * 4)       # left edge wrong
    shifted = an.FrameDetection((0.12, 0.84, 0.16, 0.88), (True,) * 4)    # whole frame moved 2 %
    blank = an.FrameDetection(an.FALLBACK_BOX, (False,) * 4)
    boxes, src = pl.reconcile_frames([good, good, half, shifted, blank, good])
    assert src == ["detected", "detected", "roll", "detected", "roll", "detected"]
    assert np.allclose(boxes[2], (0.10, 0.82, 0.14, 0.86))  # kept its good right edge, roll width
    assert np.allclose(boxes[3], shifted.box)               # same size, so it stays where it is
    assert np.allclose(boxes[4], good.box)                  # nothing trustworthy: roll position


# ----------------------------------------------------------------------------- tone

def test_greys_come_out_neutral_and_in_order(tmp_path):
    """Six varied frames (incl. a night sky) as a roll: the chart's greys must be neutral."""
    folder = tmp_path / "roll"
    folder.mkdir()
    photos = PHOTOS + [skimage_data.immunohistochemistry, skimage_data.hubble_deep_field, lambda: None]
    for i, photo in enumerate(photos):
        img, fbox, _, b = _scan(photo(), checker=(i == 0), seed=i)
        if i == 0:
            boxes = b
        fs.write_scan(folder / f"frame{i + 1:02d}.tif", img)
    pl.convert_roll(sorted(folder.glob("*.tif")), tmp_path / "out",
                    pl.Settings(film="generic-color", crop=False), log=lambda s: None)
    out = tifffile.imread(_picture(tmp_path / "out", 1)) / 65535.0
    greys = _patch_means(out, fbox, boxes, fs.GRAY_PATCHES)
    spread = greys.max(axis=1) - greys.min(axis=1)
    assert spread[:-1].max() < 0.03 and spread[:-1].mean() < 0.02, spread  # no visible cast
    lum = greys.mean(axis=1)
    assert np.all(np.diff(lum) < 0), lum                # white -> black, strictly darker


def test_roll_balance_keeps_a_tinted_scene_tinted(tmp_path):
    """A frame that really is blue must not be 'corrected' to grey in roll mode."""
    folder = tmp_path / "roll"
    folder.mkdir()
    for i, photo in enumerate(PHOTOS):
        img, *_ = _scan(photo(), checker=False, seed=i)
        fs.write_scan(folder / f"f{i}.tif", img)
    img, fbox, _, boxes = _scan(PHOTOS[0](), tint=(0.6, 0.85, 1.4), seed=9)
    fs.write_scan(folder / "f9_blue.tif", img)
    errs = {}
    for mode in ("roll", "frame"):
        pl.convert_roll(sorted(folder.glob("*.tif")), tmp_path / mode,
                        pl.Settings(crop=False, balance=mode), log=lambda s: None)
        out = tifffile.imread(_picture(tmp_path / mode, 4)) / 65535.0
        g = _patch_means(out, fbox, boxes, fs.GRAY_PATCHES[:-1])
        errs[mode] = float((g.max(axis=1) - g.min(axis=1)).mean())
    assert errs["roll"] < 0.03
    assert errs["roll"] < errs["frame"]


def test_pushed_roll_matches_normal_roll(tmp_path):
    """One stop under, pushed one stop: told about it, the result stays close to a normal roll."""
    normal_fbox, _ = _write_roll(tmp_path / "normal", checker_first=False)
    _write_roll(tmp_path / "pushed", ev=-1.0, push=1.0, checker_first=False)
    outs = {}
    for name, push in (("normal", 0), ("pushed", 1)):
        pl.convert_roll(sorted((tmp_path / name).glob("*.tif")), tmp_path / f"{name}_out",
                        pl.Settings(film="portra400", push=push, crop=False), log=lambda s: None)
        outs[name] = tifffile.imread(_picture(tmp_path / f"{name}_out", 1)) / 65535.0
    t, b, l, r = normal_fbox
    diff = np.abs(outs["normal"][t:b, l:r] - outs["pushed"][t:b, l:r]).mean()
    assert diff < 0.05, diff


def test_bw_roll_outputs_greyscale(tmp_path):
    _write_roll(tmp_path / "bw", stock=fs.BW_NEG)
    reports = pl.convert_roll(sorted((tmp_path / "bw").glob("*.tif")), tmp_path / "out",
                              pl.Settings(), log=lambda s: None)
    assert reports[0].film_class == "bw"
    out = tifffile.imread(_picture(tmp_path / "out", 1))
    assert out.ndim == 2


def _colour_scan_as_loaded(tmp_path):
    """A simulated colour negative, saved as a 16-bit TIFF and read back the way negconv reads scans."""
    img, _, base, _ = _scan(PHOTOS[1]())
    fs.write_scan(tmp_path / "scan.tif", img)
    return io.load_linear(tmp_path / "scan.tif"), base


@pytest.mark.parametrize("film, push, roll", [("portra400", 0, False), ("cinestill800t", 2, True)])
def test_lookup_table_gives_the_same_pixels(tmp_path, film, push, roll):
    """Colour negatives are converted through a table of all 16-bit values: no pixel may differ."""
    img, base = _colour_scan_as_loaded(tmp_path)
    rendering = resolve(find_profile(load_profiles(), film), push=push)
    if push:
        assert rendering.neutralize > 0 and rendering.lift > 0      # every step is used
    box = an.find_frame(img, base).box
    alignment = pl.Alignment(np.array([1.1, 1, 0.9], np.float32), np.array([0.05, 0, -0.04], np.float32), "roll")
    kw = dict(alignment=alignment if roll else None, roll_exposure=pl.RollExposure(1.6, 0.4) if roll else None)
    assert io.exact_codes(img) is not None
    fast, fast_info = pl.render(img, base, box, rendering, **kw)
    slow, slow_info = pl.render(img, base, box, rendering, table=False, **kw)
    assert np.array_equal(fast, slow)
    assert fast_info == slow_info


def test_lookup_table_is_only_used_where_it_is_exact(tmp_path):
    img, base = _colour_scan_as_loaded(tmp_path)
    assert io.exact_codes(io.all_codes()) is not None                 # every value a scan can hold
    assert np.array_equal(io.exact_codes(io.all_codes())[:, 0, 0], np.arange(io.CODES))
    rendering = resolve(find_profile(load_profiles(), "portra400"))
    box = an.find_frame(img, base).box
    # a dust fill between two codes, and one above the sensor's limit (base brighter than the clip)
    for value, bright_base in ((img[300, 400, 1] + 1e-6, 1.0), (1.08, 1.2)):
        filled = img.copy()
        filled[300:303, 400:403] = value
        assert io.exact_codes(filled) is None
        b = base * np.float32(bright_base)
        assert np.array_equal(pl.render(filled, b, box, rendering)[0],
                              pl.render(filled, b, box, rendering, table=False)[0])


def test_lookup_table_works_with_older_opencv(monkeypatch):
    """OpenCV before 5 can't look up 16-bit pictures."""
    import cv2

    codes = np.random.default_rng(0).integers(0, io.CODES, (50, 60, 3)).astype(np.uint16)
    table = np.random.default_rng(1).random((io.CODES, 1, 3)).astype(np.float32)
    expected = np.stack([table[codes[..., c], 0, c] for c in range(3)], axis=-1)
    assert np.array_equal(io.look_up(codes, table), expected)

    def old_lut(*args):
        raise cv2.error("8-bit only")

    monkeypatch.setattr(cv2, "LUT", old_lut)
    assert np.array_equal(io.look_up(codes, table), expected)


def test_contrast_presets_are_ordered_and_keep_brightness():
    """Midtone contrast rises low -> normal -> high, measured at the same mid-grey output."""
    from negconv import tone

    prof = load_profiles()["generic-color"]
    mid = pl.Tuning().mid_output
    slopes = []
    for c in ("low", "normal", "high"):
        r = resolve(prof, contrast=c)
        xm = tone.paper_inverse(mid, r.k, r.print_range)
        xs = np.array([xm - 0.02, xm + 0.02], dtype=np.float32)
        ys = tone.paper(xs, r.k, r.print_range)
        slopes.append(float(ys[1] - ys[0]) / 0.04)
    assert slopes[0] < slopes[1] < slopes[2], slopes


def test_profile_lookup_is_forgiving():
    profiles = load_profiles()
    assert find_profile(profiles, "Portra 400").key == "portra400"
    assert find_profile(profiles, "hp5").film_class == "bw"
    with pytest.raises(KeyError):
        find_profile(profiles, "kodachrome64")  # K-14: not supported


def test_every_profile_loads_and_resolves():
    profiles = load_profiles()
    assert len(profiles) >= 60
    names = [p.name for p in profiles.values()]
    assert len(set(names)) == len(names)                 # no two stocks share a name
    for p in profiles.values():
        assert p.film_class in ("color", "bw"), p.key
        assert find_profile(profiles, p.name).key == p.key  # every name finds its own profile
        for push in (-1, 0, 2):
            r = resolve(p, push=push)
            assert 0.3 < r.gamma < 1.2 and r.k >= 0 and r.saturation > 0, (p.key, push)
    for query, key in [("Kodacolor 200", "kodacolor200"), ("lady grey", "ladygrey400"),
                       ("XP2", "xp2"), ("LomoChrome Purple", "lomochromepurple")]:
        assert find_profile(profiles, query).key == key


# ----------------------------------------------------------------------------- auto-exposed scans

def _exposure_roll(folder: Path, monkeypatch, stock, levels):
    """The same six negatives, each scanned so that clear film reads `level` in red (> 1 clips)."""
    folder.mkdir(parents=True)
    # B&W film is neutral but the light is warm, as on real scans: red clips first, blue last
    light = -np.log10([1.0, 1.0, 1.0] if stock.color else [1.0, 0.7, 0.5]).astype(np.float32)
    exposures = {}
    for i, level in enumerate(levels):
        scene, _ = fs.scene_from_photo(PHOTOS[i % 3](), H, W, checker=False)
        img, *_ = fs.scan(fs.expose(scene, stock) + light, fs.film_base(stock) + light,
                          rng=np.random.default_rng(i), brightest_base=level, layout="holder")
        path = folder / f"frame{i + 1:02d}.tif"
        fs.write_scan(path, img)
        exposures[path] = level / 40.0          # clear film reads 40 per second of exposure
    monkeypatch.setattr(pl.io, "read_exposure", lambda p: exposures.get(Path(p)))
    return sorted(folder.glob("*.tif"))


@pytest.mark.parametrize("stock, film", [(fs.COLOR_NEG, "generic-color"), (fs.BW_NEG, "hp5")])
def test_auto_exposed_scans_match_fixed_exposure(tmp_path, monkeypatch, stock, film):
    """Scans up to 1.6 stops apart, some clipped: same pictures as a roll scanned at one exposure."""
    import cv2

    quiet, st = (lambda s: None), pl.Settings(film=film, sharpness="soft")
    fixed = _exposure_roll(tmp_path / "fixed", monkeypatch, stock, [0.6] * 6)
    ref = pl.convert_roll(fixed, tmp_path / "ref", st, log=quiet)
    assert all(r.base_method != "exposure" for r in ref)         # equal exposures: nothing to correct
    varied = _exposure_roll(tmp_path / "varied", monkeypatch, stock, [0.6, 0.4, 0.9, 1.2, 0.5, 1.2])
    reports = pl.convert_roll(varied, tmp_path / "out", st, log=quiet)
    assert all(r.base_method == "exposure" for r in reports)
    assert any("not shot at one fixed exposure" in n for n in reports[0].notes)
    monkeypatch.setattr(pl.io, "read_exposure", lambda p: None)  # no exposure data: can't correct
    pl.convert_roll(varied, tmp_path / "blind", st, log=quiet)

    def error(folder, i):
        a, b = (tifffile.imread(_picture(tmp_path / d, i + 1)) / 65535.0 for d in ("ref", folder))
        h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
        blur = lambda x: cv2.GaussianBlur(x[:h, :w].astype(np.float32), (0, 0), 6)
        return float(np.abs(blur(a) - blur(b)).mean())

    corrected, blind = ([error(d, i) for i in range(6)] for d in ("out", "blind"))
    assert max(corrected) < 0.03, (corrected, blind)
    assert max(blind) > 2 * max(corrected), (corrected, blind)


def test_base_per_exposure_takes_the_clearest_agreement():
    est = lambda g: an.BaseEstimate(np.array([1.4 * g, g, 0.7 * g], np.float32), 0.1, "plateau")
    t = [1 / 100, 1 / 90, 1 / 110, 1 / 25, 1 / 8, 1 / 8, 1 / 8]
    g = [0.36, 0.41, 0.33, 0.30, 0.40, 0.41, 0.40]               # ~36/s; the long ones clipped (picture measured)
    rate = pl.base_per_exposure([est(v) for v in g], t)
    assert np.allclose(rate, [1.4 * 36.5, 36.5, 0.7 * 36.5], rtol=0.05)
    assert pl.base_per_exposure([est(0.36)] * 4, [0.01] * 4) is None                # fixed exposure
    assert pl.base_per_exposure([est(0.36)] * 4, [0.01, 0.02, None, 0.01]) is None  # unknown exposure
    assert pl.base_per_exposure([est(0.4)] * 4, [0.01, 0.02, 0.04, 0.08]) is None   # no agreement


def test_mono_density_ignores_clipped_channels():
    d = np.array([[0.10, 0.30, 0.30], [0.30, 0.30, 0.30], [0.12, 0.08, 0.02]], np.float32)
    clipped = np.array([[True, False, False], [False] * 3, [True] * 3])
    assert np.allclose(an.mono_density(d, clipped, pl.BW_MIX), [0.30, 0.30, 0.02])


def test_exposure_works_when_auto_exposure_is_at_its_limit():
    look = lambda ev: resolve(load_profiles()["hp5"], exposure=ev)
    night = pl.ExposureStats(0.0, 1.6, 0.05)                     # nearly all black: auto hits its limit
    roll = pl.RollExposure(1.6, 0.03)
    g = [pl.plan_exposure(night, roll, look(ev), pl.Tuning())[2] for ev in (-1, 0, 1)]
    assert g[1] == pytest.approx(0.6) and g[0] > g[1] > g[2], g


# ----------------------------------------------------------------------------- slides (E-6)

LIGHT_CAST = np.array([1.08, 1.0, 0.85], np.float32)  # a warm scanning light


def _slide_roll(folder: Path, stock=fs.SLIDE, evs=(0, 0, 0, -1.0, 0)):
    """Slides on a strip (black unexposed border, sprocket holes) under a warm light.

    Frame 4 is frame 1's photo shot a stop under. Returns (frame box, checker boxes, true densities).
    """
    folder.mkdir(parents=True, exist_ok=True)
    photos = [PHOTOS[0], PHOTOS[1], PHOTOS[2], PHOTOS[0], skimage_data.astronaut]
    truth = []
    for i, (photo, ev) in enumerate(zip(photos, evs)):
        scene, b = fs.scene_from_photo(photo(), H, W, checker=(i == 0))
        if i == 0:
            boxes = b
        D = fs.expose_slide(scene, stock, ev)
        img, fbox, _ = fs.scan(D, np.array(stock.dmin, np.float32), rng=np.random.default_rng(i),
                               brightest_base=0.6, border_d=stock.dmax)
        fs.write_scan(folder / f"frame{i + 1:02d}.tif", np.clip(img * LIGHT_CAST, 0, 1))
        truth.append(D)
    return fbox, boxes, truth


def _convert_slides(roll: Path, out: Path, **kw):
    reports = pl.convert_roll(sorted(roll.glob("*.tif")), out, pl.Settings(**{"film": "e6", "crop": False, **kw}),
                              log=lambda s: None)
    return reports, [tifffile.imread(_picture(out, i + 1)) / 65535.0 for i in range(len(reports))]


def _inner(img, fbox, m=15):
    return img[fbox[0] + m: fbox[1] - m, fbox[2] + m: fbox[3] - m]


def test_slide_frame_detection_finds_the_picture(tmp_path):
    fbox, _, _ = _slide_roll(tmp_path / "roll")
    h, w = int(H * 1.5), int(W * 1.25)
    true = (fbox[0] / h, fbox[1] / h, fbox[2] / w, fbox[3] / w)
    reports = pl.convert_roll(sorted((tmp_path / "roll").glob("*.tif")), tmp_path / "out",
                              pl.Settings(film="velvia50"), log=lambda s: None)
    for rep in reports[:4]:  # frame 5 (astronaut) has a black backdrop; the roll fixes it
        assert _box_ok(rep.box, true), (rep.file, rep.box, true)
        assert rep.positive and rep.film == "velvia50"


def test_slides_are_reproduced_not_reinterpreted(tmp_path):
    """Tones match the slide itself, the light's cast is gone, and a dark slide stays dark."""
    fbox, boxes, truth = _slide_roll(tmp_path / "roll")
    _, outs = _convert_slides(tmp_path / "roll", tmp_path / "out")
    for out, D in zip(outs, truth):
        o = fs.srgb_to_linear(_inner(out, fbox))
        ref = 10.0 ** -(D[15:-15, 15:-15] - np.array(fs.SLIDE.dmin, np.float32))  # light through the slide
        sel = (ref > 0.02) & (ref < 0.5)
        slope = np.polyfit(np.log10(ref[sel]), np.log10(np.maximum(o[sel], 1e-4)), 1)[0]
        assert 0.95 < slope < 1.05, slope                       # the slide's own contrast, not a new curve
    greys = _patch_means(outs[0], fbox, boxes, fs.GRAY_PATCHES)
    spread = greys.max(axis=1) - greys.min(axis=1)
    assert spread.max() < 0.03, spread                          # warm light removed
    assert np.all(np.diff(greys.mean(axis=1)) < 0)
    normal = np.median(fs.srgb_to_linear(_inner(outs[0], fbox)))
    under = np.median(fs.srgb_to_linear(_inner(outs[3], fbox)))
    assert under < 0.5 * normal, (under, normal)                # no auto exposure "rescue"


def test_slide_exposure_and_contrast(tmp_path):
    fbox, _, _ = _slide_roll(tmp_path / "roll")
    lum = lambda o: fs.srgb_to_linear(_inner(o, fbox)).mean(axis=2)
    _, base = _convert_slides(tmp_path / "roll", tmp_path / "base")
    _, brighter = _convert_slides(tmp_path / "roll", tmp_path / "ev1", exposure=1.0)
    _, low = _convert_slides(tmp_path / "roll", tmp_path / "low", contrast="low")
    _, high = _convert_slides(tmp_path / "roll", tmp_path / "high", contrast="high")
    b, e, lo, hi = (lum(o[1]) for o in (base, brighter, low, high))
    assert 1.5 < np.median(e) / np.median(b) < 2.3
    for x in (lo, hi):
        assert abs(np.median(x) / np.median(b) - 1.0) < 0.05   # contrast keeps brightness
    p5 = [np.percentile(x, 5) for x in (lo, b, hi)]
    assert p5[0] > p5[1] > p5[2], p5                             # harder grade = deeper shadows


def test_bw_slides_output_greyscale(tmp_path):
    _slide_roll(tmp_path / "roll", stock=fs.BW_SLIDE)
    reports, outs = _convert_slides(tmp_path / "roll", tmp_path / "out", film="fomapanr100")
    assert all(o.ndim == 2 for o in outs)
    assert all(r.positive and r.film_class == "bw" for r in reports)


# ----------------------------------------------------------------------------- auto-rotate

class _FakeUpright:
    """Stands in for the model, so these tests need neither ONNX Runtime nor a download."""
    answers: list = []
    seen: list = []
    version = orient.TESTED

    def __init__(self, log=print):
        self._answers = iter(self.answers)

    def predict(self, img):
        self.seen.append(img.shape)
        return next(self._answers)


def _p(turn: int, confidence: float, second: int | None = None) -> np.ndarray:
    """Model answer: `turn` degrees with this confidence, most of the rest on `second`."""
    p = np.full(4, (1 - confidence) / 3 if second is None else 0.02)
    if second is not None:
        p[second // 90] = 1 - confidence - 0.04
    p[turn // 90] = confidence
    return p


def _fake_upright(monkeypatch, answers):
    monkeypatch.setattr(_FakeUpright, "answers", answers)
    monkeypatch.setattr(_FakeUpright, "seen", [])
    monkeypatch.setattr(orient, "OrientationModel", _FakeUpright)


@pytest.mark.parametrize("stock, film", [(fs.COLOR_NEG, "generic-color"), (fs.BW_NEG, "hp5")])
def test_auto_rotate_turns_output_only_when_sure(tmp_path, monkeypatch, stock, film):
    _write_roll(tmp_path / "roll", stock=stock)
    files = sorted((tmp_path / "roll").glob("*.tif"))
    plain = pl.convert_roll(files, tmp_path / "plain", pl.Settings(film=film), log=lambda s: None)
    _fake_upright(monkeypatch, [_p(90, 0.95), _p(180, 0.95), _p(270, 0.60)])
    reports = pl.convert_roll(files, tmp_path / "up", pl.Settings(film=film, auto_rotate=True), log=lambda s: None)
    before, after = ([tifffile.imread(_picture(tmp_path / d, i)) for i in (1, 2, 3)] for d in ("plain", "up"))
    assert np.array_equal(after[0], np.rot90(before[0], -1))     # 90 clockwise, pixels untouched
    assert np.array_equal(after[1], np.rot90(before[1], 2))
    assert np.array_equal(after[2], before[2])                   # 0.60 and too few votes: left alone
    assert [r.rotation for r in reports] == [90, 180, 0]
    assert [r.rotation_source for r in reports] == ["model", "model", "unsure"]
    assert any("unsure which way is up" in n for n in reports[2].notes)
    assert all(r.rotation == 0 and r.rotation_confidence is None for r in plain)


def test_unsure_frames_follow_the_roll():
    roll = [_p(180, 0.92)] * 4 + [_p(270, 0.92)] * 3
    turns = orient.decide_turns(roll + [
        _p(0, 0.60, second=180),    # nothing on this roll is upright as scanned
        _p(270, 0.70),              # agrees with the roll's portrait frames
        _p(90, 0.95),               # sure: stands, even if it is the only one
    ])
    assert [t.degrees for t in turns[-3:]] == [180, 270, 90]
    assert [t.source for t in turns[-3:]] == ["roll", "roll", "model"]
    few = orient.decide_turns(roll[:4] + [_p(0, 0.60, second=180)])[-1]
    assert (few.degrees, few.source) == (0, "unsure")


def test_auto_rotate_judges_the_picture_not_the_border(tmp_path, monkeypatch):
    _write_roll(tmp_path / "roll")
    _fake_upright(monkeypatch, [_p(90, 0.95)] * 3)
    reports = pl.convert_roll(sorted((tmp_path / "roll").glob("*.tif")), tmp_path / "out",
                              pl.Settings(auto_rotate=True, crop=False), log=lambda s: None)
    full = (int(H * 1.5), int(W * 1.25))
    for rep, seen in zip(reports, _FakeUpright.seen):
        t, b, l, r = rep.box
        assert abs(seen[1] / seen[0] - (r - l) * full[1] / ((b - t) * full[0])) < 0.02
    assert tifffile.imread(_picture(tmp_path / "out", 1)).shape[:2] == full[::-1]  # border kept, turned


@pytest.mark.parametrize("stock, film, extra", [(fs.COLOR_NEG, "gold200", ["--jpeg"]), (fs.BW_NEG, "hp5", ["--preview"])])
def test_turn_by_hand_fixes_finished_pictures_and_is_remembered(tmp_path, monkeypatch, stock, film, extra):
    from PIL import Image

    folder, out = tmp_path / "roll", tmp_path / "roll" / "positives"
    _write_roll(folder, stock=stock)
    (folder / "roll.json").write_text(json.dumps({"film": film, "title": "Köln"}))
    _fake_upright(monkeypatch, [_p(180, 0.95), _p(0, 0.95), _p(90, 0.60)])
    assert main([str(folder), "--auto-rotate", *extra]) == 0
    suffix = "tiff" if extra == ["--jpeg"] else "jpg"
    read = lambda i, ext=suffix: np.asarray(tifffile.imread(_picture(out, i)) if ext == "tiff"
                                            else Image.open(_picture(out, i, ext))).astype(int)
    before = [read(i) for i in (1, 2, 3)]
    sheet = (out / "contact_sheet.pdf").read_bytes()
    headings = []
    real = contact.write_contact_sheet
    monkeypatch.setattr(contact, "write_contact_sheet", lambda shots, p, *h: headings.append(h) or real(shots, p, *h))

    assert main([str(folder), "--turn", "01=90", "frame03.tif=-90"]) == 0
    tol = 0 if suffix == "tiff" else 4                             # JPEG noise; a wrong turn gives > 20
    for i, quarter in ((0, -1), (1, 0), (2, 1)):
        assert np.abs(read(i + 1) - np.rot90(before[i], quarter)).mean() <= tol
    if suffix == "tiff":
        assert read(1, "jpg").shape == read(1).shape              # both files of a frame are turned
    roll = json.loads((folder / "roll.json").read_text())
    assert roll == {"film": film, "title": "Köln", "turns": {"frame01": 270, "frame03": 270}}
    reports = json.loads((out / "negconv_log.json").read_text())["reports"]
    assert [(r["rotation"], r["rotation_source"]) for r in reports] == [(270, "hand"), (0, "model"), (270, "hand")]
    assert not any("which way is up" in n for n in reports[2]["notes"])
    assert (out / "contact_sheet.pdf").read_bytes() != sheet
    assert not list(out.glob(".*"))                               # no temporary files left

    turned = [read(i) for i in (1, 2, 3)]
    for flags, answers in (([], []), (["--auto-rotate"], [_p(180, 0.95), _p(0, 0.95), _p(0, 0.95)])):
        _fake_upright(monkeypatch, answers)
        assert main([str(folder), *flags, *extra]) == 0           # a new conversion keeps them
        assert all(np.abs(read(i + 1) - turned[i]).mean() <= tol for i in range(3))
    assert len(set(headings)) == 1 and headings[0][0] == "Köln"   # same heading when the sheet is remade


@pytest.mark.parametrize("turn, message", [
    ("5=90", "no frame"), ("frame=90", "no frame"), ("01=45", "expected"), ("01", "expected"), ("=90", "expected"),
    ("1=90", "several frames: frame01 (picture 01), frame11 (picture 02)"),
])
def test_bad_turns_change_nothing(tmp_path, capsys, turn, message):
    folder = tmp_path / "roll"
    folder.mkdir()
    for n in ("frame01", "frame11"):
        fs.write_scan(folder / f"{n}.tif", _scan()[0])
    assert main([str(folder), "--turn", "01=90"]) == 1            # nothing converted yet
    assert "convert the roll first" in capsys.readouterr().err
    assert main([str(folder), "--preview"]) == 0
    files = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert main([str(folder), "--turn", "01=90", turn]) == 1
    assert message in capsys.readouterr().err
    assert files == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_turns_by_hand_count_as_sure_for_the_roll():
    unsure = [_p(0, 0.60, second=180)] * 6
    turns = orient.decide_turns(unsure, {i: 180 for i in range(5)})
    assert [t.source for t in turns] == ["hand"] * 5 + ["roll"] and turns[-1].degrees == 180


class _FakeHub:
    """A model hub in a local folder: publish() adds a version, like a new upload to the real one."""

    def __init__(self, tmp_path, monkeypatch):
        self.root, self.entries = tmp_path / "hub", []
        monkeypatch.setattr(orient, "HUB", self.root.as_uri())
        monkeypatch.setattr(orient, "MODEL_DIR", tmp_path / "models")
        self.index = self.root / "api"

        real_open = orient._open
        monkeypatch.setattr(orient, "_open", lambda url, timeout:   # file:// URLs have no query string
                            real_open(self.index.as_uri() if "/api/models/" in url else url, timeout))
        self.tested = self.publish("model_v1.onnx", b"v1", "2025-01-01")
        monkeypatch.setattr(orient, "TESTED", self.tested)

    def publish(self, name, content, date, sha=None):
        import hashlib

        v = orient.ModelVersion(name, f"rev{len(self.entries)}", sha or hashlib.sha256(content).hexdigest())
        file = self.root / orient.REPO / "resolve" / v.revision / name
        file.parent.mkdir(parents=True)
        file.write_bytes(content)
        self.entries.append({"type": "file", "path": name, "lfs": {"oid": v.sha256},
                             "lastCommit": {"id": v.revision, "date": date}})
        self.index.write_text(json.dumps(self.entries))
        return v

    def go_offline(self):
        self.root.rename(self.root.with_name("gone"))


@pytest.fixture
def hub(tmp_path, monkeypatch):
    class Session:                                                # loads anything except b"broken"
        def get_inputs(self):
            return [type("I", (), {"name": "input"})]

    def load(path):
        if path.read_bytes() == b"broken":
            raise orient.OrientationError("it does not load or run")
        return Session()

    monkeypatch.setitem(sys.modules, "onnxruntime", type(sys)("onnxruntime"))
    monkeypatch.setattr(orient.OrientationModel, "_load", staticmethod(load))
    return _FakeHub(tmp_path, monkeypatch)


def _used(log=None):
    return orient.OrientationModel((log if log is not None else []).append).version


def test_orientation_model_is_updated_when_a_new_one_is_published(hub):
    assert _used() == hub.tested
    log = []
    assert _used(log) == hub.tested and log == []                 # checked, nothing new: no download
    v2 = hub.publish("model_v2.onnx", b"v2", "2025-02-01")
    assert _used(log) == v2 and v2.path.read_bytes() == b"v2"
    assert any("updated: model_v1.onnx -> model_v2.onnx" in line for line in log)
    same_name = hub.publish("model_v2.onnx", b"v2 again", "2025-03-01")
    assert _used() == same_name and same_name.path.read_bytes() == b"v2 again"
    assert not v2.path.exists() and hub.tested.path.exists()      # old one cleaned up, tested one kept


def test_orientation_model_works_offline_with_the_saved_one(hub):
    v2 = hub.publish("model_v2.onnx", b"v2", "2025-02-01")
    assert _used() == v2
    hub.go_offline()
    log = []
    assert _used(log) == v2
    assert any("could not check for a newer" in line for line in log)


def test_orientation_model_offline_and_never_downloaded(hub):
    hub.go_offline()
    with pytest.raises(orient.OrientationError, match="could not download.*yourself"):
        _used()


@pytest.mark.parametrize("content, sha", [(b"broken", None), (b"tampered", "0" * 64)])
def test_bad_orientation_model_update_falls_back(hub, content, sha):
    v2 = hub.publish("model_v2.onnx", b"v2", "2025-02-01")
    assert _used() == v2
    hub.publish("model_v3.onnx", content, "2025-03-01", sha)
    log = []
    assert _used(log) == v2 and orient.saved_version() == v2      # keeps the one that last worked
    assert any("model_v3.onnx not used" in line for line in log)
    v2.path.write_bytes(b"damaged on disk")
    assert _used() == v2 and v2.path.read_bytes() == b"v2"        # checksum notices, downloads again


def test_orientation_model_ignores_odd_hub_answers(hub):
    hub.publish("model_v9.onnx", b"v9", "2025-09-01")
    hub.entries[-1]["path"] = "../../evil.onnx"
    hub.index.write_text(json.dumps(hub.entries))
    assert _used() == hub.tested                                  # never writes outside the model folder
    for answer in ("[]", "{}", "not json", '[{"type": "file", "path": "x.onnx"}]'):
        hub.index.write_text(answer)
        assert _used() == hub.tested


def test_cli_auto_rotate_flag_and_missing_install(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "roll"
    _write_roll(folder)
    (folder / "roll.json").write_text(json.dumps({"auto_rotate": True}))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)        # as if not installed
    assert main([str(folder), "--preview"]) == 1                 # asked for in roll.json
    assert "pip install onnxruntime" in capsys.readouterr().err
    assert not (folder / "positives").exists()                   # failed before any work
    assert main([str(folder), "--preview", "--no-auto-rotate"]) == 0  # CLI flag wins


@pytest.mark.skipif(not orient.TESTED.path.is_file(),
                    reason="orientation model not downloaded (run negconv --auto-rotate once)")
@pytest.mark.parametrize("stock", [fs.COLOR_NEG, fs.BW_NEG])
def test_real_orientation_model_on_converted_frames(tmp_path, monkeypatch, stock):
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(orient, "newest_version", lambda: orient.TESTED)   # no network in tests
    monkeypatch.setattr(orient, "CURRENT", str(tmp_path / "current.json"))  # leave the real one alone
    monkeypatch.setattr(orient, "saved_version", lambda: orient.TESTED)
    _write_roll(tmp_path / "roll", stock=stock, checker_first=False)
    pl.convert_roll(sorted((tmp_path / "roll").glob("*.tif")), tmp_path / "out", pl.Settings(), log=lambda s: None)
    model = orient.OrientationModel(lambda s: None)
    for f in sorted((tmp_path / "out").glob("*.tiff")):
        upright = tifffile.imread(f) / 65535.0
        for turned in (0, 90, 180, 270):                         # scanned turned clockwise by this much
            p = model.predict(orient.rotate(upright, turned))
            assert (turned + 90 * p.argmax()) % 360 == 0 and p.max() >= orient.MIN_CONFIDENCE, (f.name, turned, p)


# ----------------------------------------------------------------------------- dust

class _FakeDust:
    """Marks whatever is nearly black in the scan (the tests' dust), instead of running the network."""

    def probability(self, d):
        half = d[: d.shape[0] // 2 * 2, : d.shape[1] // 2 * 2].reshape(d.shape[0] // 2, 2, -1, 2).max((1, 3))
        half = np.pad(half, ((0, d.shape[0] % 2), (0, d.shape[1] % 2)))
        return (half > self.threshold).astype(np.float32)

    threshold = 3.0


def _film_scan(photo, stock, size=(900, 1350), grain=0.02):
    """Like a real scan at 100 %: softer than the dust on it, with grain."""
    import cv2

    rng = np.random.default_rng(5)
    scene = cv2.GaussianBlur(cv2.resize(fs.srgb_to_linear(photo / 255.0), size[::-1], interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
    slide = isinstance(stock, fs.SlideStock)
    d = fs.expose_slide(scene, stock) if slide else fs.expose(scene, stock)
    d = d + cv2.GaussianBlur(rng.normal(0, 1, d.shape[:2]).astype(np.float32), (0, 0), 0.8)[..., None] * grain * 2.8
    return np.clip(10.0 ** -(d - (0 if slide else fs.film_base(stock))) * 0.8, 0, 1).astype(np.float32), rng


def test_repair_keeps_grain_and_touches_nothing_else():
    clean, rng = _film_scan(skimage_data.chelsea(), fs.BW_NEG)
    dusty, mask = fs.add_dust(clean, (0, 900, 0, 1350), 60, rng)
    import cv2

    mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5))) > 0
    fixed = dusty.copy()
    dust.repair(fixed, mask)
    far = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11))) == 0
    assert np.array_equal(fixed[far], dusty[far])
    err = lambda img: np.abs(np.log10(np.maximum(img, 1e-4)) - np.log10(clean))[mask].mean()
    assert err(fixed) < 0.4 * err(dusty)                          # what is left is the grain itself
    fine = lambda img: (dust.to_density(img) - cv2.GaussianBlur(dust.to_density(img), (0, 0), 2))[mask].std()
    assert 0.7 < fine(fixed) / fine(clean) < 1.3                  # as grainy as the film, not a smooth patch
    everything = np.ones((60, 60), bool)
    dust.repair(dusty[:60, :60].copy(), everything)               # nothing to copy from: no crash


@pytest.mark.parametrize("stock", [fs.COLOR_NEG, fs.BW_NEG, fs.SLIDE, fs.BW_SLIDE])
def test_dust_model_finds_dust_and_leaves_the_picture(stock):
    pytest.importorskip("onnxruntime")
    model = dust.DustModel()
    for photo in (skimage_data.chelsea(), skimage_data.coffee(), skimage_data.rocket()):   # rocket: lights at night
        clean, rng = _film_scan(photo, stock)
        box = (slice(0, 900), slice(0, 1350))
        found, _ = dust.clean(clean.copy(), box, model)
        assert found.mask.mean() < 0.0005 and len(found.spots) <= 8
        dusty, mask = fs.add_dust(clean, (0, 900, 0, 1350), 40, rng)
        fixed = dusty.copy()
        found, crops = dust.clean(fixed, box, model)
        assert 0 < len(crops) <= dust.CHECK_COLS
        err = lambda img: np.abs(dust.to_density(img) - dust.to_density(clean))[mask].mean()
        assert err(fixed) < 0.5 * err(dusty)


@pytest.mark.parametrize("stock, film", [(fs.COLOR_NEG, "gold200"), (fs.BW_NEG, "hp5")])
def test_dust_removal_in_the_pipeline(tmp_path, monkeypatch, stock, film):
    monkeypatch.setattr(dust, "DustModel", _FakeDust)
    folder = tmp_path / "roll"
    fbox, _ = _write_roll(folder, stock=stock)
    main([str(folder), "-f", film, "-o", str(tmp_path / "clean")])
    rng = np.random.default_rng(3)
    for i in (1, 2):                                              # the third frame stays clean
        f = folder / f"frame{i:02d}.tif"
        img = tifffile.imread(f).astype(np.float32) / 65535
        ys = rng.integers(fbox[0] + 60, fbox[1] - 60, 12)
        xs = rng.integers(fbox[2] + 60, fbox[3] - 60, 12)
        for y, x in zip(ys, xs):
            img[y: y + 5, x: x + 5] = 0.0001
        fs.write_scan(f, img)
    assert main([str(folder), "-f", film, "-o", str(tmp_path / "dusty")]) == 0
    assert main([str(folder), "-f", film, "--dust", "-o", str(tmp_path / "fixed")]) == 0
    read = lambda d, i: tifffile.imread(_picture(tmp_path / d, i)).astype(np.float32) / 65535
    for i in (1, 2):
        worst = [np.quantile(np.abs(read(d, i) - read("clean", i)), 0.9998) for d in ("dusty", "fixed")]
        assert worst[0] > 0.25 and worst[1] < 0.6 * worst[0]
    reports = json.loads((tmp_path / "fixed" / "negconv_log.json").read_text())["reports"]
    assert all(8 <= r["dust_spots"] <= 12 and r["dust_pct"] > 0 for r in reports[:2])
    assert reports[2]["dust_spots"] == 0
    assert (tmp_path / "fixed" / "dust_check.jpg").is_file() and not (tmp_path / "dusty" / "dust_check.jpg").exists()
    assert json.loads((tmp_path / "dusty" / "negconv_log.json").read_text())["reports"][0]["dust_spots"] is None

    assert main([str(folder), "-f", film, "--dust", "--preview", "-o", str(tmp_path / "small")]) == 0
    assert not (tmp_path / "small" / "dust_check.jpg").exists()   # only at full size

    assert main([str(folder), "-f", film, "--dust", "--keep-dust", "02", "77", "-o", str(tmp_path / "keep")]) == 0
    assert np.array_equal(read("keep", 2), read("dusty", 2)) and np.array_equal(read("keep", 1), read("fixed", 1))

    monkeypatch.setattr(_FakeDust, "threshold", 0.0)              # "everything is dust": leave the picture alone
    assert main([str(folder), "-f", film, "--dust", "-o", str(tmp_path / "all")]) == 0
    assert np.array_equal(read("all", 1), read("dusty", 1))
    assert any("dust not removed" in n for n in json.loads((tmp_path / "all" / "negconv_log.json").read_text())["reports"][0]["notes"])


def test_models_send_and_store_no_usage_data(tmp_path):
    """ONNX Runtime's telemetry would leave a device id and a queue of events in the home folder."""
    import os
    import subprocess

    pytest.importorskip("onnxruntime")
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    for name in ("HOME", "USERPROFILE", "LOCALAPPDATA", "XDG_CACHE_HOME", "XDG_DATA_HOME"):
        env[name] = str(tmp_path)
    subprocess.run([sys.executable, "-c", "from negconv.dust import DustModel; DustModel()"], check=True, env=env,
                   cwd=Path(__file__).parents[1])
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_dust_needs_onnx_runtime(tmp_path, monkeypatch, capsys):
    _write_roll(tmp_path / "roll")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert main([str(tmp_path / "roll"), "--dust"]) == 1
    assert "pip install onnxruntime" in capsys.readouterr().err
    assert not (tmp_path / "roll" / "positives").exists()


# ----------------------------------------------------------------------------- contact sheet

LAND, PORT, PANO = (480, 720), (720, 480), (265, 720)


@pytest.mark.parametrize("sizes, n_pages", [
    ([LAND], 1), ([LAND] * 39, 1), ([LAND] * 60, 1), ([LAND] * 61, 2), ([LAND] * 38 + [PANO], 1),
    ([PANO] * 20, 1), ([(500, 500)] * 36, 1), ([(500, 500)] * 72, 2),
])
def test_contact_sheet_layout_is_a_uniform_grid(sizes, n_pages):
    frame_h, pages = contact.layout(sizes)
    assert len(pages) == n_pages
    assert [i for page in pages for i, _, _ in page] == list(range(len(sizes)))   # roll order, none lost
    bottom = contact.PAGE_H - contact.MARGIN - (contact.FOOTER_H if n_pages > 1 else 0)
    for page in pages:
        rows = [page[k:k + 6] for k in range(0, len(page), 6)]
        for row in rows:
            assert len({y for _, _, y in row}) == 1                                # six per row, in line
            assert [x for _, x, _ in row] == [x for _, x, _ in rows[0]][: len(row)]
        tops = [row[0][2] for row in rows]
        assert tops[0] == contact.MARGIN + contact.HEADER_H
        assert all(b - a >= frame_h + contact.CAPTION_H for a, b in zip(tops, tops[1:]))
        assert tops[-1] + frame_h + contact.CAPTION_H <= bottom
        assert max(x for _, x, _ in page) + contact.COLUMN_W <= contact.PAGE_W - contact.MARGIN


def test_contact_sheet_frames_are_trimmed_to_one_size_but_never_cut_badly():
    w, h = contact.COLUMN_W, round(contact.COLUMN_W / 1.5)
    for ph, pw in [(480, 720), (470, 720), (480, 700)]:                            # crops differ a little
        assert contact._uniform(np.zeros((ph, pw, 3), np.uint8), w, h).shape == (h, w, 3)
    for ph, pw in [PORT, PANO]:                                                    # other shapes: shown whole
        out = contact._uniform(np.zeros((ph, pw), np.uint8), w, h)
        assert out.shape[0] <= h and out.shape[1] <= w and abs(out.shape[1] / out.shape[0] - pw / ph) < 0.03


def test_contact_sheet_pictures_are_always_landscape():
    img = np.zeros((600, 400, 3), np.float32)
    img[:60] = 1.0                                                                 # bright top
    lying = contact.thumbnail(img)
    assert lying.shape[0] < lying.shape[1]
    assert lying[:, :20].min() > 200 and lying[:, -20:].max() < 50                 # top to the left
    assert contact.thumbnail(img[:300])[:20].min() > 200                           # landscape: left alone


def test_contact_sheet_is_an_a5_pdf(tmp_path):
    import re

    rng = np.random.default_rng(0)
    shots = [contact.Shot(f"a_rather_long_scan_file_name_{i:04d}", rng.integers(0, 255, (*LAND, 3), np.uint8))
             for i in range(70)]
    for n, n_pages in [(70, 2), (4, 1)]:
        contact.write_contact_sheet(shots[:n], tmp_path / "sheet.pdf", "Köln – Straßenfest " * 9, "Film", "Café Studio")
        boxes = re.findall(rb"/MediaBox \[ ?0 0 ([\d.]+) ([\d.]+)", (tmp_path / "sheet.pdf").read_bytes())
        assert len(boxes) == n_pages
        assert all(abs(float(w) / 72 * 25.4 - 148) < 0.5 and abs(float(h) / 72 * 25.4 - 210) < 0.5 for w, h in boxes)
    frame_h, pages = contact.layout([LAND] * 4)
    page = np.asarray(contact._draw_page(shots, pages[0], frame_h, "Köln – Straßenfest " * 9, "Film", "Café Studio", 1, 1))
    assert page[:, : contact.MARGIN - 2].min() == 255 and page[:, -contact.MARGIN + 2:].min() == 255  # long title fits


@pytest.mark.parametrize("stock, film", [(fs.COLOR_NEG, "gold200"), (fs.BW_NEG, "hp5")])
def test_contact_sheet_shows_the_finished_pictures(tmp_path, monkeypatch, stock, film):
    """Pictures on the sheet are the converted ones, turned like the files but always landscape."""
    folder = tmp_path / "roll"
    _write_roll(folder, stock=stock)
    (folder / "roll.json").write_text(json.dumps({"film": film, "push": 1, "title": "Berlin", "credit": "Me"}))
    seen = {}
    real = contact.write_contact_sheet
    monkeypatch.setattr(contact, "write_contact_sheet", lambda *a: seen.update(args=a) or real(*a))
    _fake_upright(monkeypatch, [_p(90, 0.95), _p(0, 0.95), _p(180, 0.95)])
    assert main([str(folder), "--auto-rotate", "--title", "Hamburg"]) == 0
    shots, path, title, details, credit = seen["args"]
    out = path.parent
    assert [p.name for p in out.glob("contact_sheet*")] == ["contact_sheet.pdf"]
    assert (title, credit) == ("Hamburg", "Me")                                    # flag beats roll.json
    assert details == f"{load_profiles()[film].name}  ·  pushed 1 stop  ·  3 frames  ·  scanned 31 January 2027"
    for s in shots:
        pic = tifffile.imread(_picture(out, s.number)).astype(np.float32) / 65535
        if s is shots[0]:
            assert pic.shape[0] > pic.shape[1]                                     # the file stands upright
            pic = orient.rotate(pic, 270)                                          # the sheet shows it lying
        assert np.abs(contact.thumbnail(pic).astype(int) - s.picture).max() <= 1
    assert all(s.picture.shape[0] < s.picture.shape[1] for s in shots)

    monkeypatch.undo()
    assert main([str(folder), "--preview", "--no-contact-sheet", "-o", str(tmp_path / "none")]) == 0
    assert not list((tmp_path / "none").glob("contact_sheet*"))


# ----------------------------------------------------------------------------- names of the finished pictures

@pytest.mark.parametrize("film, slug", [
    ("Kodak Portra 800", "kodak_portra_800"), ("Kodak T-Max P3200", "kodak_tmax_p3200"),
    ("Kodak Vision3 50D (ECN-2)", "kodak_vision3_50d"), ("Fujifilm 200 / C200", "fujifilm_200"),
    ("Größe/Nº 1", "groe_no_1"), ("フィルム", "film"),
])
def test_film_names_become_file_names(film, slug):
    assert film_slug(film) == slug


def test_every_film_has_its_own_file_name():
    slugs = [film_slug(p.name) for p in load_profiles().values()]
    assert len(set(slugs)) == len(slugs) and "film" not in slugs


def test_pictures_are_named_film_date_number(tmp_path):
    folder, out = tmp_path / "roll", tmp_path / "out"
    _write_roll(folder)
    assert main([str(folder), "-f", "portra800", "--preview", "-o", str(out)]) == 0
    names = [f"kodak_portra_800_31012027_{i:02d}.jpg" for i in (1, 2, 3)]
    assert sorted(p.name for p in out.glob("*_0?.*")) == names
    reports = json.loads((out / "negconv_log.json").read_text())["reports"]
    assert [(r["file"], r["number"], r["files"]) for r in reports] == [
        (f"frame{i:02d}.tif", i, [names[i - 1]]) for i in (1, 2, 3)]

    before = {n: (out / n).read_bytes() for n in names}             # one frame alone keeps its number
    assert main([str(folder / "frame02.tif"), "-f", "portra800", "--exposure", "1", "--preview", "-o", str(out)]) == 0
    assert [n for n in names if (out / n).read_bytes() != before[n]] == [names[1]]


def test_roll_numbers_and_date(tmp_path):
    from datetime import datetime
    import os

    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
    tiny = np.zeros((4, 4, 3))
    for i in range(101):
        fs.write_scan(a / f"s{i:03d}.tif", tiny, fs.SCAN_DATE if i == 0 else datetime(2027, 2, 1))
    (a / "roll.json").write_text("{}")                              # not a scan
    roll = RollNumbers.of([a / "s100.tif", a / "s000.tif"])
    assert roll.names("X") == ["x_31012027_101", "x_31012027_001"]  # roll's first scan gives the date
    fs.write_scan(b / "s.tif", tiny, None)                          # file without a date: when it was written
    os.utime(b / "s.tif", (datetime(2026, 3, 4).timestamp(),) * 2)
    assert RollNumbers.of([b / "s.tif"]).names("X") == ["x_04032026_01"]
    assert RollNumbers.of([b / "s.tif", a / "s007.tif"]).numbers == [1, 2]
    with pytest.raises(ValueError, match="Unsupported"):
        RollNumbers.of([a / "roll.json"])


def test_frames_are_found_by_scan_or_by_finished_picture():
    scans = [f"_DSF{n}" for n in range(5119, 5158)]
    for outputs in ([f"18112026_{i:02d}" for i in range(1, 40)],
                    [f"kodak_tmax_p3200_18112026_{i:02d}" for i in range(1, 40)]):
        find = lambda name: match_frame(name, scans, outputs)
        assert find("5146") == find("_dsf5146.RAF") == find("_28") == 27
        assert find("kodak_tmax_p3200_18112026_28.tiff") == find("18112026_28") == 27
        with pytest.raises(ValueError, match=r"several frames: _DSF5128 \(picture 10\), _DSF5146 \(picture 28\)"):
            find("28")                                              # scan 5128 or picture 28?
        for name in ("", "99", "kodak_tmax_p3200_18112026_40"):
            with pytest.raises(ValueError, match="no frame"):
                find(name)


def test_another_roll_is_never_overwritten(tmp_path, capsys):
    """Two rolls of one film scanned on the same day get the same names."""
    out = tmp_path / "out"
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        fs.write_scan(tmp_path / name / f"{name}.tif", _scan()[0])
    run = lambda name, *extra: main([str(tmp_path / name), "-f", "gold200", "--preview", "-o", str(out), *extra])
    assert run("one") == 0
    files = {p: p.read_bytes() for p in out.iterdir()}
    assert run("two") == 1
    assert "already holds another roll" in capsys.readouterr().err
    assert files == {p: p.read_bytes() for p in out.iterdir()}
    assert run("one") == 0                                          # the same roll again is fine
    assert run("two", "-f", "ektar100") == 0                        # and so is another film


def test_pictures_converted_by_older_versions(tmp_path, capsys):
    """Their names were <scan>_pos.tif, and the log did not list them."""
    folder, out = tmp_path / "roll", tmp_path / "roll" / "positives"
    _write_roll(folder)
    assert main([str(folder)]) == 0
    log = json.loads((out / "negconv_log.json").read_text())
    for r in log["reports"]:
        (out / r.pop("files")[0]).rename(out / f"{Path(r['file']).stem}_pos.tif")
        del r["number"]
    (out / "negconv_log.json").write_text(json.dumps(log))
    before = tifffile.imread(out / "frame02_pos.tif")
    assert main([str(folder), "--turn", "02=90"]) == 0
    assert np.array_equal(tifffile.imread(out / "frame02_pos.tif"), np.rot90(before, -1))
    capsys.readouterr()
    assert main([str(folder)]) == 0
    assert "3 picture(s) from an earlier run are still there, e.g. frame01_pos.tif" in capsys.readouterr().out


# ----------------------------------------------------------------------------- decoding ahead

@pytest.mark.parametrize("n_scans, n_decoders", [(0, 4), (1, 4), (3, 4), (4, 4), (9, 4), (5, 1)])
def test_scans_are_decoded_ahead_in_order_without_piling_up(monkeypatch, n_scans, n_decoders):
    import threading
    import time

    monkeypatch.setattr(io, "decoders", lambda: n_decoders)
    lock, started, taken, ahead = threading.Lock(), [], 0, []

    def load(path):
        with lock:
            started.append(path)
            ahead.append(len(started) - taken)
        time.sleep(0.002 * (path % 3))                              # later scans may be ready first
        return path * 10

    got = []
    for scan in io.load_ahead(load, range(n_scans)):
        got.append(scan)
        time.sleep(0.003)
        with lock:
            taken += 1
    assert got == [10 * i for i in range(n_scans)] and sorted(started) == list(range(n_scans))
    assert all(a <= n_decoders + 1 for a in ahead)                  # the one in use and those waiting


def test_an_unreadable_scan_stops_the_conversion(monkeypatch):
    def load(path):
        if path == 2:
            raise ValueError("broken scan")
        return path

    scans = io.load_ahead(load, range(5))
    assert [next(scans), next(scans)] == [0, 1]
    with pytest.raises(ValueError, match="broken scan"):
        next(scans)


def test_number_of_decoders_fits_the_computer(monkeypatch):
    for gb, cores, n in ((8, 8, 1), (16, 8, 3), (64, 18, 4), (64, 2, 1), (4, 1, 1)):
        monkeypatch.setattr(io.os, "cpu_count", lambda: cores)
        monkeypatch.setattr(io.os, "sysconf", lambda name: gb * 1024**3 if "PHYS" in name else 1, raising=False)
        assert io.decoders() == n, (gb, cores)
    monkeypatch.delattr(io.os, "sysconf")                           # Windows
    assert io.decoders() == 1


# ----------------------------------------------------------------------------- progress on the command line

class _Terminal:
    """Keeps what a terminal would show: \\r goes back to the start of the line and overwrites."""
    encoding = "utf-8"

    def __init__(self, live=True, encoding="utf-8"):
        self.live, self.encoding, self.lines, self.at, self.states = live, encoding, [""], 0, []

    def isatty(self):
        return self.live

    def write(self, text):
        for c in text:
            if c == "\n":
                self.lines.append("")
                self.at = 0
            elif c == "\r":
                self.at = 0
            else:
                line = self.lines[-1]
                self.lines[-1] = line[:self.at] + c + line[self.at + 1:]
                self.at += 1

    def flush(self):
        self.states.append(self.lines[-1].rstrip())


def test_progress_bar_is_one_line_that_fills_up(monkeypatch):
    clock = iter(range(0, 1000, 60))
    monkeypatch.setattr("negconv.progress.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("negconv.progress.shutil.get_terminal_size", lambda: type("S", (), {"columns": 100}))
    out = _Terminal()
    with ProgressBar("Converting", 12, out) as bar:
        for _ in range(12):
            bar.advance()
    assert len(out.lines) == 2 and out.lines[1] == ""               # one line, then the next message starts a new one
    assert out.states[0] == "Converting      " + "░" * 40 + "   0/12"
    assert "  1/12  about" in out.states[1] and "min left" in out.states[1]
    assert out.lines[0].rstrip() == "Converting      " + "█" * 40 + "  12/12"   # nothing left over from longer texts


def test_progress_bar_fits_narrow_windows_old_encodings_and_files(monkeypatch):
    monkeypatch.setattr("negconv.progress.shutil.get_terminal_size", lambda: type("S", (), {"columns": 34}))
    out = _Terminal(encoding="cp1252")
    with pytest.raises(RuntimeError), ProgressBar("Converting", 39, out) as bar:
        bar.advance()
        raise RuntimeError
    assert all(len(s) < 34 for s in out.states) and "#" not in out.states[0] and "-" in out.states[0]
    assert out.lines[-1] == ""                                      # an error message starts on its own line
    file = _Terminal(live=False)
    with ProgressBar("Converting", 2, file) as bar:
        bar.advance()
        bar.advance()
    assert len(file.lines) == 2 and file.lines[0].endswith("2/2")   # in a file: only the end result


def test_command_line_shows_steps_instead_of_file_names(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "roll"
    _write_roll(folder)
    _fake_upright(monkeypatch, [_p(0, 0.95), _p(0, 0.60), _p(180, 0.95)])
    assert main([str(folder), "-f", "gold200", "--preview", "--auto-rotate"]) == 0
    text = capsys.readouterr().out
    lines = text.splitlines()
    assert lines[0].startswith("negconv: 3 scan(s)")
    assert lines[1].startswith("Pre-processing") and lines[1].endswith("3/3")
    assert lines[2].startswith("film: Kodak Gold 200")
    assert lines[3].startswith("Converting") and lines[3].endswith("3/3")
    assert "not sure which way is up in _02;" in lines[4] and "--turn _02=90" in lines[4]
    assert lines[5:] == ["Applying finishing touches"]
    assert not any(name in text for name in ("frame0", "kodak_gold", ".jpg", ".json", ".pdf"))


# ----------------------------------------------------------------------------- RAW scale, colour profile, EXIF

def _write_dng(path: Path, brightest: int, white: int = 16383) -> None:
    """A small RAW file: an even 4000 with one brighter patch."""
    raw = np.full((256, 384), 4000, np.uint16)
    raw[100:140, 100:160] = brightest
    matrix = [v for x in (1, 0, 0, 0, 1, 0, 0, 0, 1) for v in (x, 1)]
    tifffile.imwrite(path, raw, photometric=32803, metadata=None, extratags=[
        (33421, "H", 2, (2, 2), True), (33422, "B", 4, bytes([0, 1, 1, 2]), True),
        (50706, "B", 4, bytes([1, 4, 0, 0]), True), (50707, "B", 4, bytes([1, 1, 0, 0]), True),
        (50708, "s", 0, "Test Camera", True), (271, "s", 0, "Test", True), (272, "s", 0, "Camera", True),
        (50714, "I", 1, 0, True), (50717, "I", 1, white, True), (50721, "2i", 9, matrix, True),
        (50728, "2I", 3, (1, 1, 1, 1, 1, 1), True), (50778, "H", 1, 21, True)])


@pytest.mark.parametrize("half", [True, False])
def test_raw_scans_share_one_scale(tmp_path, half):
    """The same light must give the same value, however bright the rest of the scan is."""
    values = []
    for brightest in (13000, 15000, 16383):
        _write_dng(tmp_path / "scan.dng", brightest)
        img = io.load_linear(tmp_path / "scan.dng", half_size=half)
        values.append(img[10, 10])
        if brightest == 13000:
            assert img.max() < an.CLIP                             # nothing reached the sensor's limit
    assert np.array_equal(values[0], values[1]) and np.array_equal(values[0], values[2])


@pytest.mark.parametrize("grey", [False, True])
def test_colour_profile_is_srgb(grey):
    from io import BytesIO

    from PIL import Image, ImageCms

    profile = ImageCms.ImageCmsProfile(BytesIO(srgb_profile(grey)))
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    picture = ramp if grey else np.stack([ramp, ramp.T, ramp[::-1]], axis=2)
    shown = ImageCms.profileToProfile(Image.fromarray(picture), profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
    wanted = np.repeat(ramp[..., None], 3, axis=2) if grey else picture
    assert np.abs(np.asarray(shown).astype(int) - wanted).max() <= 1


def _file_tags(path: Path) -> tuple[dict, dict, bytes]:
    """(main, exif, colour profile) of a finished file, read with a library that did not write it where possible."""
    from PIL import Image

    if path.suffix == ".tiff":
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            exif = {tifffile.TIFF.EXIF_TAGS[k]: v for k, v in tags.valueof(34665).items()}
            main = {t.code: t.value for t in tags if isinstance(t.value, str)}
            return main, exif, tags.valueof(34675)
    with Image.open(path) as im:
        exif = im.getexif()
        return {k: v for k, v in exif.items() if isinstance(v, str)}, dict(exif.get_ifd(34665)), im.info["icc_profile"]


@pytest.mark.parametrize("stock, film, name", [(fs.COLOR_NEG, "gold200", "Kodak Gold 200"), (fs.BW_NEG, "hp5", "Ilford HP5 Plus")])
def test_finished_files_describe_themselves(tmp_path, stock, film, name):
    folder, out = tmp_path / "roll_7", tmp_path / "out"
    _write_roll(folder, stock=stock)
    (folder / "roll.json").write_text(json.dumps({"film": film, "camera": "Canon A-1", "developer": "D-76"}))
    assert main([str(folder), "-o", str(out), "--jpeg", "--push", "2", "--credit", "Zoë", "--lens", "FD 50mm f/1.4"]) == 0

    def check():
        for ext in ("tiff", "jpg"):
            tags, exif, icc = _file_tags(_picture(out, 2, ext))
            assert tags[270] == f"{name}, pushed 2 stops, developed in D-76, frame 2"
            assert tags[269] == "roll 7" and tags[272] == "Canon A-1" and tags[305].startswith("negconv ")
            assert tags[315] in ("Zoë", "Zoë".encode().decode("latin-1"))   # stored as UTF-8; Pillow reads Latin-1
            assert 271 not in tags and 306 not in tags              # nothing about the scanning camera or the clock
            assert exif[36868] == "2027:01:31 12:00:00" and 36867 not in exif   # scanned then; taken: unknown
            assert exif[42036] == "FD 50mm f/1.4" and exif[40961] == 1
            assert icc == srgb_profile(grey=stock is fs.BW_NEG)

    check()
    before = tifffile.imread(_picture(out, 2))
    assert main([str(folder), "-o", str(out), "--turn", "02=90"]) == 0
    check()
    assert np.array_equal(tifffile.imread(_picture(out, 2)), np.rot90(before, -1))


def test_turning_keeps_what_other_apps_wrote(tmp_path):
    """Files from older versions have no tags, and edited files can have another colour profile."""
    from PIL import Image

    folder, out = tmp_path / "roll", tmp_path / "roll" / "positives"
    _write_roll(folder)
    assert main([str(folder), "--jpeg"]) == 0
    old, edited, jpeg = _picture(out, 1), _picture(out, 2), _picture(out, 3, "jpg")
    tifffile.imwrite(old, tifffile.imread(old), photometric="rgb")
    tifffile.imwrite(edited, tifffile.imread(edited), photometric="rgb", iccprofile=b"other profile", metadata=None)
    with Image.open(jpeg) as im:
        exif, picture = im.getexif(), im.copy()
    exif[33432] = "Copyright note"
    picture.save(jpeg, exif=exif, icc_profile=b"other profile")
    assert main([str(folder), "--turn", "01=90", "02=90", "03=90"]) == 0
    tags, _, icc = _file_tags(old)
    assert 270 not in tags and icc == srgb_profile()
    assert _file_tags(edited)[2] == b"other profile"
    tags, _, icc = _file_tags(jpeg)
    assert tags[33432] == "Copyright note" and icc == b"other profile"


# ----------------------------------------------------------------------------- CLI

def test_cli_version_and_help(capsys):
    from dataclasses import fields

    import negconv

    for flag in ("--version", "-V"):
        with pytest.raises(SystemExit) as stop:
            main([flag])
        assert stop.value.code == 0 and capsys.readouterr().out == f"negconv {negconv.__version__}\n"
    for flag in ("--help", "-h"):
        with pytest.raises(SystemExit) as stop:
            main([flag])
        text = capsys.readouterr().out
        assert stop.value.code == 0 and "examples:" in text
    for setting in {f.name for f in fields(pl.Settings)} - {"turns", "profiles_file", "crop"}:
        assert "--" + setting.replace("_", "-") in text, setting    # every setting is explained
    assert main([]) == 2
    assert "--help" in capsys.readouterr().out
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert f"negconv-{negconv.__version__}-py3-none-any.whl" in readme


@pytest.mark.parametrize("columns", ["60", "110", "200"])
def test_help_is_coloured_in_a_terminal_only(monkeypatch, capsys, columns):
    import re

    def shown(flag="--help", terminal=True, **env):
        for name in ("NO_COLOR", "FORCE_COLOR"):
            monkeypatch.delenv(name, raising=False)
        for name, value in {"TERM": "xterm", "WT_SESSION": "1", "COLUMNS": columns, **env}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
        with pytest.raises(SystemExit):
            main([flag])
        return capsys.readouterr().out

    plain, coloured = shown(terminal=False), shown()
    assert "\033" not in plain
    assert re.sub(r"\033\[[\d;]*m", "", coloured) == plain          # the same text in the same columns
    for part, colour in (("film:", "1;35"), ("examples:", "1;35"), ("--film", "1;36"), ("-f", "1;36"), ("FILM", "32"),
                         ("--no-contact-sheet", "1;36"), ("SCANS", "32"), ("(default: 1)", "2")):
        assert f"\033[{colour}m{part}\033[0m" in coloured, part
    assert shown(NO_COLOR="1") == plain and shown(TERM="dumb") == plain
    assert shown(terminal=False, FORCE_COLOR="1") == coloured
    assert "\033" not in shown("--version")


def test_cli_reads_roll_json_and_writes_outputs(tmp_path):
    folder = tmp_path / "roll"
    _write_roll(folder)
    (folder / "roll.json").write_text(json.dumps({"film": "gold200", "sharpness": "soft"}))
    assert main([str(folder), "--jpeg", "-c", "high"]) == 0
    out = folder / "positives"
    assert len(list(out.glob("*.tiff"))) == 3
    assert len(list(out.glob("*_0?.jpg"))) == 3
    log = json.loads((out / "negconv_log.json").read_text())
    assert log["settings"]["film"] == "gold200"        # from roll.json
    assert log["settings"]["contrast"] == "high"       # CLI flag wins
    assert log["settings"]["sharpness"] == "soft"


@pytest.mark.parametrize("stock, film", [(fs.COLOR_NEG, "gold200"), (fs.BW_NEG, "hp5")])
def test_quality_levels_go_from_small_to_lossless(tmp_path, monkeypatch, stock, film):
    from PIL import Image

    monkeypatch.setitem(io.QUALITY, "low", io.JpegLevel(io.QUALITY["low"].quality, 300))   # test scans are small
    folder = tmp_path / "roll"
    _write_roll(folder, stock=stock)
    (folder / "roll.json").write_text(json.dumps({"film": film, "quality": "medium"}))
    exact, real = [], io.save_picture
    monkeypatch.setattr(io, "save_picture", lambda d, stem, img, *a: exact.append(img) or real(d, stem, img, *a))

    sizes, errors = [], []
    for level, flags in (("low", ["-q", "low"]), ("medium", []), ("high", ["--quality", "high", "--jpeg"]),
                         ("lossless", ["-q", "lossless"])):
        out = tmp_path / level
        assert main([str(folder), *flags, "-o", str(out)]) == 0
        ext = "tiff" if level == "lossless" else "jpg"
        files = sorted(p.name for p in out.glob("*_0?.*"))
        assert files == [f"{film_slug(load_profiles()[film].name)}_31012027_{i:02d}.{ext}" for i in (1, 2, 3)]
        log = json.loads((out / "negconv_log.json").read_text())
        assert log["settings"]["quality"] == level and [f for r in log["reports"] for f in r["files"]] == files
        sizes.append(sum((out / f).stat().st_size for f in files))
        picture = exact[-3]                                            # frame 1 as the pipeline computed it
        if level == "lossless":
            got = tifffile.imread(out / files[0])
            assert np.array_equal(got, np.round(np.clip(picture, 0, 1) * 65535).astype(np.uint16))   # every value kept
            assert sizes[-1] < 3 * got.nbytes                          # and still smaller than uncompressed
            continue
        with Image.open(out / files[0]) as im:
            got = np.asarray(im).astype(np.float32) / 255
        if level == "low":
            assert max(got.shape[:2]) == 300
            assert abs(got.shape[1] / got.shape[0] - picture.shape[1] / picture.shape[0]) < 0.01
        else:
            assert got.shape == picture.shape
            errors.append(np.abs(got - picture).mean())
    assert sizes == sorted(sizes)
    assert errors[1] < errors[0] < 0.02


def test_changing_quality_in_the_same_folder(tmp_path, capsys):
    """Old pictures stay, the user is told, and the contact sheet is remade from the new ones."""
    folder, out = tmp_path / "roll", tmp_path / "roll" / "positives"
    _write_roll(folder)
    assert main([str(folder)]) == 0
    assert "earlier run" not in capsys.readouterr().out
    assert main([str(folder), "-q", "high", "--exposure", "1"]) == 0
    assert "3 picture(s) from an earlier run" in capsys.readouterr().out
    assert len(list(out.glob("*.tiff"))) == 3
    sheets, real = [], contact.write_contact_sheet
    with pytest.MonkeyPatch.context() as m:
        m.setattr(contact, "write_contact_sheet", lambda shots, *a: sheets.append(shots) or real(shots, *a))
        assert main([str(folder), "--turn", "01=180"]) == 0
    from PIL import Image
    with Image.open(_picture(out, 2, "jpg")) as im:
        new = contact.thumbnail(np.asarray(im).astype(np.float32) / 255)
    assert np.array_equal(sheets[0][1].picture, new)


def test_unknown_quality_in_roll_json_stops_before_any_work(tmp_path, capsys):
    folder = tmp_path / "roll"
    _write_roll(folder)
    (folder / "roll.json").write_text(json.dumps({"quality": "best"}))
    assert main([str(folder)]) == 1
    assert "unknown quality 'best': expected low, medium, high, lossless" in capsys.readouterr().err
    assert not (folder / "positives").exists()


def test_cli_out_option_writes_to_chosen_folder(tmp_path):
    folder = tmp_path / "roll"
    _write_roll(folder)
    out = tmp_path / "elsewhere" / "nested"
    assert main([str(folder), "--film", "gold200", "-o", str(out)]) == 0
    assert len(list(out.glob("*.tiff"))) == 3
    assert (out / "negconv_log.json").is_file()
    assert not (folder / "positives").exists()
