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
from negconv import pipeline as pl  # noqa: E402
from negconv.cli import main  # noqa: E402
from negconv.profiles import find_profile, load_profiles, resolve  # noqa: E402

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
    t, b, l, r = an.detect_frame(d)
    h, w = img.shape[:2]
    true = (fbox[0] / h, fbox[1] / h, fbox[2] / w, fbox[3] / w)
    # inside the true frame, and not more than 3 % short on any side
    assert true[0] <= t <= true[0] + 0.03
    assert true[1] - 0.03 <= b <= true[1]
    assert true[2] <= l <= true[2] + 0.03
    assert true[3] - 0.03 <= r <= true[3]


# ----------------------------------------------------------------------------- tone

def test_greys_come_out_neutral_and_in_order(tmp_path):
    fbox, boxes = _write_roll(tmp_path / "roll")
    pl.convert_roll(sorted((tmp_path / "roll").glob("*.tif")), tmp_path / "out",
                    pl.Settings(film="generic-color", crop=False), log=lambda s: None)
    out = tifffile.imread(tmp_path / "out" / "frame01_pos.tif") / 65535.0
    greys = _patch_means(out, fbox, boxes, fs.GRAY_PATCHES)
    spread = greys.max(axis=1) - greys.min(axis=1)
    # white..dark grey: at most a faint cast. Only 3 frames here; a full roll balances better.
    assert spread[:-1].max() < 0.05 and spread[:-1].mean() < 0.035, spread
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
        out = tifffile.imread(tmp_path / mode / "f9_blue_pos.tif") / 65535.0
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
        outs[name] = tifffile.imread(tmp_path / f"{name}_out" / "frame01_pos.tif") / 65535.0
    t, b, l, r = normal_fbox
    diff = np.abs(outs["normal"][t:b, l:r] - outs["pushed"][t:b, l:r]).mean()
    assert diff < 0.05, diff


def test_bw_roll_outputs_greyscale(tmp_path):
    _write_roll(tmp_path / "bw", stock=fs.BW_NEG)
    reports = pl.convert_roll(sorted((tmp_path / "bw").glob("*.tif")), tmp_path / "out",
                              pl.Settings(), log=lambda s: None)
    assert reports[0].film_class == "bw"
    out = tifffile.imread(tmp_path / "out" / "frame01_pos.tif")
    assert out.ndim == 2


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
        find_profile(profiles, "velvia50")


# ----------------------------------------------------------------------------- CLI

def test_cli_reads_roll_json_and_writes_outputs(tmp_path):
    folder = tmp_path / "roll"
    _write_roll(folder)
    (folder / "roll.json").write_text(json.dumps({"film": "gold200", "sharpness": "soft"}))
    assert main([str(folder), "--jpeg", "-c", "high"]) == 0
    out = folder / "positives"
    assert len(list(out.glob("*_pos.tif"))) == 3
    assert len(list(out.glob("*_pos.jpg"))) == 3
    log = json.loads((out / "negconv_log.json").read_text())
    assert log["settings"]["film"] == "gold200"        # from roll.json
    assert log["settings"]["contrast"] == "high"       # CLI flag wins
    assert log["settings"]["sharpness"] == "soft"
