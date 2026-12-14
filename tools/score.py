"""How close is a conversion to the original scene? python tools/score.py [--patches] [--crosstalk]

Photographs a ColorChecker on simulated colour negative film (tests/filmsim.py),
as part of a small roll, converts the roll and compares the 24 patches with the
real chart. The result is a colour distance, Delta E (CIE 1976, in Lab):
about 2 is barely visible, 10 is obvious. Lower is better.

  all      colour and brightness together
  colour   hue and saturation only
  chroma   saturation compared with the chart: 1.00 = the same, below 1 = duller

Part of the brightness error is intended: the film profile and the paper curve
give a print its look. And the simulator is simpler than real film, so also
judge every change on real scans.

--crosstalk makes the film more real: every dye also absorbs some of the light
meant for the other two. The amounts are invented, not measured on any film.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import filmsim as fs  # noqa: E402
from negconv import pipeline as pl  # noqa: E402
from negconv.profiles import find_profile, load_profiles  # noqa: E402

SIZE = (600, 900)     # height and width of a simulated picture
MARGIN = 5            # pixels left out at the edge of a patch

# Rows: what the scan's red, green and blue channel see of the cyan, magenta and
# yellow dye. Every row adds up to 1, so greys stay as they are.
CROSSTALK = np.array([[0.85, 0.12, 0.03],
                      [0.10, 0.80, 0.10],
                      [0.03, 0.17, 0.80]], dtype=np.float32)


def write_roll(folder: Path, crosstalk: bool = False):
    """A chart and four other pictures as scans. Returns where the chart's frame and patches are."""
    from skimage import data

    base = fs.film_base(fs.COLOR_NEG)
    for i, photo in enumerate((data.coffee(), data.chelsea(), data.rocket(), None)):
        scene, boxes = fs.scene_from_photo(photo, *SIZE, checker=(i == 0))
        density = fs.expose(scene, fs.COLOR_NEG)
        if crosstalk:
            density = base + (density - base) @ CROSSTALK.T
        scan, frame, _ = fs.scan(density, base, rng=np.random.default_rng(i))
        fs.write_scan(folder / f"frame{i + 1:02d}.tif", scan)
        if i == 0:
            chart = frame, boxes
    return chart


def patches(picture: np.ndarray, frame, boxes) -> np.ndarray:
    """Average colour of each patch, (24, 3)."""
    top, _, left, _ = frame
    return np.array([picture[top + y0 + MARGIN:top + y1 - MARGIN, left + x0 + MARGIN:left + x1 - MARGIN].mean((0, 1))
                     for y0, y1, x0, x1 in boxes], dtype=np.float32)


def lab(srgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.asarray(srgb, np.float32)[None], cv2.COLOR_RGB2Lab)[0]


def score(film: str = "generic-color", crosstalk: bool = False, **settings) -> dict:
    """Convert the simulated roll and compare the chart. `settings` go to pipeline.Settings."""
    with tempfile.TemporaryDirectory() as tmp:
        roll = Path(tmp) / "roll"
        roll.mkdir()
        frame, boxes = write_roll(roll, crosstalk)
        pl.convert_roll(sorted(roll.glob("*.tif")), Path(tmp) / "out",
                        pl.Settings(film=film, crop=False, contact_sheet=False, **settings), log=lambda s: None)
        (picture,) = (Path(tmp) / "out").glob("*_01.tiff")
        got = patches(tifffile.imread(picture) / 65535.0, frame, boxes)
    want = fs.CHECKER_SRGB
    a, b = lab(got), lab(want)
    coloured = [i for i in range(len(want)) if i not in fs.GRAY_PATCHES]
    saturation = [np.hypot(x[coloured, 1], x[coloured, 2]).mean() for x in (a, b)]
    return {
        "got": got, "want": want, "got_lab": a, "want_lab": b,
        "each": np.linalg.norm(a - b, axis=1),
        "all": float(np.linalg.norm(a - b, axis=1).mean()),
        "colour": float(np.hypot(*(a - b)[:, 1:].T).mean()),
        "chroma": float(saturation[0] / saturation[1]),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--film", default="generic-color", help="colour negative profile to convert with (default: %(default)s)")
    ap.add_argument("--crosstalk", action="store_true", help="simulate dyes that also absorb each other's light")
    ap.add_argument("--patches", action="store_true", help="list every patch")
    args = ap.parse_args(argv)
    try:
        profile = find_profile(load_profiles(), args.film)
    except KeyError as e:
        ap.error(e.args[0])
    if profile.film_class != "color" or profile.positive:
        ap.error(f"the simulated chart is on colour negative film; {profile.name} is not")

    r = score(args.film, args.crosstalk)
    print(f"Delta E   all {r['all']:.2f}   colour {r['colour']:.2f}   worst patch {r['each'].max():.2f}"
          f"   chroma {r['chroma']:.2f}")
    greys = fs.GRAY_PATCHES
    print("greys, lightness 0-100, white to black")
    for name, values in (("chart", r["want_lab"]), ("picture", r["got_lab"])):
        print(f"  {name:8}" + "".join(f"{v:6.1f}" for v in values[greys, 0]))
    if args.patches:
        print("patch   chart RGB        picture RGB      Delta E")
        for i, (want, got, e) in enumerate(zip(r["want"], r["got"], r["each"]), 1):
            rgb = ["".join(f"{v:5.0f}" for v in c * 255) for c in (want, got)]
            print(f"{i:5}{rgb[0]}  {rgb[1]}{e:11.2f}")


if __name__ == "__main__":
    main()
