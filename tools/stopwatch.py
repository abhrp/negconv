"""Where does the time go, and are the pixels still the same?

    python tools/stopwatch.py SCAN.RAF                           time every stage
    python tools/stopwatch.py SCAN.RAF --save /tmp/before.npy    keep the picture, then change the code
    python tools/stopwatch.py SCAN.RAF --compare /tmp/before.npy

Converts one scan in memory and writes no picture. A change that should only
make things faster must leave every pixel the same; compare with the same scan
and film. The saved picture takes 100 to 300 MB for a 26 megapixel scan.

Indented stages are part of the one above them. A stage can also run inside\nanother one (to_density in print_colour): then both include its time. Times are the fastest of
several runs, which is the least disturbed by whatever else the computer does.
For a whole roll, decoding runs in the background on several cores, so a faster
stage does not save its full time there: also time the real command.

B&W negatives are timed with clipped channels left out, as for rolls scanned
with auto exposure; that is the slower of the two ways.
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from negconv import analysis as an  # noqa: E402
from negconv import io, tone  # noqa: E402
from negconv import pipeline as pl  # noqa: E402
from negconv.profiles import find_profile, load_profiles, resolve  # noqa: E402

# Module, function, level. Functions you remove or rename are skipped; add your own here.
STAGES = [
    (an, "to_density", 0),
    (an, "mono_density", 0),
    (pl, "channel_alignment", 0),
    (pl, "align", 0),
    (pl, "exposure_stats", 0),
    (pl, "print_colour", 0),
    (io, "exact_codes", 0),
    (io, "look_up", 0),
    (tone, "paper", 0),
    (tone, "s_curve", 1),
    (tone, "encode_srgb", 1),
    (pl, "_look", 0),
    (tone, "saturate", 1),
    (tone, "detail", 1),
]


OUTSIDE = "(outermost stages)"   # time in stages not called by another stage, so nothing counts twice


@contextmanager
def timed_stages():
    """While active, every call of a stage adds its time to the dict this gives."""
    spent: dict[str, float] = {}
    originals = [(module, name, getattr(module, name)) for module, name, _ in STAGES if hasattr(module, name)]
    depth = [0]

    def timed(name, function):
        def call(*args, **kwargs):
            start = time.perf_counter()
            depth[0] += 1
            try:
                return function(*args, **kwargs)
            finally:
                depth[0] -= 1
                took = time.perf_counter() - start
                spent[name] = spent.get(name, 0.0) + took
                if not depth[0]:
                    spent[OUTSIDE] = spent.get(OUTSIDE, 0.0) + took
        return call

    for module, name, function in originals:
        setattr(module, name, timed(name, function))
    try:
        yield spent
    finally:
        for module, name, function in originals:
            setattr(module, name, function)


def converter(img: np.ndarray, film: str):
    """A function that converts the scan, with everything measured on this one frame."""
    rendering = resolve(find_profile(load_profiles(), film))
    if rendering.positive:
        box = an.find_frame_positive(img).box
        tuning = pl.Tuning()
        px = an.box_pixels(-np.log10(np.maximum(img, 1e-5)), box)
        clipped = an.box_pixels(an.clipped_mask(img), box)
        whites, rng = pl.slide_levels([px], [clipped], rendering.film_class == "color", False, rendering, tuning)
        return lambda: pl.render_positive(img, whites[0], box, rendering, rng, tuning)[0]
    base = an.estimate_base(img).rgb
    box = an.find_frame(img, base).box
    return lambda: pl.render(img, base, box, rendering, skip_clipped=rendering.film_class == "bw")[0]


def measure(convert, runs: int) -> tuple[np.ndarray, float, dict[str, float]]:
    """(picture, total seconds, seconds per stage) of the fastest run."""
    best = None
    for _ in range(runs):
        with timed_stages() as spent:
            start = time.perf_counter()
            picture = convert()
            total = time.perf_counter() - start
        if best is None or total < best[0]:
            best = total, dict(spent)
    return picture, *best


def difference(now: np.ndarray, before: np.ndarray) -> str:
    if now.shape != before.shape:
        return f"DIFFERENT SIZE: {now.shape}, was {before.shape}"
    if np.array_equal(now, before):
        return "same pixels, bit for bit"
    # what counts is the 16-bit file
    a, b = (np.round(p * 65535.0).astype(np.int64) for p in (now, before))
    steps = np.abs(a - b)
    if not steps.any():
        return "same pixels in a 16-bit file (tiny rounding differences before that)"
    return (f"DIFFERENT: {100.0 * (steps > 0).mean():.2f} % of the values, "
            f"by {steps.mean():.2f} on average and {steps.max()} at most, of 65535")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan", type=Path, help="one RAW or TIFF scan")
    ap.add_argument("--film", default="generic-color", help="film profile (default: %(default)s)")
    ap.add_argument("--runs", type=int, default=5, help="how often to convert (default: %(default)s)")
    ap.add_argument("--save", type=Path, metavar="FILE.npy", help="keep the finished picture to compare with later")
    ap.add_argument("--compare", type=Path, metavar="FILE.npy", help="check the pixels against a saved picture")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be at least 1")
    if not args.scan.is_file():
        ap.error(f"no such scan: {args.scan}")
    if args.save and args.save.suffix != ".npy":
        ap.error("--save needs a file name that ends in .npy")
    if args.compare and not args.compare.is_file():
        ap.error(f"no such file: {args.compare}")
    try:
        find_profile(load_profiles(), args.film)
    except KeyError as e:
        ap.error(e.args[0])

    start = time.perf_counter()
    img = io.load_linear(args.scan)
    print(f"{args.scan.name}, {img.shape[1]} x {img.shape[0]}, as {args.film}")
    print(f"{'load the scan':24}{time.perf_counter() - start:8.3f} s")
    picture, total, spent = measure(converter(img, args.film), args.runs)
    print(f"{'convert':24}{total:8.3f} s   fastest of {args.runs}")
    for _, name, level in STAGES:
        if name in spent:
            print(f"{'  ' * (level + 1) + name:24}{spent[name]:8.3f} s{100 * spent[name] / total:5.0f} %")
    rest = total - spent.get(OUTSIDE, 0.0)
    print(f"{'  everything else':24}{rest:8.3f} s{100 * rest / total:5.0f} %")

    if args.compare:
        print("compared with", args.compare.name + ":", difference(picture, np.load(args.compare)))
    if args.save:
        np.save(args.save, picture)
        print("saved", args.save)


if __name__ == "__main__":
    main()
