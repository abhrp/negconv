"""Command line: negconv SCANS... [options]

Settings come from, in increasing priority:
  film profile defaults  <  roll.json in the scan folder  <  command-line flags
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

from . import __version__
from .dust import DustError
from .io import QUALITY, scans_in
from .orient import OrientationError
from .pipeline import Settings, Tuning, convert_roll
from .profiles import load_profiles
from .progress import ProgressBar
from .turns import ROLL_FILE, turn_pictures


def _contrast(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="negconv",
        description="Convert camera scans of film negatives into finished positives.",
    )
    p.add_argument("inputs", nargs="*", help="scan files and/or folders (one roll per run)")
    p.add_argument("-o", "--out", help="output folder (default: <first input folder>/positives)")
    p.add_argument("-f", "--film", help="film profile, e.g. portra400, hp5, velvia50 (slides: -f e6 for generic; default: auto colour/B&W negative)")
    p.add_argument("-p", "--push", type=float, help="stops pushed (+) or pulled (-), e.g. 1 or -1")
    p.add_argument("-c", "--contrast", type=_contrast, help="low | normal | high | a number (paper k)")
    p.add_argument("-s", "--sharpness", choices=["soft", "normal", "sharp"])
    p.add_argument("--saturation", type=float, help="multiplier, 1.0 = profile default")
    p.add_argument("--exposure", type=float, help="EV brighter (+) or darker (-) than auto")
    p.add_argument("--warmth", type=float, help="-1 (cooler) .. +1 (warmer)")
    p.add_argument("--balance", choices=["auto", "roll", "frame"],
                   help="colour balance from the whole roll or each frame (auto: roll if >= 3 frames)")
    p.add_argument("--no-crop", dest="crop", action="store_false", default=None,
                   help="keep the film border instead of cropping to the picture")
    p.add_argument("--auto-rotate", action=argparse.BooleanOptionalAction, default=None,
                   help="turn pictures upright with a pretrained model "
                        "(downloads it on first use, 81 MB, and again when a newer version is published)")
    p.add_argument("--turn", nargs="+", action="extend", metavar="FRAME=DEGREES",
                   help="turn finished pictures clockwise from how they look now, e.g. --turn 5146=90 5156=270 "
                        "(after converting, takes seconds; kept in roll.json for later conversions)")
    p.add_argument("--dust", action=argparse.BooleanOptionalAction, default=None,
                   help="remove dust and hairs; look at dust_check.jpg afterwards")
    p.add_argument("--keep-dust", nargs="+", metavar="FRAME",
                   help="frames that --dust leaves alone, e.g. --keep-dust 5130 5153")
    p.add_argument("--base-from", help="shot of blank developed film to read the base colour from")
    p.add_argument("--camera-wb", action="store_true", default=None,
                   help="use the white balance stored in the RAW instead of fixed daylight")
    p.add_argument("--tiff-gamma", choices=["linear", "srgb"], help="how TIFF inputs are encoded")
    p.add_argument("--frame-auto", type=float,
                   help="0 = print every frame like the roll average, 1 = auto-expose each frame "
                        "on its own (default 0.5)")
    p.add_argument("-q", "--quality", choices=list(QUALITY),
                   help="finished files: low = small JPEG (long side 2048 pixels); medium, high = full-size JPEG; "
                        "lossless = 16-bit TIFF (default)")
    p.add_argument("--profiles", help="extra profiles JSON to merge in")
    p.add_argument("--contact-sheet", action=argparse.BooleanOptionalAction, default=None,
                   help="contact sheet of the finished pictures, a PDF for A5 paper (default: on)")
    p.add_argument("--title", help="contact sheet heading (default: the scan folder's name)")
    p.add_argument("--credit", help="contact sheet, top right: photographer or studio")
    p.add_argument("--preview", action="store_true", help="half size, JPEG only (fast; ignores --quality)")
    p.add_argument("--jpeg", action="store_true", help="also write JPEGs next to the lossless TIFFs")
    p.add_argument("--list-films", action="store_true", help="list film profiles and exit")
    p.add_argument("--version", action="version", version=f"negconv {__version__}")
    return p


def collect_inputs(inputs: list[str]) -> tuple[list[Path], dict]:
    """Expand folders into scan files and read roll.json if one is present."""
    files: list[Path] = []
    roll: dict = {}
    for item in inputs:
        path = Path(item).expanduser()
        if path.is_dir():
            files += scans_in(path)
            if (path / ROLL_FILE).is_file():
                roll.update(json.loads((path / ROLL_FILE).read_text()))
        elif path.is_file():
            files.append(path)
            if not roll and (path.parent / ROLL_FILE).is_file():
                roll.update(json.loads((path.parent / ROLL_FILE).read_text()))
        else:
            raise FileNotFoundError(item)
    return files, roll


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_films:
        for key, prof in load_profiles(args.profiles).items():
            kind = prof.film_class + (" slide" if prof.positive else "")
            print(f"{key:15s} {kind:11s}  {prof.name}" + (f"  - {prof.notes}" if prof.notes else ""))
        return 0
    if not args.inputs:
        build_parser().print_usage()
        return 2

    files, roll = collect_inputs(args.inputs)
    if not files:
        print("No supported scans found.", file=sys.stderr)
        return 1

    out = Path(args.out).expanduser() if args.out else files[0].parent / "positives"
    if args.turn:
        try:
            turn_pictures(files, out, args.turn)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0

    known = {f.name for f in fields(Settings)}
    unknown = set(roll) - known
    if unknown:
        print(f"warning: ignoring unknown roll.json keys: {sorted(unknown)}", file=sys.stderr)
    values = {k: v for k, v in roll.items() if k in known}
    for k in known:
        cli_value = getattr(args, k, None)
        if cli_value is not None:
            values[k] = cli_value
    if args.profiles:
        values["profiles_file"] = args.profiles
    settings = Settings(**values)

    print(f"negconv: {len(files)} scan(s) -> {out}")
    try:
        convert_roll(files, out, settings, Tuning(), preview=args.preview, jpeg=args.jpeg,
                     progress=ProgressBar)
    except (OrientationError, DustError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
