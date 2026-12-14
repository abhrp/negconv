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
from .colours import ColourParser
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


EXAMPLES = """\
examples:
  negconv ~/scans/roll-042 -f portra400
  negconv ~/scans/roll-042 -f hp5 --push 2 --contrast high --auto-rotate --dust
  negconv ~/scans/roll-042 -f velvia50 --quality high -o ~/Pictures/roll-042
  negconv ~/scans/roll-042 --preview               a quick look first
  negconv ~/scans/roll-042 --turn 5146=90          fix the rotation of a finished picture

Settings for a roll can also be kept in a roll.json next to the scans, e.g.
  { "film": "hp5", "push": 2, "contrast": "high", "auto_rotate": true }
Options on the command line win over it.
"""


def build_parser() -> argparse.ArgumentParser:
    p = ColourParser(
        prog="negconv",
        usage="negconv SCANS [SCANS ...] [options]",
        description="Convert camera scans of film negatives and slides into finished pictures, one roll at a time.",
        epilog=EXAMPLES,
        formatter_class=lambda prog: argparse.RawDescriptionHelpFormatter(prog, max_help_position=30),
        add_help=False,
    )
    p.add_argument("inputs", nargs="*", metavar="SCANS", help="folder with the scans of one roll (RAW or TIFF), or single files")

    g = p.add_argument_group("film")
    g.add_argument("-f", "--film", help="film profile, e.g. portra400, hp5, velvia50; e6 for any slide film "
                                        "(default: colour or B&W negative, detected)")
    g.add_argument("-p", "--push", type=float, metavar="STOPS", help="pushed (2) or pulled (-1) by this many stops (default: 0)")
    g.add_argument("--list-films", action="store_true", help="list all film profiles and exit")

    g = p.add_argument_group("look")
    g.add_argument("-c", "--contrast", type=_contrast, help="low, normal, high or a number (default: normal)")
    g.add_argument("-s", "--sharpness", choices=["soft", "normal", "sharp"], metavar="LEVEL",
                   help="soft, normal or sharp (default: normal)")
    g.add_argument("--exposure", type=float, metavar="EV", help="brighter (0.5) or darker (-0.5) than automatic (default: 0)")
    g.add_argument("--saturation", type=float, metavar="FACTOR", help="more (1.2) or less (0.8) colour than the film profile (default: 1)")
    g.add_argument("--warmth", type=float, metavar="AMOUNT", help="-1 (cooler) to 1 (warmer) (default: 0)")
    g.add_argument("--frame-auto", type=float, metavar="AMOUNT",
                   help="0 = expose every frame like the roll's average, 1 = each on its own (default: 0.5)")
    g.add_argument("--balance", choices=["auto", "roll", "frame"], metavar="FROM",
                   help="colour balance from the whole roll or each frame: auto, roll or frame "
                        "(default: auto = roll, if it has 3 frames or more)")

    g = p.add_argument_group("rotation, dust and crop")
    g.add_argument("--auto-rotate", action=argparse.BooleanOptionalAction, default=None,
                   help="turn pictures upright with a pretrained model (downloads it on first use, 81 MB, "
                        "and again when a newer version is published)")
    g.add_argument("--turn", nargs="+", action="extend", metavar="FRAME=DEGREES",
                   help="turn finished pictures clockwise from how they look now, e.g. 5146=90 _28=270; "
                        "nothing is converted again, and later conversions keep it")
    g.add_argument("--dust", action=argparse.BooleanOptionalAction, default=None,
                   help="remove dust and hairs; look at dust_check.jpg afterwards")
    g.add_argument("--keep-dust", nargs="+", metavar="FRAME", help="frames that --dust leaves alone, e.g. 5130 _35")
    g.add_argument("--no-crop", dest="crop", action="store_false", default=None, help="keep the film border")

    g = p.add_argument_group("output")
    g.add_argument("-o", "--out", metavar="FOLDER", help="where the pictures go (default: 'positives' in the scan folder)")
    g.add_argument("-q", "--quality", choices=list(QUALITY), metavar="LEVEL",
                   help="low = small JPEG (long side 2048 pixels), medium or high = full-size JPEG, "
                        "lossless = 16-bit TIFF (default: lossless)")
    g.add_argument("--jpeg", action="store_true", help="also write JPEGs next to the lossless TIFFs")
    g.add_argument("--preview", action="store_true", help="half size, JPEG only: fast (ignores --quality)")
    g.add_argument("--contact-sheet", action=argparse.BooleanOptionalAction, default=None,
                   help="contact sheet of the finished pictures, a PDF for A5 paper (default: on)")
    g.add_argument("--title", metavar="TEXT", help="contact sheet heading (default: the scan folder's name)")
    g.add_argument("--credit", metavar="TEXT", help="photographer or studio, on the contact sheet and in the files")
    g.add_argument("--camera", metavar="TEXT", help="camera the pictures were taken with, e.g. 'Canon A-1'; "
                                                    "written into the files, like the next two")
    g.add_argument("--lens", metavar="TEXT", help="lens, e.g. 'FD 50mm f/1.4'")
    g.add_argument("--developer", metavar="TEXT", help="how the film was developed, e.g. 'D-76 1+1'")

    g = p.add_argument_group("scans")
    g.add_argument("--base-from", metavar="FILE", help="shot of blank developed film to read the base colour from")
    g.add_argument("--camera-wb", action="store_true", default=None,
                   help="use the white balance stored in the RAW instead of fixed daylight")
    g.add_argument("--tiff-gamma", choices=["linear", "srgb"], metavar="KIND",
                   help="how TIFF scans are encoded: linear or srgb (default: linear)")
    g.add_argument("--profiles", metavar="FILE", help="JSON file with more film profiles")

    g = p.add_argument_group("about")
    g.add_argument("-h", "--help", action="help", help="show this help and exit")
    g.add_argument("-V", "--version", action="version", version=f"negconv {__version__}", help="show the version and exit")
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
        print("negconv --help shows all options and some examples.")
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
