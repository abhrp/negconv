"""Turn single finished pictures by hand, without converting the roll again.

The result is stored in roll.json next to the scans, so the next conversion
keeps it, with or without auto-rotate.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

from . import contact, io
from .naming import match_frame
from .orient import rotate
from .pipeline import LOG_FILE, sheet_heading
from .tags import Tags, jpeg_options, read_tiff_tags

ROLL_FILE = "roll.json"


def parse_turn(text: str) -> tuple[str, int]:
    """'5146=90' -> ('5146', 90). Degrees clockwise, in quarter turns."""
    name, _, degrees = text.rpartition("=")
    try:
        value = int(degrees)
    except ValueError:
        value = 1
    if not name or value % 90:
        raise ValueError(f"'{text}': expected FRAME=DEGREES with 90, 180 or 270 (clockwise), e.g. 5146=90")
    return name, value % 360


def _write(path: Path, save: Callable[[Path], None]) -> None:
    """Write next to the file and swap it in, so an interruption never leaves half a file."""
    tmp = path.with_name(f".{path.stem}.part{path.suffix}")
    try:
        save(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict) -> None:
    _write(path, lambda p: p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"))


def _read(path: Path) -> np.ndarray:
    if path.suffix != ".jpg":
        import tifffile

        return tifffile.imread(path).astype(np.float32) / 65535.0
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im).astype(np.float32) / 255.0


def _jpeg_data(path: Path) -> dict:
    """EXIF and colour profile of a JPEG, as Pillow's options for saving it again."""
    from PIL import Image

    with Image.open(path) as im:
        kept = {key: im.info[key] for key in ("exif", "icc_profile") if im.info.get(key)}
        return {**jpeg_options(Tags(), im.mode == "L"), **kept}


def turn_pictures(scans: list[Path], out_dir: Path, requests: list[str],
                  log: Callable[[str], None] = print) -> None:
    """Turn converted pictures clockwise from how they look now. Raises ValueError before changing anything."""
    log_path = out_dir / LOG_FILE
    if not log_path.is_file():
        raise ValueError(f"no converted pictures in {out_dir}; convert the roll first (or give its folder with -o)")
    data = json.loads(log_path.read_text(encoding="utf-8"))
    reports = {Path(r["file"]).stem: r for r in data["reports"]}
    folders = {p.stem: p.parent for p in scans}
    stems = list(reports)
    names = [Path((r.get("files") or [f"{stem}_pos.tif"])[0]).stem for stem, r in reports.items()]
    wanted: dict[str, int] = {}
    for text in requests:
        name, degrees = parse_turn(text)
        stem = stems[match_frame(name, stems, names)]
        if stem in wanted:
            raise ValueError(f"{stem} is given twice")
        wanted[stem] = degrees

    def files(stem: str) -> list[Path]:
        name = names[stems.index(stem)]
        return [p for p in (out_dir / (name + ext) for ext in (".tiff", ".tif", ".jpg")) if p.is_file()]

    for stem in wanted:
        if not files(stem):
            raise ValueError(f"{out_dir} has no converted picture of {stem}")
        if stem not in folders:
            raise ValueError(f"the scan of {stem} is not among the given files")

    for stem, degrees in wanted.items():
        for path in files(stem):
            picture = rotate(_read(path), degrees)
            if path.suffix != ".jpg":
                tags = read_tiff_tags(path)
                _write(path, lambda p: io.save_tiff16(p, picture, tags))
            else:                                                           # second save: keep the loss invisible
                data_kept = _jpeg_data(path)
                _write(path, lambda p: io.save_jpeg(p, picture, quality=97, tags=data_kept))
        rep = reports[stem]
        rep["rotation"] = (rep.get("rotation", 0) + degrees) % 360          # from the scan, like the conversion's
        rep["rotation_source"], rep["rotation_confidence"] = "hand", None
        rep["notes"] = [n for n in rep.get("notes", []) if "which way is up" not in n]
        _write_json(log_path, data)
        roll_path = folders[stem] / ROLL_FILE
        roll = json.loads(roll_path.read_text(encoding="utf-8")) if roll_path.is_file() else {}
        roll["turns"] = {**(roll.get("turns") or {}), stem: rep["rotation"]}
        _write_json(roll_path, roll)
        log(f"  turned {stem} {degrees}° clockwise (now {rep['rotation']}° from the scan, kept in {ROLL_FILE})")

    if data["settings"].get("contact_sheet", False):
        log("Applying finishing touches")
        def newest(stem: str) -> Path:      # files of the last conversion, not of an earlier one in another format
            return min(files(stem), key=lambda p: p.name not in reports[stem].get("files", []))

        shots = [contact.Shot(stem, contact.thumbnail(_read(newest(stem))), r.get("number"))
                 for stem, r in reports.items() if files(stem)]
        title, details, credit = sheet_heading(data["settings"], data["reports"][0]["film"], scans[0], len(shots))
        _write(out_dir / contact.SHEET_FILE, lambda p: contact.write_contact_sheet(shots, p, title, details, credit))
