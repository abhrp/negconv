"""What finished files say about themselves: the colour profile, and film, roll and scan date as EXIF.

Only what the user set or what is known about the film goes in. The scanning camera's
own data (model, serial number, position) is left out, since it did not take the picture.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

# EXIF tag numbers
DOCUMENT_NAME, DESCRIPTION, MODEL, SOFTWARE, ARTIST = 269, 270, 272, 305, 315     # main directory
EXIF_VERSION, DIGITIZED, COLOR_SPACE, LENS_MODEL = 36864, 36868, 40961, 42036     # EXIF directory
EXIF_POINTER, ICC_PROFILE = 34665, 34675
ASCII, SHORT, LONG, UNDEFINED = 2, 3, 4, 7           # TIFF data types
MAIN_TEXTS = (DOCUMENT_NAME, DESCRIPTION, MODEL, SOFTWARE, ARTIST)
EXIF_TEXTS = {DIGITIZED: "DateTimeDigitized", LENS_MODEL: "LensModel"}

# sRGB as an ICC profile describes it: primaries adapted to D50
_D50 = (0.9642, 1.0, 0.8249)
_PRIMARIES = {"r": (0.43607, 0.22249, 0.01392), "g": (0.38515, 0.71687, 0.09708), "b": (0.14307, 0.06061, 0.71410)}


@dataclass
class Tags:
    """Texts for a finished file, by EXIF tag number."""
    main: dict[int, str] = field(default_factory=dict)
    exif: dict[int, str] = field(default_factory=dict)
    icc: bytes | None = None         # None = sRGB, or its grey version for greyscale pictures


def _clean(value) -> str:
    return " ".join(str(value or "").replace("\0", " ").split())


def stops(push: float) -> str:
    """'pushed 2 stops', 'pulled 1 stop', or nothing."""
    if not push:
        return ""
    return f"{'pushed' if push > 0 else 'pulled'} {abs(push):g} stop{'' if abs(push) == 1 else 's'}"


def picture_tags(film: str, push: float, roll: str, number: int, scanned: datetime | None, software: str,
                 camera: str | None = None, lens: str | None = None, developer: str | None = None,
                 credit: str | None = None) -> Tags:
    description = [film, stops(push), f"developed in {_clean(developer)}" if _clean(developer) else "", f"frame {number}"]
    main = {DOCUMENT_NAME: roll, DESCRIPTION: ", ".join(filter(None, description)), MODEL: camera,
            SOFTWARE: software, ARTIST: credit}
    exif = {DIGITIZED: f"{scanned:%Y:%m:%d %H:%M:%S}" if scanned else None, LENS_MODEL: lens}
    return Tags(*({k: _clean(v) for k, v in d.items() if _clean(v)} for d in (main, exif)))


# ----------------------------------------------------------------------------- colour profile

@lru_cache
def srgb_profile(grey: bool = False) -> bytes:
    """An ICC (version 2) profile for sRGB, or for greyscale with sRGB's tone curve."""
    def s15(*values: float) -> bytes:
        return struct.pack(f">{len(values)}i", *(round(v * 65536) for v in values))

    name = b"Grey, sRGB tone curve" if grey else b"sRGB"
    steps = [i / 1023 for i in range(1024)]
    curve = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in steps]
    trc = b"curv" + struct.pack(">II1024H", 0, 1024, *(round(v * 65535) for v in curve))
    blocks = {
        b"desc": b"desc" + struct.pack(">II", 0, len(name) + 1) + name + b"\0" + bytes(78),   # no Unicode or Mac name
        b"cprt": b"text" + bytes(4) + b"No copyright, use freely\0",
        b"wtpt": b"XYZ " + bytes(4) + s15(*_D50),
    }
    if grey:
        blocks[b"kTRC"] = trc
    else:
        for channel, xyz in _PRIMARIES.items():
            blocks[f"{channel}XYZ".encode()] = b"XYZ " + bytes(4) + s15(*xyz)
            blocks[f"{channel}TRC".encode()] = trc

    table, data, offsets = b"", b"", {}
    start = 128 + 4 + 12 * len(blocks)
    for key, block in blocks.items():
        if block not in offsets:                     # the three channels share one curve
            offsets[block] = start + len(data)
            data += block + bytes(-len(block) % 4)
        table += key + struct.pack(">II", offsets[block], len(block))
    header = (struct.pack(">I4sI4s4s4s6H4s", start + len(data), b"\0" * 4, 0x02100000, b"mntr",
                          b"GRAY" if grey else b"RGB ", b"XYZ ", 2026, 1, 1, 0, 0, 0, b"acsp")
              + bytes(28) + s15(*_D50))
    return header.ljust(128, b"\0") + struct.pack(">I", len(blocks)) + table + data


# ----------------------------------------------------------------------------- EXIF

def _directory(entries: list[tuple[int, int, bytes]], at: int) -> bytes:
    """A little-endian TIFF directory for file position `at`, from (tag, type, value), with the long values behind it."""
    values_at, table, values = at + 2 + 12 * len(entries) + 4, b"", b""
    for tag, kind, value in sorted(entries):
        count = len(value) // {SHORT: 2, LONG: 4}.get(kind, 1)
        if len(value) <= 4:
            table += struct.pack("<HHI4s", tag, kind, count, value)
        else:
            table += struct.pack("<HHII", tag, kind, count, values_at + len(values))
            values += value + bytes(len(value) % 2)
    return struct.pack("<H", len(entries)) + table + bytes(4) + values


def _texts(texts: dict[int, str]) -> list[tuple[int, int, bytes]]:
    return [(tag, ASCII, text.encode() + b"\0") for tag, text in texts.items()]


def _exif_directory(tags: Tags, at: int) -> bytes:
    return _directory([(EXIF_VERSION, UNDEFINED, b"0232"), (COLOR_SPACE, SHORT, struct.pack("<H", 1)),
                       *_texts(tags.exif)], at)


def jpeg_options(tags: Tags, grey: bool) -> dict:
    """Arguments for Pillow's save()."""
    exif = _exif_directory(tags, 8)
    main = _directory([*_texts(tags.main), (EXIF_POINTER, LONG, struct.pack("<I", 8))], 8 + len(exif))
    return {"exif": b"Exif\0\0" + struct.pack("<2sHI", b"II", 42, 8 + len(exif)) + exif + main,
            "icc_profile": tags.icc or srgb_profile(grey)}


def tiff_options(tags: Tags, grey: bool) -> dict:
    """Arguments for tifffile's imwrite(). add_tiff_exif() must follow."""
    extra = [(tag, "s", 0, text.encode() + b"\0", True) for tag, text in tags.main.items()
             if tag not in (DESCRIPTION, SOFTWARE)]
    return {"description": tags.main.get(DESCRIPTION, "").encode() or None, "metadata": None,
            "software": tags.main.get(SOFTWARE, "").encode() or False, "byteorder": "<",
            "iccprofile": tags.icc or srgb_profile(grey), "extratags": extra}


def add_tiff_exif(path: Path, tags: Tags) -> None:
    """Add the EXIF directory, which tifffile does not write.

    It goes to the end of the file, followed by a copy of the main directory that
    points to it. The picture itself is not touched.
    """
    with open(path, "r+b") as f:
        order, version, main_at = struct.unpack("<2sHI", f.read(8))
        if (order, version) != (b"II", 42):           # pictures over 4 GB use another layout; they go without EXIF
            return
        f.seek(main_at)
        n, = struct.unpack("<H", f.read(2))
        entries = [f.read(12) for _ in range(n)]      # their values stay where they are
        start = f.seek(0, 2)
        start += f.write(bytes(start % 2))            # directories start at an even position
        block = _exif_directory(tags, start)
        f.write(block)
        entries.append(struct.pack("<HHII", EXIF_POINTER, LONG, 1, start))
        entries.sort(key=lambda e: struct.unpack("<H", e[:2]))
        f.write(struct.pack("<H", len(entries)) + b"".join(entries) + bytes(4))
        f.seek(4)
        f.write(struct.pack("<I", start + len(block)))


def read_tiff_tags(path: Path) -> Tags:
    """What an earlier conversion wrote, to keep it when the file is written again."""
    import tifffile

    def text(value) -> str:
        return _clean(value.decode(errors="replace") if isinstance(value, bytes) else value)

    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        exif = tags.valueof(EXIF_POINTER)
        exif = exif if isinstance(exif, dict) else {}
        main = {tag: text(tags.valueof(tag)) for tag in MAIN_TEXTS}
        if main[DESCRIPTION].startswith('{"shape"'):  # tifffile's own note, in pictures from before version 0.3
            del main[DESCRIPTION], main[SOFTWARE]
        return Tags({k: v for k, v in main.items() if v},
                    {tag: text(exif[name]) for tag, name in EXIF_TEXTS.items() if exif.get(name)},
                    tags.valueof(ICC_PROFILE))
