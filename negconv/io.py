"""Image loading and saving.

Everything inside the pipeline is float32, linear, HxWx3, with 1.0 = sensor clip.
"""
from __future__ import annotations

import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np

from .tags import Tags, add_tiff_exif, jpeg_options, tiff_options

RAW_EXTS = {
    ".dng", ".arw", ".cr2", ".cr3", ".nef", ".nrw", ".raf", ".orf",
    ".rw2", ".pef", ".srw", ".3fr", ".iiq", ".erf", ".kdc", ".x3f",
}
TIFF_EXTS = {".tif", ".tiff"}
SUPPORTED_EXTS = RAW_EXTS | TIFF_EXTS


@dataclass(frozen=True)
class JpegLevel:
    quality: int
    max_side: int | None = None  # shrink the picture to this many pixels on its long side


QUALITY: dict[str, JpegLevel | None] = {
    "low": JpegLevel(80, 2048),  # to send or post
    "medium": JpegLevel(85),
    "high": JpegLevel(95),       # 8 bit, loss not visible
    "lossless": None,            # 16-bit TIFF
}


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTS


def scans_in(folder: Path) -> list[Path]:
    """The scans in a folder, in the order of the roll."""
    return sorted(f for f in folder.iterdir() if f.is_file() and is_supported(f))


CODES = 65536   # 16-bit scans: every value a scan can hold is code / 65535


def to_codes(img: np.ndarray) -> np.ndarray:
    """A linear scan (H, W, C) as the nearest 16-bit codes (uint16): below 0 becomes 0, above 1 65535."""
    import cv2

    # one pass with rounding and limits (NumPy needs four); flattened to one
    # channel because OpenCV would multiply only the first channel by a plain number
    flat = np.ascontiguousarray(img, dtype=np.float32).reshape(img.shape[0], -1)
    return cv2.multiply(flat, 65535.0, dtype=cv2.CV_16U).reshape(img.shape)


def exact_codes(img: np.ndarray) -> np.ndarray | None:
    """The scan as 16-bit codes, if every value is exactly code / 65535 as load_linear makes it; else None.

    True for RAWs and 8- or 16-bit TIFFs. Not for float TIFFs, nor where --dust
    filled a spot: a fill lies between codes and can be above 1.0, which
    matters when the film base is brighter than the sensor's limit.
    """
    import cv2

    codes = to_codes(img)
    flat = codes.reshape(codes.shape[0], -1)
    back = cv2.divide(flat, 65535.0, dtype=cv2.CV_32F)  # if OpenCV rounds differently: None, never wrong
    differ = cv2.compare(back, np.ascontiguousarray(img, dtype=np.float32).reshape(flat.shape), cv2.CMP_NE)
    return None if cv2.countNonZero(differ) else codes


def all_codes(channels: int = 3) -> np.ndarray:
    """Every value a 16-bit scan can hold, as linear floats shaped like a picture: (CODES, 1, channels)."""
    ramp = np.arange(CODES, dtype=np.float32) / 65535.0
    return np.repeat(ramp[:, None, None], channels, axis=2)


def look_up(codes: np.ndarray, table: np.ndarray) -> np.ndarray:
    """table[code] for every pixel, per channel: codes (H, W, 3) uint16, table (CODES, 1, 3) -> (H, W, 3) float32."""
    import cv2

    lut = np.ascontiguousarray(table, dtype=np.float32).reshape(1, CODES, -1)
    try:
        return cv2.LUT(codes, lut)
    except cv2.error:   # OpenCV before 5 only looks up 8-bit pictures
        out = np.empty(codes.shape, dtype=np.float32)
        for c in range(codes.shape[-1]):
            out[..., c] = lut[0, :, c][codes[..., c]]
        return out


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def load_linear(
    path: str | Path,
    half_size: bool = False,
    camera_wb: bool = False,
    tiff_gamma: str = "linear",
) -> np.ndarray:
    """Load a scan as linear camera RGB.

    RAW files are demosaiced by LibRaw (via rawpy) with:
      * no gamma, no auto-brightening  -> values stay proportional to light
      * camera-native colour space     -> no colour matrix before the inversion
      * white = the sensor's limit     -> one scale for every scan. LibRaw would otherwise
        stretch scans whose brightest spot is a little below it, each by another amount
      * fixed daylight white balance   -> identical for every frame of a roll
        (pass camera_wb=True to use the WB stored in the file instead)
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext in RAW_EXTS:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                output_color=rawpy.ColorSpace.raw,
                gamma=(1, 1),
                no_auto_bright=True,
                adjust_maximum_thr=0.0,
                output_bps=16,
                use_camera_wb=camera_wb,
                use_auto_wb=False,
                half_size=half_size,
            )
        return rgb.astype(np.float32) / 65535.0

    if ext in TIFF_EXTS:
        import tifffile

        arr = tifffile.imread(str(path))
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)  # planar -> interleaved
        if arr.dtype == np.uint16:
            img = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.uint8:
            img = arr.astype(np.float32) / 255.0
        else:
            img = arr.astype(np.float32)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        img = img[..., :3]
        if tiff_gamma == "srgb":
            img = _srgb_to_linear(np.clip(img, 0, 1))
        if half_size:
            img = img[::2, ::2]
        return np.ascontiguousarray(img)

    raise ValueError(f"Unsupported file type: {path.name}")


def decoders() -> int:
    """How many scans to decode at the same time. Each needs a processor core and up to 1 GB of memory.

    The conversion itself needs several GB, so small computers get fewer. More
    than four is no faster: then the conversion can't keep up.
    """
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):    # Windows
        memory = 8 * 1024**3
    return max(1, min(4, (os.cpu_count() or 2) - 1, memory // (5 * 1024**3)))


def load_ahead(load: Callable[[Path], np.ndarray], paths: Iterable[Path]) -> Iterator[np.ndarray]:
    """load(path) for every path, in order, with the next scans decoded in the background.

    Demosaicing takes far longer than everything else and LibRaw does it on one
    core, but it lets other threads work meanwhile. Never more than decoders()
    scans are being decoded or waiting, so memory use does not grow with the roll.
    """
    paths, n = iter(paths), decoders()
    with ThreadPoolExecutor(n) as pool:
        waiting = deque(pool.submit(load, p) for p in islice(paths, n))
        while waiting:
            scan = waiting.popleft().result()
            waiting.extend(pool.submit(load, p) for p in islice(paths, 1))
            yield scan
            del scan


def read_exposure(path: str | Path) -> float | None:
    """How much light the camera let in for this scan (seconds x ISO / 100 / f-number^2), or None.

    Only ratios between scans of one roll mean anything. Adapted lenses report no
    aperture; it is then left out, which is right as long as it was not changed.
    """
    if Path(path).suffix.lower() not in RAW_EXTS:
        return None
    import rawpy

    with rawpy.imread(str(path)) as raw:
        other = getattr(raw, "other", None)  # rawpy >= 0.27
    if other is None or not other.shutter_speed or other.shutter_speed <= 0:
        return None
    iso = other.iso_speed if other.iso_speed and other.iso_speed > 0 else 100.0
    f_number = other.aperture if other.aperture and other.aperture > 0 else 1.0
    return float(other.shutter_speed * iso / 100.0 / f_number**2)


def read_date(path: str | Path) -> datetime | None:
    """When this scan was taken, by the camera's clock. None if the file does not say."""
    if Path(path).suffix.lower() in RAW_EXTS:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            date = getattr(getattr(raw, "other", None), "timestamp", None)
    else:
        import tifffile

        with tifffile.TiffFile(str(path)) as tif:
            tags = tif.pages[0].tags
            exif = tags.valueof("ExifTag")
            text = (exif.get("DateTimeOriginal") if isinstance(exif, dict) else None) or tags.valueof("DateTime")
        try:
            date = datetime.strptime(str(text).strip("\0 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:
            date = None
    return date if date and date.year > 1990 else None  # cameras without a set clock say 1970 or 1980


def save_tiff16(path: str | Path, img: np.ndarray, tags: Tags | None = None) -> None:
    """Write a 16-bit TIFF (RGB or greyscale), values already display-encoded.

    ZIP compression with a predictor is lossless: the same pixels in a smaller file.
    """
    import tifffile

    arr = np.round(np.clip(img, 0.0, 1.0) * 65535.0).astype(np.uint16)
    grey, tags = arr.ndim == 2, tags or Tags()
    tifffile.imwrite(str(path), arr, photometric="minisblack" if grey else "rgb", compression="zlib", predictor=True,
                     **tiff_options(tags, grey))
    add_tiff_exif(Path(path), tags)


def save_jpeg(path: str | Path, img: np.ndarray, quality: int = 92, tags: Tags | dict | None = None) -> None:
    """`tags` can also be Pillow's own options, to keep what a JPEG contained."""
    from PIL import Image

    arr = np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    options = tags if isinstance(tags, dict) else jpeg_options(tags or Tags(), arr.ndim == 2)
    Image.fromarray(arr).save(str(path), quality=quality, subsampling=0, **options)


def save_picture(out_dir: Path, name: str, img: np.ndarray, quality: str, tags: Tags | None = None) -> Path:
    """Write a finished picture as <name>.tiff or .jpg, depending on the quality level."""
    level = QUALITY[quality]
    if level is None:
        path = out_dir / f"{name}.tiff"
        save_tiff16(path, img, tags)
        return path
    path = out_dir / f"{name}.jpg"
    h, w = img.shape[:2]
    if level.max_side and max(h, w) > level.max_side:
        import cv2

        s = level.max_side / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    save_jpeg(path, img, level.quality, tags)
    return path
