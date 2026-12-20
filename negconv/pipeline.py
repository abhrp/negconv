"""The conversion itself: density -> aligned channels -> exposure -> paper -> look.

Stages (each one is a small, separately testable function, and maps 1:1 to
what a C++ port would need):

  1. density      D = -log10(scan / film_base)              removes orange mask
  2. alignment    A_c = (D_c - offset_c) / slope_c          removes colour cast & crossover
  3. neutralise   optional midtone cast removal (push crossover)
  4. normalise    x = (A - black) / range                   0 = scene black, 1 = scene white
  5. exposure     x ** g  (g puts the midtones where they belong)
  6. paper        log exposure -> print density -> light (contrast k, black depth)
  7. look         saturation, sharp / soft

For a roll, steps 2, 4 and 5 blend roll-wide numbers with per-frame ones, so
frames print consistently but a badly exposed frame still gets rescued.

Slide film (E-6, B&W reversal) is already a positive: see render_positive.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import __version__
from . import analysis as an
from . import contact, dust
from . import io
from . import orient
from . import tone
from .naming import RollNumbers, match_frame
from .progress import Progress
from .profiles import DEFAULT_PRINT_RANGE, Rendering, find_profile, load_profiles, resolve
from .tags import picture_tags, stops

LOG10_2 = 0.30103  # one stop in log10 units
SLIDE_MAX_RANGE = 3.0  # densest slide black reproduced (1000:1); beyond this is scan noise and flare
BW_MIX = np.array([0.25, 0.5, 0.25], dtype=np.float32)


@dataclass
class Tuning:
    align_frac: float = 0.5    # % darkest / brightest pixels assumed neutral black / white
    range_lo: float = 0.2      # black point percentile
    range_hi: float = 99.9     # white point percentile
    mid_output: float = 0.35   # sRGB value the median tone is printed at (auto exposure)
    saturation: float = 0.9    # per-channel paper curves add saturation; this offsets it
    frame_auto: float = 0.5    # 0 = print every frame like the roll average, 1 = fully per frame


@dataclass
class Alignment:
    slope: np.ndarray    # relative contrast of each channel vs green
    offset: np.ndarray   # density offset of each channel vs green
    source: str          # "frame" or "roll"


@dataclass
class ExposureStats:
    """Tonal statistics of one frame, in aligned density units."""
    lo: float
    hi: float
    med: float


@dataclass
class RollExposure:
    range: float         # typical density range of the roll
    mid: float           # typical (median - black) / range


@dataclass
class FrameReport:
    file: str                    # the scan
    number: int                  # in the roll, as in the finished picture's name
    film: str
    film_class: str
    positive: bool               # slide film (no inversion)
    base_rgb: list[float]
    base_method: str
    box: tuple[float, float, float, float]
    box_source: str              # "detected" or "roll" (snapped to the roll's frame)
    scan_clipped_pct: float      # % of the picture at sensor maximum in the scan
    alignment: str
    density_range: float
    midtone_gamma: float
    contrast_k: float
    scan_exposure: float | None = None   # camera exposure from the RAW (s x ISO/100 / f^2)
    rotation: int = 0            # degrees clockwise applied to the output (auto_rotate)
    rotation_confidence: float | None = None   # None = auto_rotate off, or turned by hand
    rotation_source: str | None = None         # "model", "roll" (unsure, follows the roll), "unsure", "hand"
    dust_spots: int | None = None        # dust and hairs removed; None = not done for this frame
    dust_pct: float | None = None        # % of the picture that was filled
    files: list[str] = field(default_factory=list)     # finished pictures written
    notes: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------------- stages

def neutral_points(px: np.ndarray, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Average colour of the darkest and the brightest `frac` % of pixels (by density).

    Deep shadows and the brightest highlights of most scenes are close to
    neutral, so these two points should come out grey. Taking whole pixels
    (rather than a separate percentile per channel) keeps a red jumper from
    defining the red channel's white point.
    """
    lum = px.mean(axis=1)
    lo_t, hi_t = np.percentile(lum, frac), np.percentile(lum, 100.0 - frac)
    return px[lum <= lo_t].mean(axis=0), px[lum >= hi_t].mean(axis=0)


def _alignment_from_points(lo: np.ndarray, hi: np.ndarray, source: str) -> Alignment:
    span = np.maximum(hi - lo, 1e-3)
    slope = span / span[1]
    offset = lo - slope * lo[1]
    return Alignment(slope.astype(np.float32), offset.astype(np.float32), source)


def channel_alignment(px: np.ndarray, tuning: Tuning) -> Alignment:
    """Per-channel slope/offset that make the frame's black and white points neutral.

    px: densities (N, 3) of a sample of the picture (an.box_pixels).
    """
    lo, hi = neutral_points(px, tuning.align_frac)
    return _alignment_from_points(lo, hi, "frame")


def align(d: np.ndarray, film_class: str, alignment: Alignment | None) -> np.ndarray:
    """Density (..., 3) -> aligned density: (..., 3) for colour, (..., 1) for B&W."""
    if film_class == "color":
        return (d - alignment.offset) / alignment.slope
    return (d @ BW_MIX)[..., None]


def exposure_stats(lum: np.ndarray, tuning: Tuning) -> ExposureStats:
    lo, med, hi = np.percentile(lum, [tuning.range_lo, 50.0, tuning.range_hi])
    return ExposureStats(float(lo), float(hi), float(med))


def plan_exposure(
    st: ExposureStats,
    roll: RollExposure | None,
    rendering: Rendering,
    tuning: Tuning,
) -> tuple[float, float, float]:
    """Black point, density range and midtone gamma for one frame.

    The black point is always the frame's own. Range and midtone placement are a
    geometric blend of 'what this frame wants' and 'what the roll typically
    needs', weighted by tuning.frame_auto. A snow scene therefore stays bright
    and a night scene stays dark, while a frame that is a stop off still gets
    pulled most of the way back.
    """
    s = float(np.clip(tuning.frame_auto, 0.0, 1.0))
    frame_rng = max(st.hi - st.lo, rendering.min_range)
    if roll is None:
        roll = RollExposure(frame_rng, (st.med - st.lo) / frame_rng)
    rng = roll.range ** (1 - s) * frame_rng ** s
    rng = max(rng, rendering.min_range)

    # where on the paper curve the median must land to print at mid_output;
    # independent of contrast, so changing contrast does not change brightness
    x_mid = tone.paper_inverse(tuning.mid_output, rendering.k, rendering.print_range)
    target = float(np.clip(x_mid, 0.12, 0.9))
    m_frame = float(np.clip((st.med - st.lo) / rng, 1e-3, 0.999))
    m_roll = float(np.clip(roll.mid, 1e-3, 0.999))
    g_frame = np.log(target) / np.log(m_frame)
    g_roll = np.log(target) / np.log(m_roll)
    g = float(np.clip(g_roll ** (1 - s) * g_frame ** s, 0.6, 1.7))

    # the user's exposure comes on top of auto exposure, so its limits never swallow it
    ev_shift = rendering.exposure * LOG10_2 * rendering.gamma / rng
    wanted = float(np.clip(target + ev_shift, 0.05, 0.95))
    g *= float(np.log(wanted) / np.log(target))
    return st.lo, rng, g


def render(
    img: np.ndarray,
    base_rgb: np.ndarray,
    box,
    rendering: Rendering,
    alignment: Alignment | None = None,
    tuning: Tuning | None = None,
    crop: bool = True,
    roll_exposure: RollExposure | None = None,
    skip_clipped: bool = False,
    table: bool = True,
) -> tuple[np.ndarray, dict]:
    """Linear scan -> display-ready positive (sRGB-encoded floats in [0, 1]).

    skip_clipped: leave clipped channels out of a B&W mix. Only right when
    base_rgb is the true film base, not the clip level.

    Colour negatives: steps 1-6 treat every pixel and every channel on its own,
    so they are worked out once for each of the 65536 values a scan can hold,
    and the pixels are looked up in that table (about 50x faster). Only the
    numbers the steps need are measured on the picture itself, on a sample.
    That is used only where it gives the same pixels as computing every one:
    when all values of the scan are exact 16-bit codes (io.exact_codes).
    table=False always computes every pixel: the reference the table must match.
    """
    tuning = tuning or Tuning()
    info: dict = {}
    colour = rendering.film_class == "color"

    if colour:
        # 1. density above the film base, of a sample of the picture
        px = an.to_density(an.box_pixels(img, box)[None], base_rgb)[0]
        # 2. channel alignment
        if alignment is None:
            alignment = channel_alignment(px, tuning)
        px = align(px, "color", alignment)
        info["alignment"] = alignment.source
        # 3. midtone neutralisation (helps the crossover that pushing causes)
        shift = None
        if rendering.neutralize > 0:
            med = np.median(px, axis=0)
            shift = (rendering.neutralize * (med - med[1])).astype(np.float32)
            px = px - shift
    else:
        # 1 + 2. density above the film base, channel mix
        d = an.to_density(img, base_rgb)
        if skip_clipped:
            a = an.mono_density(d, img >= an.CLIP, BW_MIX)[..., None]
        else:
            a = align(d, "bw", None)
        info["alignment"] = "mono"
        del d
        px = an.box_pixels(a, box)

    # 4 + 5. black point, range, midtones
    lo, rng, g = plan_exposure(exposure_stats(px.mean(axis=1), tuning), roll_exposure,
                               rendering, tuning)
    info["density_range"], info["midtone_gamma"] = rng, g

    # steps 1-6 for every pixel
    codes = io.exact_codes(img) if colour and table else None
    if codes is not None:
        y = io.look_up(codes, print_colour(io.all_codes(), base_rgb, alignment, shift, lo, rng, g, rendering))
        del codes
    elif colour:
        y = print_colour(img, base_rgb, alignment, shift, lo, rng, g, rendering)
    else:
        y = print_density(a, lo, rng, g, rendering)
        del a

    # 7. look
    return _look(y, rendering, rendering.saturation * tuning.saturation, box, crop), info


def print_colour(
    values: np.ndarray,
    base_rgb: np.ndarray,
    alignment: Alignment,
    shift: np.ndarray | None,
    lo: float,
    rng: float,
    g: float,
    rendering: Rendering,
) -> np.ndarray:
    """Steps 1-6 for colour negatives: linear scan values (H, W, 3) -> sRGB-encoded print.

    Each value is treated on its own, so this runs on pictures and on io.all_codes() alike.
    """
    a = align(an.to_density(values, base_rgb), "color", alignment)
    if shift is not None:
        a -= shift
    return print_density(a, lo, rng, g, rendering)


def print_density(a: np.ndarray, lo: float, rng: float, g: float, rendering: Rendering) -> np.ndarray:
    """Steps 4-6: aligned density -> sRGB-encoded print, before the look."""
    # 4 + 5. normalise, colour bias, midtones
    x = (a - lo) / rng
    if rendering.film_class == "color":
        x += rendering.color_bias
    np.clip(x, 0.0, 1.5, out=x)
    if g != 1.0:
        x **= g

    # 6. paper curve and black level
    y = tone.paper(x, rendering.k, rendering.print_range)
    del x
    if rendering.lift > 0:
        y = rendering.lift + (1.0 - rendering.lift) * y
    return y


def _look(y: np.ndarray, rendering: Rendering, saturation: float, box, crop: bool) -> np.ndarray:
    """Saturation (colour) or single channel (B&W), sharp/soft, crop."""
    if rendering.film_class == "color":
        y = tone.saturate(y, saturation)
    else:
        y = y[..., 0]
    y = tone.detail(y, rendering.sharpness, rendering.detail_strength)
    y = np.clip(y, 0.0, 1.0)
    if crop:
        ys, xs = an.box_slice(y.shape, box)
        y = y[ys, xs]
    return np.ascontiguousarray(y)


# ----------------------------------------------------------------------------- slides

def slide_levels(
    frame_px: list[np.ndarray],
    frame_clipped: list[np.ndarray],
    colour: bool,
    use_roll: bool,
    rendering: Rendering,
    tuning: Tuning,
) -> tuple[list[np.ndarray], float]:
    """White point (per frame, per channel) and density range for a set of slides.

    Inputs are densities relative to the sensor clip, -log10(scan), inside each picture.

    White is the brightest highlight on the roll (the film's clearest density,
    Dmin, can't be measured: a slide has no clear film around it). Its *level*
    is shared by every slide of the roll, so a dark or foggy slide is not
    stretched to white; it stays the way it was exposed. Its *colour* is the
    light source's cast, taken from the highlights (roll median, or the frame's
    own with --balance frame). Clipped pixels are left out of the colour: a
    clipped channel has no colour. A single slide is its own roll.

    The range is film black (Dmax) above white: the densest shadows on the
    roll, limited to [min_range, SLIDE_MAX_RANGE].
    """
    bright, dense = [], []
    for px, clipped in zip(frame_px, frame_clipped):
        ok = px[~clipped] if (~clipped).sum() >= 100 else px
        bright.append(neutral_points(ok, tuning.align_frac)[0])
        dense.append(neutral_points(px, tuning.align_frac)[1])
    bright, dense = np.array(bright), np.array(dense)
    level = float(bright.mean(axis=1).min())
    casts = bright - bright.mean(axis=1, keepdims=True)
    if not colour:
        casts[:] = 0.0
    roll_cast = np.median(casts, axis=0)
    whites = [(level + (roll_cast if use_roll else c)).astype(np.float32) for c in casts]
    rng = float(np.clip(dense.mean(axis=1).max() - level, rendering.min_range, SLIDE_MAX_RANGE))
    return whites, rng


def render_positive(
    img: np.ndarray,
    white_d: np.ndarray,
    box,
    rendering: Rendering,
    rng: float,
    tuning: Tuning | None = None,
    crop: bool = True,
) -> tuple[np.ndarray, dict]:
    """Linear slide scan -> display-ready picture (sRGB-encoded floats in [0, 1]).

    A slide is already the finished picture, so with the default look this
    reproduces it as it is: light through the slide relative to the roll's
    brightest highlight, with only the scanning light's cast removed. There is
    no auto exposure: a dark slide stays dark. --exposure moves the midtones by
    about that many stops and --contrast changes the curve; both keep the ends
    fixed, and contrast does not change brightness.

      1. density above white   D = -log10(scan / white)     white = roll's brightest highlight
      2. normalise             x = 1 - D / range            1 = white, 0 = slide black
      3. exposure              x ** g                       median moves by --exposure stops
      4. paper                 k = 0, range = slide range   -> the slide's own tones
      5. look                  saturation, sharp/soft, crop
    """
    tuning = tuning or Tuning()
    colour = rendering.film_class == "color"

    # 1 + 2. density above the white point, normalised to the slide's range
    d = an.to_density(img, np.power(10.0, -white_d).astype(np.float32))
    if not colour:
        d = (d @ BW_MIX)[..., None]
    x = 1.0 - d / np.float32(rng)
    del d
    if colour:
        x += rendering.color_bias
    np.clip(x, 0.0, 1.0, out=x)

    # 3. exposure: keep the slide's median brightness (times ~2 ** exposure), whatever the contrast
    print_range = rng * rendering.print_range / DEFAULT_PRINT_RANGE
    xm = float(np.clip(np.median(an.box_pixels(x, box).mean(axis=1)), 1e-3, 0.999))
    black = 10.0 ** (-rng)
    lin = (10.0 ** (-rng * (1.0 - xm)) - black) / (1.0 - black)   # the slide's own median
    target = float(tone.encode_srgb(np.float32(min(lin * 2.0 ** rendering.exposure, 0.97))))
    xt = tone.paper_inverse(target, rendering.k, print_range)
    g = float(np.clip(np.log(max(xt, 1e-3)) / np.log(xm), 0.5, 2.0))
    if abs(g - 1.0) > 1e-3:
        x **= g

    # 4. paper: k = 0 and the slide's range reproduce the slide exactly
    y = tone.paper(x, rendering.k, print_range)
    del x
    if rendering.lift > 0:
        y = rendering.lift + (1.0 - rendering.lift) * y

    info = {"alignment": "highlights" if colour else "mono", "density_range": rng, "midtone_gamma": g}
    return _look(y, rendering, rendering.saturation, box, crop), info


# ----------------------------------------------------------------------------- roll

@dataclass
class Settings:
    film: str | None = None          # profile key/name, None = detect colour vs B&W
    push: float = 0.0                # stops; negative = pulled
    contrast: str | float = "normal"
    sharpness: str = "normal"
    saturation: float = 1.0
    exposure: float = 0.0
    warmth: float = 0.0
    balance: str = "auto"            # auto | roll | frame
    frame_auto: float = 0.5          # see Tuning.frame_auto
    crop: bool = True
    auto_rotate: bool = False        # turn pictures upright
    turns: dict[str, int] | None = None   # frame name -> degrees clockwise from the scan, set by hand
    dust: bool = False               # remove dust and hairs
    keep_dust: list[str] | None = None   # frames that dust removal leaves alone
    camera_wb: bool = False
    tiff_gamma: str = "linear"
    base_from: str | None = None     # shot of blank film for the base colour
    profiles_file: str | None = None
    quality: str = "lossless"        # finished files, see io.QUALITY
    contact_sheet: bool = True       # contact_sheet.pdf of the finished pictures (A5)
    title: str | None = None         # contact sheet heading (default: the scan folder's name)
    credit: str | None = None        # photographer or studio: contact sheet, top right, and in the files
    camera: str | None = None        # what the pictures were taken with, written into the files
    lens: str | None = None
    developer: str | None = None


@dataclass
class _FrameInfo:
    path: Path
    base: an.BaseEstimate
    detection: an.FrameDetection
    absd: np.ndarray     # subsampled -log10(scan): density for any base is absd + log10(base)
    clipped: np.ndarray  # subsampled clip mask
    exposure: float | None  # camera exposure of the scan (see io.read_exposure)
    thumb: np.ndarray    # small sRGB preview (uint8, BGR) for frames_check.jpg
    small: np.ndarray | None = None  # averaged-down linear scan, only for auto_rotate
    box: tuple = ()      # final crop after roll reconciliation
    box_source: str = "detected"


# Clipped-base decision: share of pixels at sensor maximum (see decide_base)
CLIPPED_BASE_MIN = 0.05
CLIPPED_BASE_SURE = 0.08


def decide_base(estimates: list[an.BaseEstimate]) -> tuple[np.ndarray, bool]:
    """One film-base colour for the roll, and whether the base is clipped in the scans.

    If the clear film is clipped, the brightest *unclipped* plateau that
    estimate_base finds is really a bright patch of picture, and it changes from
    frame to frame. Using it would flatten every part of the picture brighter
    than it to zero density. The honest answer is then "the base is at least
    the clip level", so the clip level (1.0) is used: densities are offset by an
    unknown constant, which the black point and colour alignment absorb anyway.
    """
    rgbs = np.stack([e.rgb for e in estimates])
    clipped = float(np.median([e.clipped for e in estimates]))
    g = rgbs[:, 1]
    spread = float(g.max() / max(g.min(), 1e-6))
    if clipped >= CLIPPED_BASE_SURE or (clipped >= CLIPPED_BASE_MIN and spread > 1.3):
        return np.ones(3, dtype=np.float32), True
    return np.median(rgbs, axis=0).astype(np.float32), False


# Scans whose camera exposure differs by more than this (stops) were not shot at a fixed exposure.
EXPOSURE_VARIES = 0.1
BASE_AGREE = 0.15   # stops: frames whose base per unit of exposure agrees this well show the same film


def base_per_exposure(estimates: list[an.BaseEstimate], exposures: list[float | None]) -> np.ndarray | None:
    """Film-base colour per unit of camera exposure, for a roll scanned with auto exposure.

    The film and the light are the same for every frame, so clear film divided by
    the exposure is a constant of the roll. Frames whose border is clipped (or
    that measured a patch of picture) give too *low* a value, never too high:
    nothing on the film is clearer than its base. So the highest value that
    enough frames agree on is the base, and it also holds for the frames where
    it could not be measured.

    None when the exposures are unknown or equal, or too few frames agree.
    """
    if len(estimates) < 3 or any(e is None for e in exposures):
        return None
    stops = np.log2(np.array(exposures, dtype=np.float64))
    if stops.max() - stops.min() <= EXPOSURE_VARIES:
        return None
    rates = np.stack([e.rgb for e in estimates]) / np.array(exposures)[:, None]
    g = np.log2(np.maximum(rates[:, 1], 1e-9))
    need = max(3, int(np.ceil(0.2 * len(g))))
    agreed = [v for v in g if (np.abs(g - v) <= BASE_AGREE).sum() >= need]
    if not agreed:
        return None
    return np.median(rates[np.abs(g - max(agreed)) <= BASE_AGREE], axis=0).astype(np.float32)


def reconcile_frames(
    detections: list[an.FrameDetection],
    tol: float = 0.02,
    max_shift: float = 0.06,
) -> tuple[list[tuple], list[str]]:
    """Make crops agree across a roll.

    In a holder or on a light table every frame of a roll has the same size,
    and usually nearly the same position. The frame size per axis is the value
    most frames agree on (within `tol`, ties going to the larger size); a frame that disagrees keeps whichever
    of its two detected edges is closest to where the roll's edges are (it may
    have shifted by up to `max_shift`) and gets the roll's size; with no
    trustworthy edge it gets the roll's position. Needs >= 3 frames.
    """
    n = len(detections)
    boxes = np.array([d.box for d in detections], dtype=np.float64)
    out = boxes.copy()
    source = ["detected"] * n
    if n < 3:
        return [tuple(map(float, b)) for b in out], source

    for a, b in ((0, 1), (2, 3)):  # (top, bottom), (left, right)
        found = np.array([d.edges_found[a] and d.edges_found[b] for d in detections])
        sizes = boxes[:, b] - boxes[:, a]
        pool = sizes[found] if found.sum() >= 2 else sizes
        # most-agreed size; on a tie the larger one (thin shadows only ever shrink a box)
        votes = np.array([(np.abs(pool - v) <= tol).sum() for v in pool])
        centre = pool[votes == votes.max()].max()
        size = float(np.median(pool[np.abs(pool - centre) <= tol]))
        good = found & (np.abs(sizes - size) <= tol)
        if good.sum() < max(2, int(np.ceil(0.25 * n))):
            continue  # no convincing agreement on this axis; leave frames alone
        pos_a = float(np.median(boxes[good, a]))
        pos_b = float(np.median(boxes[good, b]))
        for i in np.flatnonzero(~good):
            ea, eb = boxes[i, a], boxes[i, b]
            da = abs(ea - pos_a) if detections[i].edges_found[a] else np.inf
            db = abs(eb - pos_b) if detections[i].edges_found[b] else np.inf
            if min(da, db) <= max_shift:
                if da <= db:
                    out[i, a], out[i, b] = ea, ea + size
                else:
                    out[i, a], out[i, b] = eb - size, eb
            else:
                out[i, a], out[i, b] = pos_a, pos_b
            source[i] = "roll"
    out = np.clip(out, 0.0, 1.0)
    return [tuple(map(float, b)) for b in out], source


def _thumbnail(img: np.ndarray, width: int = 320) -> np.ndarray:
    import cv2

    step = max(1, img.shape[1] // width)
    prev = tone.srgb_preview(img[::step, ::step])
    return np.ascontiguousarray((prev * 255).astype(np.uint8)[:, :, ::-1])


def _shrink(img: np.ndarray, long_side: int = 1000) -> np.ndarray:
    """Averaged-down copy: enough to see what the picture shows, with little grain."""
    import cv2

    h, w = img.shape[:2]
    s = min(1.0, long_side / max(h, w))
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def write_frames_check(frames: list[_FrameInfo], path: Path, cols: int = 6) -> None:
    """Contact sheet of every scan with its crop: green = detected, orange = fixed by the roll."""
    import cv2

    tw = 320
    tiles = []
    for f in frames:
        t = f.thumb
        th = int(t.shape[0] * tw / t.shape[1])
        t = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
        top, bottom, left, right = f.box
        colour = (60, 200, 60) if f.box_source == "detected" else (0, 140, 255)
        cv2.rectangle(t, (int(left * tw), int(top * th)), (int(right * tw), int(bottom * th)), colour, 3)
        label = f.path.stem + ("" if f.box_source == "detected" else "  (roll)")
        cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    th = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, th - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    pad = lambda t: np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255)
    rows = [np.hstack([pad(t) for t in tiles[i:i + cols]]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


LOG_FILE = "negconv_log.json"


def _earlier_files(out_dir: Path) -> dict[str, list[str]]:
    """Scan -> finished pictures of the last conversion into this folder."""
    try:
        reports = json.loads((out_dir / LOG_FILE).read_text(encoding="utf-8"))["reports"]
        return {r["file"]: r.get("files", []) for r in reports}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _refuse_other_roll(earlier: dict[str, list[str]], paths: list[Path], names: list[str], out_dir: Path) -> None:
    """Two rolls of one film scanned on the same day get the same names: never overwrite one with the other."""
    if not {p.name for p in paths} & set(earlier):
        taken = {Path(f).stem for files in earlier.values() for f in files if (out_dir / f).is_file()} & set(names)
        if taken:
            raise ValueError(f"{out_dir} already holds another roll with the same names, e.g. {min(taken)}; "
                             "choose another folder with -o")


def _roll_title(title: str | None, first_scan: Path) -> str:
    return title or first_scan.resolve().parent.name.replace("_", " ")


def sheet_heading(settings: dict, film: str, first_scan: Path, n: int) -> tuple[str, str, str]:
    """Contact sheet (title, details, credit) from the settings, the profile key and the first scan."""
    name = find_profile(load_profiles(settings.get("profiles_file")), film).name
    return (_roll_title(settings.get("title"), first_scan),
            _roll_details(name, settings.get("push", 0.0), n, io.read_date(first_scan)),
            settings.get("credit") or "")


def _find_frames(names: Iterable[str], paths: list[Path], endings: list[str], setting: str,
                 log: Callable[[str], None]) -> dict[str, int]:
    """Frame name as the user wrote it -> index in `paths`. Names that are not part of this run are skipped."""
    stems = [p.stem for p in paths]
    found = {}
    for name in names:
        try:
            found[name] = match_frame(name, stems, endings)
        except ValueError as e:
            log(f"  note: {setting} ignored: {e}")
    return found


def _hand_turns(turns: dict[str, int] | None, paths: list[Path], endings: list[str],
                log: Callable[[str], None]) -> dict[int, int]:
    """Frame index -> degrees for the turns set by hand."""
    turns = turns or {}
    for name, degrees in turns.items():
        if not isinstance(degrees, int) or degrees % 90:
            raise ValueError(f"turns: {name} must be 0, 90, 180 or 270 degrees, not {degrees!r}")
    return {i: turns[name] % 360 for name, i in _find_frames(turns, paths, endings, "turn", log).items()}


def _film_text(name: str) -> str:
    name = name.removeprefix("Generic ")
    return name[0].upper() + name[1:]


def _roll_details(film: str, push: float, n: int, scanned) -> str:
    """The line under the contact sheet's title: film, push/pull, frames, scan date."""
    parts = [_film_text(film)]
    if push:
        parts.append(stops(push))
    parts.append(f"{n} frame{'' if n == 1 else 's'}")
    if scanned:
        parts.append(f"scanned {scanned.day} {scanned:%B %Y}")
    return "  ·  ".join(parts)


def convert_roll(
    paths: Iterable[str | Path],
    out_dir: str | Path,
    settings: Settings,
    tuning: Tuning | None = None,
    preview: bool = False,
    jpeg: bool = False,
    log: Callable[[str], None] = print,
    progress: Callable[[str, int], Progress] = Progress,
) -> list[FrameReport]:
    """Convert a set of scans from one roll.

    Pass 1 (half size, fast) measures every frame: film base, picture area and
    a sample of its densities. Medians over the roll give one base colour, one
    channel alignment and typical exposure numbers, so frames match each other
    and a frame full of blue sky is not 'corrected' to grey.
    Pass 2 renders each frame at full size with those numbers.
    `progress(label, number of frames)` is opened for each pass.
    """
    if settings.quality not in io.QUALITY:          # from roll.json; fail before any work is done
        raise ValueError(f"unknown quality '{settings.quality}': expected {', '.join(io.QUALITY)}")
    tuning = tuning or Tuning()
    tuning.frame_auto = settings.frame_auto
    paths = [Path(p) for p in paths]
    roll = RollNumbers.of(paths)
    by_hand = _hand_turns(settings.turns, paths, roll.endings(), log)
    # load first: a missing model should fail now, not after the whole roll is measured
    upright = orient.OrientationModel(log) if settings.auto_rotate else None
    cleaner = dust.DustModel() if settings.dust else None
    if cleaner and preview:              # at half size the picture itself is as sharp as dust: too many false hits
        cleaner = None
        log("  note: the preview shows the dust; it is only removed at full size")
    untouched = set(_find_frames(settings.keep_dust or [], paths, roll.endings(), "keep-dust", log).values()) if cleaner else set()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def load(p, half):
        return io.load_linear(p, half_size=half, camera_wb=settings.camera_wb,
                              tiff_gamma=settings.tiff_gamma)

    profiles = load_profiles(settings.profiles_file)
    chosen = find_profile(profiles, settings.film) if settings.film else None
    positive = bool(chosen and chosen.positive)
    roll_notes = []

    fixed_base = None
    if settings.base_from and positive:
        roll_notes.append("--base-from is not used for slide film (its unexposed film is black)")
        log("  note: " + roll_notes[-1])
    elif settings.base_from:
        fixed_base = an.base_from_blank(load(settings.base_from, True))
        log(f"film base from {Path(settings.base_from).name}: {np.round(fixed_base.rgb, 4)}")

    # ---- pass 1: measure
    frames: list[_FrameInfo] = []
    S = an.SAMPLE_STEP
    with progress("Pre-processing", len(paths)) as bar:
        scans = io.load_ahead(lambda p: load(p, True), paths)
        for p in paths:
            img = next(scans)
            if positive:
                base = an.BaseEstimate(np.ones(3, dtype=np.float32), 1.0, "highlights")
                det = an.find_frame_positive(img)
            else:
                base = fixed_base or an.estimate_base(img)
                det = an.find_frame(img, base.rgb)
            small = img[::S, ::S]
            frames.append(_FrameInfo(p, base, det,
                                     -np.log10(np.maximum(small, 1e-5)).astype(np.float32),
                                     an.clipped_mask(small), io.read_exposure(p), _thumbnail(img),
                                     _shrink(img) if upright else None))
            del img, small
            bar.advance()

    # ---- one film base, consistent crops
    if positive:
        roll_base, base_clipped = np.ones(3, dtype=np.float32), False
    elif fixed_base:
        roll_base, base_clipped = fixed_base.rgb, False
    else:
        roll_base, base_clipped = decide_base([f.base for f in frames])

    # scans shot with auto exposure: every frame has its own base brightness
    exposures = [f.exposure for f in frames]
    known = [e for e in exposures if e is not None]
    varies = len(known) > 1 and np.log2(max(known) / min(known)) > EXPOSURE_VARIES
    base_rate = None
    if varies:
        if fixed_base:
            blank = io.read_exposure(settings.base_from)
            if blank and len(known) == len(frames):
                base_rate = fixed_base.rgb / blank
        elif not positive:
            base_rate = base_per_exposure([f.base for f in frames], exposures)
        spread = f"the scans were not shot at one fixed exposure ({np.log2(max(known) / min(known)):.1f} stops apart)"
        if base_rate is not None:
            base_clipped = False
            roll_notes.append(spread + "; corrected from the camera's exposure data")
        else:
            roll_notes.append(spread + "; scan with manual exposure for reliable results")
        log("  note: " + roll_notes[-1])
    if base_clipped:
        roll_notes.append(
            "the clear film is clipped in the scans, so the film base could not be measured; "
            "scan about 1 stop darker (clear film just below clipping) for full shadow detail")
        log("  note: " + roll_notes[-1])
    # colour vs B&W from the base, or from the brightest picture areas if the base is clipped
    if positive:
        film_class = chosen.film_class
    else:
        film_class = an.classify_film(
            np.median(np.stack([f.base.rgb for f in frames]), axis=0) if base_clipped
            else roll_base if base_rate is None else base_rate)

    boxes, sources = reconcile_frames([f.detection for f in frames])
    for f, box, src in zip(frames, boxes, sources):
        f.box, f.box_source = box, src
    n_fixed = sources.count("roll")
    if n_fixed:
        log(f"  {n_fixed} frame crop(s) adjusted to match the rest of the roll")
    # ---- film profile
    if chosen:
        profile = chosen
    else:
        profile = profiles["generic-color" if film_class == "color" else "generic-bw"]
    if profile.film_class != film_class:
        roll_notes.append(f"film looks like {film_class} but profile '{profile.key}' "
                          f"is {profile.film_class}; using the profile")
        log("  note: " + roll_notes[-1])
    names = roll.names(profile.name)
    earlier = _earlier_files(out_dir)
    _refuse_other_roll(earlier, paths, names, out_dir)
    write_frames_check(frames, out_dir / "frames_check.jpg")
    rendering = resolve(profile, settings.push, settings.contrast, settings.sharpness,
                        settings.saturation, settings.exposure, settings.warmth)
    kind = f"{profile.film_class} slide" if positive else profile.film_class
    log(f"film: {profile.name} ({kind}), push {settings.push:+g}, "
        f"contrast k={rendering.k:.2f} range {rendering.print_range:.2f}, sharpness {settings.sharpness}")

    # ---- roll-wide colour alignment and exposure
    balance = settings.balance
    if balance == "auto":
        balance = "roll" if len(frames) >= 3 else "frame"
    use_roll = balance == "roll"
    colour = profile.film_class == "color"

    def frame_base(f: _FrameInfo) -> np.ndarray:
        if base_rate is not None:
            return (base_rate * f.exposure).astype(np.float32)
        if use_roll or base_clipped or fixed_base:
            return roll_base
        return f.base.rgb

    roll_alignment = None
    frame_px = []
    for f in frames:
        ys, xs = an.box_slice(f.absd.shape, f.box)
        scan_d = f.absd[ys, xs].reshape(-1, 3)
        px = np.maximum(scan_d + np.log10(frame_base(f)), 0.0)
        if base_rate is not None and not colour:  # same channel choice as render(skip_clipped=True)
            px = np.repeat(an.mono_density(px, scan_d <= -np.log10(an.CLIP), BW_MIX)[:, None], 3, axis=1)
        frame_px.append(px)
    slide_whites, slide_range = None, 0.0
    if positive:
        clips = []
        for f in frames:
            ys, xs = an.box_slice(f.clipped.shape, f.box)
            clips.append(f.clipped[ys, xs].reshape(-1))
        slide_whites, slide_range = slide_levels(frame_px, clips, colour, use_roll, rendering, tuning)
    elif use_roll and colour:
        als = [_alignment_from_points(*neutral_points(px, tuning.align_frac), "roll")
               for px in frame_px]
        roll_alignment = Alignment(np.median([a.slope for a in als], axis=0).astype(np.float32),
                                   np.median([a.offset for a in als], axis=0).astype(np.float32),
                                   "roll")
    roll_exposure = None
    if use_roll and not positive:
        stats = []
        for px in frame_px:
            al = roll_alignment if colour else None
            stats.append(exposure_stats(align(px, profile.film_class, al).mean(axis=1), tuning))
        rng = float(np.median([max(s.hi - s.lo, rendering.min_range) for s in stats]))
        mid = float(np.median([(s.med - s.lo) / rng for s in stats]))
        roll_exposure = RollExposure(rng, mid)

    def finish(i: int, img: np.ndarray, crop: bool) -> tuple[np.ndarray, np.ndarray, dict]:
        """Frame i rendered with the roll's numbers: (base, picture, info)."""
        f = frames[i]
        if positive:
            white_d = slide_whites[i]
            return (np.power(10.0, -white_d),
                    *render_positive(img, white_d, f.box, rendering, slide_range, tuning, crop))
        base = frame_base(f)
        return (base, *render(img, base, f.box, rendering, roll_alignment, tuning, crop, roll_exposure,
                              skip_clipped=base_rate is not None))

    reports, shots, cleaned = [], [], []
    with progress("Converting", len(frames)) as bar:
        scans = io.load_ahead(lambda p: load(p, preview), [f.path for f in frames])
        # ---- which way is up: judged on small cropped renders, so the whole roll can be compared first
        turns = [orient.Turn(by_hand[i], 1.0, "hand") if i in by_hand else None for i in range(len(frames))]
        if upright:
            turns = orient.decide_turns([upright.predict(finish(i, f.small, True)[1]) for i, f in enumerate(frames)],
                                        by_hand)
            for f in frames:
                f.small = None

        # ---- pass 2: render
        for i, f in enumerate(frames):
            img = next(scans)
            clean_it = cleaner is not None and i not in untouched
            removed = dust.clean(img, an.box_slice(img.shape, f.box), cleaner) if clean_it else None
            base, out, info = finish(i, img, settings.crop)
            del img
            ys, xs = an.box_slice(f.clipped.shape, f.box)
            clip_pct = float(f.clipped[ys, xs].mean())
            frame_notes = [] if base_clipped else list(f.base.notes)
            if f.box_source == "roll":
                frame_notes.append("crop taken from the rest of the roll (detection disagreed)")
            if clip_pct > 0.005:
                lost = "brightest highlights print as flat white" if positive else \
                    "thinnest shadows print as flat black"
                frame_notes.append(f"{100 * clip_pct:.1f}% of the picture is clipped in the scan ({lost})")
            if removed:
                cleaned.append((f.path.stem, len(removed[0].spots), removed[1]))
            elif clean_it:
                frame_notes.append("dust not removed: so much was marked as dust that it is probably picture detail")
            turn = turns[i]
            if turn:
                out = orient.rotate(out, turn.degrees)
                if turn.source == "roll":
                    frame_notes.append(f"unsure which way is up (confidence {turn.confidence:.2f}); "
                                       "turned to fit the rest of the roll, please check")
                elif turn.source == "unsure":
                    frame_notes.append(f"not rotated: unsure which way is up (confidence {turn.confidence:.2f})")
            stem = f.path.stem
            if settings.contact_sheet:
                shots.append(contact.Shot(stem, contact.thumbnail(out), roll.numbers[i]))
            tags = picture_tags(_film_text(profile.name), settings.push, _roll_title(settings.title, f.path),
                                roll.numbers[i], io.read_date(f.path), f"negconv {__version__}", settings.camera, settings.lens,
                                settings.developer, settings.credit)
            written = []
            if not preview:
                written.append(io.save_picture(out_dir, names[i], out, settings.quality, tags).name)
            if preview or (jpeg and io.QUALITY[settings.quality] is None):
                io.save_jpeg(out_dir / f"{names[i]}.jpg", out, tags=tags)
                written.append(f"{names[i]}.jpg")
            rep = FrameReport(
                file=f.path.name, number=roll.numbers[i], film=profile.key, film_class=profile.film_class,
                base_rgb=[float(v) for v in base],
                base_method="clipped" if base_clipped else "exposure" if base_rate is not None else f.base.method,
                box=f.box, scan_exposure=f.exposure,
                positive=positive,
                box_source=f.box_source, scan_clipped_pct=round(100 * clip_pct, 2),
                alignment=info["alignment"], density_range=round(info["density_range"], 3),
                midtone_gamma=round(info["midtone_gamma"], 3), contrast_k=round(rendering.k, 2),
                rotation=turn.degrees if turn else 0,
                rotation_confidence=round(turn.confidence, 3) if turn and turn.source != "hand" else None,
                rotation_source=turn.source if turn else None,
                dust_spots=len(removed[0].spots) if removed else None,
                dust_pct=round(100 * float(removed[0].mask.mean()), 3) if removed else None,
                files=written,
                notes=frame_notes + roll_notes,
            )
            reports.append(rep)
            bar.advance()

    unsure = [f"_{n:0{roll.digits}d}" for n, t in zip(roll.numbers, turns) if t and t.source in ("roll", "unsure")]
    if unsure:
        log(f"  note: not sure which way is up in {', '.join(unsure)}; "
            f"if one is wrong, fix it with e.g. --turn {unsure[0]}=90")
    dusty = [f"_{r.number:0{roll.digits}d}" for r in reports if any(n.startswith("dust not removed") for n in r.notes)]
    if dusty:
        log(f"  note: dust left in {', '.join(dusty)}: so much was marked that it is probably picture detail")
    earlier_names = {old for p, name in zip(paths, names)
                     for old in (*earlier.get(p.name, []), f"{name}.tiff", f"{name}.jpg",
                                 f"{p.stem}_pos.tif", f"{p.stem}_pos.jpg")}   # _pos: names before film_date_number
    leftovers = sorted(old for old in earlier_names - {name for r in reports for name in r.files}
                       if (out_dir / old).is_file())
    if leftovers:
        log(f"  note: {len(leftovers)} picture(s) from an earlier run are still there, e.g. {leftovers[0]}")

    log("Applying finishing touches")
    (out_dir / LOG_FILE).write_text(
        json.dumps({"settings": asdict(settings),
                    "orientation_model": asdict(upright.version) if upright else None,
                    "reports": [asdict(r) for r in reports]}, indent=2)
    )
    if cleaned:
        dust.write_check(cleaned, out_dir / "dust_check.jpg", positive)
    if shots:
        contact.write_contact_sheet(shots, out_dir / contact.SHEET_FILE,
                                    *sheet_heading(asdict(settings), profile.key, paths[0], len(shots)))
    return reports


def convert_file(path: str | Path, out_dir: str | Path, settings: Settings | None = None, **kw):
    """Convenience wrapper for a single scan."""
    return convert_roll([path], out_dir, settings or Settings(), **kw)[0]
