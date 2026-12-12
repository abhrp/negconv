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
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import analysis as an
from . import io
from . import tone
from .profiles import Rendering, find_profile, load_profiles, resolve

LOG10_2 = 0.30103  # one stop in log10 units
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
    file: str
    film: str
    film_class: str
    base_rgb: list[float]
    base_method: str
    box: tuple[float, float, float, float]
    alignment: str
    density_range: float
    midtone_gamma: float
    contrast_k: float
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


def channel_alignment(density: np.ndarray, box, tuning: Tuning) -> Alignment:
    """Per-channel slope/offset that make the frame's black and white points neutral."""
    lo, hi = neutral_points(an.box_pixels(density, box), tuning.align_frac)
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
    ev_shift = rendering.exposure * LOG10_2 * rendering.gamma / rng
    target = float(np.clip(x_mid + ev_shift, 0.12, 0.9))
    m_frame = float(np.clip((st.med - st.lo) / rng, 1e-3, 0.999))
    m_roll = float(np.clip(roll.mid, 1e-3, 0.999))
    g_frame = np.log(target) / np.log(m_frame)
    g_roll = np.log(target) / np.log(m_roll)
    g = float(np.clip(g_roll ** (1 - s) * g_frame ** s, 0.6, 1.7))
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
) -> tuple[np.ndarray, dict]:
    """Linear scan -> display-ready positive (sRGB-encoded floats in [0, 1])."""
    tuning = tuning or Tuning()
    info: dict = {}

    # 1. density above the film base
    d = an.to_density(img, base_rgb)

    # 2. channel alignment (colour) or channel mix (B&W)
    if rendering.film_class == "color" and alignment is None:
        alignment = channel_alignment(d, box, tuning)
    a = align(d, rendering.film_class, alignment)
    info["alignment"] = alignment.source if rendering.film_class == "color" else "mono"
    del d
    px = an.box_pixels(a, box)

    # 3. midtone neutralisation (helps the crossover that pushing causes)
    if rendering.film_class == "color" and rendering.neutralize > 0:
        med = np.median(px, axis=0)
        shift = (rendering.neutralize * (med - med[1])).astype(np.float32)
        a -= shift
        px = px - shift

    # 4 + 5. black point, range, midtones
    lo, rng, g = plan_exposure(exposure_stats(px.mean(axis=1), tuning), roll_exposure,
                               rendering, tuning)
    info["density_range"], info["midtone_gamma"] = rng, g
    x = (a - lo) / rng
    del a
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

    # 7. look
    if rendering.film_class == "color":
        y = tone.saturate(y, rendering.saturation * tuning.saturation)
    else:
        y = y[..., 0]
    y = tone.detail(y, rendering.sharpness, rendering.detail_strength)
    y = np.clip(y, 0.0, 1.0)

    if crop:
        ys, xs = an.box_slice(y.shape, box)
        y = y[ys, xs]
    return np.ascontiguousarray(y), info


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
    camera_wb: bool = False
    tiff_gamma: str = "linear"
    base_from: str | None = None     # shot of blank film for the base colour
    profiles_file: str | None = None


@dataclass
class _FrameInfo:
    path: Path
    base: an.BaseEstimate
    box: tuple
    px: np.ndarray       # subsampled densities inside the picture (frame's own base)


def convert_roll(
    paths: Iterable[str | Path],
    out_dir: str | Path,
    settings: Settings,
    tuning: Tuning | None = None,
    preview: bool = False,
    jpeg: bool = False,
    log: Callable[[str], None] = print,
) -> list[FrameReport]:
    """Convert a set of scans from one roll.

    Pass 1 (half size, fast) measures every frame: film base, picture area and
    a sample of its densities. Medians over the roll give one base colour, one
    channel alignment and typical exposure numbers, so frames match each other
    and a frame full of blue sky is not 'corrected' to grey.
    Pass 2 renders each frame at full size with those numbers.
    """
    tuning = tuning or Tuning()
    tuning.frame_auto = settings.frame_auto
    paths = [Path(p) for p in paths]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def load(p, half):
        return io.load_linear(p, half_size=half, camera_wb=settings.camera_wb,
                              tiff_gamma=settings.tiff_gamma)

    fixed_base = None
    if settings.base_from:
        fixed_base = an.base_from_blank(load(settings.base_from, True))
        log(f"film base from {Path(settings.base_from).name}: {np.round(fixed_base.rgb, 4)}")

    # ---- pass 1: measure
    frames: list[_FrameInfo] = []
    for p in paths:
        img = load(p, True)
        base = fixed_base or an.estimate_base(img)
        d = an.to_density(img, base.rgb)
        box = an.detect_frame(d)
        frames.append(_FrameInfo(p, base, box, an.box_pixels(d, box)))
        log(f"  measured {p.name}: base {np.round(base.rgb, 4)}  frame {np.round(box, 3)}")
        del img, d

    roll_base = np.median(np.stack([f.base.rgb for f in frames]), axis=0).astype(np.float32)
    film_class = an.classify_film(roll_base)

    # ---- film profile
    profiles = load_profiles(settings.profiles_file)
    if settings.film:
        profile = find_profile(profiles, settings.film)
    else:
        profile = profiles["generic-color" if film_class == "color" else "generic-bw"]
    roll_notes = []
    if profile.film_class != film_class:
        roll_notes.append(f"base looks like {film_class} film but profile '{profile.key}' "
                          f"is {profile.film_class}; using the profile")
        log("  note: " + roll_notes[-1])
    rendering = resolve(profile, settings.push, settings.contrast, settings.sharpness,
                        settings.saturation, settings.exposure, settings.warmth)
    log(f"film: {profile.name} ({profile.film_class}), push {settings.push:+g}, "
        f"contrast k={rendering.k:.2f} range {rendering.print_range:.2f}, sharpness {settings.sharpness}")

    # ---- roll-wide colour alignment and exposure
    balance = settings.balance
    if balance == "auto":
        balance = "roll" if len(frames) >= 3 else "frame"
    use_roll = balance == "roll"
    colour = profile.film_class == "color"

    roll_alignment = None
    frame_px = []
    for f in frames:
        # re-express each frame's densities relative to the roll's base
        frame_px.append(f.px + np.log10(roll_base / f.base.rgb) if use_roll else f.px)
    if use_roll and colour:
        als = [_alignment_from_points(*neutral_points(px, tuning.align_frac), "roll")
               for px in frame_px]
        roll_alignment = Alignment(np.median([a.slope for a in als], axis=0).astype(np.float32),
                                   np.median([a.offset for a in als], axis=0).astype(np.float32),
                                   "roll")
    roll_exposure = None
    if use_roll:
        stats = []
        for px in frame_px:
            al = roll_alignment if colour else None
            stats.append(exposure_stats(align(px, profile.film_class, al).mean(axis=1), tuning))
        rng = float(np.median([max(s.hi - s.lo, rendering.min_range) for s in stats]))
        mid = float(np.median([(s.med - s.lo) / rng for s in stats]))
        roll_exposure = RollExposure(rng, mid)

    # ---- pass 2: render
    reports = []
    for f in frames:
        img = load(f.path, preview)
        base = roll_base if use_roll else f.base.rgb
        out, info = render(img, base, f.box, rendering, roll_alignment, tuning,
                           settings.crop, roll_exposure)
        del img
        stem = f.path.stem
        if jpeg or preview:
            io.save_jpeg(out_dir / f"{stem}_pos.jpg", out)
        if not preview:
            io.save_tiff16(out_dir / f"{stem}_pos.tif", out)
        rep = FrameReport(
            file=f.path.name, film=profile.key, film_class=profile.film_class,
            base_rgb=[float(v) for v in base], base_method=f.base.method, box=f.box,
            alignment=info["alignment"], density_range=round(info["density_range"], 3),
            midtone_gamma=round(info["midtone_gamma"], 3), contrast_k=round(rendering.k, 2),
            notes=list(f.base.notes) + roll_notes,
        )
        reports.append(rep)
        log(f"  wrote {stem}_pos  (range {rep.density_range}, midtone gamma {rep.midtone_gamma})")

    (out_dir / "negconv_log.json").write_text(
        json.dumps({"settings": asdict(settings), "reports": [asdict(r) for r in reports]}, indent=2)
    )
    return reports


def convert_file(path: str | Path, out_dir: str | Path, settings: Settings | None = None, **kw):
    """Convenience wrapper for a single scan."""
    return convert_roll([path], out_dir, settings or Settings(), **kw)[0]
