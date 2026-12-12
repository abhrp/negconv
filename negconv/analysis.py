"""Measuring the scan: film base, film class, where the picture is.

Nothing here changes the image; it only measures it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CLIP = 0.98          # anything above this (in any channel) counts as clipped
DARK = 1e-4          # below this is the film carrier / no light
SAMPLE_STEP = 4      # use every 4th pixel for statistics (16x fewer pixels)


@dataclass
class BaseEstimate:
    rgb: np.ndarray            # linear camera RGB of the unexposed film base
    fraction: float            # share of sampled pixels that looked like base
    method: str
    notes: list[str] = field(default_factory=list)


def _sample(img: np.ndarray, step: int = SAMPLE_STEP) -> np.ndarray:
    return img[::step, ::step].reshape(-1, img.shape[-1])


def estimate_base(img: np.ndarray) -> BaseEstimate:
    """Find the colour of the clear film base (the orange mask on colour negative).

    The base is the *least dense* film in the scan, so it is the brightest
    large plateau that is not clipped. Open light through sprocket holes is
    usually clipped and ignored; if it is not, a colour-negative base is still
    picked over it because the base is orange and the light is neutral.
    """
    px = _sample(img)
    ok = (px.max(axis=1) < CLIP) & (px.mean(axis=1) > DARK)
    px = px[ok]
    notes: list[str] = []
    if len(px) < 100:
        raise ValueError("Scan is almost entirely clipped or black; check exposure.")

    log_y = np.log2(px.mean(axis=1))
    top = log_y.max()
    edges = np.arange(top - 8.0, top + 0.1, 0.05)
    hist, edges = np.histogram(log_y, edges)
    smooth = np.convolve(hist, np.ones(5) / 5, mode="same")
    total = len(log_y)

    # Local maxima with real mass (>= 0.5 % of pixels within +-0.15 stops).
    peaks = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            centre = 0.5 * (edges[i] + edges[i + 1])
            sel = np.abs(log_y - centre) < 0.15
            mass = sel.mean()
            if mass >= 0.005:
                rgb = np.median(px[sel], axis=0)
                peaks.append((centre, mass, rgb))
    if not peaks:
        # Fallback: brightest 0.5 % of usable pixels.
        sel = log_y >= np.percentile(log_y, 99.5)
        notes.append("no clear base plateau; used brightest 0.5% of pixels")
        return BaseEstimate(np.median(px[sel], axis=0), float(sel.mean()), "brightest", notes)

    peaks.sort(key=lambda p: -p[0])  # brightest first
    # Merge peaks that are within 0.2 stops (one noisy plateau).
    merged = [peaks[0]]
    for p in peaks[1:]:
        if merged[-1][0] - p[0] > 0.2:
            merged.append(p)
    chosen = merged[0]
    if not is_orange(chosen[2]):
        for p in merged[1:]:
            if chosen[0] - p[0] < 3.5 and is_orange(p[2]):
                notes.append("ignored a brighter neutral patch (probably open light)")
                chosen = p
                break
    if chosen[1] < 0.02:
        notes.append(
            "film base area is small; include some rebate in your scans "
            "or use --base-from with a shot of blank film"
        )
    return BaseEstimate(chosen[2].astype(np.float32), float(chosen[1]), "plateau", notes)


def base_from_blank(img: np.ndarray) -> BaseEstimate:
    """Base colour from a shot of blank (unexposed, developed) film: centre crop median."""
    h, w = img.shape[:2]
    crop = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    px = _sample(crop)
    px = px[px.max(axis=1) < CLIP]
    if len(px) < 100:
        raise ValueError("Blank-film shot is clipped; lower the exposure by a stop.")
    return BaseEstimate(np.median(px, axis=0).astype(np.float32), 1.0, "blank frame")


def is_orange(rgb: np.ndarray) -> bool:
    """Colour-negative base: strongly orange (blue far below red)."""
    r, g, b = (float(v) for v in rgb)
    return b / max(r, 1e-9) < 0.7 and r > g > b


def classify_film(base_rgb: np.ndarray) -> str:
    """'color' for an orange-masked base, 'bw' for a neutral one."""
    return "color" if is_orange(base_rgb) else "bw"


def to_density(img: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """Optical density above the base: D = -log10(I / I_base), per channel.

    Dividing by the base removes the orange mask; working in log units makes
    film behave linearly (the straight part of its characteristic curve).
    """
    t = img / base_rgb.reshape(1, 1, 3).astype(np.float32)
    np.maximum(t, 1e-5, out=t)
    d = -np.log10(t)
    np.maximum(d, 0.0, out=d)  # brighter than base (sprocket holes) -> 0
    return d


def detect_frame(density: np.ndarray, inset: float = 0.015) -> tuple[float, float, float, float]:
    """Find the picture area, returned as fractions (top, bottom, left, right).

    Picture pixels are denser than the base (rebate ~0) but not as dense as the
    black film holder (> ~2.8). Rows/columns where most pixels look like
    picture form the frame.
    """
    d = density[::SAMPLE_STEP, ::SAMPLE_STEP].mean(axis=2)
    pic = (d > 0.08) & (d < 2.8)
    h, w = pic.shape

    def longest_run(profile: np.ndarray) -> tuple[int, int]:
        k = max(3, len(profile) // 100)
        prof = np.convolve(profile, np.ones(k) / k, mode="same")
        on = prof > 0.5 * prof.max()
        best, start, cur = (0, len(prof)), None, 0
        best_len = 0
        for i, v in enumerate(np.append(on, False)):
            if v and start is None:
                start = i
            elif not v and start is not None:
                if i - start > best_len:
                    best_len, best = i - start, (start, i)
                start = None
        return best

    x0, x1 = longest_run(pic.mean(axis=0))
    y0, y1 = longest_run(pic[:, x0:x1].mean(axis=1))
    if (x1 - x0) < 0.3 * w or (y1 - y0) < 0.3 * h:
        return (0.05, 0.95, 0.05, 0.95)  # detection failed: use centre 90 %

    top, bottom = y0 / h + inset, y1 / h - inset
    left, right = x0 / w + inset, x1 / w - inset
    return (float(top), float(bottom), float(left), float(right))


def box_slice(shape: tuple[int, ...], box: tuple[float, float, float, float]):
    h, w = shape[:2]
    t, b, l, r = box
    return slice(int(t * h), int(b * h)), slice(int(l * w), int(r * w))


def box_pixels(arr: np.ndarray, box) -> np.ndarray:
    """Subsampled pixels inside the box, flattened to (N, C)."""
    ys, xs = box_slice(arr.shape, box)
    region = arr[ys, xs][::SAMPLE_STEP, ::SAMPLE_STEP]
    return region.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else region.reshape(-1)
