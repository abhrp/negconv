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
    clipped: float = 0.0       # share of sampled pixels at sensor maximum (any channel)


@dataclass
class FrameDetection:
    box: tuple[float, float, float, float]       # top, bottom, left, right as fractions
    edges_found: tuple[bool, bool, bool, bool]   # was a clear film border found on that side?

    @property
    def reliable(self) -> bool:
        return all(self.edges_found)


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
    is_clipped = px.max(axis=1) >= CLIP
    clipped = float(is_clipped.mean())
    ok = ~is_clipped & (px.mean(axis=1) > DARK)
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
        return BaseEstimate(np.median(px[sel], axis=0), float(sel.mean()), "brightest", notes, clipped)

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
    return BaseEstimate(chosen[2].astype(np.float32), float(chosen[1]), "plateau", notes, clipped)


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
    """Colour-negative base: strongly orange (blue far below red, green well below red).

    A B&W base under a warm scanning light can reach b/r ~0.65, g/r ~0.8 with the
    fixed daylight white balance, so the limits sit well below that. A real orange
    mask is around b/r 0.2-0.4, g/r 0.4-0.6.
    """
    r, g, b = (float(v) for v in rgb)
    r = max(r, 1e-9)
    return b / r < 0.5 and g / r < 0.75 and r > g > b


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


def mono_density(d: np.ndarray, clipped: np.ndarray, mix: np.ndarray) -> np.ndarray:
    """One density from three channels of a B&W film, using only channels that did not clip.

    Silver is neutral, so with the right base colour every channel measures the
    same density. The scanning light is not neutral: red usually clips first while
    blue still holds the detail. A clipped channel is left out; where all three
    clip, the last one to clip gives the closest bound (the lowest density).
    """
    w = mix * ~clipped
    total = w.sum(axis=-1)
    return np.where(total > 0, (d * w).sum(axis=-1) / np.maximum(total, 1e-6), d.min(axis=-1)).astype(np.float32)


def clipped_mask(img: np.ndarray) -> np.ndarray:
    """Pixels at sensor maximum in any channel."""
    return img.max(axis=2) >= CLIP


FALLBACK_BOX = (0.05, 0.95, 0.05, 0.95)


def find_frame(img: np.ndarray, base_rgb: np.ndarray) -> FrameDetection:
    """Picture area of a linear scan, robust to scans where the clear film is clipped.

    Two readings of "clear film" are tried: near the measured base density, and
    near the sensor maximum. When the film border is clipped in the scan, the
    measured "base" is really a bright patch of picture, and the first reading
    would also mark thin shadows as border. The reading that finds more border
    sides wins; on a tie, the larger box (thin shadows only ever shrink it).
    """
    small = np.ascontiguousarray(img[::SAMPLE_STEP, ::SAMPLE_STEP])
    clipped = clipped_mask(small)
    candidates = [detect_frame(to_density(small, base_rgb), clipped, step=1)]
    if clipped.mean() > 0.02:
        ones = np.ones(3, dtype=np.float32)
        candidates.append(detect_frame(to_density(small, ones), clipped, step=1))

    def score(det: FrameDetection):
        t, b, l, r = det.box
        return (sum(det.edges_found), (b - t) * (r - l))

    return max(candidates, key=score)


def detect_frame(
    density: np.ndarray,
    clipped: np.ndarray | None = None,
    inset: float = 0.01,
    t_clear: float = 0.04,
    line_frac: float = 0.97,
    step: int = SAMPLE_STEP,
) -> FrameDetection:
    """Find the picture area by locating the clear film border around it.

    Every frame is surrounded by clear film: the gap to the next frame and the
    rebate (or the opening of the film holder). Clear film is as thin as the
    film gets, so it is either within `t_clear` of the base density or clipped
    in the scan. A *line* (row or column) of the border is clear almost
    everywhere along it, which a line through a picture practically never is,
    even when the scene has large shadow areas as thin as the base.

    So, for each side: start at the centre of the scan and walk outwards; the
    first run of lines that are >= `line_frac` clear (measured over the middle
    half, away from the corners) is the border. No border on a side means the
    picture runs to the edge of the scan there.

    The result says which sides found a border, so a roll can override frames
    where detection was unsure (see pipeline.reconcile_frames).
    """
    d = density[::step, ::step].mean(axis=2)
    clear = d < t_clear
    if clipped is not None:
        clear |= clipped[::step, ::step]
    return frame_from_border(clear, inset, line_frac)


def frame_from_border(border: np.ndarray, inset: float = 0.01, line_frac: float = 0.97) -> FrameDetection:
    """Walk out from the centre to the first run of lines that are >= `line_frac` border.

    `border` marks pixels that look like the film border: clear film for a
    negative, unexposed (black) film or slide mount for a slide.
    """
    h, w = border.shape
    col_f = border[int(h * 0.25): int(h * 0.75)].mean(axis=0)
    row_f = border[:, int(w * 0.25): int(w * 0.75)].mean(axis=1)

    def walk(frac: np.ndarray, direction: int) -> int | None:
        """Index of the first border line met walking from the centre, or None."""
        min_run = max(2, int(round(0.004 * len(frac))))  # border is >= 0.4 % thick
        i, run = len(frac) // 2, 0
        while 0 <= i < len(frac):
            if frac[i] >= line_frac:
                run += 1
                if run >= min_run:
                    return i - direction * (run - 1)
            else:
                run = 0
            i += direction
        return None

    left, right = walk(col_f, -1), walk(col_f, +1)
    top, bottom = walk(row_f, -1), walk(row_f, +1)
    found = (top is not None, bottom is not None, left is not None, right is not None)
    y0 = top + 1 if top is not None else 0
    y1 = bottom if bottom is not None else h
    x0 = left + 1 if left is not None else 0
    x1 = right if right is not None else w

    if (x1 - x0) < 0.3 * w or (y1 - y0) < 0.3 * h:
        # Blank frame, or a scene that is clear film right through the middle.
        return FrameDetection(FALLBACK_BOX, (False, False, False, False))

    box = (y0 / h + inset, y1 / h - inset, x0 / w + inset, x1 / w - inset)
    return FrameDetection(tuple(float(v) for v in box), found)


# A slide border is unexposed film or the mount: at least this much denser than the brightest
# light in the scan (1 % of it). Light through sprocket holes (clipped) belongs to the border too.
SLIDE_BORDER_D = 2.0


def find_frame_positive(img: np.ndarray) -> FrameDetection:
    """Picture area of a slide (reversal film) scan.

    The opposite of a negative: unexposed slide film is black, so the gap
    between frames, the rebate and the mount are the *darkest* parts of the
    scan, and sprocket holes are open light. The same line test as for
    negatives then separates border from picture; a scene with large black
    shadows can fool one side, which the roll reconciliation fixes.

    The border sits at the sensor's noise floor, so the scan is averaged down
    (not subsampled) and "dark" is measured against the brightest light, not
    against the darkest pixel (which is just noise).
    """
    import cv2

    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, w // SAMPLE_STEP), max(1, h // SAMPLE_STEP)),
                       interpolation=cv2.INTER_AREA)
    lum = small.mean(axis=2)
    clipped = clipped_mask(small)
    unclipped = lum[~clipped]
    light = float(np.percentile(unclipped if unclipped.size else lum, 99.5))
    border = (lum < light * 10.0 ** (-SLIDE_BORDER_D)) | clipped
    return frame_from_border(border)


def box_slice(shape: tuple[int, ...], box: tuple[float, float, float, float]):
    h, w = shape[:2]
    t, b, l, r = box
    return slice(int(t * h), int(b * h)), slice(int(l * w), int(r * w))


def box_pixels(arr: np.ndarray, box) -> np.ndarray:
    """Subsampled pixels inside the box, flattened to (N, C)."""
    ys, xs = box_slice(arr.shape, box)
    region = arr[ys, xs][::SAMPLE_STEP, ::SAMPLE_STEP]
    return region.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else region.reshape(-1)
