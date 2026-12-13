"""Dust and hairs: find them in the scan and fill them from the film next to them.

Works on the linear scan, before any inversion. Dust lies on the film and blocks
light, so it is always *darker* than the film around it, on negatives (where it
would print white) and on slides alike.

1. detect: a small network marks dust pixels. It was trained on simulated dust
   only (tools/train_dust.py); it tells dust from picture detail mostly by its
   sharpness, since the picture went through a camera lens and dust did not.
2. repair: each spot is filled with the best matching piece of film nearby,
   adjusted to the brightness around the spot, so the grain stays real. Nothing
   is invented by a network.

Needs `pip install -e ".[ml]"`. Runs on this computer; the model is part of negconv.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).with_name("models") / "dust.onnx"
# A spot needs one pixel above SEED and covers what is connected above GROW. SEED is strict on purpose: with
# simulated dust on a real roll, 0.95 instead of 0.7 found 82 % instead of 83 % of it, with half the false hits.
SEED, GROW = 0.95, 0.35
MAX_AREA = 0.02              # more "dust" than this share of the picture is a texture: leave the frame alone
TILE, OVERLAP = 1024, 64     # full-size pixels; multiples of 16


class DustError(RuntimeError):
    """Dust removal was asked for but can't run."""


def to_density(img: np.ndarray) -> np.ndarray:
    """Density of the whole scan (one channel): dust is an increase."""
    return -np.log10(np.maximum(img.mean(axis=2), 1e-4)).astype(np.float32)


def features(d: np.ndarray) -> np.ndarray:
    """Network input (2, H, W): density against the surroundings, plain and relative to the local contrast."""
    size = (65, 65)
    r = d - cv2.blur(d, size)
    sd = np.sqrt(np.maximum(cv2.blur(r * r, size), 0))
    return np.stack([np.clip(r / 0.2, -5, 5), np.clip(r / (sd + 0.01), -6, 6)]).astype(np.float32)


class DustModel:
    def __init__(self, path: Path = MODEL_PATH):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise DustError('dust removal needs ONNX Runtime: pip install -e ".[ml]"') from e
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def probability(self, d: np.ndarray) -> np.ndarray:
        """How likely each 2 x 2 block of pixels is dust: (H/2, W/2), rounded up."""
        h, w = d.shape
        step = TILE - 2 * OVERLAP
        f = features(d)
        ph, pw = -h % 16, -w % 16
        f = np.pad(f, ((0, 0), (OVERLAP, OVERLAP + ph), (OVERLAP, OVERLAP + pw)), mode="reflect")
        out = np.zeros(((h + ph) // 2, (w + pw) // 2), np.float32)
        m = OVERLAP // 2
        for y in range(0, h, step):
            for x in range(0, w, step):
                tile = f[:, y: y + TILE, x: x + TILE]
                p = self._session.run(None, {"x": tile[None]})[0][0, 0]
                p = p[m: p.shape[0] - m, m: p.shape[1] - m]
                out[y // 2: y // 2 + p.shape[0], x // 2: x // 2 + p.shape[1]] = p
        return out[: (h + 1) // 2, : (w + 1) // 2]


@dataclass
class Dust:
    mask: np.ndarray                             # bool, full size: pixels to fill
    spots: list[tuple[int, int, int, int]]       # left, top, width, height


def find(d: np.ndarray, model: DustModel) -> Dust:
    """Dust in a density image."""
    p = model.probability(d)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((p > GROW).astype(np.uint8), connectivity=8)
    sure = np.zeros(n, bool)
    sure[np.unique(labels[p > SEED])] = True
    sure[0] = False
    small = sure[labels].astype(np.uint8)
    mask = cv2.resize(small, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)[: d.shape[0], : d.shape[1]]
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return Dust(mask.astype(bool), [tuple(int(2 * v) for v in stats[i, :4]) for i in np.flatnonzero(sure)])


_PIECE, _PAD, _REACH = 40, 14, 70    # largest piece filled at once, film around it to match, search distance


def repair(img: np.ndarray, mask: np.ndarray) -> None:
    """Fill the masked pixels of a linear scan in place."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    for x, y, w, h, _ in stats[1:]:
        for py in range(y, y + h, _PIECE):
            for px in range(x, x + w, _PIECE):
                _fill(img, mask, py, min(py + _PIECE, y + h), px, min(px + _PIECE, x + w))


def _fill(img: np.ndarray, mask: np.ndarray, t: int, b: int, l: int, r: int) -> None:
    if not mask[t:b, l:r].any():
        return
    H, W = mask.shape
    t, b, l, r = max(t - _PAD, 0), min(b + _PAD, H), max(l - _PAD, 0), min(r + _PAD, W)
    T, B, L, R = max(t - _REACH, 0), min(b + _REACH, H), max(l - _REACH, 0), min(r + _REACH, W)
    area = np.log(np.maximum(img[T:B, L:R], 1e-5)).astype(np.float32)
    bad = mask[T:B, L:R].astype(np.float32)
    y, x = t - T, l - L
    h, w = b - t, r - l
    hole = bad[y: y + h, x: x + w].copy()
    known = 1.0 - hole
    if known.sum() < 30:
        return
    # compare without grain, and without the dust leaking into its surroundings
    good = 1.0 - bad
    weight = cv2.GaussianBlur(good, (0, 0), 1.5)
    smooth = cv2.GaussianBlur(area.mean(axis=2) * good, (0, 0), 1.5) / np.maximum(weight, 1e-3)
    cost = cv2.matchTemplate(smooth, smooth[y: y + h, x: x + w], cv2.TM_SQDIFF, mask=known)
    dirty = cv2.matchTemplate(bad, hole, cv2.TM_CCORR)          # dust inside the piece that would be copied
    cost = np.where(np.isfinite(cost) & (dirty < 0.5), cost, np.inf)
    sy, sx = np.unravel_index(int(cost.argmin()), cost.shape)
    here = area[y: y + h, x: x + w]
    if np.isfinite(cost[sy, sx]):
        source = area[sy: sy + h, sx: sx + w]
        usable = known * good[sy: sy + h, sx: sx + w]
    else:                                                       # dust everywhere: fall back to a smooth fill
        source, usable = np.zeros_like(here), known
    # brightness difference between both places, continued smoothly into the hole
    s = max(4.0, min(h, w) / 6)
    weight = cv2.GaussianBlur(usable, (0, 0), s) + 1e-4
    shift = cv2.GaussianBlur((here - source) * usable[..., None], (0, 0), s) / weight[..., None]
    soft = np.maximum(cv2.GaussianBlur(hole, (0, 0), 1.0), hole)[..., None]
    filled = np.exp(here * (1 - soft) + (source + shift) * soft)
    img[t:b, l:r] = np.where(soft > 0.01, filled, img[t:b, l:r])    # the rest stays exactly as scanned


def clean(img: np.ndarray, box: tuple[slice, slice], model: DustModel) -> tuple[Dust, list[np.ndarray]] | None:
    """Find and fill dust inside the picture area, in place.

    Returns what was filled and before/after crops of the largest spots, or
    None if so much was found that it can't be dust; then nothing is changed.
    """
    part = img[box]
    before = to_density(part)
    found = find(before, model)
    if found.mask.mean() > MAX_AREA:
        return None
    repair(part, found.mask)
    largest = sorted(found.spots, key=lambda s: -s[2] * s[3])[:CHECK_COLS]
    return found, [_before_after(before, part, s) for s in largest]


CHECK_COLS, _CHECK_SIZE = 12, 128


def _before_after(before: np.ndarray, part: np.ndarray, spot: tuple[int, int, int, int]) -> np.ndarray:
    """Density around a spot at 100 %, before above after."""
    x, y, w, h = spot
    H, W = before.shape
    size = min(_CHECK_SIZE, H, W)
    t = min(max(y + h // 2 - size // 2, 0), H - size)
    l = min(max(x + w // 2 - size // 2, 0), W - size)
    pair = np.vstack([before[t: t + size, l: l + size], to_density(part[t: t + size, l: l + size])])
    lo, hi = np.percentile(pair, [0.5, 99.8])
    grey = np.clip((pair - lo) / max(hi - lo, 0.15), 0, 1)
    return np.round(grey * 255).astype(np.uint8)


def write_check(rows: list[tuple[str, int, list[np.ndarray]]], path: Path, positive: bool) -> None:
    """One row per frame (name, number of spots, crops): what was removed, before and after."""
    gap, label_h, size = 6, 26, _CHECK_SIZE
    sheet = []
    for name, n, crops in rows:
        row = np.full((label_h + 2 * size + 3 * gap, CHECK_COLS * (size + gap) + gap), 255, np.uint8)
        text = f"{name}: {n} spots" + (f", largest {len(crops)} shown" if n > len(crops) else "")
        cv2.putText(row, text + "  (top: scan, bottom: cleaned)", (gap, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        for i, crop in enumerate(crops):
            half = crop.shape[0] // 2
            for k, tile in enumerate((crop[:half], crop[half:])):
                y, x = label_h + k * (size + gap), gap + i * (size + gap)
                row[y: y + half, x: x + tile.shape[1]] = 255 - tile if positive else tile
        sheet.append(row)
    cv2.imwrite(str(path), np.vstack(sheet), [cv2.IMWRITE_JPEG_QUALITY, 90])
