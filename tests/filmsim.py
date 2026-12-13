"""A small film + camera-scan simulator, so the converter can be tested without real scans.

scene (linear light) -> film characteristic curves (per-channel gamma, toe,
orange mask, push = more gamma + fog) -> transmittance -> camera on a
light table (film strip, rebate, sprocket holes, neighbouring frames, black
film holder) -> noisy linear 16-bit "scan".
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

# X-Rite ColorChecker Classic, approximate sRGB values (row-major, 4 x 6).
CHECKER_SRGB = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52],
], dtype=np.float32) / 255.0
GRAY_PATCHES = list(range(18, 24))  # white ... black


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


@dataclass
class Stock:
    color: bool = True
    base: tuple = (0.22, 0.58, 0.92)     # base + fog density per channel (orange mask)
    gamma: tuple = (0.64, 0.60, 0.55)    # slightly different per channel = crossover
    toe_shift: tuple = (0.0, 0.04, 0.08)  # toe position differs per channel too


COLOR_NEG = Stock()


@dataclass
class SlideStock:
    """Reversal (slide) film: a positive with high contrast. Unexposed film is black (dmax)."""
    color: bool = True
    dmin: tuple = (0.16, 0.18, 0.22)    # clearest highlight, slightly tinted
    dmax: float = 3.3
    gamma: float = 1.7                  # |slope| of density vs log exposure at the midtones
    mid_shift: tuple = (0.0, 0.02, -0.02)  # per-channel speed differences


SLIDE = SlideStock()
BW_SLIDE = SlideStock(color=False, dmin=(0.18, 0.18, 0.18), mid_shift=(0, 0, 0))


def expose_slide(scene: np.ndarray, stock: SlideStock, ev: float = 0.0) -> np.ndarray:
    """Scene light -> slide density (H, W, 3). Brighter scene = thinner film."""
    if not stock.color:
        lum = scene @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        scene = np.repeat(lum[..., None], 3, axis=2)
    logE = np.log10(np.maximum(scene * (2.0 ** ev), 1e-6))
    dmin = np.array(stock.dmin, np.float32)
    span = stock.dmax - dmin
    a = 4.0 * stock.gamma / span                     # logistic slope giving `gamma` at the midpoint
    mid = np.log10(0.18) - 0.4 + np.array(stock.mid_shift, np.float32)
    return (dmin + span / (1.0 + np.exp(a * (logE - mid)))).astype(np.float32)
BW_NEG = Stock(color=False, base=(0.28, 0.28, 0.28), gamma=(0.6, 0.6, 0.6), toe_shift=(0, 0, 0))


def scene_from_photo(photo_u8: np.ndarray | None, h: int, w: int, tint=(1, 1, 1), checker=True):
    """Linear scene radiance with an optional ColorChecker pasted in. Returns (scene, patch_boxes)."""
    import cv2

    if photo_u8 is None:
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        scene = 0.05 + 0.6 * (1 - yy) * np.ones((1, 1, 3), np.float32) + 0.1 * xx
    else:
        scene = srgb_to_linear(cv2.resize(photo_u8, (w, h), interpolation=cv2.INTER_CUBIC) / 255.0)
    scene = scene * np.array(tint, dtype=np.float32)
    boxes = []
    if checker:
        ps = int(min(h, w) * 0.075)
        gap = ps // 5
        y0, x0 = int(h * 0.55), int(w * 0.04)
        lin = srgb_to_linear(CHECKER_SRGB)
        for i in range(24):
            r, c = divmod(i, 6)
            ys, xs = y0 + r * (ps + gap), x0 + c * (ps + gap)
            scene[ys:ys + ps, xs:xs + ps] = lin[i]
            boxes.append((ys, ys + ps, xs, xs + ps))
    return scene.astype(np.float32), boxes


def film_base(stock: Stock, push: float = 0.0) -> np.ndarray:
    """Density of unexposed (but developed) film: base + fog. Pushing adds fog."""
    return np.array(stock.base, np.float32) + 0.04 * max(push, 0)


def expose(scene: np.ndarray, stock: Stock, ev: float = 0.0, push: float = 0.0) -> np.ndarray:
    """Scene light -> negative density (H, W, 3)."""
    if not stock.color:
        lum = scene @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        scene = np.repeat(lum[..., None], 3, axis=2)
    e = np.maximum(scene * (2.0 ** ev), 1e-6)
    logE = np.log10(e)
    gamma = np.array(stock.gamma, np.float32) * (1 + 0.25 * push)
    base = film_base(stock, push)
    toe = np.log10(0.18) - 1.5 + np.array(stock.toe_shift, np.float32)
    s = 3.0
    u = s * (logE - toe)
    softplus = np.where(u > 20, u, np.log1p(np.exp(np.minimum(u, 20)))) / s
    return (base + gamma * softplus).astype(np.float32)


def scan(
    density: np.ndarray,
    base_d: np.ndarray,
    rng: np.random.Generator | None = None,
    neighbour: np.ndarray | None = None,
    brightest_base: float = 0.7,
    layout: str = "strip",
    border_d: float | np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    """Place the frame on a light table and 'photograph' it.

    layout="strip":  whole film strip visible: rebate with sprocket holes,
                     slivers of the neighbouring frames, black surround.
    layout="holder": a masking film holder: only a thin ring of clear film
                     around the frame, then the holder, which is dark but not
                     black (some light gets round it) and has some texture.
    brightest_base > 1 over-exposes the scan so the clear film clips.
    border_d: density of the strip around the frame (default base_d, i.e. clear
    film); a slide's unexposed border is black, so pass its dmax.

    Returns (scan, frame_box_px, true_base_camera_rgb).
    """
    rng = rng or np.random.default_rng(0)
    h, w = density.shape[:2]
    if layout == "holder":
        return _scan_holder(density, base_d, rng, brightest_base)
    H, W = int(h * 1.5), int(w * 1.25)
    strip_top, strip_bot = int(h * 0.09), H - int(h * 0.09)
    fy0 = (H - h) // 2
    fx0 = (W - w) // 2

    # density canvas: carrier = very dense, strip = base, frame inside
    D = np.full((H, W, 3), 4.0, np.float32)
    D[strip_top:strip_bot] = base_d if border_d is None else border_d
    D[fy0:fy0 + h, fx0:fx0 + w] = density
    # slivers of neighbouring frames left and right
    gap = int(w * 0.03)
    nb = neighbour if neighbour is not None else density[:, ::-1]
    left_w = fx0 - gap
    if left_w > 0:
        D[fy0:fy0 + h, :left_w] = nb[:, -left_w:]
        D[fy0:fy0 + h, W - left_w:] = nb[:, :left_w]
    # sprocket holes (no film -> density 0)
    hole_h, hole_w = int(h * 0.05), int(w * 0.025)
    for x in range(int(w * 0.02), W - hole_w, int(w * 0.065)):
        for y in (strip_top + int(h * 0.02), strip_bot - int(h * 0.02) - hole_h):
            D[y:y + hole_h, x:x + hole_w] = 0.0

    t = 10.0 ** (-D)
    scale = brightest_base / (10.0 ** (-base_d)).max()
    img = t * scale
    img += rng.normal(0, 1, img.shape).astype(np.float32) * (0.0015 * np.sqrt(np.maximum(img, 0)) + 0.0003)
    img = np.clip(img, 0, 1)
    img = np.round(img * 65535) / 65535
    true_base = (10.0 ** (-base_d)) * scale
    return img.astype(np.float32), (fy0, fy0 + h, fx0, fx0 + w), true_base.astype(np.float32)


def _expose_camera(D, base_d, rng, brightest_base):
    t = 10.0 ** (-D)
    scale = brightest_base / (10.0 ** (-base_d)).max()
    img = t * scale
    img += rng.normal(0, 1, img.shape).astype(np.float32) * (0.0015 * np.sqrt(np.maximum(img, 0)) + 0.0003)
    img = np.round(np.clip(img, 0, 1) * 65535) / 65535
    return img.astype(np.float32), ((10.0 ** (-base_d)) * scale).astype(np.float32)


def _scan_holder(density, base_d, rng, brightest_base):
    import cv2

    h, w = density.shape[:2]
    H, W = int(h * 1.35), int(w * 1.25)
    fy0, fx0 = (H - h) // 2, (W - w) // 2
    ring = int(0.02 * w)
    texture = cv2.resize(rng.normal(0, 1, (H // 40 + 1, W // 40 + 1)).astype(np.float32), (W, H),
                         interpolation=cv2.INTER_CUBIC)
    D = (1.9 + 0.25 * texture)[..., None] * np.ones((1, 1, 3), np.float32)
    D[fy0 - ring: fy0 + h + ring, fx0 - ring: fx0 + w + ring] = base_d
    D[fy0: fy0 + h, fx0: fx0 + w] = density
    img, true_base = _expose_camera(D, base_d, rng, brightest_base)
    return img, (fy0, fy0 + h, fx0, fx0 + w), true_base


def add_dust(img: np.ndarray, box, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Specks and hairs on the film inside box (top, bottom, left, right): they block light in every channel.

    Returns the dusty scan and a mask of the pixels that lost at least 15 % of their light.
    """
    import cv2

    t, b, l, r = box
    blocked = np.zeros(img.shape[:2], np.float32)
    for i in range(n):
        y, x = rng.uniform(t + 30, b - 30), rng.uniform(l + 30, r - 30)
        one = np.zeros_like(blocked)
        if i % 3:
            cv2.ellipse(one, (int(x * 8), int(y * 8)), tuple(int(8 * v) for v in rng.uniform(1.5, 5, 2)),
                        float(rng.uniform(0, 180)), 0, 360, 1.0, -1, cv2.LINE_AA, 3)
        else:
            a = rng.uniform(0, 6.28) + np.linspace(0, rng.uniform(-2, 2), 20)
            pts = np.array([x, y]) + np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * rng.uniform(1, 3), 0)
            cv2.polylines(one, [np.round(pts * 8).astype(np.int32)], False, 1.0, 2, cv2.LINE_AA, 3)
        blocked = np.maximum(blocked, cv2.GaussianBlur(one, (0, 0), 0.7) * rng.uniform(0.6, 0.95))
    return (img * (1 - blocked[..., None])).astype(np.float32), blocked > 0.15


SCAN_DATE = datetime(2027, 1, 31, 12)


def write_scan(path, img, date=SCAN_DATE):
    import tifffile

    tifffile.imwrite(str(path), np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16), photometric="rgb",
                     datetime=date)
