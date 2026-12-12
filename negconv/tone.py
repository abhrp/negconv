"""Turning normalised log-exposure into a finished picture: the 'printing' stage."""
from __future__ import annotations

import numpy as np

REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def s_curve(x: np.ndarray, k: float) -> np.ndarray:
    """Paper-like S-curve on [0, 1]: fixed end points, slope set by contrast k.

    Normalised logistic: k -> 0 is a straight line, larger k = harder paper grade.
    """
    if k < 0.3:
        return np.clip(x, 0.0, 1.0)
    lo = 1.0 / (1.0 + np.exp(0.5 * k))
    hi = 1.0 / (1.0 + np.exp(-0.5 * k))
    y = 1.0 / (1.0 + np.exp(-k * (x - 0.5)))
    y = (y - lo) / (hi - lo)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def encode_srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(linear, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def paper(x: np.ndarray, k: float, print_range: float = 2.1) -> np.ndarray:
    """Print x (normalised log exposure, 0 = black, 1 = white) like photo paper.

    Paper turns log exposure into print density, and density into reflected
    light: reflectance = 10 ** (-print_range * (1 - c(x))). With k = 0 this
    is a straight line in log-log, i.e. a faithful 1:1 tone reproduction when
    print_range matches the scene; k > 0 adds an S (harder grade: more
    midtone contrast, gentler toe and shoulder). Output is sRGB-encoded.
    """
    c = s_curve(x, k)
    lin = np.power(np.float32(10.0), (np.float32(-print_range) * (1.0 - c)).astype(np.float32))
    black = 10.0 ** (-print_range)
    lin = (lin - black) / (1.0 - black)  # paper black -> display black
    return encode_srgb(lin)


def paper_inverse(y: float, k: float, print_range: float) -> float:
    """The x that paper() prints as output value y (monotonic, so a lookup is enough)."""
    xs = np.linspace(0.0, 1.0, 2049, dtype=np.float32)
    ys = paper(xs, k, print_range)
    return float(np.interp(y, ys, xs))


def auto_midtone_gamma(x_sample: np.ndarray, target: float, limits=(0.6, 1.6)) -> float:
    """Power g so that the median of x**g lands on `target` (auto exposure).

    Black (0) and white (1) stay where they are; only the midtones move,
    like choosing print exposure without clipping the ends.
    """
    m = float(np.median(np.clip(x_sample, 1e-4, 1.0)))
    if m <= 1e-3 or m >= 0.999:
        return 1.0
    g = np.log(target) / np.log(m)
    return float(np.clip(g, *limits))


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ REC709


def saturate(rgb: np.ndarray, amount: float) -> np.ndarray:
    if abs(amount - 1.0) < 1e-3:
        return rgb
    lum = luminance(rgb)[..., None]
    return lum + amount * (rgb - lum)


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def detail(img: np.ndarray, mode: str, strength: float = 1.0) -> np.ndarray:
    """Sharp / normal / soft rendering, applied to luminance only.

    Radii scale with image size so a half-size preview looks like the full file.
    sharp/normal: unsharp mask with a soft threshold so film grain is not boosted.
    soft: a gentle diffusion glow (blend with a wide blur), like a soft filter.
    """
    h, w = img.shape[:2]
    diag = float(np.hypot(h, w))
    lum = luminance(img) if img.ndim == 3 else img
    lum = np.ascontiguousarray(lum, dtype=np.float32)

    if mode == "soft":
        # Wide blurs are done at quarter size: same look, far less work.
        import cv2

        small = cv2.resize(lum, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        small = _blur(small, max(1.0, diag * 0.0035 / 4))
        glow = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        # Diffusion mostly lifts and spreads the brighter tones.
        weight = 0.30 * strength * np.clip(glow * 1.4, 0.0, 1.0)
        new = lum + weight * (glow - lum)
    else:
        amount = {"normal": 0.35, "sharp": 0.9}.get(mode, 0.35) * strength
        if amount <= 0:
            return img
        sigma = max(0.6, diag / 6000.0)
        d = lum - _blur(lum, sigma)
        thr = 0.004
        d *= 1.0 - np.exp(-((d / thr) ** 2))  # ignore tiny (grain-level) detail
        new = lum + amount * d

    delta = (new - lum).astype(np.float32)
    return img + delta[..., None] if img.ndim == 3 else img + delta


def srgb_preview(linear: np.ndarray) -> np.ndarray:
    """Encode linear values for display (used for showing the raw negative)."""
    x = np.clip(linear, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)
