"""Which way is up: an optional pretrained model that finds each picture's rotation.

It only *measures* (0, 90, 180 or 270 degrees and a confidence); the pixels are
turned in exact quarter turns, never resampled. Needs `pip install -e ".[ml]"`.
The model is downloaded once; pictures are never sent anywhere.

Model: DuarteBarbosa/deep-image-orientation-detection (EfficientNetV2-S, MIT licence).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

MODEL_FILE = "orientation_model_v2_0.9882.onnx"
MODEL_URL = ("https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection/resolve/"
             "9bc7687b9fd5152e220084ca23e13e7fa1daec38/" + MODEL_FILE)
MODEL_SHA256 = "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba"
MODEL_DIR = Path.home() / ".negconv" / "models"

# Below this the picture has no clear "up" (sky, stars, texture) and is left alone.
MIN_CONFIDENCE = 0.85

_RESIZE, _INPUT = 416, 384  # the model's own preprocessing: resize, then centre crop
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OrientationError(RuntimeError):
    """Auto-rotation was asked for but can't run (not installed, or no model)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def model_path(log: Callable[[str], None] = print) -> Path:
    """The model file, downloaded on first use. Only a file with the expected checksum is used."""
    path = MODEL_DIR / MODEL_FILE
    if path.is_file() and _sha256(path) == MODEL_SHA256:
        return path
    log(f"downloading the orientation model (81 MB, once) to {path}")
    tmp = None
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=MODEL_DIR, suffix=".part")
        tmp = Path(name)
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(MODEL_URL, timeout=60) as resp:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        if _sha256(tmp) != MODEL_SHA256:
            raise OrientationError("the downloaded orientation model has the wrong checksum; not using it")
        os.replace(tmp, path)
    except OSError as e:
        raise OrientationError(f"could not download the orientation model ({e}). "
                               f"Download {MODEL_URL} yourself and save it as {path}") from e
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


class OrientationModel:
    def __init__(self, log: Callable[[str], None] = print):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise OrientationError('auto-rotate needs ONNX Runtime: pip install -e ".[ml]"') from e
        self._session = ort.InferenceSession(str(model_path(log)), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def predict(self, img: np.ndarray) -> tuple[int, float]:
        """Clockwise turn (0, 90, 180, 270) that puts a finished picture upright, and the confidence.

        `img` is display-encoded [0, 1], (H, W, 3) or (H, W).
        """
        import cv2

        small = cv2.resize(np.ascontiguousarray(img, dtype=np.float32), (_RESIZE, _RESIZE),
                           interpolation=cv2.INTER_AREA)
        if small.ndim == 2:
            small = np.repeat(small[..., None], 3, axis=2)
        m = (_RESIZE - _INPUT) // 2
        x = (small[m: m + _INPUT, m: m + _INPUT] - _MEAN) / _STD
        logits = self._session.run(None, {self._input: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        best = int(p.argmax())
        return 90 * best, float(p[best])


def rotate(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Turn clockwise by a multiple of 90 degrees (lossless)."""
    turns = degrees_cw // 90 % 4
    return np.ascontiguousarray(np.rot90(img, -turns)) if turns else img
