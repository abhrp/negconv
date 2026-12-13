"""Which way is up: an optional pretrained model that finds each picture's rotation.

It only *measures* (how likely each quarter turn is). The roll helps where one
picture is not enough (decide_turns), and the pixels are turned in exact quarter
turns, never resampled. Needs `pip install -e ".[ml]"`.

Every run asks Hugging Face for the newest version of the model and downloads it
if it changed. Without a connection the saved one is used. Pictures are never
sent anywhere.

Model: DuarteBarbosa/deep-image-orientation-detection (EfficientNetV2-S, MIT licence).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

HUB = "https://huggingface.co"
REPO = "DuarteBarbosa/deep-image-orientation-detection"
MODEL_DIR = Path.home() / ".negconv" / "models"
CURRENT = "orientation_model.json"   # in MODEL_DIR: the version that last worked
CHECK_TIMEOUT = 5                    # seconds; a slow network should not hold up a conversion


@dataclass(frozen=True)
class ModelVersion:
    file: str
    revision: str    # commit on the hub: the address of exactly this file
    sha256: str

    @property
    def url(self) -> str:
        return f"{HUB}/{REPO}/resolve/{self.revision}/{self.file}"

    @property
    def path(self) -> Path:
        """Versions never overwrite each other, even if a file is replaced under the same name."""
        name = Path(self.file)
        return MODEL_DIR / (self.file if self == TESTED else f"{name.stem}-{self.sha256[:8]}{name.suffix}")


# The version negconv was tested with: used when nothing newer can be found or loaded.
TESTED = ModelVersion("orientation_model_v2_0.9882.onnx", "9bc7687b9fd5152e220084ca23e13e7fa1daec38",
                      "cffe911c1dff47fbfbbd90110aaab9c07134645c460d35b3ae8832079bea91ba")

# Below this the picture alone does not show which way is up (sky, stars, night scenes).
MIN_CONFIDENCE = 0.85
# Unsure frames follow the roll once this many other frames were sure.
MIN_VOTES = 5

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


def newest_version() -> ModelVersion:
    """The most recently published ONNX file of the model. Raises OSError or ValueError."""
    with urllib.request.urlopen(f"{HUB}/api/models/{REPO}/tree/main?expand=true", timeout=CHECK_TIMEOUT) as resp:
        entries = json.load(resp)
    try:
        models = [e for e in entries if e["type"] == "file" and e["path"].endswith(".onnx")
                  and Path(e["path"]).name == e["path"]]          # top level only: the name becomes a local file
        new = max(models, key=lambda e: e["lastCommit"]["date"])
        return ModelVersion(new["path"], new["lastCommit"]["id"], new["lfs"]["oid"])
    except (KeyError, TypeError) as e:
        raise ValueError(f"unexpected answer from {HUB}") from e


def saved_version() -> ModelVersion:
    """The version that last worked on this computer, else the tested one."""
    try:
        return ModelVersion(**json.loads((MODEL_DIR / CURRENT).read_text()))
    except (OSError, ValueError, TypeError):
        return TESTED


def fetch(version: ModelVersion, log: Callable[[str], None] = print) -> Path:
    """Local file of this version, downloaded if needed. Only a file with the right checksum is used."""
    path = version.path
    if path.is_file() and _sha256(path) == version.sha256:
        return path
    log(f"downloading the orientation model {version.file} to {path}")
    tmp = None
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=MODEL_DIR, suffix=".part")
        tmp = Path(name)
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(version.url, timeout=60) as resp:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        if _sha256(tmp) != version.sha256:
            raise OrientationError("the downloaded orientation model has the wrong checksum; not using it")
        os.replace(tmp, path)
    except OSError as e:
        raise OrientationError(f"could not download the orientation model ({e}). "
                               f"Download {version.url} yourself and save it as {path}") from e
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


class OrientationModel:
    """The newest model that works: the latest published, else the last one that worked, else the tested one."""

    def __init__(self, log: Callable[[str], None] = print):
        try:
            import onnxruntime  # noqa: F401  (fail before any download)
        except ImportError as e:
            raise OrientationError('auto-rotate needs ONNX Runtime: pip install -e ".[ml]"') from e
        saved = saved_version()
        candidates = [saved, TESTED]
        try:
            candidates.insert(0, newest_version())
        except (OSError, ValueError) as e:
            log(f"could not check for a newer orientation model ({e}); using the saved one")
        error = None
        for version in dict.fromkeys(candidates):
            try:
                self._session = self._load(fetch(version, log))
                break
            except OrientationError as e:
                log(f"orientation model {version.file} not used: {e}")
                error = e
        else:
            raise error
        self.version = version
        self._input = self._session.get_inputs()[0].name
        if version != saved:
            log(f"orientation model updated: {saved.file} -> {version.file}")
            if saved != TESTED:
                saved.path.unlink(missing_ok=True)
        (MODEL_DIR / CURRENT).write_text(json.dumps(asdict(version), indent=2))

    @staticmethod
    def _load(path: Path):
        """Open the model and check that it still takes and returns what predict() expects."""
        import onnxruntime as ort

        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            out = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, _INPUT, _INPUT), np.float32)})
        except Exception as e:  # ONNX Runtime has no common public base class for its errors
            raise OrientationError(f"it does not load or run ({e})") from e
        if np.shape(out[0]) != (1, 4):
            raise OrientationError(f"it answers with shape {np.shape(out[0])} instead of four turns")
        return session

    def predict(self, img: np.ndarray) -> np.ndarray:
        """Probability that a finished picture needs a clockwise turn of 0, 90, 180, 270 degrees.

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
        return p / p.sum()


@dataclass
class Turn:
    degrees: int        # clockwise
    confidence: float   # the model's own confidence in its first choice
    source: str         # "model", "roll" (unsure, so weighed with the rest of the roll), "unsure" (not turned)
                        # or "hand" (set by the user)


def match_frame(name: str, stems: list[str]) -> str:
    """The frame a user means: its file name with or without extension, or just how the name ends (5146)."""
    wanted = name.strip().lower()
    for exact in (lambda s: s == wanted, lambda s: s == Path(wanted).stem):
        if hits := [s for s in stems if exact(s.lower())]:
            return hits[0]
    hits = [s for s in stems if s.lower().endswith(wanted)] if wanted else []
    if len(hits) != 1:
        raise ValueError(f"'{name}' matches " + (f"several frames: {', '.join(hits[:5])}" if hits else "no frame")
                         + "; use the file name, e.g. " + stems[0])
    return hits[0]


def decide_turns(probabilities: list[np.ndarray], by_hand: dict[int, int] | None = None) -> list[Turn]:
    """One turn per frame from the model's answers for a whole roll.

    A sure answer stands. Film goes through camera and scanner the same way every
    time, so landscape frames of a roll share one turn, and portrait frames
    usually one other. An unsure frame therefore weighs its probabilities by how
    often the sure frames needed each turn. Without enough sure frames it is
    left as scanned. `by_hand` (frame number -> degrees) always stands and counts
    as sure.
    """
    by_hand = by_hand or {}
    best = [int(p.argmax()) for p in probabilities]
    sure = [float(p.max()) >= MIN_CONFIDENCE for p in probabilities]
    for i, degrees in by_hand.items():
        best[i], sure[i] = degrees // 90 % 4, True
    votes = np.bincount([b for b, s in zip(best, sure) if s], minlength=4).astype(float)
    turns = []
    for i, (p, b, s) in enumerate(zip(probabilities, best, sure)):
        if i in by_hand:
            turns.append(Turn(90 * b, 1.0, "hand"))
        elif s:
            turns.append(Turn(90 * b, float(p.max()), "model"))
        elif votes.sum() >= MIN_VOTES:
            turns.append(Turn(90 * int((p * (votes + 0.5)).argmax()), float(p.max()), "roll"))
        else:
            turns.append(Turn(0, float(p.max()), "unsure"))
    return turns


def rotate(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    """Turn clockwise by a multiple of 90 degrees (lossless)."""
    turns = degrees_cw // 90 % 4
    return np.ascontiguousarray(np.rot90(img, -turns)) if turns else img
