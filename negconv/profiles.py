"""Film profiles and looks -> concrete rendering numbers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

# contrast preset -> (S-curve strength k, print density range).
# k = 0 with range ~2.1 reproduces scene tones 1:1; more k = harder paper grade,
# less range = lighter blacks (a matte, low-contrast print).
CONTRAST_PRESETS = {"low": (0.0, 1.8), "normal": (1.0, 2.3), "high": (2.6, 2.6)}
DEFAULT_PRINT_RANGE = 2.3
SHARPNESS_MODES = ("soft", "normal", "sharp")


@dataclass
class PushResponse:
    gamma_per_stop: float
    contrast_per_stop: float
    lift_per_stop: float
    neutralize_per_stop: float
    sharpen_per_stop: float


@dataclass
class FilmProfile:
    key: str
    name: str
    film_class: str          # "color" or "bw"
    positive: bool           # reversal (slide) film: E-6, or B&W reversal
    gamma: float
    min_range: float
    contrast: float
    saturation: float
    color_bias: tuple[float, float, float]
    neutralize: float
    push: PushResponse
    pull: PushResponse
    notes: str = ""


@dataclass
class Rendering:
    """Everything the pipeline needs, after film + push/pull + look are combined."""
    film_class: str
    positive: bool           # slide film: no inversion, the slide's own tones are kept
    gamma: float             # negative gamma after push/pull (for EV maths)
    min_range: float
    k: float                 # paper contrast (S-curve strength)
    print_range: float       # paper density range (black depth)
    lift: float              # black level
    neutralize: float        # midtone cast removal strength 0..1
    saturation: float
    color_bias: np.ndarray
    sharpness: str
    detail_strength: float
    exposure: float          # EV offset on top of auto exposure


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def load_profiles(extra: str | Path | None = None) -> dict[str, FilmProfile]:
    """Built-in profiles, overlaid with ~/.negconv/profiles.json and an optional file."""
    data = json.loads(resources.files("negconv").joinpath("profiles.json").read_text())
    for path in (Path.home() / ".negconv" / "profiles.json", Path(extra) if extra else None):
        if path and path.is_file():
            user = json.loads(path.read_text())
            for k, v in user.items():
                data[k] = _merge(data.get(k, {}), v) if isinstance(v, dict) else v

    defaults = data["_defaults"]
    profiles = {}
    for key, raw in data.items():
        if key.startswith("_"):
            continue
        p = _merge(defaults, raw)
        profiles[key] = FilmProfile(
            key=key,
            name=p["name"],
            film_class=p["class"],
            positive=bool(p.get("positive", False)),
            gamma=float(p["gamma"]),
            min_range=float(p["min_range"]),
            contrast=float(p["contrast"]),
            saturation=float(p["saturation"]),
            color_bias=tuple(float(v) for v in p["color_bias"]),
            neutralize=float(p["neutralize"]),
            push=PushResponse(**p["push"]),
            pull=PushResponse(**p["pull"]),
            notes=p.get("notes", ""),
        )
    return profiles


def _norm_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def find_profile(profiles: dict[str, FilmProfile], query: str) -> FilmProfile:
    """Match 'portra400', 'Portra 400', 'portra-400' ... to a profile."""
    q = _norm_key(query)
    for key, p in profiles.items():
        if q in (_norm_key(key), _norm_key(p.name)):
            return p
    hits = [p for k, p in profiles.items() if q in _norm_key(k) or q in _norm_key(p.name)]
    if len(hits) == 1:
        return hits[0]
    options = ", ".join(sorted(profiles))
    raise KeyError(f"Unknown film '{query}'. Known: {options}")


def resolve(
    profile: FilmProfile,
    push: float = 0.0,
    contrast: str | float = "normal",
    sharpness: str = "normal",
    saturation: float = 1.0,
    exposure: float = 0.0,
    warmth: float = 0.0,
) -> Rendering:
    """Combine film profile, push/pull (in stops; negative = pull) and the look."""
    resp = profile.push if push >= 0 else profile.pull
    stops = abs(push)

    if isinstance(contrast, str):
        if contrast not in CONTRAST_PRESETS:
            raise ValueError(f"contrast must be one of {list(CONTRAST_PRESETS)} or a number")
        k, print_range = CONTRAST_PRESETS[contrast]
    else:
        k, print_range = float(contrast), DEFAULT_PRINT_RANGE
    if profile.positive:
        # A slide already has its contrast: "normal" reproduces it as it is (k = 0),
        # and print_range is applied relative to the slide's own density range.
        k -= CONTRAST_PRESETS["normal"][0]
    k = k + profile.contrast + resp.contrast_per_stop * stops
    if k < 0:  # softer than a straight line: take it out of the black depth instead
        print_range = max(1.4, print_range + 0.4 * k)
        k = 0.0

    if sharpness not in SHARPNESS_MODES:
        raise ValueError(f"sharpness must be one of {SHARPNESS_MODES}")

    gamma = profile.gamma * (1.0 + resp.gamma_per_stop * stops)
    bias = np.array(profile.color_bias, dtype=np.float32)
    bias += np.array([0.015, 0.0, -0.015], dtype=np.float32) * float(warmth)

    return Rendering(
        film_class=profile.film_class,
        positive=profile.positive,
        gamma=gamma,
        min_range=profile.min_range * (1.0 + resp.gamma_per_stop * stops),
        k=k,
        print_range=print_range,
        lift=max(0.0, resp.lift_per_stop * stops),
        neutralize=float(np.clip(profile.neutralize + resp.neutralize_per_stop * stops, 0.0, 1.0)),
        saturation=profile.saturation * float(saturation),
        color_bias=bias,
        sharpness=sharpness,
        detail_strength=max(0.2, 1.0 + resp.sharpen_per_stop * stops),
        exposure=float(exposure),
    )
