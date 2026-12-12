# CLAUDE.md

Guidance for Claude Code when working in this repository. User-facing docs live in `README.md`.

## What this is

`negconv`: Python CLI that converts camera scans (RAW) of film negatives into finished
16-bit TIFF positives, processing a whole roll at once. Working prototype, **validated only on
simulated negatives** (`tests/filmsim.py`), not real scans yet.

## Commands

```bash
pip install -e ".[dev]"          # install with test deps (pytest, scikit-image)
pytest -q                        # run tests (all simulated, no real scans needed)
negconv <folder> -f portra400    # convert a roll; outputs to <folder>/positives/
negconv --list-films             # list film profiles
python -m negconv ...            # same as the console script
```

## Layout

- `negconv/io.py` — load RAW (rawpy/LibRaw) / TIFF as linear float32; save TIFF16 / JPEG.
- `negconv/analysis.py` — film-base estimate, colour vs B&W classification, picture-area detection, density conversion.
- `negconv/pipeline.py` — the conversion stages, `Settings` (user options), `Tuning` (internal constants), two-pass `convert_roll`.
- `negconv/tone.py` — paper curve, auto exposure (midtone gamma), saturation, sharpen/soften, sRGB encode.
- `negconv/profiles.py` + `profiles.json` — film stocks and resolving look settings to numbers. Users can add `~/.negconv/profiles.json`.
- `negconv/cli.py` — argparse, `roll.json` handling.
- `tests/filmsim.py` — film + scan simulator (characteristic curves, orange mask, push, sprocket holes).
- `tests/test_pipeline.py` — tests that score output against the simulated originals.

## Pipeline (pipeline.py)

1. density `D = -log10(scan / film_base)` — removes orange mask
2. alignment `A = (D - offset) / slope` per channel — neutral shadows/highlights → grey
3. normalise `x = (A - black) / range`
4. exposure `x ** g` — median tone lands on `Tuning.mid_output`
5. paper `10^(-print_range * (1 - S(x)))` — contrast `k`
6. look — saturation, sharp/soft, crop → 16-bit sRGB TIFF

Each stage is a small, separately testable function on purpose: it maps 1:1 to a planned C++ port.

## Design invariants (don't break these)

- **Work in density (log) space.** Mask removal is a division, crossover fix is per-channel scale + offset.
- **Roll is measured as a whole (two passes).** Pass 1 measures every frame at half size; roll medians give one film base and one colour balance. A genuinely blue frame must stay blue. Per-frame values are blended with roll values (`frame_auto`).
- **Colour balance anchors on whole pixels** (darkest/brightest 0.5 %), not separate per-channel percentiles.
- **Contrast changes must not change overall brightness.** Test `test_contrast_presets_are_ordered_and_keep_brightness` guards this.
- **Push compensation stays light.** Density range is measured per negative, so push mainly affects exposure maths, flat-scene limits and sharpening. Heavier push correction was tested and made results worse.
- **Settings priority:** film profile defaults < `roll.json` in scan folder < CLI flags.
- Inversion runs in camera-native RGB, no colour matrix (calibration is roadmap step 1).

## Working conventions

- Any change to conversion maths must be checked with `pytest -q`; tests score results numerically against simulated originals. Add/extend simulator cases in `filmsim.py` rather than needing real scans.
- Keep each frame's decisions recorded in `negconv_log.json` (`FrameReport`) when adding new measured or decided values.
- Profile numbers in `profiles.json` are hand-set starting points, not measurements.
- Performance: ~5 s and 2.8 GB RAM per 29 MP frame in numpy. Watch memory when adding full-resolution intermediates.

## Not supported yet

Slide film (E-6), dust/scratch removal, rotation, colour calibration matrices. Roadmap in `README.md`: calibrate → real-scan test set → C++ core (pybind11, Python stays the reference) → GUI → extras.
