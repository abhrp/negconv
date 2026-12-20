# CLAUDE.md

Guidance for Claude Code when working in this repository. User-facing docs: `README.md` is the short start page (also shown on PyPI, so it links with full URLs), `docs/GUIDE.md` has all details. Put new details in the guide.

## What this is

`negconv`: Python CLI that converts camera scans (RAW) of film negatives into finished
16-bit TIFF positives, processing a whole roll at once. Slide film (E-6, B&W reversal) is handled by profiles with `"positive": true`. Working prototype. Tests use
simulated negatives (`tests/filmsim.py`); checked by eye on one real roll so far (T-Max P3200, Fujifilm RAF), no real colour or slide roll yet.

## Commands

```bash
pip install -e ".[dev]"          # install with test and build deps
pytest -q                        # run tests (all simulated, no real scans needed)
negconv <folder> -f portra400    # convert a roll; outputs to <folder>/positives/
negconv --list-films             # list film profiles
python -m negconv ...            # same as the console script
python tools/build_package.py    # wheel + sdist in dist/
```

## Layout

- `negconv/io.py` — load RAW (rawpy/LibRaw) / TIFF as linear float32; save TIFF16 (ZIP + predictor, pixel-identical) / JPEG. `QUALITY` holds the `--quality` levels (low, medium, high JPEG; lossless TIFF, the default); they only affect how the finished picture is saved, never the conversion.
- `negconv/tags.py` — what finished files say about themselves: ICC profile (built here, sRGB or grey) and EXIF (film, push, roll title, frame, scan date as `DateTimeDigitized`, camera/lens/developer/credit). Nothing from the scanning camera. tifffile cannot write an EXIF directory, so `add_tiff_exif` appends one. `--turn` carries the tags over.
- `negconv/analysis.py` — film-base estimate, colour vs B&W classification, picture-area detection (`find_frame` / `detect_frame` for negatives, `find_frame_positive` for slides, both via `frame_from_border`), density conversion.
- `negconv/pipeline.py` — the conversion stages, `Settings` (user options), `Tuning` (internal constants), two-pass `convert_roll`, roll-level `decide_base` / `reconcile_frames`, `frames_check.jpg` crop overview. Slides: `slide_levels` + `render_positive`.
- `negconv/tone.py` — paper curve, auto exposure (midtone gamma), saturation, sharpen/soften, sRGB encode.
- `negconv/profiles.py` + `profiles.json` — film stocks and resolving look settings to numbers. Users can add `~/.negconv/profiles.json`.
- `negconv/contact.py` — contact sheet of the finished pictures (PDF only, A5 upright, 600 dpi). User's choices: uniform frames, always 6 per row, always landscape; auto-rotate applies, and portrait shots are then laid on their side (`thumbnail`). Uses the bundled `fonts/Inter.ttf` (OFL): Pillow's built-in font has no accented letters. Not the same as `frames_check.jpg`, which shows scans and crops.
- `negconv/orient.py` — optional auto-rotation: checks Hugging Face for the newest model each run, checksummed download to `~/.negconv/models`, fallback newest → last that worked → `TESTED`, prediction, lossless quarter turns.
- `negconv/dust.py` + `models/dust.onnx` — `--dust`: U-Net (230k weights) marks dust in the linear scan, `repair` clones matching grain from nearby; `dust_check.jpg` shows before/after. Trained by `tools/train_dust.py` on simulated dust only; the same `features()` is used for training and inference, so changing it means retraining.
- `negconv/turns.py` — `--turn`: turns finished files in place (relative to how they look), updates the log, contact sheet and `roll.json` `turns` (absolute, clockwise from the scan; the only file negconv writes next to the scans). `convert_roll` applies `Settings.turns` over the model's answer.
- `negconv/naming.py` — finished pictures are `<film>_<DDMMYYYY>_<NN>.tiff/.jpg` (user's choice). Number and date come from the scan folder, not from the inputs, so one frame converted alone keeps its name. `match_frame` finds frames by scan or picture name. Inside the code, log, `roll.json` and contact sheet, frames are still identified by their scan (`FrameReport.file`); `FrameReport.files` lists what was written. `_refuse_other_roll` stops two rolls with equal names from overwriting each other.
- `negconv/progress.py` — command-line progress bars. `convert_roll(progress=...)` opens one per pass; the default shows nothing. No per-file output on the command line (user's choice): details go in `negconv_log.json`, and whatever the user should check is summed up in one note per topic after the conversion.
- `tools/build_package.py` — release build from a clean copy of the repo, with checks on the content. The orientation model (81 MB) is deliberately in neither git nor the package (user's choice, to keep it small): `orient.fetch` downloads it on first use. `dust.onnx` (1 MB) is bundled because it is published nowhere else. Update `THIRD_PARTY_NOTICES.md` when bundled work changes. Version: `tools/next_version.py` sets it on every build from what changed since the last commit that touched `__version__` (nothing = same, breaking interface change or `BREAKING CHANGE` in a commit message = major, else minor; `--bump patch` only when the user asks for it); don't edit it by hand. If a change breaks something that script can't see (file names, output look), say `BREAKING CHANGE` in the commit message.
- `.github/workflows/package.yml` — on every push to `main`: tests, `build_package.py --dev <run number>`, GitHub release `v<version>`. A version that is already committed becomes a normal release, changes without a new version number a pre-release `X.Y.Z.devN`; an existing release is never replaced. The workflow never commits, so the version is still set by a local build. Only the release job can write, and it runs no project code.
- `tools/score.py`, `tools/stopwatch.py` — measuring tools for work on the conversion. Score = Delta E of a simulated ColorChecker, `--crosstalk` with invented dye crosstalk that `filmsim.py` lacks; stopwatch = time per stage of one scan, `--save` / `--compare` for pixel equality.
- `negconv/colours.py` — colours for `--help`, added to argparse's finished plain text so the layout is unaffected. Only in a terminal; respects `NO_COLOR` / `FORCE_COLOR`.
- `negconv/cli.py` — argparse, `roll.json` handling.
- `tests/filmsim.py` — film + scan simulator (characteristic curves, orange mask, push; `SLIDE` / `BW_SLIDE` + `expose_slide` for reversal film, `border_d` for a black slide border; `layout="strip"` with sprocket holes, or `layout="holder"` with a thin clear ring; `brightest_base > 1` clips the clear film).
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
- **Colour negatives go through a lookup table** (`render`): steps 1-6 work per pixel and per channel, so `print_colour` runs once on all 65536 16-bit values (`io.all_codes`) and pixels are looked up (`io.look_up`). Only when every value of the scan is an exact code (`io.exact_codes`); otherwise (`--dust` fills, float TIFFs) every pixel is computed, because a fill can lie above 1.0 and matters when the film base is brighter than the clip. Output must equal `render(table=False)` bit for bit. Anything that mixes channels or neighbouring pixels (a colour matrix, B&W `mono_density`) breaks that: then it's table, mix, table, or the per-pixel path.
- **All RAWs are decoded on one scale** (`adjust_maximum_thr=0.0` in `io.load_linear`). LibRaw's default stretches a scan whose brightest spot is at 75-100 % of the sensor's limit, by up to 0.4 stop and differently per frame, which breaks the EXIF exposure correction and makes unclipped film look clipped.
- **Crops come from the clear film border, not from pixel density.** Scene shadows (pushed/under-exposed film) can be as thin as clear film, so classifying pixels as picture vs border produced half-frame crops on a real Tri-X roll. `detect_frame` walks out from the centre to the first run of rows/columns that are >= 97 % clear (near base density or clipped). `find_frame` tries "clear = near measured base" and "clear = near clip level" and keeps the reading that finds more sides (tie: larger box).
- **Crops are reconciled across the roll** (`reconcile_frames`): the frame size per axis is the value most frames agree on (ties → larger); outliers keep their edge nearest the roll's and get the roll's size, or the roll's position if no edge is trustworthy. `FrameReport.box_source` records `detected` vs `roll`.
- **A clipped film base is detected, not guessed** (`decide_base`): if the clear film clips in the scans, the base is set to the clip level (1.0) and the log says so. Using a bright picture patch as "base" would flatten all thinner areas to zero density.
- **Auto-exposed scans are corrected from EXIF** (`base_per_exposure`): clear film / camera exposure is a constant of the roll, so each frame's base = roll rate x its exposure, even where the border clipped. The rate is the *highest* value enough frames agree on, since clipped or picture patches only read too low. Only used when exposures differ; RAW only; assumes constant light and aperture. Slides only get a warning.
- **B&W from unclipped channels** (`mono_density`): red clips first under a warm light. Only valid when the base is the true base, so only on the EXIF path, not when the base is set to the clip level.
- **`--exposure` is applied after the auto-exposure limits**, so it always has an effect.
- **Slides are reproduced, not reinterpreted** (`render_positive`). Default contrast is k = 0 with the slide's own density range (resolve subtracts the `normal` preset's k for positive profiles), no auto exposure, white = roll's brightest highlight (shared level, so dark slides stay dark), only the light's cast is removed. The negative path must stay untouched by slide changes.
- **Slide crops come from a black border** (`find_frame_positive`): border = darker than 1 % of the brightest light, or clipped (sprocket holes). The image is averaged down, not subsampled, because the border is at the noise floor.
- **Dust is found in the scan, where it is always darker**, so one model serves negatives and slides. The fill is copied film, never generated. False hits cost real detail, so `SEED` is strict, frames with too much "dust" are left alone, and preview size is skipped (pictures look as sharp as dust there). To improve it, add what it got wrong to the *picture* side of the simulation (`draw_lights`), and judge on real scans that were not used for training.
- **ML measures or repairs; it never does the conversion.** Models are off by default, run locally (ONNX Runtime, imported lazily, its telemetry switched off in `negconv/__init__.py`), and log what they decided with a confidence. The orientation model auto-updates (user's choice, not pinned): downloads must match the SHA-256 the hub publishes, must load and return four values, and the version used goes in `negconv_log.json`; `orient.TESTED` is the fallback. Unsure = follow the roll if enough frames are sure, and mark it for checking; otherwise leave the picture alone (`orient.decide_turns`). Check each model's licence: several film/white-balance models are non-commercial or all rights reserved.

## Working conventions

- Any change to conversion maths must be checked with `pytest -q`; tests score results numerically against simulated originals. Add/extend simulator cases in `filmsim.py` rather than needing real scans. Tests must not use the network or write to `~/.negconv`: use a fake (`_FakeUpright`); the real-model test is skipped unless the model is already in `~/.negconv/models`.
- Keep each frame's decisions recorded in `negconv_log.json` (`FrameReport`) when adding new measured or decided values. Crop problems: look at `positives/frames_check.jpg` first (green = detected, orange = taken from the roll).
- Profile numbers in `profiles.json` are hand-set starting points, not measurements.
- Performance: LibRaw's demosaic (7 s per 26 MP X-Trans frame, one core) used to be 80 % of the time; `io.load_ahead` runs it on threads (rawpy releases the GIL), output is byte-identical. The conversion itself takes 0.3 s (colour, table) to 1.1 s (B&W) per 26 MP frame on the main thread, most of it now `_look` (saturation, sharpening); so whole rolls are bound by decoding, peak memory 6 GB (B&W) to 8 GB (colour). Watch memory when adding full-resolution intermediates. Profile before optimising, and compare output files with `cmp`.

## Not supported yet

Slide auto-detection (needs `-f`), repair of dark scratches, mirrored-film detection, colour calibration matrices. Roadmap in `docs/GUIDE.md`: calibrate → real-scan test set → C++ core (pybind11, Python stays the reference) → GUI → extras.
