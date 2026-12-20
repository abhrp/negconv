# negconv guide

All the details. For a quick start, see the [README](../README.md).

**Using it:** [Options and `roll.json`](#options-and-rolljson) · [Output files](#output-files) · [Output quality](#output-quality) · [Dust and hairs](#dust-and-hairs) · [Contact sheet](#contact-sheet) · [Auto-rotation](#auto-rotation) · [Turning single pictures by hand](#turning-single-pictures-by-hand) · [Slide film (E-6)](#slide-film-e-6) · [Scanning so the automation works](#scanning-so-the-automation-works) · [Speed and memory](#speed-and-memory)

**Behind it:** [How it works](#how-it-works) · [Known limits](#known-limits)

**Developing it:** [Project layout](#project-layout) · [Working on the conversion](#working-on-the-conversion) · [Building a release](#building-a-release) · [Roadmap (and the learning path)](#roadmap-and-the-learning-path)

## Options and `roll.json`

`negconv --help` lists all options with examples, in colour if the terminal can show it (`NO_COLOR=1` switches that off).

Put a `roll.json` next to the scans and just run `negconv <folder>`:

```json
{ "film": "hp5", "push": 2, "contrast": "high", "sharpness": "sharp" }
```

Command-line flags override `roll.json`, which overrides the film profile's defaults.

| Setting | Values | What it does |
|---|---|---|
| `-f / --film` | `portra400`, `kodacolor200`, `lomo800`, `hp5`, `kentmere400`, `fomapan100` … (`--list-films`; Kodak, Fujifilm, Ilford, Kentmere, Lomography, CineStill, Harman, Foma, Rollei, AgfaPhoto) | Film profile. Omit it and colour vs B&W is detected from the film base. |
| `-p / --push` | stops, e.g. `1`, `2`, `-1` (pull) | Adjusts exposure maths, the limit on stretching flat scenes, and grain-aware sharpening. |
| `-c / --contrast` | `low` `normal` `high` or a number | Paper grade. Changing it does not change overall brightness. |
| `-s / --sharpness` | `soft` `normal` `sharp` | Unsharp mask that ignores grain-level detail, or a soft diffusion glow. |
| `--saturation` | multiplier, `1.0` = profile | |
| `--warmth` | `-1` … `+1` | Cooler / warmer. |
| `--exposure` | EV, e.g. `+0.5` | Brighter or darker than auto. |
| `--frame-auto` | `0` … `1` (default `0.5`) | `0` prints every frame like the roll average (snow stays bright, night stays dark); `1` auto-exposes each frame by itself. |
| `--balance` | `auto` `roll` `frame` | Colour balance from the whole roll (default when there are 3 or more frames) or per frame. |
| `--base-from` | a RAW of blank film | Most accurate film-base colour (see below). |
| `--no-crop` | | Keep the film border. |
| `--auto-rotate` | | Turn every picture upright (see below). `--no-auto-rotate` overrides `roll.json`. |
| `--dust` | | Remove dust and hairs (see below). `--keep-dust 5130 5153` leaves single frames alone. |
| `--turn` | `FRAME=DEGREES` ... | Turn finished pictures by hand, e.g. `--turn 5146=90` (see below). |
| `-q / --quality` | `low` `medium` `high` `lossless` | Size and quality of the finished files (see below). Default `lossless`. |
| `--jpeg` | | Also write JPEGs next to the lossless TIFFs. |
| `--title`, `--credit` | text | Roll title (default: the folder's name) and your name or studio, for the contact sheet and in the files. |
| `--camera`, `--lens`, `--developer` | text | Written into the finished files (see below). |
| `--no-contact-sheet` | | Skip the contact sheet. |
| `--preview` | | Half size, JPEG only: quick look at a whole roll. Ignores `--quality`. |
| `-o / --out` | a folder | Where to write results (created if missing). Default `<folder>/positives/`. |

While it works, negconv shows one progress bar for measuring the roll and one for the conversion:

```
Pre-processing  ████████████████████████████████████████  39/39
Converting      ███████████████████░░░░░░░░░░░░░░░░░░░░░  19/39  about 3 min left
```

Notes in between are worth reading: they tell you about problems with the scans, and which pictures to check. What was done to each
picture is in `negconv_log.json`.

## Output files

Outputs go to `<folder>/positives/`, or the folder given with `-o`. Pictures are named **film, scan date (day, month, year), number
in the roll**: `kodak_portra_800_01012027_01.tiff`.

- The film is the profile's name, so give `-f`; without it the name starts with `generic_colour_negative` or `generic_black_white`.
- The date is when the roll's first scan was taken, by the camera's clock. TIFF scans that carry no date use the file's own date.
- The number is the scan's place in its folder, sorted by file name. One frame converted alone keeps its number, but if you add or
  remove scans, the numbers after them move: convert the whole roll again.
- Two rolls of the same film scanned on the same day get the same names. negconv refuses to overwrite one with the other;
  give each roll its own output folder.

Every picture also carries, in EXIF, what photo apps show and search: film and push, frame number, roll title, scan date
(as "digitized"), and, if you give them, camera, lens, developer and credit:

```json
{ "film": "hp5", "push": 2, "camera": "Canon A-1", "lens": "FD 50mm f/1.4", "developer": "D-76 1+1", "credit": "Your Name" }
```

Nothing about the scanning camera is copied, and no place or serial number. The roll title is the folder's name unless you give
`--title`; keep that in mind before you post a picture. The colour profile (sRGB, or grey with the same tone curve) is
embedded too, so apps show the pictures the way they were made. `--turn` keeps all of this.

More files are written there:

- `contact_sheet.pdf` shows the finished roll on one A5 page (see below).
- `dust_check.jpg` (with `--dust`) shows removed dust before and after.
- `frames_check.jpg` is a working overview of every scan with its crop drawn on it. Green means the crop
  was detected; orange means it was taken from the rest of the roll because detection disagreed.
  Look at this first if a crop seems wrong.
- `negconv_log.json` records what was measured and decided for each frame, including the crop
  source and how much of the picture was clipped in the scan.

## Output quality

```bash
negconv ~/scans/roll-042 -q high         # or "quality": "high" in roll.json
```

| Level | File | Size per frame* | For |
|---|---|---|---|
| `low` | JPEG, long side 2048 pixels | 0.4 MB | sending, posting |
| `medium` | JPEG, full size | 2 MB | viewing, small prints |
| `high` | JPEG, full size, very light compression | 4 MB | prints, archive of finished pictures |
| `lossless` | 16-bit TIFF, full size | 24 MB | editing, master files |

\* Average of four 14 MP black-and-white frames with strong grain. Colour TIFFs are about three times as large.

`lossless` keeps every 16-bit value negconv calculated. The TIFFs are ZIP-compressed, which makes them smaller without
changing a pixel. JPEGs have 8 bits per channel, so choose `lossless` if you want to edit the pictures further. The level only
changes the files: every conversion is calculated at full size and 16-bit precision or better, so a lower level is not faster.

Changing the level does not delete pictures from an earlier run; negconv tells you if some are left. `--turn` saves
a JPEG again at high quality, so a turned `low` or `medium` picture becomes about twice as large.

## Dust and hairs

```bash
negconv ~/scans/roll-042 --dust
```

Dust on the film blocks light, so it prints white on negatives and black on slides. A small network that comes with
negconv finds it in the scan, before the inversion, and each spot is filled with matching film from right next to it, so the
grain stays real. It adds about 1 s per frame and runs on your computer.

**Look at `dust_check.jpg` afterwards.** It shows the largest spots of every frame before and after. With simulated dust
on a real T-Max P3200 roll, about 8 in 10 clearly visible spots were found. It leaves the faintest, and some short
straight specks that look like a small light. It can also take real detail that is as sharp and thin as a hair, such as
the rim of a distant wheel; on that roll it changed 2 or 3 tiny spots per frame, hardly visible. If a frame lost something, convert again with `--keep-dust` and its name (or
`"keep_dust": ["5130"]` in `roll.json`).

Only what blocks light is removed, not scratches that print black on a negative, and nothing at `--preview` size. A blower before scanning still beats any software.

The network was trained on simulated dust over public domain photos; `tools/train_dust.py` rebuilds it.

## Contact sheet

```bash
negconv ~/scans/roll-042 --auto-rotate --title "Winter market, Berlin" --credit "Studio Name"
```

Every run ends with a contact sheet of the finished pictures: a PDF for A5 photo paper (upright page, 600 dpi; print
it at 100 %). Frames are in roll order with their number (the one in the finished picture's name) and the name of the scan, and a heading with the film, push, number of frames and scan date. All frames are the same size, six to a
row and always landscape: with `--auto-rotate` landscape shots stand upright and portrait shots lie on their side.
A 36-exposure roll fits on one page; longer rolls continue on more pages. Put `"title"` and `"credit"` in `roll.json` to keep them with the roll. With
`--preview` it is a fast way to see a whole roll before converting it at full size.

## Auto-rotation

```bash
negconv ~/scans/roll-042 --auto-rotate   # or "auto_rotate": true in roll.json
```

A small pretrained model looks at each finished picture and finds which way is up; negconv then turns
it in exact quarter turns, so no pixel is resampled. If the model is less than 85 % sure (night scenes,
plain sky, textures), the frame follows the rest of the roll, because film goes through the camera the same
way every time; the log marks these frames for you to check. With fewer than 5 sure frames to go by, it is left as scanned.
Each frame's turn and confidence are in `negconv_log.json`.

Every `--auto-rotate` run asks Hugging Face for the newest version of the model and downloads it (81 MB,
checksum verified) to `~/.negconv/models/` if it changed. Offline, or if a new version does not work, the last
one that worked is used. `negconv_log.json` records which version turned your pictures; if results change
after an update, look there. Everything runs on your computer; your pictures are not uploaded, and negconv switches off the usage
statistics that ONNX Runtime sends to Microsoft by default. Model:
[deep-image-orientation-detection](https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection) (MIT).

## Turning single pictures by hand

```bash
negconv ~/scans/roll-042 --turn 5146=90 5156=270
```

This turns finished pictures clockwise *from how they look now*, remakes the contact sheet and takes seconds; nothing is
converted again, so other options are ignored. Name a frame by its scan (`_DSF5146`) or its finished picture
(`kodak_tmax_p3200_18112026_28`), or just how either ends (`5146`, `_28`). If the
pictures are not in `<folder>/positives/`, add `-o`. The result is kept in `roll.json` next to the scans, as degrees clockwise
from the scan (`"turns": {"_DSF5146": 270}`), and every later conversion uses it, with or without `--auto-rotate`. It does not notice film scanned from the wrong side (mirrored).

## Slide film (E-6)

Pick a slide profile and negconv treats the roll as positives instead of inverting it:

```bash
negconv ~/scans/roll-043 -f velvia50     # or provia100f, e100, astia100f, fomapanr100, scala50 …
negconv ~/scans/roll-044 -f e6           # generic colour slide
```

A slide is already the finished picture, so negconv reproduces it rather than reinterpreting it:

- **Tones are the slide's own.** Its contrast is kept as it is (default contrast `normal` = no change),
  and there is no auto exposure: a slide you under-exposed stays dark. `--exposure` and `--contrast`
  still work as adjustments on top.
- **White is the brightest highlight on the roll**, shared by every frame, so a foggy or dark slide
  is not stretched to white.
- **Only the scanning light's colour cast is removed**, measured on the highlights across the roll.
  Velvia stays Velvia.
- **Crops come from the black border**: unexposed slide film and slide mounts are black, sprocket
  holes are open light.

There is no auto-detection for slides: without `-f`, negconv assumes a negative. `--base-from` is
not used (blank slide film is black). Scan slides so the **brightest highlight is just below
clipping**; light through sprocket holes may clip.

## Scanning so the automation works

- **RAW, manual exposure, fixed white balance for the whole roll.** The software
  measures the roll as a set. If the camera changed the exposure anyway (aperture priority), negconv
  reads each RAW's shutter speed and ISO and corrects for it, as long as light and aperture stayed the
  same; the log says so. Over-exposed scans still lose shadow detail that no correction brings back.
- **Expose so the clear film base is about 1 stop below clipping.** Check the camera's
  histogram or highlight warning on the clear border between frames: it must not clip.
  Light through sprocket holes may clip; that is ignored. If the clear film itself is clipped,
  the base can't be measured. negconv notices, uses the clip level instead and says so in the
  log, but the thinnest shadows (pushed or under-exposed film especially) print as flat black.
- **Leave a little film border in the frame**, or shoot one frame of blank film
  (the leader works) and pass it with `--base-from`.
- **High-CRI (95+) light source.** Cheap LEDs make colour separation harder than any code can fix.

## Speed and memory

A roll of 39 frames (26 MP, Fujifilm X-Trans) takes about 1½ minutes on an M5 Pro, with `--auto-rotate --dust` about
15 s more. Most of that is LibRaw turning RAW files into images, so negconv decodes up to four scans at the same time while it converts
another. It needs 6 GB of memory for B&W and 8 GB for colour; computers with less than 20 GB decode fewer scans at once.
The need for memory is the main reason to write a C++ core.

## How it works

```
RAW ──LibRaw──► linear camera RGB
  1 density     D = −log10(scan / film_base)     orange mask gone, film is linear in log units
  2 alignment   A = (D − offset) / slope          per channel; neutral shadows + highlights → grey
  3 normalise   x = (A − black) / range           0 = scene black, 1 = scene white
  4 exposure    x ** g                            median tone lands on a fixed output brightness
  5 paper       10^(−print_range·(1 − S(x)))      log exposure → print density → light
  6 look        saturation, sharp/soft, crop      → sRGB, 16-bit TIFF or JPEG
```

A few design decisions are worth knowing about:

- **Crops come from the clear film border.** Every frame is surrounded by clear film (the gap
  between frames, the rebate or the holder opening). Walking outwards from the centre, the first
  rows and columns that are clear almost all the way along are the border. A scene's shadows can be
  as thin as clear film, so pixel density alone can't separate picture from border. A whole line
  of clear film can, and so can the roll: every frame in a holder has the same size, so a frame
  whose crop disagrees with the rest is snapped to the roll's frame.
- **Everything happens in density (log) space.** Film's response is a straight line there,
  so removing the orange mask is a division and fixing colour crossover is a per-channel
  scale + offset.
- **The roll is measured as a whole (two passes).** Pass 1 measures every frame at half
  size; medians across the roll give one film base and one colour balance. A frame
  that really is blue (sky, dusk) stays blue instead of being "corrected" to grey. On a
  simulated 5-frame roll this cut the colour error on grey patches about fourfold
  (average channel spread 0.073 → 0.019) compared with balancing each frame alone.
- **The colour balance anchors on whole pixels.** It takes the darkest and brightest 0.5 % of pixels
  rather than a separate percentile per channel, so a red jumper can't define the red channel's white point.
- **The paper model gives faithful tone.** With contrast `k = 0` the print reproduces scene tones
  1:1; `normal` adds a gentle S-curve. On simulated rolls, correctly exposed frames land within
  about 0.02–0.045 mean absolute error (on a 0–1 scale) of the original images.
- **Push/pull matters less than you'd think.** Each negative's density range is measured,
  so extra development contrast is compensated automatically. Push mainly changes the
  exposure maths, flat-scene limits and sharpening (less, because pushed film has more grain).
  Tests confirmed that heavier "push correction" made results *worse*.

## Known limits

- Profile numbers are hand-set starting points, not measurements.
- Inversion runs in camera-native RGB with no colour matrix, so hues are close but not exact
  until you calibrate (step 1 of the [roadmap](#roadmap-and-the-learning-path)).
- Dust removal has not been tried on real colour film or slides yet, and dark scratches are not repaired. Slides must be selected with `-f` (no auto-detection).
- Slide white is the roll's brightest highlight, not the film's Dmin (a slide roll has no clear film
  to measure). A roll with no bright highlights at all prints a little brighter than projected.
- Per-frame balance (single frames, or `--balance frame`) can drift on scenes dominated
  by one colour. Converting whole rolls avoids this.

## Project layout

```
negconv/
  io.py          load RAW/TIFF as linear float32, save TIFF/JPEG
  analysis.py    film base, colour vs B&W, picture-area detection, density
  pipeline.py    the stages above + two-pass roll processing
  tone.py        paper curve, auto exposure, saturation, sharp/soft
  contact.py     contact sheet (PDF, A5)
  fonts/         Inter, for the contact sheet (SIL Open Font License)
  dust.py        find and fill dust (models/dust.onnx)
  tags.py        colour profile and EXIF of the finished files
  turns.py       turn single finished pictures by hand
  naming.py      names of the finished pictures, finding a frame by name
  progress.py    progress bars for the command line
  orient.py      optional auto-rotation model (download, predict, turn)
  profiles.py    film profiles + look → concrete numbers
  profiles.json  the film stocks (edit, or add ~/.negconv/profiles.json)
  cli.py         command line, roll.json handling
  colours.py     colours for --help
tests/
  filmsim.py     film + camera-scan simulator (characteristic curves, orange mask, push, sprocket holes)
  test_pipeline.py, test_tools.py, test_next_version.py
tools/
  score.py       colour error against a simulated ColorChecker
  stopwatch.py   time per conversion stage, and a check that pixels stay the same
  build_package.py, next_version.py   build a release and set its version number
  train_dust.py  train the dust model
```

Run the tests with `pip install -e ".[dev]" && pytest -q`.

## Working on the conversion

Two tools show whether a change helps:

```bash
python tools/score.py                                        # colour error of a simulated ColorChecker
python tools/score.py --crosstalk --patches                  # with more realistic dyes, patch by patch
python tools/stopwatch.py scan.RAF --save /tmp/before.npy    # time per stage; keeps the result
python tools/stopwatch.py scan.RAF --compare /tmp/before.npy # after your change: faster, and the same pixels?
```

A change for quality should lower the score *and* look better on real scans. A change for speed
should leave the pixels the same.

## Building a release

```bash
python tools/build_package.py            # writes the wheel and source archive to dist/
```

This builds from a clean copy of the repository and checks that everything needed is inside, and the orientation model is not.

It also sets the version number, by comparing the code with the last version in git:

| Since the last version | Version |
|---|---|
| nothing in the package changed (only docs, tests or tools) | stays |
| something people rely on is gone or has another default: a command-line option or one of its values, a setting, a film profile; or a commit message says `BREAKING CHANGE` | next major, `1.2.0` → `2.0.0` |
| anything else | next minor, `1.2.0` → `1.3.0` |

It can't see every breaking change, such as different file names or different looking pictures. Write `BREAKING CHANGE` in the commit
message for those, or decide yourself with `--bump major`, `--bump minor` or, for small changes, `--bump patch` (`1.2.0` → `1.2.1`). Building twice does not count twice. The new number is
written to `negconv/__init__.py` and the README; commit both before publishing.

GitHub also builds every push to `main` (`.github/workflows/package.yml`): it runs the tests and puts the wheel and source archive
on the repository's Releases page.

| Pushed | On the Releases page |
|---|---|
| a new version number, as written by `build_package.py` | release `v0.5.0` |
| changes in the package, but no new version number yet | pre-release `v0.5.0.dev7`; 7 is the number of the workflow run |
| nothing new in the package (only docs, tests or tools) | nothing; the files stay with the workflow run for 30 days |

To publish on PyPI: `twine check dist/*`, then `twine upload dist/*`. PyPI never lets you replace a version, so try TestPyPI first
(`twine upload -r testpypi dist/*`).

## Roadmap (and the learning path)

1. **Calibrate (Python).** Shoot a ColorChecker on each stock you use, scan it, and fit a
   3×3 matrix per stock in density space plus per-channel curves. Store them in
   `profiles.json`. This is what turns "close" into "right".
2. **Real-scan test set.** Keep 10–20 of your own scans with hand-corrected targets and score
   every change against them, the same way `tests/` does with simulated scans.
3. **C++ core.** Port `analysis.py`, `pipeline.render` and `tone.py` (LibRaw, OpenCV or Eigen,
   LittleCMS for ICC output). Expose it to Python with pybind11 and keep the Python version as
   the reference: the existing tests should pass against both, pixel for pixel within tolerance.
4. **GUI.** Qt (C++) or PySide6: a roll grid, and per-frame overrides saved back to `roll.json`.
   Previews use the half-size pass that already exists.
5. **Extras.** Scratch repair, reading DX edge codes to pick the
   profile automatically.
