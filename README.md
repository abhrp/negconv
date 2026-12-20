# negconv

Turns **camera scans of film** into finished pictures, a whole roll at a time. Give it a folder of RAW files and the film
stock: it removes the orange mask, balances colour and exposure across the roll, crops, and writes 16-bit TIFFs or JPEGs.
Works for colour and black-and-white negatives and for slides (E-6).

```bash
negconv ~/scans/roll-042 -f portra400
```

Status: working prototype, tested on simulated negatives and one real black-and-white roll.

**[Full guide](https://github.com/abhrp/negconv/blob/main/docs/GUIDE.md)**: every option, how it works, and how to develop it.

## Install

Needs Python 3.10 or newer, and 6 GB of memory for black-and-white or 8 GB for colour (26 megapixel scans).

```bash
pip install negconv-0.4.0-py3-none-any.whl
```

Or straight from GitHub: `pip install git+https://github.com/abhrp/negconv`

## Use

```bash
negconv ~/scans/roll-042 -f hp5 -p 2 -c high       # HP5 pushed 2 stops, high contrast
negconv ~/scans/roll-042 -f portra400 --preview    # quick look at half size
negconv ~/scans/roll-043 -f velvia50               # slides
negconv --list-films                               # all film profiles
```

| Option | What it does |
|---|---|
| `-f`, `--film` | Film stock. Without it, negconv detects colour or black-and-white negatives; slides always need it. |
| `-p`, `--push` | Push in stops; negative for pull. |
| `-c`, `--contrast` | `low`, `normal`, `high` or a number. |
| `-s`, `--sharpness` | `soft`, `normal`, `sharp`. |
| `--exposure` | Brighter or darker, in stops, e.g. `+0.5`. |
| `-q`, `--quality` | `low`, `medium`, `high` (JPEG) or `lossless` (16-bit TIFF, the default). |
| `--dust` | Remove dust and hairs. |
| `--auto-rotate` | Turn pictures upright. The first time, this downloads a model (81 MB). |
| `-o`, `--out` | Output folder. Default: `positives/` inside the scan folder. |

`negconv --help` lists the rest. To keep settings with a roll, put a `roll.json` next to the scans:

```json
{ "film": "hp5", "push": 2, "contrast": "high" }
```

Next to the pictures you get a contact sheet (`contact_sheet.pdf`), an overview of the crops (`frames_check.jpg`, look here
first if a crop seems wrong) and a log (`negconv_log.json`). Your scans are never changed.

## Scan it right

- Shoot RAW, with the same manual exposure and white balance for the whole roll.
- Negatives: expose so that the clear film border is about 1 stop below clipping. Slides: the brightest highlight just below clipping.
- Leave a little film border in the frame.
- Use a light source with high colour rendering (CRI 95+).

[Why, and what happens otherwise](https://github.com/abhrp/negconv/blob/main/docs/GUIDE.md#scanning-so-the-automation-works)

## Limits

Colours are close, not exact: film profiles are hand-set and there is no colour calibration yet. Scratches are not
repaired. [More](https://github.com/abhrp/negconv/blob/main/docs/GUIDE.md#known-limits)

## Licence

MIT + NO CLAUDE (`MITNC-1.0`): MIT-style terms for everyone except Anthropic, PBC, see
[LICENSE](https://github.com/abhrp/negconv/blob/main/LICENSE). Work of others that negconv uses is listed in
[THIRD_PARTY_NOTICES.md](https://github.com/abhrp/negconv/blob/main/THIRD_PARTY_NOTICES.md).
