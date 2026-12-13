"""Names of the finished pictures: film, scan date and number in the roll, e.g. kodak_portra_800_01012027_01."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .io import read_date, scans_in


def film_slug(name: str) -> str:
    """'Kodak T-Max P3200' -> 'kodak_tmax_p3200'. Remarks in brackets and second names after a slash are left out."""
    name = re.sub(r"\(.*?\)", " ", name).split(" / ")[0]
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"[-']", "", name)).strip("_") or "film"


@dataclass(frozen=True)
class RollNumbers:
    """Number of every scan in its roll, and the roll's scan date.

    Both come from the scan folder rather than from the scans given, so converting
    a single frame again writes the same name as converting the whole roll.
    """
    date: datetime
    numbers: list[int]
    digits: int

    @classmethod
    def of(cls, paths: list[Path]) -> "RollNumbers":
        if len({p.absolute().parent for p in paths}) == 1:
            roll = [f.name for f in scans_in(paths[0].parent)]
            for p in paths:
                if p.name not in roll:
                    raise ValueError(f"Unsupported file type: {p.name}")
            first = paths[0].with_name(roll[0])
            numbers = [roll.index(p.name) + 1 for p in paths]
        else:
            roll, first = paths, paths[0]
            numbers = list(range(1, len(paths) + 1))
        date = read_date(first) or datetime.fromtimestamp(first.stat().st_mtime)
        return cls(date, numbers, max(2, len(str(len(roll)))))

    def endings(self) -> list[str]:
        """The part of each name that does not depend on the film: '01012027_01'."""
        return [f"{self.date:%d%m%Y}_{n:0{self.digits}d}" for n in self.numbers]

    def names(self, film: str) -> list[str]:
        return [f"{film_slug(film)}_{end}" for end in self.endings()]


def match_frame(name: str, scans: list[str], outputs: list[str]) -> int:
    """Index of the frame a user means, by its scan (_DSF5146) or its finished picture (..._01012027_28).

    Both can be given with or without extension, or shortened to how the name ends
    (5146, _28). `outputs` are names of finished pictures, or just their endings.
    """
    wanted = name.strip().lower()
    low_scans, low_outputs = [s.lower() for s in scans], [o.lower() for o in outputs]
    for full in (wanted, Path(wanted).stem):
        if full in low_scans:
            return low_scans.index(full)
        if hits := [i for i, o in enumerate(low_outputs) if full == o or full.endswith("_" + o)]:
            return hits[0]
    hits = [i for i, (s, o) in enumerate(zip(low_scans, low_outputs))
            if wanted and (s.endswith(wanted) or o.endswith(wanted))]
    if len(hits) != 1:
        found = ", ".join(f"{scans[i]} (picture {outputs[i].rsplit('_', 1)[-1]})" for i in hits[:5])
        raise ValueError(f"'{name}' matches " + (f"several frames: {found}" if hits else "no frame")
                         + f"; use the name of the scan, e.g. {scans[0]}, or of the finished picture")
    return hits[0]
