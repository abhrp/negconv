"""Progress bars for the command line: one line per step, redrawn in place."""
from __future__ import annotations

import shutil
import sys
import time
from typing import TextIO

LABEL_W = 14    # so the bars of all steps line up
BAR_W = 40


class Progress:
    """Where one step of a roll stands. This one shows nothing: for use as a library, and in tests."""

    def __init__(self, label: str, total: int):
        self.label, self.total, self.done = label, total, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def advance(self) -> None:
        self.done += 1


class ProgressBar(Progress):
    """Converting      ██████████░░░░░░░░░░  12/39  about 3 min left"""

    def __init__(self, label: str, total: int, out: TextIO | None = None):
        super().__init__(label, total)
        self._out = out or sys.stdout
        self._live = self._out.isatty()     # in a file or a pipe, only the end result is written
        self._shown = 0                     # characters on the line, to wipe what a shorter text leaves
        try:
            "█░".encode(self._out.encoding or "ascii")
            self._full, self._empty = "█", "░"
        except (UnicodeEncodeError, LookupError):
            self._full, self._empty = "#", "-"

    def __enter__(self):
        self._start = time.monotonic()
        if self._live:
            self._draw()
        return self

    def __exit__(self, *exc):
        """Leave the line as it is, also after an error, so the next message starts on its own line."""
        if not self._live:
            self._draw()
        print(file=self._out, flush=True)

    def advance(self) -> None:
        super().advance()
        if self._live:
            self._draw()

    def _time_left(self) -> str:
        if not 0 < self.done < self.total:
            return ""
        left = (time.monotonic() - self._start) / self.done * (self.total - self.done)
        return f"  about {round(left / 60)} min left" if left >= 90 else f"  about {max(1, round(left))} s left"

    def _draw(self) -> None:
        count = f"{self.done:{len(str(self.total))}d}/{self.total}"
        room = shutil.get_terminal_size().columns - 1
        width = max(5, min(BAR_W, room - LABEL_W - len(count) - 4))
        full = width * self.done // max(1, self.total)
        line = f"{self.label:{LABEL_W}s}  {self._full * full}{self._empty * (width - full)}  {count}"
        left = self._time_left()
        if len(line) + len(left) <= room:
            line += left
        print("\r" * self._live + line.ljust(self._shown), end="", file=self._out, flush=True)
        self._shown = len(line)
