"""Colours for the --help text.

Only the terminal's own sixteen colours are used, so they fit light and dark themes.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import TextIO

HEADING, OPTION, VALUE, STRONG, FAINT = "1;35", "1;36", "32", "1", "2"   # magenta, cyan, green, bold, dim
_OPTION = r"(?<![\w-])--?[A-Za-z][\w-]*"


def wanted(out: TextIO) -> bool:
    """Colours are for people: not for files and pipes, and not if switched off (https://no-color.org)."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM") == "dumb" or (os.name == "nt" and not os.environ.get("WT_SESSION")):
        return False                              # the old Windows console shows the codes as text
    return out.isatty()


def _paint(text: str, colour: str) -> str:
    return f"\033[{colour}m{text}\033[0m" if text else ""


def _options(text: str) -> str:
    return re.sub(_OPTION, lambda m: _paint(m[0], OPTION), text)


def _left_column(text: str) -> str:
    """'-f FILM, --film FILM': the options in one colour, what to fill in in another."""
    return re.sub(rf"(?P<option>{_OPTION})|[A-Z][A-Z=]+", lambda m: _paint(m[0], OPTION if m["option"] else VALUE), text)


def colour_help(text: str) -> str:
    """The plain help text with colours. Nothing else changes, so the columns stay aligned."""
    lines, section = [], ""
    for line in text.split("\n"):
        if m := re.fullmatch(r"usage: (\S+)(.*)", line):
            line = f"{_paint('usage:', HEADING)} {_paint(m[1], STRONG)}{_left_column(m[2])}"
        elif m := re.fullmatch(r"(\w[^.]*):", line):
            section, line = m[1], _paint(line, HEADING)
        elif section == "examples" and (m := re.fullmatch(r"  (negconv)(.*?)(   +.*)?", line)):
            line = f"  {_paint(m[1], STRONG)}{_options(m[2])}{_paint(m[3] or '', FAINT)}"
        elif m := re.fullmatch(r"  (\S.*?)(  .*)?", line) if section != "examples" else None:
            line = f"  {_left_column(m[1])}{_options(m[2] or '')}"
        else:
            line = _options(line)
        lines.append(line)
    return re.sub(r"\(default:[^)]*\)", lambda m: _paint(m[0], FAINT), "\n".join(lines))


class ColourParser(argparse.ArgumentParser):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.color = False                        # Python 3.14 has colours of its own

    def _print_message(self, message: str, file: TextIO | None = None) -> None:
        file = file or sys.stderr
        if message and message.startswith("usage:") and wanted(file):
            message = colour_help(message)
        super()._print_message(message, file)
