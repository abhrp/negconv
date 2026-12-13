"""The version number the current code should have, judged by what changed since the last one.

The last version is the latest commit that changed `__version__`. Compared with it:

* nothing in the package changed          -> the same version
* something users rely on is gone or      -> next major version (1.2.0 -> 2.0.0)
  behaves differently by default, or a
  commit message says BREAKING CHANGE
* any other change                        -> next minor version (1.2.0 -> 1.3.0)

Only the interface can be compared automatically: command-line options and their
values, settings (roll.json) with their defaults, and film profiles. Other breaking
changes, such as different file names, need the words BREAKING CHANGE in the commit
message, or --bump major when building. Small changes, such as one more film profile,
can be released as 1.2.0 -> 1.2.1 with --bump patch; this is never chosen automatically.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from io import BytesIO
from pathlib import Path

VERSION_FILE = "negconv/__init__.py"
PACKAGED = ["negconv", "pyproject.toml"]     # a change here is a change for users
_VERSION = re.compile(r'^__version__ = "(\d+)\.(\d+)\.(\d+)"', re.M)

# Run inside a copy of the code, old or new: prints what users rely on.
_INTERFACE = """
import json
from dataclasses import fields
from negconv.cli import build_parser
from negconv.pipeline import Settings
from negconv.profiles import load_profiles
print(json.dumps({
    "option": {o: [a.nargs == 0, sorted(map(str, a.choices or []))]
               for a in build_parser()._actions for o in a.option_strings},
    "setting": {f.name: repr(f.default) for f in fields(Settings)},
    "film": sorted(load_profiles()),
}))
"""


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def read_version(text: str) -> tuple[int, int, int]:
    found = _VERSION.search(text)
    if not found:
        raise SystemExit(f'{VERSION_FILE}: expected a line like __version__ = "1.2.0"')
    return tuple(int(n) for n in found.groups())


def interface(code: Path) -> dict:
    with tempfile.TemporaryDirectory() as home:           # without the film profiles of whoever builds
        env = {**os.environ, "HOME": home, "USERPROFILE": home, "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1"}
        run = subprocess.run([sys.executable, "-c", _INTERFACE], cwd=code, env=env, capture_output=True, text=True)
    if run.returncode:
        raise SystemExit(f"could not compare with the last version; choose with --bump major or --bump minor\n{run.stderr}")
    return json.loads(run.stdout)


def breaking(old: dict, new: dict) -> list[str]:
    """What worked with the old interface and does not, or not in the same way, with the new one."""
    found = []
    for option, (is_flag, choices) in old["option"].items():
        if option not in new["option"]:
            found.append(f"option {option} is gone")
            continue
        now_flag, now_choices = new["option"][option]
        if is_flag != now_flag:
            found.append(f"option {option} {'now needs' if is_flag else 'no longer takes'} a value")
        elif now_choices:
            gone = sorted(set(choices) - set(now_choices))
            if gone or not choices:
                found.append(f"option {option} no longer accepts {', '.join(gone) or 'any value'}")
    for name, default in old["setting"].items():
        if name not in new["setting"]:
            found.append(f"setting {name} is gone")
        elif new["setting"][name] != default:
            found.append(f"setting {name} is now {new['setting'][name]} by default, was {default}")
    return found + [f"film profile {name} is gone" for name in old["film"] if name not in new["film"]]


def _changed(root: Path, base: str) -> bool:
    """Whether the packaged files, as they are on disk, differ from the commit, apart from the version number."""
    if _git(root, "ls-files", "--others", "--exclude-standard", "--", *PACKAGED).strip():
        return True
    names = _git(root, "diff", "--name-only", "-z", base, "--", *PACKAGED).decode().split("\0")
    if any(n for n in names if n and n != VERSION_FILE):
        return True
    old = _git(root, "show", f"{base}:{VERSION_FILE}").decode()
    return _VERSION.sub("", old) != _VERSION.sub("", (root / VERSION_FILE).read_text())


def decide(root: Path, bump: str | None = None) -> tuple[str, list[str]]:
    """The version for the code in `root`, and why. `bump` ("major", "minor" or "patch") overrules the comparison."""
    base = _git(root, "log", "-1", "--format=%H", "-G^__version__ = ", "--", VERSION_FILE).decode().strip()
    last = read_version(_git(root, "show", f"{base}:{VERSION_FILE}").decode())
    here = read_version((root / VERSION_FILE).read_text())
    why = []
    if bump:
        why = [f"--bump {bump}"]
    elif _changed(root, base):
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(fileobj=BytesIO(_git(root, "archive", base, "negconv"))) as t:
                t.extractall(tmp, filter="data")
            why = breaking(interface(Path(tmp)), interface(root))
        if b"BREAKING CHANGE" in _git(root, "log", "--format=%B", f"{base}..HEAD"):
            why.append("a commit message says BREAKING CHANGE")
        bump = "major" if why else "minor"
        why = why or ["changes, but everything that worked before still does"]
    major, minor, patch = last
    new = {"major": (major + 1, 0, 0), "minor": (major, minor + 1, 0), "patch": (major, minor, patch + 1), None: last}[bump]
    if here > new:                   # set by hand, or by an earlier build from the same commit
        new, why = here, [f"already set in {VERSION_FILE}"]
    return ".".join(map(str, new)), [f"since {'.'.join(map(str, last))}: {w}" for w in why or ["no changes in the package"]]


def write(root: Path, version: str) -> bool:
    """Put the version into the code and the README. False if it was there already."""
    path, readme = root / VERSION_FILE, root / "README.md"
    text = path.read_text()
    new = _VERSION.sub(f'__version__ = "{version}"', text)
    readme.write_text(re.sub(r"negconv-\d+\.\d+\.\d+-py3", f"negconv-{version}-py3", readme.read_text()))
    path.write_text(new)
    return new != text
