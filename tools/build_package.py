"""Build the publishable package, with both models inside: python tools/build_package.py

The orientation model (81 MB) is not kept in git. This fetches the version negconv
is tested with, checks its checksum and builds a wheel and a source archive in dist/
from a clean copy of the repository, so stray files never end up in a release.
Needs `pip install -e ".[dev]"`. Nothing is uploaded.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from negconv import __version__, orient  # noqa: E402

PYPI_LIMIT = 100 * 1024**2      # per file, unless PyPI grants more
REQUIRED = ["negconv/models/dust.onnx", f"negconv/models/{orient.TESTED.file}", "negconv/profiles.json",
            "negconv/fonts/Inter.ttf", "negconv/fonts/Inter-OFL.txt"]


def copy_repository(to: Path) -> None:
    """Every file that is, or could be, committed."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for name in filter(None, listed.split("\0")):
        if (ROOT / name).is_file():
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, to / name)


def check(path: Path) -> None:
    """Stop if a file is missing, differs from the repository, or the archive is too large for PyPI."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            content = {n: z.read(n) for n in z.namelist()}
    else:
        with tarfile.open(path) as t:
            content = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    for name in REQUIRED + [f"negconv/{p.name}" for p in (ROOT / "negconv").glob("*.py")]:
        if name not in content:
            raise SystemExit(f"{path.name}: {name} is missing")
        wanted = (orient.TESTED.sha256 if name.endswith(orient.TESTED.file)
                  else hashlib.sha256((ROOT / name).read_bytes()).hexdigest())
        if hashlib.sha256(content[name]).hexdigest() != wanted:
            raise SystemExit(f"{path.name}: {name} has the wrong content")
    for licence in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if not any(Path(n).name == licence for n in content):
            raise SystemExit(f"{path.name}: {licence} is missing")
    size = path.stat().st_size
    if size > PYPI_LIMIT:
        raise SystemExit(f"{path.name}: {size / 1e6:.0f} MB is more than PyPI accepts")
    print(f"  {path}  ({size / 1e6:.1f} MB, {len(content)} files)")


def main() -> None:
    model = orient.fetch(orient.TESTED)
    with tempfile.TemporaryDirectory() as tmp:
        copy_repository(Path(tmp))
        shutil.copyfile(model, Path(tmp) / "negconv" / "models" / orient.TESTED.file)
        subprocess.run([sys.executable, "-m", "build", "--outdir", str(ROOT / "dist"), tmp],
                       check=True, stdout=subprocess.DEVNULL)
    print(f"negconv {__version__}:")
    for name in (f"negconv-{__version__}-py3-none-any.whl", f"negconv-{__version__}.tar.gz"):
        check(ROOT / "dist" / name)


if __name__ == "__main__":
    main()
