"""Build the publishable package: python tools/build_package.py [--bump major|minor|patch] [--dev N]

First sets the version number from what changed since the last one (see
next_version.py). --bump overrules that. --dev N is for GitHub (see
.github/workflows/package.yml): a version that is not committed yet is built as
development version N of it, such as 0.5.0.dev7, which pip ranks below 0.5.0.

Builds a wheel and a source archive in dist/ from a clean copy of the repository, so
stray files never end up in a release, and checks what is inside. The orientation
model (81 MB) stays out: negconv downloads it on first use. The dust model is
part of the package, since it is small and published nowhere else. Builds of other
versions are removed from dist/.
Needs `pip install -e ".[dev]"`. Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import next_version

ROOT = Path(__file__).resolve().parents[1]
MAX_MB = 5          # more means that something large slipped in
REQUIRED = ["negconv/models/dust.onnx", "negconv/profiles.json", "negconv/fonts/Inter.ttf", "negconv/fonts/Inter-OFL.txt"]


def copy_repository(to: Path) -> None:
    """Every file that is, or could be, committed."""
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, check=True, capture_output=True, text=True).stdout
    for name in filter(None, listed.split("\0")):
        if (ROOT / name).is_file():
            (to / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, to / name)


def check(path: Path) -> None:
    """Stop if a file is missing, differs from the repository, or does not belong in the archive."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            content = {n: z.read(n) for n in z.namelist()}
    else:
        with tarfile.open(path) as t:
            content = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    for name in REQUIRED + [f"negconv/{p.name}" for p in (ROOT / "negconv").glob("*.py")]:
        if name not in content:
            raise SystemExit(f"{path.name}: {name} is missing")
        if content[name] != (ROOT / name).read_bytes():
            raise SystemExit(f"{path.name}: {name} has the wrong content")
    for licence in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if not any(Path(n).name == licence for n in content):
            raise SystemExit(f"{path.name}: {licence} is missing")
    models = {n for n in content if n.endswith((".onnx", ".pth"))}
    if models != {"negconv/models/dust.onnx"}:
        raise SystemExit(f"{path.name}: unexpected models {sorted(models)}; only dust.onnx belongs in the package")
    size = path.stat().st_size / 1e6
    if size > MAX_MB:
        raise SystemExit(f"{path.name}: {size:.1f} MB, expected less than {MAX_MB}")
    print(f"  {path}  ({size:.1f} MB, {len(content)} files)")


def mark_development(version: str, committed: str, number: int | None) -> str:
    """`version`, or development version `number` of it if the code does not carry that version yet."""
    return version if number is None or version == committed else f"{version}.dev{number}"


def main() -> None:
    p = argparse.ArgumentParser(description="Set the version number and build the package in dist/.")
    p.add_argument("--bump", choices=["major", "minor", "patch"], help="next version, instead of judging by the changes")
    p.add_argument("--dev", type=int, metavar="N", help="number for a development version, if the next version is not committed yet")
    args = p.parse_args()
    version, why = next_version.decide(ROOT, args.bump)
    committed = next_version.read_version((ROOT / next_version.VERSION_FILE).read_text())
    version = mark_development(version, ".".join(map(str, committed)), args.dev)
    print(f"negconv {version}\n  " + "\n  ".join(why))
    next_version.write(ROOT, version)
    with tempfile.TemporaryDirectory() as tmp:
        copy_repository(Path(tmp))
        subprocess.run([sys.executable, "-m", "build", "--outdir", str(ROOT / "dist"), tmp],
                       check=True, stdout=subprocess.DEVNULL)
    built = {ROOT / "dist" / f"negconv-{version}-py3-none-any.whl", ROOT / "dist" / f"negconv-{version}.tar.gz"}
    for path in sorted(built):
        check(path)
    for old in {*(ROOT / "dist").glob("negconv-*.whl"), *(ROOT / "dist").glob("negconv-*.tar.gz")} - built:
        old.unlink()        # or "twine upload dist/*" would publish it too
        print(f"  removed the earlier build {old.name}")
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *next_version.PACKAGED], cwd=ROOT).returncode:
        print(f"  commit the changes, with {next_version.VERSION_FILE} and README.md, before publishing this version")


if __name__ == "__main__":
    main()
