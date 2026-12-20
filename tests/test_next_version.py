"""tools/next_version.py: the version number follows from what changed."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import next_version as nv  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("git"), reason="needs git")


class _Repo:
    """A copy of negconv in a git repository of its own, at version 1.4.0."""

    def __init__(self, root: Path):
        self.root = root
        shutil.copytree(REPO / "negconv", root / "negconv", ignore=shutil.ignore_patterns("__pycache__", "*.ttf", "*.onnx"))
        for name in ("pyproject.toml", "README.md"):
            shutil.copy(REPO / name, root)
        (root / ".gitignore").write_text("__pycache__/\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        nv.write(root, "1.4.0")
        self.commit("Version 1.4.0")

    def commit(self, message):
        for args in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                                     "commit", "-q", "--allow-empty", "-m", message]):
            subprocess.run(["git", *args], cwd=self.root, check=True)

    def edit(self, name, old, new):
        text = (self.root / name).read_text()
        assert text.count(old) == 1, (name, old)
        (self.root / name).write_text(text.replace(old, new))

    def decide(self, bump=None):
        version, why = nv.decide(self.root, bump)
        return version, " / ".join(why)


@pytest.fixture
def repo(tmp_path):
    return _Repo(tmp_path)


def test_without_changes_the_version_stays(repo):
    assert repo.decide() == ("1.4.0", "since 1.4.0: no changes in the package")
    (repo.root / "README.md").write_text("other words, negconv-1.4.0-py3-none-any.whl")
    (repo.root / "notes.txt").write_text("not part of the package")
    repo.commit("Docs")
    assert repo.decide()[0] == "1.4.0"


def test_other_changes_are_minor_and_building_twice_counts_once(repo):
    repo.edit("negconv/cli.py", '    g.add_argument("--profiles"', '    g.add_argument("--new-option")\n    g.add_argument("--profiles"')
    assert repo.decide()[0] == "1.5.0"
    (repo.root / "README.md").write_text("pip install negconv-1.4.0-py3-none-any.whl")
    assert nv.write(repo.root, "1.5.0")
    assert "negconv-1.5.0-py3" in (repo.root / "README.md").read_text()
    assert repo.decide()[0] == "1.5.0"                              # not committed yet, built again
    repo.commit("New option")
    assert repo.decide()[0] == "1.5.0"                              # the last version is now this one
    (repo.root / "negconv" / "extra.py").write_text("")             # not even added to git
    assert repo.decide()[0] == "1.6.0"


@pytest.mark.parametrize("name, old, new, reason", [
    ("negconv/cli.py", '"-c", "--contrast"', '"-c", "--grade", dest="contrast"', "option --contrast is gone"),
    ("negconv/cli.py", 'choices=["soft", "normal", "sharp"]', 'choices=["soft", "sharp"]', "--sharpness no longer accepts normal"),
    ("negconv/cli.py", '"--preview", action="store_true"', '"--preview", type=float', "--preview now needs a value"),
    ("negconv/pipeline.py", 'quality: str = "lossless"', 'quality: str = "high"', "setting quality is now 'high' by default"),
    ("negconv/profiles.json", '"hp5"', '"hp5plus"', "film profile hp5 is gone"),
])
def test_breaking_changes_are_major(repo, name, old, new, reason):
    repo.edit(name, old, new)
    repo.commit("Change something")
    version, why = repo.decide()
    assert version == "2.0.0" and reason in why


def test_commit_message_or_flag_can_decide(repo):
    repo.edit("negconv/naming.py", "class RollNumbers", "# other file names\nclass RollNumbers")
    repo.commit("Name files differently\n\nBREAKING CHANGE: pictures have other names")
    assert repo.decide()[0] == "2.0.0"
    assert repo.decide("minor") == ("1.5.0", "since 1.4.0: --bump minor")
    assert repo.decide("patch") == ("1.4.1", "since 1.4.0: --bump patch")
    nv.write(repo.root, "3.0.0")                                    # set by hand: never lowered
    assert repo.decide()[0] == "3.0.0"


def test_version_that_is_not_committed_is_a_development_version():
    """GitHub builds every push (.github/workflows/package.yml)."""
    import build_package as bp

    assert bp.mark_development("1.5.0", "1.4.0", 7) == "1.5.0.dev7"     # the package changed since 1.4.0
    assert bp.mark_development("1.4.0", "1.4.0", 7) == "1.4.0"          # 1.4.0 itself
    assert bp.mark_development("1.5.0", "1.4.0", None) == "1.5.0"       # built by hand
