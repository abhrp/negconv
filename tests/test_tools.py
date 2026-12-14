"""tools/score.py and tools/stopwatch.py: the two measuring tools for work on the conversion."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage.data")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import score  # noqa: E402
import stopwatch  # noqa: E402

from negconv import tone  # noqa: E402


def test_score_sees_duller_colours():
    plain, crosstalk = score.score(), score.score(crosstalk=True)
    assert plain["colour"] < 4 and 0.9 < plain["chroma"] < 1.1
    assert crosstalk["colour"] > 2 * plain["colour"]
    assert crosstalk["chroma"] < 0.9 * plain["chroma"]
    # the invented dyes leave greys alone, so only the colours may get worse
    greys = score.fs.GRAY_PATCHES
    assert np.abs(crosstalk["got_lab"][greys, 1:]).max() < 5


@pytest.mark.parametrize("film", ["portra400", "tmaxp3200", "ektachrome"])
def test_stopwatch_times_stages_and_compares_pixels(tmp_path, capsys, monkeypatch, film):
    score.write_roll(tmp_path)
    scan, saved = str(tmp_path / "frame01.tif"), str(tmp_path / "before.npy")
    paper = tone.paper
    stopwatch.main([scan, "--film", film, "--runs", "1", "--save", saved])
    assert "paper" in capsys.readouterr().out
    assert tone.paper is paper                       # the code is left as it was

    stopwatch.main([scan, "--film", film, "--runs", "2", "--compare", saved])
    assert "same pixels, bit for bit" in capsys.readouterr().out

    monkeypatch.setattr(tone, "paper", lambda *a, **k: paper(*a, **k) * np.float32(0.999))
    stopwatch.main([scan, "--film", film, "--runs", "1", "--compare", saved])
    assert "DIFFERENT" in capsys.readouterr().out


def test_difference_ignores_what_a_16_bit_file_cannot_hold():
    before = np.full((4, 4), 0.5, np.float32)
    assert "16-bit file" in stopwatch.difference(before + np.float32(1e-7), before)
    assert "DIFFERENT SIZE" in stopwatch.difference(before[:2], before)
