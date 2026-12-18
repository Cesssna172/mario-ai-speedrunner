import json
from pathlib import Path

import numpy as np
import pytest

from ai.evolution import breed, population, quality
from dashboard.race import Reel


def test_pace_uses_first_arrival_and_preserves_progress():
    fast = dict(level="1-1", reason="stuck", frames=510, distance=530,
                frontier_frame=330, reward=0)
    slow = dict(fast, frontier_frame=480, frames=480, reward=500)
    assert quality(fast) > quality(slow)
    assert quality(fast) > quality(dict(slow, distance=535))
    assert quality(dict(fast, distance=768, frontier_frame=2100)) > quality(fast)
    assert quality(dict(fast, reason="death", frames=330)) < quality(fast)


def test_fastest_finish_beats_points_and_shortcuts_beat_longer_runs():
    best = dict(level="8-4", reason="win", frames=19991, reward=10, distance=11000)
    assert quality(best) > quality(dict(best, frames=19992, reward=5000, distance=25000))
    assert quality(best) > quality(dict(best, frames=8000, reason="death"))


def test_selection_and_elitism():
    rng = np.random.default_rng(92)
    before = population(rng, 40)
    scores = [
        dict(level="1-1", reason="death", distance=i, frames=50, reward=1)
        for i in range(40)
    ]
    scores[8]["level"] = "1-2"
    after = breed(before, scores, rng, 0.1, 0.2)
    assert np.array_equal(after[:2], before[[8, 39]])
    assert not np.array_equal(before[2:], after[2:])


def test_recorded_generations_and_reel():
    folder = Path(__file__).resolve().parents[1]
    path = folder / "logs/evolution-check.jsonl"
    if not path.exists():
        pytest.skip("local two-generation run required")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert (
        rows[0]["offspring_sha256"]
        == rows[1]["parent_sha256"]
        != rows[0]["parent_sha256"]
    )
    assert rows[0]["best"] == rows[1]["episodes"][0]
    history = Reel()
    for name in rows[1]["waves"]:
        history.load(folder / "checkpoints/evolution-check" / name)
    assert len({i for i, *rest in history.timeline[6]}) == 20
    assert len(history.sprites) > 1
