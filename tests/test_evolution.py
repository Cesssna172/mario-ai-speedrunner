import json
from pathlib import Path

import numpy as np
import pytest

from ai.evolution import (
    HIDDEN,
    INPUTS,
    Controller,
    breed,
    focus_mutations,
    population,
    quality,
    redirect,
)
from dashboard.race import Reel
from emulator.pool import ACTIONS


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


def test_targeted_children_preserve_earlier_decisions_and_rng():
    rng = np.random.default_rng(92)
    original = population(rng, 20)
    hidden = rng.uniform(-1, 1, (80, HIDDEN)).astype(np.float32)

    def decisions(genome):
        output = Controller(genome).output
        return (hidden @ output[:-1] + output[-1]).argmax(axis=1)

    actions = decisions(original[0])
    trace = np.column_stack((hidden, actions)).astype(np.float32)
    saved = json.loads(json.dumps(rng.bit_generator.state))
    result = {"frontier_frame": 438, "reason": "death"}
    children = original.copy()
    plans = focus_mutations(children, trace, result, 6, 8, rng)
    assert len(plans) == 14
    assert np.array_equal(children[0], original[0])
    assert np.array_equal(children[15:], original[15:])
    for plan in plans:
        child = children[plan["slot"]]
        assert np.array_equal(Controller(child).hidden, Controller(original[0]).hidden)
        actual = decisions(child)
        first = np.flatnonzero(actual != actions)[0]
        assert first * 6 == plan["frame"]
        assert actual[first] == plan["action"]
    rng.bit_generator.state = saved
    resumed = original.copy()
    assert focus_mutations(resumed, trace, result, 6, 8, rng) == plans
    assert np.array_equal(resumed, children)


def test_no_trace_or_conflicting_decisions_preserve_fallback():
    rng = np.random.default_rng(23)
    genes = population(rng, 20)
    before = genes.copy()
    assert focus_mutations(genes, None, {}, 6, 0, rng) == []
    trace = np.zeros((2, HIDDEN + 1), np.float32)
    trace[:, -1] = Controller(genes[0]).output[-1].argmax()
    other = (int(trace[-1, -1]) + 1) % Controller(genes[0]).output.shape[1]
    assert redirect(genes[0], trace, 1, other) is None
    assert np.array_equal(genes, before)


def test_pit_children_diverge_before_falling_and_do_not_repeat():
    rng = np.random.default_rng(42)
    original = population(rng, 20)
    x = rng.uniform(-0.4, 0.4, (60, INPUTS + 1)).astype(np.float32)
    x[:, -1] = 1
    motion = x[:, -(8 + len(ACTIONS)):-1 - len(ACTIONS)]
    motion[:, 1] = 191 / 112 - 1
    motion[:, 6] = 1
    motion[-6:, 1] = 212 / 112 - 1
    motion[-3:, 6] = 0

    def run(genome):
        net = Controller(genome)
        hidden = np.tanh(x @ net.hidden)
        actions = (hidden @ net.output[:-1] + net.output[-1]).argmax(1)
        return hidden, actions

    hidden, actions = run(original[0])
    trace = np.column_stack((hidden, actions)).astype(np.float32)
    result = {"reason": "pit", "frontier_frame": 342, "playable_frame": 120}
    recent = set()
    for _ in range(2):
        children = original.copy()
        plans = focus_mutations(children, trace, result, 6, 4, rng, x, recent)
        assert len(plans) == 14
        assert np.array_equal(children[0], original[0])
        assert np.array_equal(children[15:], original[15:])
        for plan in plans:
            _, actual = run(children[plan["slot"]])
            k = np.flatnonzero(actual != actions)[0]
            assert 20 <= k < len(x) - 6
            assert k * 6 == plan["frame"] and actual[k] == plan["action"]
            assert (k, actual[k]) not in recent
            recent.add((k, actual[k]))


def test_pit_with_no_visible_approach_keeps_normal_children():
    rng = np.random.default_rng(15)
    genes = population(rng, 20)
    before = genes.copy()
    trace = np.zeros((24, HIDDEN + 1), np.float32)
    inputs = np.zeros((24, INPUTS + 1), np.float32)
    result = {"reason": "pit", "frontier_frame": 132}
    assert not focus_mutations(genes, trace, result, 6, 1, rng, inputs)
    assert np.array_equal(genes, before)
