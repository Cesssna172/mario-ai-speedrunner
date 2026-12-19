import json
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from ai.evolution import HIDDEN, INPUTS, Controller, approach_choices, ledge_children, population
from ai.rewards import Tracker
from emulator.pool import ACTIONS, ROOT
from vision.screen import locate


def test_red_enemy_cannot_earn_progress_after_fall():
    folder = ROOT / "checkpoints/before-vision-000252/evolution-20"
    if not (folder / "completed.json").exists() or not (ROOT / "data/start.png").exists():
        pytest.skip("Needs the original recording of the elevator gap on 1-2")
    report = json.loads((folder / "completed.json").read_text())
    with zipfile.ZipFile(folder / report["film"]) as film:
        def image(frame):
            png = np.frombuffer(film.read(f"{frame // 6 - 1:06}.png"), np.uint8)
            return cv2.imdecode(png, cv2.IMREAD_COLOR)

        assert locate(image(4884))[0] == (121, 210)
        assert locate(image(4890), (121, 210)) == (None, False)
        assert locate(image(4896), (121, 210))[0] == (119, 206)
        assert locate(image(4950), (170, 188)) == (None, False)
        start = cv2.imread(str(ROOT / "data/start.png"))
        t = Tracker(start, yaml.safe_load((ROOT / "config.yaml").read_text()))
        for frame in range(6, 4933, 6):
            t.observe(image(frame), 6, 102400, 180, speed=True)
            if frame < 4932:
                assert not t.done
        assert t.done == "pit" and t.frontier_frame == 4914
        assert t.frontier == 5588


def test_long_fall_explores_takeoff_before_descent():
    trace = np.zeros((32, HIDDEN + 1), np.float32)
    x = np.zeros((32, INPUTS + 1), np.float32)
    motion = x[:, -(8 + len(ACTIONS)):-1 - len(ACTIONS)]
    motion[:, 6] = 1
    y = np.array([191] * 11 + [172, 150, 131, 118, 110, 108, 110, 118, 132,
                              151, 174, 192, 213] + [215] * 8)
    motion[:, 1] = y / 112 - 1
    motion[1:, 3] = np.diff(y) / 40
    motion[-8:, 6] = 0
    choices = list(approach_choices(trace, x, {"reason": "pit"}, 6, 0,
                                    np.random.default_rng(42)))
    assert {8, 9, 10}.issubset({i for i, _ in choices[:4]})
    assert all(i <= 22 for i, _ in choices)


def test_secondary_parent_must_be_on_the_same_route_near_the_gap():
    rng = np.random.default_rng(42)
    genes = population(rng, 20)
    original = genes.copy()
    parent = Controller(original[2])
    inputs = rng.uniform(-0.4, 0.4, (60, INPUTS + 1)).astype(np.float32)
    inputs[:, -1] = 1
    h = np.tanh(inputs @ parent.hidden)
    actions = (h @ parent.output[:-1] + parent.output[-1]).argmax(1)
    best = {"reason": "pit", "level_distance": 2180, "route": ["1-1", "1-2"]}
    stopped = dict(best, reason="stuck", frontier_frame=180, level_distance=2100)
    args = (genes, original[2], inputs, actions)
    assert not ledge_children(*args, dict(stopped, route=["1-1"]), best, 6, rng)
    assert not ledge_children(*args, dict(stopped, level_distance=100), best, 6, rng)
    plans = ledge_children(*args, stopped, best, 6, rng)
    assert len(plans) == 4
    assert np.array_equal(genes[:8], original[:8])
    assert np.array_equal(genes[12:], original[12:])
    for plan in plans:
        child = Controller(genes[plan["slot"]])
        predicted = (np.tanh(inputs @ child.hidden) @ child.output[:-1] + child.output[-1]).argmax(1)
        first = np.flatnonzero(predicted != actions)[0]
        assert first * 6 == plan["frame"] and predicted[first] == plan["action"]


def test_clipped_platform_cannot_replace_falling_avatar():
    frame = np.zeros((224, 256, 3), dtype=np.uint8)
    frame[96:103:2, 242:256] = (32, 50, 181)
    assert locate(frame, (121, 217)) == (None, False)


def test_plateau_explores_before_takeoff():
    trace = np.zeros((40, HIDDEN + 1), np.float32)
    trace[:, -1] = ACTIONS.index("Right A B")
    x = np.zeros((40, INPUTS + 1), np.float32)
    motion = x[:, -(8 + len(ACTIONS)):-1 - len(ACTIONS)]
    motion[:, 6] = 1
    motion[21:25, 1] = -0.2
    plans = list(approach_choices(trace, x, {"reason": "pit"}, 6, 20,
                                  np.random.default_rng(42)))
    assert any(i <= 12 and a == ACTIONS.index("Right B") for i, a in plans[:26])
