import zipfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from ai import rewards
from ai.anypercent import Shortcuts, opportunity, pace_children
from ai.evolution import Controller, INPUTS, population, quality
from ai.routes import marker
from dashboard.race import cut
from emulator.pool import ROOT
from vision.screen import DIGITS, warp_pipe


def test_castle_dialogue_grants_bounded_wait_and_only_final_castle_wins(monkeypatch):
    frame = np.zeros((224, 256, 3), np.uint8)
    hud = [(1, 1), 0, 321, 0]
    monkeypatch.setattr(rewards, "hud", lambda _: hud)
    monkeypatch.setattr(rewards, "locate", lambda *_: ((48, 191), False))
    monkeypatch.setattr(rewards, "scroll", lambda *_: (0, True))
    monkeypatch.setattr(rewards, "ending", lambda _: True)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    t, frozen, final = [rewards.Tracker(frame, cfg) for _ in range(3)]
    for game in (t, frozen):
        hud[0] = (1, 4)
        for _ in range(80):
            game.observe(frame, 6, 5000, 180)
            assert not game.done
    for _ in range(120):
        frozen.observe(frame, 6, 5000, 180)
        if frozen.done:
            break
    assert frozen.done == "stuck"
    hud[0] = (2, 1)
    t.observe(frame, 6, 5000, 180)
    assert t.route[-1] == "2-1" and t.dialogue_frame is None
    hud[0] = (8, 4)
    for _ in range(3):
        final.observe(frame, 6, 5000, 180)
    assert final.done == "win"


def test_pipe_detection_needs_glyph_and_green_lip():
    frame = np.zeros((224, 256, 3), np.uint8)
    digit = next(k for k, v in DIGITS.items() if v == 8)
    glyph = np.unpackbits(np.frombuffer(digit, np.uint8)).reshape(8, 8)
    frame[96:104, 60:68] = (glyph * 255)[:, :, None]
    assert warp_pipe(frame, 8) is None
    frame[120:126, 54:82] = [0, 217, 137]
    assert warp_pipe(frame, 8) == (68, 111)
    assert warp_pipe(frame, 4) is None


def test_speed_can_outweigh_small_distance_gap_but_not_next_screen():
    fast = dict(level="4-1", frames=6012, frontier_frame=5994, playable_frame=5706,
                distance=6515, level_distance=436, reason="death", reward=0)
    slow = dict(fast, frontier_frame=6132, playable_frame=5874, level_distance=478)
    assert quality(fast) > quality(slow)
    assert quality(fast) < quality(dict(slow, level_distance=512))


def test_shortcut_archive_can_keep_a_detour_and_retire_it(tmp_path):
    from evolve import commit

    rng = np.random.default_rng(16)
    genes = population(rng, 30)
    before = genes.copy()
    net = Controller(genes[0])
    x = rng.normal(0, .3, (80, INPUTS + 1)).astype(np.float32)
    x[:, -1] = 1
    hidden = np.tanh(x @ net.hidden)
    actions = (hidden @ net.output[:-1] + net.output[-1]).argmax(1)
    net.inputs = list(x)
    net.trace = np.column_stack((hidden, actions))
    t = SimpleNamespace(route=["1-1", "1-2"], entering=False, done="", pos=(47, 143),
                        distance=5500, base=3000, pipe_target=(46, 143), frames=360)
    search = Shortcuts(tmp_path, commit)
    candidates = {}
    search.consider(candidates, t, 0)
    t.pos = (180, 143)
    assert opportunity(t)[1] < candidates["1-2"][0]
    search.save(candidates, [net], genes, 6)
    search = Shortcuts(tmp_path, commit)
    result = dict(route=["1-1", "1-2", "1-3", "1-4"], reason="stuck")
    plans = search.children(genes, result, 6, rng, dict(generation=1))
    assert len(plans) == 8 and np.array_equal(genes[:16], before[:16])
    assert np.array_equal(genes[24:], before[24:])
    for plan in plans:
        child = Controller(genes[plan["slot"]])
        actual = (np.tanh(x @ child.hidden) @ child.output[:-1] + child.output[-1]).argmax(1)
        first = np.flatnonzero(actual != actions)[0]
        assert first * 6 == plan["frame"] and actual[first] == plan["action"]
    result["route"] = ["1-1", "1-2", "4-1"]
    assert not search.children(genes, result, 6, rng, dict(generation=2))
    x[:, 216] = 0
    assert not pace_children(genes, x, net.trace, dict(splits=[[256, 420]]), 6, rng)


def test_native_warp_recording():
    path = ROOT / "data/verify-any.zip"
    if not path.exists() or not (ROOT / "data/start.png").exists():
        pytest.skip("Needs local Any% recording")
    t = rewards.Tracker(cv2.imread(str(ROOT / "data/start.png")),
                        yaml.safe_load((ROOT / "config.yaml").read_text()))
    roof, pipe = False, False
    with zipfile.ZipFile(path) as movie:
        for name in movie.namelist():
            image = cv2.imdecode(np.frombuffer(movie.read(name), np.uint8), 1)
            t.observe(image, 6, 102400, 180, True)
            assert not t.done
            if t.pos and t.pos[1] < 20:
                assert cut(image, *t.pos).any()
                roof = True
            if marker(t, 6) == -2:
                pipe = True
            if t.level == (4, 1) and not t.entering:
                break
    assert roof and pipe and t.route == ["1-1", "1-2", "4-1"]
    assert t.route_frames == [0, 3078, 5874] and t.resumed_frame == 0
