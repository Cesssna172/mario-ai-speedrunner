import zipfile

import cv2
import numpy as np
import pytest
import yaml

from ai import rewards
from ai.evolution import quality
from dashboard.race import lanes, scene_id
from emulator.pool import ROOT


def test_shared_view_groups_players_only_within_the_same_room():
    a = (11, 3020, 192, None, True)
    b = (11, 2990, 190, None, True)
    c = (112, 22, 190, None, True)
    ghost = (12, 144, 192, None, False)
    views = {11: None, 112: None}
    samples = [a, b, c, ghost]
    assert lanes(samples, views, False, False, False) == [(112, [c]), (11, [a, b])]
    assert lanes(samples, views, True, False, True) == [(112, [c])]
    assert lanes([a, b], {11: None}, True, False, False) == [(11, [a, b])]
    assert lanes([ghost, c], {}, True, True, False) == [(112, [c]), (12, [ghost])]
    assert lanes([], {12: None}, False, False, False) == [(12, [])]


def test_transition_is_bounded_and_resets_stall(monkeypatch):
    frame = np.zeros((224, 256, 3), np.uint8)
    hud = [(1, 1), 0, 399, 0]
    avatar = [(48, 191), False]
    monkeypatch.setattr(rewards, "hud", lambda _: hud)
    monkeypatch.setattr(rewards, "locate", lambda *_: avatar)
    monkeypatch.setattr(rewards, "scroll", lambda *_: (0, True))
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    t = rewards.Tracker(frame, cfg)
    timeout = rewards.Tracker(frame, cfg)
    hud[0], hud[2] = (1, 2), None
    avatar[0] = (157, 191)
    t.observe(frame, 6, 5000, 180)
    avatar[0] = None
    for _ in range(80):
        t.observe(frame, 6, 5000, 180)
    assert t.entering and not t.done and t.stale == 0
    assert scene_id(t) == 12
    for _ in range(152):
        timeout.observe(frame, 6, 5000, 180)
    assert timeout.done == "transition_timeout"
    previous = t.result()
    hud[2], avatar[0] = 400, (48, 66)
    t.observe(frame, 6, 5000, 180)
    assert not t.entering and t.playable_frame == t.frames
    assert scene_id(t) == 112
    assert quality(t.result()) > quality(previous)
    avatar[0] = (53, 90)
    t.observe(frame, 6, 5000, 180)
    assert t.frontier == previous["distance"] + 5
    for _ in range(29):
        t.observe(frame, 6, 5000, 180)
    assert not t.done
    t.observe(frame, 6, 5000, 180)
    assert t.done == "stuck"


def test_real_underground_entry():
    path = ROOT / "data/transition-check.zip"
    if not path.exists():
        pytest.skip("Needs the local generation 202 capture")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    with zipfile.ZipFile(path) as archive:
        def frame(i):
            png = np.frombuffer(archive.read(f"{i:06d}.png"), np.uint8)
            return cv2.imdecode(png, cv2.IMREAD_COLOR)

        t = rewards.Tracker(frame(0), cfg)
        for i in range(6, 3259, 6):
            t.observe(frame(i), 6, 102400, 180, speed=True)
            if i == 3042:
                assert t.entering and not t.done
            if i == 3078:
                assert t.level == (1, 2) and t.timer == 400
                assert t.playable_frame == i and t.stale == 0
            if i < 3258:
                assert not t.done
        assert t.done == "stuck" and t.clear_frame == 2544
