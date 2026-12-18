"""Uses screenshots captured on this machine by probe.py, never synthetic substitutes."""

import cv2
import pytest
import yaml

from ai.rewards import Tracker
from emulator.pool import ROOT
from vision.screen import hud, locate


def screenshot(name):
    path = ROOT / "data" / (name + ".png")
    if not path.exists():
        pytest.skip("Capture the real frames with probe.py 2")
    return cv2.imread(str(path))


def test_native_hud_and_death():
    f = screenshot("start")
    assert hud(f) == ((1, 1), 0, 399, 0)
    assert locate(f) == ((48, 191), False)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    t = Tracker(f, cfg)
    for i in range(0, 40, 5):
        t.observe(screenshot("probe" + str(i)), 6 if i == 0 else 30, 3200, 420)
        if i <= 25:
            assert not t.done
    assert t.done == "death"
    # First question block moves from x=238 (probe10) to x=80 (probe30).
    # It started one screen width away. The avatar moves from x=48 to x=119.
    assert abs(t.frontier - ((256 - 80) + (119 - 48))) <= 2
    assert locate(screenshot("probe40"))[1]
    t = Tracker(f, cfg)
    t.observe(screenshot("probe85"), 6, 3200, 420)
    assert t.done == "death" and t.frontier == 0


def test_no_idle_reward_or_camera_drift():
    f = screenshot("start")
    t = Tracker(f, yaml.safe_load((ROOT / "config.yaml").read_text()))
    for _ in range(10):
        t.observe(f, 6, 3200, 60)
    assert t.done == "stuck" and t.reward < 0 and t.frontier == 0 and t.camera == 0
