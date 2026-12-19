import numpy as np
import yaml

from ai import rewards
from ai.evolution import INPUTS, Controller, population, quality
from ai.routes import alternatives, key_for, marker, match
from emulator.pool import ROOT


def test_warp_uses_only_observed_destinations(monkeypatch):
    image = np.zeros((224, 256, 3), np.uint8)
    hud = [(1, 1), 0, 399, 0]
    monkeypatch.setattr(rewards, "hud", lambda _: hud)
    monkeypatch.setattr(rewards, "locate", lambda *_: ((48, 191), False))
    monkeypatch.setattr(rewards, "scroll", lambda *_: (0, True))
    t = rewards.Tracker(image, yaml.safe_load((ROOT / "config.yaml").read_text()))
    for level in ((1, 2), (4, 1), (4, 2), (8, 1)):
        hud[0], hud[2] = level, None
        t.observe(image, 6, 1000, 180)
        assert marker(t, 6) is None
        hud[2] = 400
        t.observe(image, 6, 1000, 180)
        assert marker(t, 6) == 0
    result = t.result()
    assert result["route"] == ["1-1", "1-2", "4-1", "4-2", "8-1"]
    assert result["route_frames"] == [0, 12, 24, 36, 48]
    assert result["clears"] == 4


def test_alternate_route_to_same_level_is_not_overwritten():
    common = ["1-1", "1-2"]
    direct = common + ["4-1"]
    detour = common + ["3-1", "3-2", "3-3", "3-4", "4-1"]
    index = {key_for(r, m): {"route": r, "mark": m}
             for r in [common, direct, detour] for m in (0, 1024)}
    assert len(index) == 6
    assert alternatives(index, direct) == [key_for(detour, 1024)]
    assert alternatives(index, detour) == [key_for(direct, 1024)]
    fast = {"level": "4-1", "distance": 6000, "level_distance": 1024,
            "frames": 5100, "playable_frame": 4400, "frontier_frame": 5000,
            "route": direct, "reward": 20, "reason": "death"}
    slow = dict(fast, route=detour, frames=9100, frontier_frame=9000,
                playable_frame=8400, distance=14000, reward=500)
    assert quality(fast) > quality(slow)
    assert quality(dict(slow, level_distance=1536)) > quality(fast)


def test_checkpoint_requires_identical_decisions_not_identical_weights():
    rng = np.random.default_rng(42)
    genome = population(rng, 1)[0]
    net = Controller(genome)
    x = rng.normal(size=(90, INPUTS + 1)).astype(np.float32)
    actions = (np.tanh(x @ net.hidden) @ net.output[:-1] + net.output[-1]).argmax(1)
    altered = Controller(genome.copy())
    altered.output *= 2
    assert len(match(altered, x, actions)) == len(x)
    actions[30] = (actions[30] + 1) % net.output.shape[1]
    assert match(net, x, actions) is None
    assert match(net, x, actions[:-1]) is None


def test_pipe_exit_preserves_distance_and_resets_stall(monkeypatch):
    dark = np.zeros((224, 256, 3), np.uint8)
    sky = np.full_like(dark, [254, 144, 147])
    monkeypatch.setattr(rewards, "hud", lambda _: ((1, 1), 0, 320, 0))
    monkeypatch.setattr(rewards, "locate", lambda *_: ((48, 159), False))
    monkeypatch.setattr(rewards, "scroll", lambda *_: (0, True))
    t = rewards.Tracker(dark, yaml.safe_load((ROOT / "config.yaml").read_text()))
    t.camera = 2400
    t.observe(dark, 6, 1000, 180)
    blocked = dict(t.result(), distance=2432, level_distance=2432)
    t.stale = 174
    t.observe(sky, 6, 1000, 180)
    assert not t.done and t.stale == 0 and t.camera == 0
    assert t.frontier == t.distance == 2400 and t.clears == 0
    assert marker(t, 6) == -1 and quality(t.result()) > quality(blocked)
    t.observe(sky, 6, 1000, 180)
    assert marker(t, 6) is None and t.stale == 6


def test_population_write_retries_windows_lock(tmp_path, monkeypatch):
    import evolve

    replace = evolve.os.replace
    calls = []

    def locked_once(src, dest):
        calls.append(src)
        if len(calls) == 1:
            raise PermissionError()
        replace(src, dest)

    monkeypatch.setattr(evolve.os, "replace", locked_once)
    path = tmp_path / "population.npz"
    evolve.commit(path, genes=np.arange(3))
    with np.load(path) as restored:
        assert np.array_equal(restored["genes"], np.arange(3))
    assert len(calls) == 2
