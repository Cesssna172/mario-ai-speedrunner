"""Reusable, verified prefixes of real NesHawk runs, indexed by observed route."""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from itertools import pairwise
from pathlib import Path

import numpy as np

from emulator.pool import reset


def key_for(route, mark):
    return "_".join(route) + f"__{mark}"


def alternatives(index, current):
    """Keep distinct branches, not earlier stops along a longer path."""
    routes = {tuple(info["route"]) for info in index.values()}
    routes.add(tuple(current))
    leaves = [path for path in routes if list(path) != list(current)
              and not any(len(other) > len(path) and other[:len(path)] == path
                          for other in routes)]
    return [max((key for key, info in index.items() if tuple(info["route"]) == path),
                key=lambda key: index[key]["mark"]) for path in sorted(leaves)]


def match(net, inputs, actions):
    """Recompute every choice with this genome, using the same arithmetic as act."""
    trace = []
    if len(inputs) != len(actions):
        return None
    for features, expected in zip(inputs, actions):
        hidden = np.tanh(features @ net.hidden)
        actual = (hidden @ net.output[:-1] + net.output[-1]).argmax()
        if actual != expected:
            return None
        trace.append(np.append(hidden, np.float32(actual)))
    return trace


def marker(t, repeat):
    if t.done or t.entering or not t.pos or t.frames % repeat:
        return None
    if getattr(t, "pipe_frame", None) == t.frames and getattr(t, "pipe_target", None):
        return -2
    if getattr(t, "surface_frame", None) == t.frames:
        return -1
    if t.playable_frame == t.frames:
        return 0
    # Save the first decision after each 1024 px of local progress.
    distance = t.frontier - t.base
    if t.frontier_frame == t.frames and distance >= 1024 and distance % 1024 < 4 * repeat + 2:
        return distance // 1024 * 1024
    return None


class Routes:
    def __init__(self, folder, settings, exe):
        self.root = Path(folder) / "routes"
        self.root.mkdir(exist_ok=True)
        self.index = {}
        self.signature = {
            "schema": 2, "emulator": hashlib.sha256(Path(exe).read_bytes()).hexdigest(),
            **{k: settings[k] for k in ("rom", "repeat", "max_frames", "stall_frames")},
        }
        for path in self.root.glob("*.npz"):
            try:
                with np.load(path, allow_pickle=False) as data:
                    info = json.loads(str(data["meta"]))
                if info["signature"] == self.signature:
                    self.index[path.stem] = info
            except (ValueError, KeyError, OSError, zipfile.BadZipFile):
                print("Skipping unreadable checkpoint", path.name, flush=True)

    def alternate_parent(self, current, generation):
        branches = alternatives(self.index, current)
        if not branches:
            return None
        key = branches[generation % len(branches)]
        try:
            with np.load(self.root / (key + ".npz"), allow_pickle=False) as data:
                return key, data["genome"]
        except (ValueError, KeyError, OSError, zipfile.BadZipFile):
            return None

    def save(self, worker, t, net, genome, film, reel, player):
        mark = marker(t, self.signature["repeat"])
        if mark is None:
            return
        key = key_for(t.route, mark)
        if key in self.index:
            fastest = self.index[key]["frame"]
            # With equal arrival times keep the current elite's controls.
            # Otherwise a harmless difference on a level card can make the
            # fastest checkpoint unusable by every descendant indefinitely.
            if fastest < t.frames or (fastest == t.frames and player != 0):
                return
        if shutil.disk_usage(self.root).free < 450 * 1024**2:
            return
        # The snapshot belongs to this exact series of destinations, including
        # direct warps. Side routes can never overwrite one another.
        info = {"signature": self.signature, "route": t.route.copy(), "mark": mark,
                "frame": t.frames, "emulator_frame": worker.frame, "previous": net.previous}
        tracker = {k: v for k, v in vars(t).items() if k not in ("old", "w")}
        rows = [r for r in reel.rows if r[1] == player]
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            path = Path(tmp) / "game.State"
            worker.snapshot(path)
            if not path.is_file():
                print("BizHawk did not save", key, flush=True)
                return
            out = Path(tmp) / "route.npz"
            np.savez_compressed(
                out, meta=json.dumps(info), tracker=json.dumps(tracker),
                core=np.frombuffer(path.read_bytes(), np.uint8), frame=t.old,
                inputs=np.asarray(net.inputs), actions=np.asarray(net.trace)[:, -1].astype(np.uint8),
                genome=genome, film=np.frombuffer(b"".join(film), np.uint8),
                lengths=np.asarray([len(p) for p in film], np.int32),
                rows=np.asarray([r[:5] for r in rows], np.int32).reshape(-1, 5),
                sprites=np.asarray([reel.sprites[r[5]] for r in rows], np.uint8),
            )
            os.replace(out, self.root / (key + ".npz"))
        self.index[key] = info
        print("Checkpoint saved", key, "at frame", t.frames, flush=True)

    def resume(self, ws, nets, tracks, frames, footage, reel, start):
        # All members of a wave must agree, keeping the display synchronized.
        for key in sorted(self.index, key=lambda k: self.index[k]["frame"], reverse=True):
            try:
                with np.load(self.root / (key + ".npz"), allow_pickle=False) as data:
                    inputs, actions = data["inputs"], data["actions"]
                    traces = []
                    for net in nets:
                        trace = match(net, inputs, actions)
                        if trace is None:
                            break
                        traces.append(trace)
                    if len(traces) != len(nets):
                        continue
                    info = self.index[key]
                    if len(inputs) * self.signature["repeat"] != info["frame"]:
                        continue
                    image = data["frame"]
                    raw = data["film"].tobytes()
                    offsets = np.concatenate(([0], np.cumsum(data["lengths"])))
                    film = [raw[a:b] for a, b in pairwise(offsets)]
                    rows, patches = data["rows"], data["sprites"]
                    state = str(data["tracker"])
                    core = data["core"].tobytes()
            except (ValueError, KeyError, OSError, zipfile.BadZipFile):
                continue
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                path = Path(tmp) / "game.State"
                path.write_bytes(core)
                loaded = [w.restore(path) for w in ws]
            if any(w.frame != info["emulator_frame"] or not np.array_equal(f, image)
                   for w, f in zip(ws, loaded)):
                frames[:] = reset(ws)
                print("Checkpoint mismatch, starting from 1-1", key, flush=True)
                return 0
            frames[:] = loaded
            for i, net in enumerate(nets):
                t = tracks[i]
                vars(t).update(json.loads(state))
                for attr in ("level", "pos", "last"):
                    setattr(t, attr, tuple(getattr(t, attr)))
                t.old = frames[i]
                t.resumed_frame = t.frames
                net.previous = tuple(info["previous"])
                net.buttons[int(actions[-1])] = 1
                net.trace = traces[i]
                net.inputs = list(inputs)
                footage[i] = film.copy()
                for (tick, _, scene, x, y), patch in zip(rows.tolist(), patches):
                    reel.add_sprite(tick, start + i, scene, x, y, patch)
            print("Checkpoint loaded", key, "at frame", info["frame"], flush=True)
            return len(raw) * len(nets)
        return 0
