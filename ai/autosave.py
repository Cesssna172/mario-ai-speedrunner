"""One atomic snapshot of all players in an unfinished wave."""
import json
import tempfile
import time
import zipfile
from itertools import pairwise
from pathlib import Path

import numpy as np

from emulator.pool import reset


class Autosave:
    def __init__(self, folder, commit, interval=600):
        self.path = folder / "autosave.npz"
        self.commit = commit
        self.interval = interval
        self.due = time.monotonic() + interval

    def save(self, key, ws, tracks, nets, footage, reel, candidates):
        arrays = {}
        meta = []
        with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
            for i, (worker, t, net, film) in enumerate(zip(ws, tracks, nets, footage)):
                path = Path(tmp) / f"{i}.State"
                worker.snapshot(path)
                arrays[f"core{i}"] = np.frombuffer(path.read_bytes(), np.uint8)
                arrays[f"screen{i}"] = t.old
                arrays[f"inputs{i}"] = np.asarray(net.inputs)
                arrays[f"trace{i}"] = np.asarray(net.trace)
                arrays[f"film{i}"] = np.frombuffer(b"".join(film), np.uint8)
                arrays[f"lengths{i}"] = np.asarray(list(map(len, film)), np.int32)
                meta.append([worker.frame, net.previous,
                             {k: v for k, v in vars(t).items() if k not in ("old", "w")}])
        self.commit(self.path, key=key, meta=json.dumps(meta), candidates=json.dumps(candidates),
                    rows=np.asarray(reel.rows, np.int32), sprites=np.asarray(reel.sprites, np.uint8),
                    **arrays)
        self.due = time.monotonic() + self.interval
        print("Autosaved", key[:2], [t.frames for t in tracks], flush=True)

    def restore(self, key, ws, tracks, nets, frames, footage, reel, candidates):
        if not self.path.exists():
            return False
        try:
            with np.load(self.path, allow_pickle=False) as data:
                if data["key"].tolist() != key:
                    return False
                meta = json.loads(str(data["meta"]))
                cached = dict(data)
            if len(meta) != len(ws):
                return False
            with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
                for i, worker in enumerate(ws):
                    path = Path(tmp) / f"{i}.State"
                    path.write_bytes(cached[f"core{i}"].tobytes())
                    screen = worker.restore(path)
                    if worker.frame != meta[i][0] or not np.array_equal(screen, cached[f"screen{i}"]):
                        frames[:] = reset(ws)
                        return False
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            print("Cannot restore autosave", exc, flush=True)
            frames[:] = reset(ws)
            return False
        for i, (_, previous, values) in enumerate(meta):
            t, net = tracks[i], nets[i]
            vars(t).update(values)
            for attr in ("level", "pos", "last", "pipe_target"):
                if getattr(t, attr) is not None:
                    setattr(t, attr, tuple(getattr(t, attr)))
            frames[i] = t.old = cached[f"screen{i}"]
            net.previous = tuple(previous)
            net.inputs = list(cached[f"inputs{i}"])
            net.trace = list(cached[f"trace{i}"])
            net.buttons[int(net.trace[-1][-1])] = 1
            raw = cached[f"film{i}"].tobytes()
            offsets = np.cumsum([0, *cached[f"lengths{i}"]])
            footage[i] = [raw[a:b] for a, b in pairwise(offsets)]
        for tick, player, scene, x, y, sprite in cached["rows"].tolist():
            reel.add_sprite(tick, player, scene, x, y, cached["sprites"][sprite])
        for stage, (rank, *rest) in json.loads(str(cached["candidates"])).items():
            candidates[stage] = (tuple(rank), *rest)
        print("Resumed autosave", key[:2], [t.frames for t in tracks], flush=True)
        return True
