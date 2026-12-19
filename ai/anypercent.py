"""Separate selection for shortcut discovery and early split improvements."""

import hashlib
import json

import numpy as np

from ai.evolution import ACTIONS, redirect_hidden


DESTINATIONS = {"1-2": "4-1", "4-2": "8-1"}


def opportunity(t):
    """Rank attempts inside one shortcut search. Never award a level here."""
    stage = t.route[-1]
    if stage not in DESTINATIONS or t.entering or t.done or not t.pos:
        return None
    x, y = t.pos
    local = t.distance - t.base
    if t.pipe_target:
        px, py = t.pipe_target
        miss = abs(x - px) + abs(y - py) * 0.5
        return stage, (3, -miss, -t.frames), x - px, y - py
    if t.room:
        if stage == "4-2" and local <= 2000:
            return stage, (2, local, -t.frames), 0, 0
        return None
    if stage == "1-2":
        # Approach the rising lift, then measure travel above the ceiling.
        if local < 2180 or y > 150:
            return None
        if y <= 24 and local > 2300:
            return stage, (2, local, -t.frames), 0, 0
        if local <= 2390:
            return stage, (1, -y, -t.frames), 0, 0
    elif 240 <= local <= 880:
        # Keep high approaches to the early blocks and vine in 4-2.
        return stage, (1, -y, -t.frames), 0, 0
    return None


class Shortcuts:
    def __init__(self, folder, commit):
        self.folder = folder
        self.commit = commit
        self.best = {}
        for stage in DESTINATIONS:
            if self.path(stage).exists():
                with np.load(self.path(stage), allow_pickle=False) as data:
                    self.best[stage] = tuple(json.loads(str(data["rank"])))

    def path(self, stage):
        return self.folder / f"shortcut-{stage}.npz"

    def consider(self, candidates, track, player):
        offer = opportunity(track)
        if offer is None:
            return
        stage, rank, dx, dy = offer
        if rank > self.best.get(stage, ()) and rank > candidates.get(stage, ((),))[0]:
            candidates[stage] = rank, player, dx, dy

    def save(self, candidates, nets, genes, repeat):
        for stage, (rank, player, dx, dy) in candidates.items():
            net = nets[player]
            stop = min(len(net.inputs), -rank[2] // repeat + 15)
            self.commit(self.path(stage), rank=json.dumps(rank), offset=[dx, dy],
                        genome=genes[player], inputs=np.asarray(net.inputs[:stop]),
                        actions=np.asarray(net.trace[:stop])[:, -1].astype(np.uint8))
            self.best[stage] = rank

    def children(self, genes, result, repeat, rng, state):
        if len(genes) != 30 or result["reason"] == "win":
            return []
        route = result["route"]
        stages = [stage for stage, dest in DESTINATIONS.items()
                  if stage in self.best and not any(
                      a == stage and b == dest for a, b in zip(route, route[1:]))]
        if not stages:
            return []
        stage = stages[state["generation"] % len(stages)]
        with np.load(self.path(stage), allow_pickle=False) as data:
            genome, inputs, actions = data["genome"], data["inputs"], data["actions"]
            dx, dy = data["offset"]
        phase, _, neg_frame = self.best[stage]
        k = min(len(inputs) - 1, -neg_frame // repeat)
        parent = hashlib.sha256(genome.tobytes()).hexdigest()
        history = state.setdefault("shortcut_history", {})
        old = history.get(stage, {})
        tried = old.get("tried", []) if old.get("parent") == parent else []
        plans = []
        for i, action in proposals(stage, phase, k, dx, dy, repeat, rng):
            if not 0 <= i < len(inputs):
                continue
            target = ACTIONS.index(action)
            if actions[i] == target or [i, target] in tried:
                continue
            tried.append([i, target])
            child = redirect_hidden(genome, inputs, actions, i, target)
            if child is None:
                continue
            slot = 16 + len(plans)
            genes[slot] = child
            plans.append(dict(slot=slot, stage=stage, frame=i * repeat, action=target))
            if len(plans) == 8:
                break
        history[stage] = dict(parent=parent, tried=tried[-160:])
        return plans


def proposals(stage, phase, k, dx, dy, repeat, rng):
    """Candidate decisions for weight updates only. In game the net acts freely."""
    if phase == 3:
        if abs(dx) <= 12 and abs(dy) <= 10:
            for shift in (0, 1, -1, 2, -2):
                yield k + shift, "Down"
        direction = "Left" if dx > 0 else "Right"
        choices = (direction + " B", direction + " A B", direction, "none", "A")
    elif stage == "4-2" and phase == 1:
        choices = ("Up", "A", "Right A B", "Left A", "Right B", "none")
    else:
        choices = ("Right B", "Right A B", "Left B", "A", "none")
    # Change takeoff before the peak or brake around a pipe. Widen on repeats.
    width = max(3, (60 if phase == 3 else 108) // repeat)
    for radius in (width, 2 * width):
        shifts = rng.permutation(np.arange(-radius, 4))
        for cycle in range(len(choices)):
            for j, shift in enumerate(shifts):
                yield k + int(shift), choices[(cycle + j) % len(choices)]


def pace_children(genes, inputs, trace, result, repeat, rng):
    """Try reducing the slowest 256-pixel splits, retaining the prefix."""
    if len(genes) != 30 or inputs is None or trace is None or not result.get("splits"):
        return []
    starts = [v for v in result.get("route_frames", []) if v is not None]
    spans = []
    previous = 0
    for _, frame in result["splits"]:
        if frame - previous > repeat and not any(previous < start <= frame for start in starts):
            spans.append((frame - previous, previous // repeat, frame // repeat))
        previous = frame
    plans = []
    for _, start, end in sorted(spans, reverse=True)[:6]:
        end = min(end, len(inputs))
        # Prefer visible, slow movement over non-interactive fades.
        slow = [j for j in range(start, end)
                if inputs[j, 216] > 0 and inputs[j, 212] < 0.6]
        for j in rng.permutation(slow)[:5]:
            j = int(j)
            target = ACTIONS.index("Right B" if "A" in ACTIONS[int(trace[j, -1])].split()
                                   else "Right A B")
            child = redirect_hidden(genes[0], inputs, trace[:, -1], j, target)
            if child is not None:
                slot = 24 + len(plans)
                genes[slot] = child
                plans.append(dict(slot=slot, frame=j * repeat, action=target))
                break
        if len(plans) == 4:
            break
    return plans
