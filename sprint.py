"""Online Any% policy search on the local BizHawk QuickNES core."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
import time
from itertools import groupby

import cv2
import numpy as np
import yaml

from ai.evolution import Controller
from ai.rewards import Tracker
from emulator.pool import ACTIONS, ROOT
from emulator.quick import MASKS, Quick
from vision.screen import DIGITS, ending, hud, locate, scroll, warp_pipe

cv2.setNumThreads(1)
BASE = ROOT / "checkpoints/evolution-30"
OUT = ROOT / "checkpoints/sprint"
TARGET = 17685


def commit(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **kw)
    os.replace(tmp, path)


def seed(w):
    population = BASE / "population.npz"
    if not population.exists():
        raise FileNotFoundError(
            f"{population}: train an evolution controller until 4-2 first"
        )
    with np.load(population) as data:
        genome = data["genes"][0]
    net = Controller(genome)
    a = w.reset()
    t = Tracker(a, yaml.safe_load((ROOT / "config.yaml").read_text()))
    pad = []
    while not t.done and t.frames < 16000:
        act = net.act(a, t)
        w.advance(MASKS[act], 6)
        pad.extend([act] * 6)
        a = w.screen()
        t.observe(a, 6, 102400, 180, True)
        if (
            t.level == (4, 2)
            and t.playable_frame
            and bricks(a) is not None
            and bricks(a) > 135
        ):
            break
    if t.level != (4, 2) or bricks(a) is None:
        raise RuntimeError("Need a learned controller reaching the vine in 4-2")
    print("Neural seed", t.route, len(pad), t.last, bricks(a), flush=True)
    commit(
        OUT / "start.npz",
        genome=genome,
        actions=np.uint8(pad),
        core=np.frombuffer(w.save(), np.uint8),
        screen=a,
    )
    return a


def bricks(a):
    row = (a[72:87, :, 0] == 142).any(axis=0)
    if not row.any():
        return None
    starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
    ends = np.flatnonzero(row & ~np.r_[row[1:], False]) + 1
    for x, end in zip(starts, ends):
        if 47 <= end - x <= 48 and a[72, x, 0] == 142:
            return int(x) + 8
    return None


class Policy:
    """Small tanh actor with clipped importance ratios and a state value baseline."""

    def __init__(self, rng):
        self.rng = rng
        self.hidden = rng.normal(0, 0.18, (83, 32)).astype(np.float32)
        self.out = np.zeros((32, len(ACTIONS) + 1), np.float32)

    def act(self, a, pos, velocity, delta, phase, previous, prior):
        x, y = pos
        patch = (
            cv2.resize(a[32:], (8, 6), interpolation=cv2.INTER_AREA)
            .mean(axis=2)
            .ravel()
            / 128
            - 1
        )
        obs = np.zeros(83, np.float32)
        obs[:48] = patch
        obs[48:55] = [
            x / 128 - 1,
            y / 112 - 1,
            velocity[0] / 12,
            velocity[1] / 20,
            np.clip(delta / 64, -1, 1),
            float(abs(delta) < 10),
            1,
        ]
        obs[55 + previous] = 1
        obs[70 + phase] = 1
        h = np.tanh(obs @ self.hidden)
        logits = h @ self.out
        w = np.exp(np.clip(logits[:-1], -2, 2)) * prior
        probs = w / w.sum()
        act = min(
            len(ACTIONS) - 1, int(np.searchsorted(np.cumsum(probs), self.rng.random()))
        )
        return act, (obs, prior, act, probs[act], logits[-1])

    def update(self, episodes):
        batch = []
        for rows, ret in episodes:
            for row in reversed(rows):
                batch.append((*row, ret))
                ret *= 0.975
        if not batch:
            return
        obs, prior, acts, old, values, returns = map(np.asarray, zip(*batch))
        adv = returns - values
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        ids = np.arange(len(acts))
        for _ in range(5):
            h = np.tanh(obs @ self.hidden)
            logits = h @ self.out
            w = np.exp(np.clip(logits[:, :-1], -2, 2)) * prior
            prob = w / w.sum(axis=1, keepdims=True)
            ratio = prob[ids, acts] / old
            keep = np.where(adv > 0, ratio < 1.2, ratio > 0.8)
            grad = -prob
            grad[ids, acts] += 1
            grad *= (adv * ratio * keep)[:, None]
            grad[np.abs(logits[:, :-1]) >= 2] = 0
            error = np.column_stack((grad, 0.25 * (returns - logits[:, -1])))
            self.hidden += (
                0.06 / len(ids) * obs.T @ ((error @ self.out.T) * (1 - h * h))
            )
            self.out += 0.18 / len(ids) * h.T @ error


def prior(**weights):
    p = np.full(len(ACTIONS), 0.01, np.float32)
    for name, val in weights.items():
        p[ACTIONS.index(name.replace("_", " "))] = val
    return p


CLIMB = prior(Right_A_B=2, Right_B=2, Left_A_B=2, Left_B=2, A=1, none=1, Up=1)
VINE = prior(Up=6, Right_B=1, Left_B=1, A=1, none=1)
RUN = prior(Right_A_B=6, Right_B=4, Right=1, none=0.3, Left_B=0.2)


def start_node():
    with np.load(OUT / "start.npz") as data:
        a = data["screen"]
        return {
            "core": data["core"].tobytes(),
            "a": a,
            "pos": locate(a)[0],
            "goal": bricks(a),
            "actions": data["actions"].tobytes(),
            "phase": 0,
            "score": 0,
            "vel": (0, 0),
        }


def vine(a):
    mask = a[44:70, :, 0] == 142
    cols = np.flatnonzero(mask.sum(axis=0) > 20)
    if 0 < len(cols) < 6:
        return int(cols[0]) + 2
    return None


def load_node(path):
    with np.load(path) as data:
        return {
            k: (
                data[k].tobytes()
                if k in ("core", "actions")
                else data[k]
                if k == "a"
                else data[k].tolist()
            )
            for k in data.files
        }


def explore(w, policy, node, count):
    w.load(node["core"])
    a, pos, goal, phase, vel = (node[k] for k in ("a", "pos", "goal", "phase", "vel"))
    hist = bytearray(node["actions"])
    rows = []
    best = None
    peak = -1000
    novel = {}
    for j in range(count):
        delta = goal - pos[0]
        weights = CLIMB if phase == 0 or pos[1] > 80 else VINE
        act, row = policy.act(a, pos, vel, delta, phase, hist[-1], weights)
        n = int(policy.rng.choice([1, 3, 6, 9, 12, 16])) if j < 2 else 6
        w.advance(MASKS[act], n)
        hist.extend([act] * n)
        rows.append(row)
        b = w.screen()
        p, dead = locate(b, pos)
        if dead:
            break
        plant = vine(b)
        goal = plant or bricks(b) or goal
        if p and (abs(p[0] - pos[0]) > 5 * n + 6 or abs(p[1] - pos[1]) > 7 * n + 6):
            break
        if not p and pos[1] > 190:
            break
        if p:
            vel = (p[0] - pos[0], p[1] - pos[1])
            pos = p
        a = b
        x, y = pos
        dist = abs(goal - x)
        if not 1 < x < 225 or dist > 98 or y > 199:
            break
        if plant:
            phase = 1
        if phase == 0:
            exposed = (
                np.count_nonzero(a[136:152, max(0, goal - 16) : goal + 32, 0] == 142)
                > 100
            )
            score = 200 - y - dist * 0.65
            if exposed:
                score += 50
                if y >= 155:
                    score += max(0, 35 - abs(dist - 34))
                if 120 <= y <= 130:
                    score += 80
            if (
                10 <= goal < 240
                and np.count_nonzero(a[65:72, goal - 6 : goal + 6, 0] == 142) > 18
                and y >= 90
            ):
                score = 300 - dist
        else:
            score = 600 - y - dist
            if y <= 18 and dist < 14:
                phase = 2
        if j % 4 == 2:
            cell = (
                phase,
                x // 12,
                y // 12,
                goal // 24,
                int(vel[0] > 0),
                int(vel[1] > 0),
            )
            novel[cell] = {
                "core": w.save(),
                "a": a,
                "pos": pos,
                "goal": goal,
                "vel": vel,
                "phase": phase,
                "actions": bytes(hist),
                "score": score,
            }
        if score > peak:
            peak = score
            best = {
                "core": w.save(),
                "a": a,
                "pos": pos,
                "goal": goal,
                "vel": vel,
                "phase": phase,
                "actions": bytes(hist),
                "score": score,
            }
        if phase == 2:
            break
    return best, rows, (peak - node["score"]) / 100, novel


def train(w, generations, start=None, policy=None, tick=None):
    policy = policy or Policy(np.random.default_rng(42))
    rng = policy.rng
    start = start or start_node()
    archive = [start]
    top = start["score"]
    best = start
    pool = {}
    for gen in range(generations):
        episodes = []
        for i in range(30):
            parent = archive[int(rng.integers(len(archive)))] if i % 4 else start
            if pool and i % 5 == 1:
                parent = pool[list(pool)[int(rng.integers(len(pool)))]]
            node, rows, ret, new = explore(w, policy, parent, 19)
            for cell, candidate in new.items():
                if cell not in pool or len(candidate["actions"]) < len(
                    pool[cell]["actions"]
                ):
                    pool[cell] = candidate
            if len(pool) > 400:
                pool.pop(next(iter(pool)))
            episodes.append((rows, max(-1, min(ret, 1))))
            if not node:
                continue
            if node["score"] > top:
                top = node["score"]
                print(
                    gen,
                    top,
                    node["pos"],
                    node["goal"],
                    len(node["actions"]),
                    flush=True,
                )
                best = node
                store_node(node, "vine")
            if node["phase"] == 2:
                store_node(node, "vine")
                return node
            archive.append(node)
            archive.sort(key=lambda c: (-c["score"], len(c["actions"])))
            archive = list(
                {
                    (tuple(n["pos"]), n["goal"], tuple(n["vel"])): n
                    for n in reversed(archive)
                }.values()
            )[::-1][:30]
        policy.update(episodes)
        if tick:
            tick(gen, best)
    return best


SWIM = prior(Right_A=5, Right_A_B=2, Right=4, Right_B=2, A=1)
ENTER = prior(Down=7, Right_Down=1, none=0.5, Right=0.3, Left=0.3)
LEFT = prior(Left_A_B=4, Left_B=4, Left=1, none=0.5, Right=0.5)
RUSH = prior(Right_A_B=8, Right_B=5, Right=1, none=0.1)
LEVELS = {5: (8, 1), 6: (8, 2), 7: (8, 3), **{i: (8, 4) for i in range(8, 13)}}


def snapshot(w, a, pos, goal, phase, vel, hist, score, cam):
    return {
        "core": w.save(),
        "a": a,
        "pos": pos,
        "goal": goal,
        "phase": phase,
        "vel": vel,
        "actions": bytes(hist),
        "score": score,
        "cam": cam,
    }


def store_node(node, name):
    commit(
        OUT / (name + ".npz"),
        **{
            k: np.frombuffer(v, np.uint8) if isinstance(v, bytes) else v
            for k, v in node.items()
        },
    )
    cv2.imwrite(str(OUT / (name + ".png")), node["a"])


def pipe(a, y):
    row = a[y + 1, :, 0]
    hits = np.flatnonzero((row[:-31] == 102) & (row[31:] == 102) & (row[1:-30] == 254))
    for k in hits.tolist():
        if np.count_nonzero(row[k + 1 : k + 31] == 254) >= 24:
            return k + 16


def life_digit(frame, pos=None):
    if np.count_nonzero(frame[65:81, 87:159, 1] > 250) < 70:
        return None
    if pos is None:
        pos, _ = locate(frame, (104, 104))
    if not (pos and abs(pos[0] - 104) < 4 and abs(pos[1] - 104) < 5):
        return None
    bits = np.packbits(frame[104:112, 144:152, 1] > 250, axis=1)
    return DIGITS.get(bits.tobytes())


def lost_life(frame, pos=None):
    lives = life_digit(frame, pos)
    return lives is not None and lives < 3


PIPES = {8: 120, 9: 88, 10: 120}


def target_pipe(a, phase, cam):
    if phase == 10 and cam < 280:
        return None
    return pipe(a, PIPES[phase])


def race(w, policy, node, steps=28):
    w.load(node["core"])
    a, pos, goal, phase, vel = (node[k] for k in ("a", "pos", "goal", "phase", "vel"))
    cam = node.get("cam", 0)
    hist = bytearray(node["actions"])
    rows = []
    samples = []
    peak = node["score"]
    missing = 0
    previous = hud(a)
    entering = False
    faded = False
    for j in range(steps + 150):
        if j >= steps:
            break
        x, y = pos
        weights = RUSH
        if phase == 2:
            weights = VINE
        if phase == 11:
            weights = SWIM
        if phase == 4:
            weights = LEFT if x > goal else RUN
            if abs(x - goal) < 12 and abs(y - cam) <= 9:
                weights = ENTER
        if phase >= 5 and phase != 11 and policy.rng.random() < 0.25:
            weights = RUN
        if phase in PIPES:
            lip = PIPES[phase]
            target = target_pipe(a, phase, cam)
            if target:
                goal = target
                if phase == 9 and y > lip + 50 and x > goal - 30 or x > goal + 7:
                    weights = LEFT
                elif abs(x - goal) < 12 and y >= lip - 14 and y < lip + 15:
                    if x < goal - 4:
                        weights = prior(Right=6, Right_Down=4)
                    elif x > goal + 3:
                        weights = prior(Left=6, Down=2)
                    else:
                        weights = ENTER
                elif x >= goal - 12:
                    weights = CLIMB
        act, row = policy.act(a, pos, vel, goal - x, phase, hist[-1], weights)
        n = int(policy.rng.integers(1, 9)) if j < 2 else 6
        if phase == 2 and y <= 20 and not missing:
            n = 12
        if missing:
            n = 12
        if (
            phase in PIPES
            and target
            and abs(x - target) < 12
            and abs(y - lip + 9) < 10
            and act in (11, 13)
        ):
            n = 14
            if not entering:
                steps = max(steps, j + 32)
            entering = True
        if phase == 4 and abs(goal - x) < 10 and y >= cam - 1 and act == 11:
            n = 12
        w.advance(MASKS[act], n)
        hist.extend([act] * n)
        rows.append(row)
        b = w.screen()
        p, dead = locate(b, pos)
        level, score, timer, _ = hud(b)
        if dead or (timer is None and lost_life(b, p)):
            break
        if phase == 11:
            blue = b[40:200, :, 0] > 220
            if not p and np.count_nonzero(b[40:]) < 100:
                faded = True
            if faded and p and timer and level == (8, 4) and blue.mean() < 0.1:
                return [snapshot(w, b, p, 200, 12, (0, 0), hist, 0, 0)], rows, 1
        if phase >= 8 and entering:
            if not p and np.count_nonzero(b[40:]) < 100:
                faded = True
            if faded and p and timer and level == (8, 4):
                return [snapshot(w, b, p, 200, phase + 1, (0, 0), hist, 0, 0)], rows, 1
        if phase == 2 and b[60, 0, 0] > 210 and timer is not None and p:
            return [snapshot(w, b, p, 200, 3, (0, 0), hist, 0, 0)], rows, 1
        if level and level[0] == 8 and level[1] + 4 > phase and p and timer is not None:
            return [snapshot(w, b, p, 200, level[1] + 4, (0, 0), hist, 0, 0)], rows, 1
        if phase == 4 and level and level[0] not in (4, 8):
            break
        if phase == 3:
            dest = warp_pipe(b, 8)
            if dest and p:
                return (
                    [
                        snapshot(
                            w,
                            b,
                            p,
                            dest[0],
                            4,
                            (0, 0),
                            hist,
                            -abs(dest[0] - p[0]) - abs(dest[1] - p[1]),
                            dest[1],
                        )
                    ],
                    rows,
                    1,
                )
        if phase == 12 and ending(b):
            return [snapshot(w, b, pos, 0, 13, vel, hist, 0, 0)], rows, 1
        if (
            phase >= 5
            and timer is not None
            and previous[2] is not None
            and score is not None
            and previous[1] is not None
            and timer < previous[2]
            and score - previous[1] == 50 * (previous[2] - timer)
        ):
            steps = max(steps, j + 100)
        if not p:
            if phase == 4 and abs(goal - x) < 12 and y >= cam - 5:
                steps = max(steps, j + 24)
            missing += n
            if phase == 11 and faded:
                steps = max(steps, j + 4) if j < 60 else steps
            if phase != 2 and (missing > 850 or y > 198):
                break
            a = b
            continue
        if phase == 3 or phase >= 5:
            dx, _ = scroll(a, b, 4 * n + 2)
            cam += dx
        else:
            dx = 0
        missing = 0
        vel = (p[0] + dx - x, p[1] - y)
        pos = p
        a = b
        x, y = p
        if phase == 2:
            continue
        if y > 200:
            break
        if phase == 4:
            dest = warp_pipe(a, 8)
            if dest:
                goal, cam = dest
            val = -abs(goal - x) - abs(cam - y) * 0.6
        else:
            val = cam + x - 0.18 * max(0, y - 155)
            if phase in PIPES:
                target = target_pipe(b, phase, cam)
                if target:
                    goal = target
                    if x > goal + 58:
                        break
                    val = cam + goal - abs(x - goal) - 0.35 * abs(y - lip + 9)
                    if phase == 9 and y > lip + 53:
                        val -= 80
                    if abs(x - goal) < 13 and abs(y - lip + 9) < 4:
                        val += 25
        previous = level, score, timer, 0
        peak = max(peak, val)
        if j % 4 == 1 or j == steps - 1:
            samples.append(snapshot(w, a, pos, goal, phase, vel, hist, val, cam))
    return samples, rows, np.clip((peak - node["score"] - len(rows) * 0.8) / 140, -1, 1)


def advance_route(w, start, gens=100, policy=None, tick=None):
    policy = policy or Policy(np.random.default_rng(42))
    rng = policy.rng
    archive = [start]
    top = start
    phase_start = len(start["actions"])
    stalled = 0
    for gen in range(gens):
        batch = []
        for i in range(30):
            parent = archive[int(rng.integers(len(archive)))] if i % 7 else start
            nodes, rows, ret = race(
                w, policy, parent, 55 if parent["phase"] == 2 else 25
            )
            batch.append((rows, ret))
            if nodes and nodes[-1]["phase"] > top["phase"]:
                top = nodes[-1]
                store_node(top, "phase" + str(top["phase"]))
                print(
                    "reached", top["phase"], len(top["actions"]), top["pos"], flush=True
                )
                if top["phase"] == 13:
                    return top
                archive = [top]
                start = top
                phase_start = len(start["actions"])
                break
            archive.extend(nodes)
        policy.update(batch)
        archive.sort(key=lambda c: -c["score"] + 0.04 * len(c["actions"]))
        keep = {}
        for n in archive:
            cell = (
                int(n["score"] // 12),
                n["pos"][1] // 12,
                n["vel"][0] // 6,
                n["vel"][1] // 10,
            )
            keep.setdefault(cell, n)
        archive = list(keep.values())[:60]
        if archive[0]["score"] > top["score"]:
            top = archive[0]
            store_node(top, "best")
            print(
                gen,
                top["phase"],
                top["score"],
                top["pos"],
                len(top["actions"]),
                flush=True,
            )
            stalled = 0
        else:
            stalled += 1
        if stalled >= 4 and top["phase"] >= 5:
            back = min(int(rng.integers(55, 190)), len(top["actions"]) - phase_start)
            if back > 0:
                start = rollback(w, top, back)
            archive = [start]
            stalled = 0
        if tick:
            tick(gen, top)
        if gen % 10 == 0:
            print("generation", gen, len(archive), flush=True)
    return top


def rollback(w, node, back):
    hist = node["actions"]
    length = max(1, len(hist) - back)
    w.reset()
    for act, group in groupby(hist[:length]):
        w.advance(MASKS[act], sum(1 for _ in group))
    core = w.save()
    a = w.screen()
    pos = locate(a, (130, 130))[0]
    if not pos or hud(a)[0] != LEVELS.get(node["phase"]):
        return node
    if node["phase"] >= 8 and hud(a)[2] is None:
        return node
    if node["phase"] == 11 and a[56:120, :, 0].mean() < 90:
        return node
    last = a
    shift = 0
    for j in range(length, len(hist), 6):
        part = hist[j : j + 6]
        for act in part:
            w.advance(MASKS[act], 1)
        b = w.screen()
        shift += scroll(last, b, 26)[0]
        last = b
    if not np.array_equal(last, node["a"]):
        raise RuntimeError("Broken prefix")
    cam = max(0, node["cam"] - shift)
    return {
        "core": core,
        "a": a,
        "pos": pos,
        "goal": 200,
        "phase": node["phase"],
        "vel": (0, 0),
        "actions": hist[:length],
        "score": cam + pos[0],
        "cam": cam,
    }


START_OFFSET = 30  # From the first 400 in the HUD to the reset checkpoint.
FPS = 60.0988


def axe_visible(frame):
    patch = frame[118:134, 229:246].astype(np.int16)
    return (
        np.count_nonzero(
            (patch[:, :, 2] - patch[:, :, 1] > 44)
            & (patch[:, :, 1] - patch[:, :, 0] > 24)
        )
        >= 70
    )


def play_actions(w, actions):
    for act, group in groupby(actions):
        w.advance(MASKS[act], sum(1 for _ in group))


def replay(w, actions, *, watch=None, prefix=None):
    """Check a complete run and measure the frame where Mario touches the axe."""
    if prefix is None:
        w.reset()
        offset, route = 0, []
    else:
        offset, core, route = prefix
        w.load(core)
        route = list(route)
    last_axe = None
    in_final = False
    while offset < len(actions):
        step = 1 if in_final else 8
        end = min(offset + step, len(actions))
        play_actions(w, actions[offset:end])
        offset = end
        frame = w.screen()
        level, _, timer, _ = hud(frame)
        if watch:
            watch(offset, frame)
        if timer is None and lost_life(frame):
            return None
        if level and (not route or level != route[-1]):
            route.append(level)
        if level == (8, 4):
            if axe_visible(frame):
                last_axe = offset
                in_final = True
            if (in_final or offset % 32 == 0 or offset == len(actions)) and ending(
                frame
            ):
                expected = [
                    (1, 1),
                    (1, 2),
                    (4, 1),
                    (4, 2),
                    (8, 1),
                    (8, 2),
                    (8, 3),
                    (8, 4),
                ]
                if route != expected or last_axe is None:
                    return None
                node = snapshot(
                    w, frame, locate(frame)[0], 0, 13, (0, 0), actions[:offset], 0, 0
                )
                node["axe_frames"] = last_axe + 1 + START_OFFSET
                return node
    return None


def optimize(w, best, policy, generations, tick=None, pump=None):
    """Try removing waits from the learned inputs. Replay every changed suffix."""
    for gen in range(generations):
        actions = best["actions"]
        rng = policy.rng
        lower = int(rng.integers(0, len(actions) - 512))
        upper = min(lower + 800, len(actions) - 512)
        # Reuse only the common, unchanged beginning of this run.
        w.reset()
        route = []
        for start in range(0, lower, 64):
            play_actions(w, actions[start : min(start + 64, lower)])
            level = hud(w.screen())[0]
            if level and (not route or route[-1] != level):
                route.append(level)
        prefix = (lower, w.save(), route)
        improved = None
        for i in range(30):
            cut = int(rng.integers(lower, upper))
            count = int(rng.choice((1, 2, 3, 6, 12, 21, 42, 63, 84, 105, 126, 168)))
            candidate = actions[:cut] + actions[cut + count :]
            result = replay(w, candidate, prefix=prefix, watch=pump)
            if result and result["axe_frames"] < (improved or best)["axe_frames"]:
                improved = result
        if improved:
            verified = replay(w, improved["actions"])
            if verified and verified["axe_frames"] < best["axe_frames"]:
                best = verified
                store_node(best, "record")
                print(f"Record: {best['axe_frames']} frames to axe", flush=True)
        if tick:
            tick(gen, best)
        if best["axe_frames"] <= TARGET:
            break
    return best


class StopTraining(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generations", type=int, help="stop after at most this many generations"
    )
    parser.add_argument("--headless", action="store_true", help="disable the preview")
    args = parser.parse_args()
    if args.generations is not None and args.generations < 1:
        parser.error("--generations must be positive")
    policy = Policy(np.random.default_rng())
    weights = OUT / "policy.npz"
    if weights.exists():
        with np.load(weights) as data:
            policy.hidden[:] = data["hidden"]
            policy.out[:] = data["out"]
            policy.rng.bit_generator.state = json.loads(data["rng"].item())
    generation = 0
    base_generation = 0
    latest = None
    last_save = time.monotonic()
    title = "Mario AI - Any% Sprint"
    next_event = 0.0

    def save():
        if latest is not None:
            store_node(latest, "resume")
        commit(
            weights,
            hidden=policy.hidden,
            out=policy.out,
            rng=json.dumps(policy.rng.bit_generator.state),
        )

    def pump(_offset=0, _frame=None):
        nonlocal next_event, last_save
        now = time.monotonic()
        if now >= next_event:
            if not args.headless:
                try:
                    closed = (
                        cv2.waitKey(1) == 27
                        or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
                    )
                except cv2.error:
                    closed = True
                if closed:
                    raise StopTraining
            if now - last_save >= 600:
                save()
                last_save = now
            next_event = now + 0.10

    def tick(gen, node):
        nonlocal latest, generation
        latest = node
        generation = base_generation + gen + 1
        if not args.headless:
            preview = cv2.resize(
                node["a"], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST
            )
            label = f"Generation {generation}   |   30 attempts   |   phase {node['phase']}/13"
            if "axe_frames" in node:
                label = f"Generation {generation}   |   Axe {node['axe_frames']} / {TARGET} frames"
            preview = cv2.copyMakeBorder(
                preview, 0, 42, 0, 0, cv2.BORDER_CONSTANT, value=(21, 21, 21)
            )
            cv2.putText(
                preview,
                label,
                (12, preview.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(title, preview)
        pump()

    w = Quick()
    try:
        resume = [
            OUT / name for name in ("resume.npz", "vine.npz", "best.npz", "record.npz")
        ]
        resume += list(OUT.glob("phase*.npz"))
        nodes = [load_node(path) for path in resume if path.exists()]
        if nodes:
            active = max(
                nodes,
                key=lambda node: (
                    node["phase"],
                    -node.get("axe_frames", 10**9),
                    node["score"],
                    -len(node["actions"]),
                ),
            )
        else:
            if not (OUT / "start.npz").exists():
                seed(w)
            active = start_node()
        latest = active
        print(
            f"Resuming phase {active['phase']} at frame {len(active['actions'])}",
            flush=True,
        )
        if active["phase"] == 13:
            checked = replay(w, active["actions"])
            if checked is None:
                raise RuntimeError("The archived run failed verification")
            active = latest = checked
            store_node(checked, "record")
            print(f"Verified run to axe: {checked['axe_frames']} frames", flush=True)
        if not args.headless:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            tick(-1, active)
        while args.generations is None or generation < args.generations:
            base_generation = generation
            limit = (
                30
                if args.generations is None
                else min(30, args.generations - generation)
            )
            if active["phase"] < 2:
                active = train(w, limit, active, policy, tick)
            elif active["phase"] < 13:
                active = advance_route(w, active, limit, policy, tick)
            else:
                if "axe_frames" not in active:
                    active = replay(w, active["actions"])
                    if active is None:
                        raise RuntimeError("The new run failed verification")
                    store_node(active, "record")
                if active["axe_frames"] <= TARGET:
                    latest = active
                    break
                active = optimize(w, active, policy, limit, tick, pump)
            latest = active
    except (KeyboardInterrupt, StopTraining):
        print("Saving before exit", flush=True)
    finally:
        w.close()
        if latest is not None:
            save()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
