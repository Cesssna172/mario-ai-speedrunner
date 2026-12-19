"""Neuroevolution on local image sensors. No RAM, scripts or pretrained policy."""

import cv2
import numpy as np

from emulator.pool import ACTIONS

# Three channels in a 10 by 7 grid around the avatar, plus motion and button state.
INPUTS = 10 * 7 * 3 + 7 + len(ACTIONS)
HIDDEN = 16
GENES = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * len(ACTIONS)


def population(rng, n):
    genes = rng.standard_normal((n, GENES), dtype=np.float32)
    genes[:, : (INPUTS + 1) * HIDDEN] *= 0.15
    genes[:, (INPUTS + 1) * HIDDEN :] *= 0.42
    return genes


class Controller:
    def __init__(self, genome):
        split = (INPUTS + 1) * HIDDEN
        self.hidden = genome[:split].reshape(INPUTS + 1, HIDDEN)
        self.output = genome[split:].reshape(HIDDEN + 1, -1)
        self.previous = None
        self.buttons = np.zeros(len(ACTIONS), np.float32)
        self.trace = []
        self.inputs = []

    def act(self, frame, t):
        x, y = t.last
        # Coarse occupancy, dark edges and bright objects. Pad visible boundaries.
        x0, y0 = x - 40, y - 56
        patch = frame[max(32, y0) : y0 + 112, max(0, x0) : x0 + 160]
        patch = cv2.copyMakeBorder(
            patch,
            max(0, 32 - y0),
            max(0, y0 + 112 - 224),
            max(0, -x0),
            max(0, x0 + 160 - 256),
            cv2.BORDER_REPLICATE,
        )
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        channels = cv2.merge(
            [
                cv2.absdiff(gray, int(gray[0, 0])),
                cv2.Canny(gray, 45, 95),
                cv2.inRange(gray, 190, 255),
            ]
        )
        sensor = (
            cv2.resize(channels, (10, 7), interpolation=cv2.INTER_AREA)
            .flatten()
            .astype(np.float32)
            / 128
        )
        px, py = self.previous or (t.camera + x, y)
        self.previous = (t.camera + x, y)
        features = np.r_[
            sensor,
            np.array(
                [
                    x / 128 - 1,
                    y / 112 - 1,
                    (t.camera + x - px) / 20,
                    (y - py) / 40,
                    min(1, t.stale / 120),
                    float(t.air),
                    float(t.pos is not None),
                ],
                np.float32,
            ),
            self.buttons,
            np.float32(1),
        ]
        hidden = np.tanh(features @ self.hidden)
        self.inputs.append(features)
        logits = hidden @ self.output[:-1] + self.output[-1]
        a = int(logits.argmax())
        self.trace.append(np.append(hidden, np.float32(a)))
        self.buttons.fill(0)
        self.buttons[a] = 1
        return a


def quality(result):
    """Finishes compete on emulator time only. Partial runs race to each screen."""
    if result["reason"] == "win":
        return (1, -result["frames"])
    world, stage = map(int, result["level"].split("-"))
    # Routes can converge on the same level with very different total lengths.
    # Compare local progress and absolute time from 1-1, including skipped work.
    distance = result.get("level_distance", result["distance"])
    arrival = result.get("frontier_frame", result["frames"])
    if "level_distance" in result:
        arrival = max(arrival, result.get("playable_frame") or 0)
    # A speed advantage can offset up to 48 px, never a full screen of progress.
    # Use first arrival so an early death cannot beat a rival for ending sooner.
    pace = distance / max(1, arrival)
    # Prefer leaving a room over standing on its pipe, without inflating pixels.
    distance += 64 * result.get("room", 0)
    return (
        0,
        world,
        stage,
        result.get("playable_frame") is not None,
        distance // 256,
        distance + min(48.0, 24 * pace),
        -arrival,
        result["reason"] not in ("death", "pit"),
        result["reward"],
    )


def breed(genes, results, rng, rate, sigma):
    """Preserve elites, then choose two survivors per child and mutate genes."""
    order = sorted(range(len(genes)), key=lambda i: quality(results[i]), reverse=True)
    pool = genes[order[: max(2, len(order) // 4)]]
    elite = max(1, len(order) // 20)
    new = np.empty_like(genes)
    new[:elite] = pool[:elite]
    for i in range(elite, len(new)):
        a, b = rng.choice(len(pool), 2, replace=False)
        # Uniform crossover. A proportion of children inherit a single parent.
        child = pool[a].copy()
        if rng.random() < 0.75:
            use_b = rng.random(GENES) < 0.5
            child[use_b] = pool[b, use_b]
        mutated = rng.random(GENES) < rate
        child[mutated] += rng.normal(0, sigma, mutated.sum())
        new[i] = child
    return new


def redirect(genome, trace, index, target):
    """Project output weights onto decision constraints up to one new decision."""
    layer = Controller(genome).output
    h = np.ones((index + 1, HIDDEN + 1), dtype=np.float64)
    h[:, :-1] = trace[:index + 1, :-1]
    wanted = trace[:index + 1, -1].astype(int)
    if wanted[-1] == target:
        return None
    wanted[-1] = target
    weights = layer.astype(np.float64)
    rows = np.arange(len(h))
    norms = (h * h).sum(axis=1)
    # Correct the worst violated inequality, including earlier decisions.
    # Keep a small margin so the float32 controller also makes the same choices.
    for _ in range(320):
        scores = h @ weights
        preferred = scores[rows, wanted]
        scores[rows, wanted] = -np.inf
        rivals = scores.argmax(axis=1)
        gap = scores[rows, rivals] - preferred
        k = gap.argmax()
        if gap[k] < -0.0002:
            child = genome.copy()
            updated = Controller(child).output
            updated[:] = weights
            logits = trace[:index + 1, :-1] @ updated[:-1] + updated[-1]
            if np.array_equal(logits.argmax(axis=1), wanted):
                return child
            return None
        delta = h[k] * (0.7 * (gap[k] + 0.001) / norms[k])
        weights[:, wanted[k]] += delta
        weights[:, rivals[k]] -= delta
    return None


def redirect_hidden(genome, inputs, actions, index, target):
    """Move a decision boundary using the visual features, preserving the prefix."""
    x = inputs[:index + 1]
    wanted = actions[:index + 1].astype(int)
    if wanted[-1] == target:
        return None
    wanted[-1] = target
    child = genome.copy()
    net = Controller(child)
    output = net.output
    rows = np.arange(len(x))
    # Downweight sensor combinations common to the entire run. This gives
    # rare views near the obstacle a chance to change the decision.
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += 0.1
    directions = np.linalg.solve(gram, x.T).T.copy()
    raw = x @ net.hidden
    for _ in range(120):
        h = np.tanh(raw)
        scores = h @ output[:-1] + output[-1]
        preferred = scores[rows, wanted]
        scores[rows, wanted] = -np.inf
        rivals = scores.argmax(axis=1)
        gap = scores[rows, rivals] - preferred
        k = gap.argmax()
        if gap[k] < -0.0005:
            # Verify with the actual updated weights, not the incremental estimate.
            logits = np.tanh(x @ net.hidden) @ output[:-1] + output[-1]
            return child if np.array_equal(logits.argmax(axis=1), wanted) else None
        grad = (output[:-1, wanted[k]] - output[:-1, rivals[k]]) * (1 - h[k] ** 2)
        denom = (grad @ grad) * (directions[k] @ x[k]) + 0.001
        change = grad * min(0.35, (gap[k] + 0.01) / denom)
        net.hidden += np.outer(directions[k], change)
        raw += np.outer(x @ directions[k], change)
    return None


def approach_choices(trace, inputs, result, repeat, stagnant, rng):
    """Explore alternative decisions before losing control, never after a fall."""
    n = len(trace)
    end = n
    if result["reason"] == "pit":
        # y/112 - 1 and visibility are the motion features from Controller.act.
        motion = inputs[:, -(8 + len(ACTIONS)):-1 - len(ACTIONS)]
        safe = np.flatnonzero((motion[:, 1] <= 193 / 112 - 1) & (motion[:, 6] > 0))
        if not len(safe):
            return
        end = int(safe[-1]) + 1
    elif result["reason"] == "death":
        end = max(1, n - max(1, 12 // repeat))
    else:
        anchor = max(result["frontier_frame"], result.get("playable_frame") or 0)
        end = min(n, anchor // repeat + max(2, 60 // repeat))
    start = min(end - 1, (result.get("playable_frame") or 0) // repeat)
    if result["reason"] == "pit":
        # A long jump can already be lost while the sprite is still visible.
        # Search the run-up and takeoff, including bounces on moving platforms.
        y = (motion[:, 1] + 1) * 112
        visible = motion[:, 6] > 0
        rises = np.flatnonzero(
            visible[:-1] & visible[1:] & (y[1:] < y[:-1] - 2)
            & (motion[:-1, 3] >= -0.05)
        )
        recent = [int(i) for i in rises if max(start, end - 180 // repeat) <= i < end
                  and y[i] <= 193]
        if stagnant >= 3 and recent:
            # Search timing around actual takeoffs. Broaden to earlier
            # platforms as the same frontier persists.
            depth = min(len(recent), 1 + stagnant // 4)
            radius = min(10, 2 + stagnant // 2)
            for offset in rng.permutation(np.arange(-radius, 3)):
                for takeoff in reversed(recent[-depth:]):
                    idx = int(takeoff + offset)
                    if start <= idx < end and visible[idx]:
                        for action in ("Right B", "Right A B", "A", "none"):
                            if ("A" in action.split()) != ("A" in ACTIONS[int(trace[idx, -1])].split()):
                                yield idx, ACTIONS.index(action)
        for i in reversed(recent[-2:]):
            for idx, action in ((i, "Right B"), (i - 1, "Right A B"),
                                (i - 2, "Right B"), (i + 1, "Right A B")):
                if start <= idx < end:
                    yield idx, ACTIONS.index(action)
        # Vary when the learned policy changes its jump button. All subsequent
        # decisions are produced by the mutated network on fresh images.
        for offset in (12, 18, 6, 24, 30, 36):
            idx = end - 1 - max(1, round(offset / repeat))
            if idx < start:
                continue
            keys = set(ACTIONS[int(trace[idx, -1])].split()) - {"none"}
            keys.symmetric_difference_update({"A"})
            for action, name in enumerate(ACTIONS):
                if set(name.split()) - {"none"} == keys:
                    yield idx, action
                    break
    span = max(6, (96 + min(stagnant, 24) * 12) // repeat)
    for j in range(60):
        width = (max(4, 48 // repeat), span, 2 * span)[j % 3]
        idx = int(rng.integers(max(start, end - width), end))
        if j % 3 == 2:
            target = int(rng.integers(len(ACTIONS)))
        else:
            target = int(trace[int(rng.integers(max(0, idx - 60), end)), -1])
        yield idx, target


def ledge_children(children, genome, inputs, actions, stopped, best, repeat, rng):
    """Keep a second family at a nearby foothold when the leader falls."""
    if (len(children) not in (20, 30) or best["reason"] != "pit" or stopped["reason"] != "stuck"
            or best["route"] != stopped["route"]
            or not 0 <= best["level_distance"] - stopped["level_distance"] <= 256):
        return []
    start = max(0, stopped["frontier_frame"] // repeat - 2)
    if len(inputs) - start < 4:
        return []
    # Spread the mutations over the wait, so a moving platform can return.
    # A held jump button must be released before a new press is possible.
    plans = []
    for window in np.array_split(np.arange(start, len(inputs)), 4):
        for idx in rng.permutation(window)[:5]:
            held = "A" in ACTIONS[int(actions[idx])].split()
            options = ("Right B", "none", "Right") if held else ("Right A B", "Right A", "A")
            target = ACTIONS.index(options[int(rng.integers(len(options)))])
            child = redirect_hidden(genome, inputs, actions, idx, target)
            if child is None:
                continue
            slot = 8 + len(plans)
            children[slot] = child
            plans.append({"slot": slot, "frame": int(idx) * repeat, "action": target})
            break
    return plans


def focus_mutations(children, trace, result, repeat, stagnant, rng, inputs=None, recent=()):
    """Use the elite's actual hidden activations, never replay inputs in-game."""
    if trace is None or len(trace) < 3:
        return []
    elite = max(1, len(children) // 20)
    count = min(len(children) - elite - 1, int(0.7 * len(children)))
    base = children[0]
    layer = Controller(base).output
    # Look a little past the last gain too. A blocked agent can still recover.
    last_progress = max(result["frontier_frame"], result.get("playable_frame") or 0)
    anchor = min(len(trace) - 1, last_progress // repeat)
    end = min(len(trace), anchor + max(1, 24 // repeat))
    window = min(end, max(3, (96 + min(stagnant, 24) * 12) // repeat))
    focused = []
    tried = set(recent)
    if inputs is not None and len(inputs) == len(trace) and result["reason"] != "win":
        for index, target in approach_choices(trace, inputs, result, repeat, stagnant, rng):
            if len(focused) >= count:
                break
            if (index, target) in tried or target == trace[index, -1]:
                continue
            tried.add((index, target))
            child = redirect_hidden(base, inputs, trace[:, -1], index, target)
            if child is None:
                continue
            slot = elite + len(focused)
            children[slot] = child
            focused.append({"slot": slot, "frame": index * repeat, "action": target})
        if result["reason"] == "pit":
            return focused
    for attempt in range(count * 4):
        if len(focused) == count:
            break
        # Mix nearby changes, longer approaches and earlier speed improvements.
        span = (max(2, 60 // repeat), window, window, end)[attempt % 4]
        if result["reason"] == "win":
            span = end
        index = int(rng.integers(max(0, end - span), end))
        old = int(trace[index, -1])
        logits = trace[index, :-1] @ layer[:-1] + layer[-1]
        logits[old] = -np.inf
        target = int(logits.argmax() if rng.random() < 0.55 else rng.integers(len(ACTIONS)))
        if target == old or (index, target) in tried:
            continue
        tried.add((index, target))
        child = redirect(base, trace, index, target)
        if child is None:
            continue
        slot = elite + len(focused)
        children[slot] = child
        focused.append({"slot": slot, "frame": index * repeat, "action": target})
    return focused
