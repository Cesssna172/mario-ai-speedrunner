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
        logits = hidden @ self.output[:-1] + self.output[-1]
        a = int(logits.argmax())
        self.buttons.fill(0)
        self.buttons[a] = 1
        return a


def quality(result):
    """Finishes compete on emulator time only. Partial runs race to each screen."""
    if result["reason"] == "win":
        return (1, -result["frames"])
    world, stage = map(int, result["level"].split("-"))
    distance = result["distance"]
    arrival = result.get("frontier_frame", result["frames"])
    # A speed advantage can offset up to 48 px, never a full screen of progress.
    # Use first arrival so an early death cannot beat a rival for ending sooner.
    pace = distance / max(1, arrival)
    return (
        0,
        world,
        stage,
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
