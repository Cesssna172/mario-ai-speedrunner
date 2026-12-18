import hashlib
import time
import zlib

import numpy as np
import torch

from ai.preprocessing import FrameStack
from ai.rewards import Tracker
from ai.rollout_buffer import Rollout
from emulator.pool import ROOT, reset, step
from resources_win import resources


def fingerprint(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def schedule(cfg, stats, speed):
    level = stats["level"]
    stage = 4 if speed else 3 if level > "1-1" else 2 if stats["distance"] >= 512 else 1
    repeat = 1 if speed else cfg["repeat"]
    limit = min(cfg["max_frames"], cfg["stage_limits"][stage - 1])
    return stage, repeat, limit


@torch.no_grad()
def collect(ws, model, gens, cfg, gen, stats, display, speed=False, evaluation=False):
    model.eval()
    version = fingerprint(model)
    device = next(model.parameters()).device
    frames = reset(ws)
    trackers = [Tracker(f, cfg) for f in frames]
    stacks = [FrameStack() for w in ws]
    obs = [s.reset(f) for s, f in zip(stacks, frames)]
    records = [[] for _ in ws]
    active = list(range(len(ws)))
    stage, repeat, limit = schedule(cfg, stats, speed)
    start = time.monotonic()
    ticks = 0
    last_draw = 0
    actions_seen = set()
    decisions = 0
    saved = False
    while active:
        batch = torch.from_numpy(np.stack([obs[i] for i in active])).to(device)
        policy, values = model(batch)
        probs = policy.probs.cpu()
        actions = [
            int(torch.multinomial(p, 1, generator=gens[i]))
            for p, i in zip(probs, active)
        ]
        actions_seen.add(tuple(actions))
        logps = policy.log_prob(torch.tensor(actions, device=device)).cpu().tolist()
        commands = {
            i: (a, min(repeat, limit - trackers[i].frames))
            for i, a in zip(active, actions)
        }
        received = step(ws, commands)
        for j, i in enumerate(active):
            frames[i] = received[i]
            a, n = commands[i]
            r = trackers[i].observe(frames[i], n, limit, cfg["stall_frames"], speed)
            decisions += 1
            if not evaluation:
                records[i].append(
                    (a, logps[j], float(values[j]), r, zlib.compress(obs[i][-1], 1))
                )
            obs[i] = stacks[i].step(frames[i])
        ticks += 1
        active = [i for i in active if not trackers[i].done]
        if ticks % cfg["rollout_steps"] == 0:
            if resources()[1] < 160:
                raise MemoryError("Insufficient memory during rollout")
            print(
                "rollout",
                gen,
                ticks,
                "active",
                len(active),
                "best px",
                max(t.frontier for t in trackers),
                flush=True,
            )
        if display and (
            time.monotonic() - last_draw > 0.12 or not active or ticks == 12
        ):
            display.paint(
                frames,
                trackers,
                gen,
                stats,
                f"S{stage}  {len(active)} live",
                version[:9],
            )
            last_draw = time.monotonic()
            if (
                ticks >= 12
                and not saved
                and (display.mode == "grid" or not display.fallback)
            ):
                import pygame

                name = ("evaluation-" if evaluation else "") + display.mode
                out = ROOT / "logs" / (name + ".png")
                pygame.image.save(display.screen, str(out))
                first = out.with_name(name + "-first.png")
                if not first.exists():
                    first.write_bytes(out.read_bytes())
                saved = True
    if fingerprint(model) != version:
        raise RuntimeError("Policy changed mid-generation")
    bootstrap = model(torch.from_numpy(np.stack(obs)).to(device))[1].cpu().tolist()
    rollout = Rollout()
    if not evaluation:
        for i, rec in enumerate(records):
            rollout.append_episode(
                rec, bootstrap[i], trackers[i].done in ("death", "pit", "win"), cfg
            )
    results = [t.result() for t in trackers]
    return (
        rollout,
        results,
        dict(
            policy=version,
            stage=stage,
            decisions=decisions,
            action_batches=len(actions_seen),
            elapsed=round(time.monotonic() - start, 2),
        ),
    )


def summarize(results):
    wins = [r["frames"] for r in results if r["reason"] == "win"]
    deaths = [r["frames"] for r in results if r["reason"] in ("death", "pit")]
    return dict(
        mean=round(float(np.mean([r["reward"] for r in results])), 5),
        distance=max(r["distance"] for r in results),
        level=max(r["level"] for r in results),
        score=max(r["score"] for r in results),
        clears=sum(r["clears"] for r in results),
        success=sum(r["clears"] > 0 for r in results) / len(results),
        deaths=len(deaths),
        death_frames=round(float(np.mean(deaths)), 1) if deaths else None,
        time=min(wins, default=None),
    )


def rank(summary):
    return [
        int(bool(summary["time"])),
        -(summary["time"] or 0),
        summary["level"],
        summary["distance"],
        summary["mean"],
    ]
