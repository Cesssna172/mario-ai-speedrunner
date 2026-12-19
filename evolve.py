"""Evolutionary alternative to the PPO trainer. Each candidate plays once."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import argparse
import ctypes
import hashlib
from itertools import count
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pygame as pg
import yaml

from ai.evolution import Controller, breed, focus_mutations, ledge_children, population, quality
from ai.rewards import Tracker
from ai.autosave import Autosave
from ai.anypercent import Shortcuts, pace_children
from ai.routes import Routes
from dashboard.race import Atlas, Race, Reel, cut, scene_id
from emulator.pool import DEFAULT_BIZ, DEFAULT_ROM, ROOT, pool, reset, step, verify
from resources_win import describe, resources


def commit(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, **values)
    for attempt in range(41):
        try:
            os.replace(temp, path)
            break
        except PermissionError:
            if attempt == 40:
                raise
            time.sleep(0.25)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def ledge_path(folder, route):
    return folder / ("ledge-" + "_".join(route) + ".npz")


def save_ledge(folder, result, net, genome):
    path = ledge_path(folder, result["route"])
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            previous = json.loads(str(data["result"]))
        if quality(previous) > quality(result):
            return
    commit(path, genome=genome, inputs=np.asarray(net.inputs),
           actions=np.asarray(net.trace)[:, -1].astype(np.uint8),
           result=json.dumps(result))


def wave(ws, genes, start, cfg, gen, atlas, history, display, routes=None, shortcuts=None,
         full_run=False, autosave=None):
    candidates = {}
    frames = reset(ws)
    tracks = [Tracker(f, cfg) for f in frames]
    nets = [Controller(g) for g in genes[start : start + len(ws)]]
    reel = Reel()
    footage = [[] for _ in ws]
    atlas.observe(frames[0], tracks[0])
    active = list(range(len(nets)))
    last = 0
    size = 0
    key = [str(gen), str(start), digest(genes[start:start + len(ws)])]
    if autosave and autosave.restore(key, ws, tracks, nets, frames, footage, reel, candidates):
        active = [i for i in active if not tracks[i].done]
        size = sum(len(png) for film in footage for png in film)
    elif routes and not full_run and (gen % 5 or start > 0):
        size = routes.resume(ws, nets, tracks, frames, footage, reel, start)
    resumed = tracks[0].resumed_frame
    while active:
        actions = {
            i: (
                nets[i].act(frames[i], tracks[i]),
                min(cfg["repeat"], cfg["max_frames"] - tracks[i].frames),
            )
            for i in active
        }
        pixels = step(ws, actions)
        for i in active:
            t = tracks[i]
            frames[i] = pixels[i]
            t.observe(frames[i], actions[i][1], cfg["max_frames"], cfg["stall_frames"], speed=True)
            if shortcuts:
                shortcuts.consider(candidates, t, i)
            atlas.observe(frames[i], t)
            reel.add(start + i, frames[i], t)
            if size < 32 * 1024**2:
                footage[i].append(ws[i].png)
                size += len(ws[i].png)
            if routes:
                routes.save(ws[i], t, nets[i], genes[start + i], footage[i], reel, start + i)
        tick = tracks[active[0]].frames
        active = [i for i in active if not tracks[i].done]
        if autosave and time.monotonic() >= autosave.due:
            autosave.save(key, ws, tracks, nets, footage, reel, candidates)
        if display and (time.monotonic() - last > 0.08 or not active):
            ghosts = history.timeline.get(tick, [])
            samples = [
                (lev, x, y, history.sprites[s], False) for _, lev, x, y, s in ghosts
            ]
            views = {}
            for i in active:
                t = tracks[i]
                scene = scene_id(t)
                rank = (t.pos is not None, t.distance)
                if scene not in views or rank > views[scene][0]:
                    views[scene] = (rank, t.camera, frames[i])
                if t.pos:
                    x, y = t.pos
                    samples.append(
                        (
                            scene,
                            t.camera + x,
                            y,
                            cut(frames[i], x, y),
                            True,
                        )
                    )
            fastest = max(tracks[:len(nets)], key=lambda t: quality(t.result()))
            status = (f"Попытки {start + 1}–{start + len(nets)} из {len(genes)}    /    В игре {len(active)}"
                      f"    /    Повторы {len(ghosts) if display.ghosts else 0}"
                      f"    /    Any%  {fastest.level[0]}-{fastest.level[1]}  "
                      f"{fastest.frames / 60.0988:.1f} с от старта")
            if resumed:
                status += f"    /    Старт с кадра {resumed}"
            try:
                display.draw(atlas, gen, samples, status,
                             views={scene: (cam, f) for scene, (_, cam, f) in views.items()})
            except KeyboardInterrupt:
                if autosave:
                    autosave.save(key, ws, tracks, nets, footage, reel, candidates)
                raise
            if 140 <= tick < 140 + cfg["repeat"]:
                pg.image.save(display.canvas, str(ROOT / "logs" / "evolution.png"))
            if 3120 <= tick < 3120 + cfg["repeat"]:
                pg.image.save(display.canvas, str(ROOT / "logs" / "next-level.png"))
            last = time.monotonic()
    if shortcuts:
        shortcuts.save(candidates, nets, genes[start:start + len(nets)], cfg["repeat"])
    results = [t.result() for t in tracks[:len(nets)]]
    for j, score in enumerate(results):
        pos = tracks[j].pos
        if score["reason"] == "stuck" and pos and pos[1] <= 193 and not tracks[j].entering:
            save_ledge(atlas.folder, score, nets[j], genes[start + j])
    i = max(range(len(results)), key=lambda i: quality(results[i]))
    return (results, reel, footage[i], i, [np.asarray(net.trace) for net in nets],
            np.asarray(nets[i].inputs))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--population", type=int, default=30)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--parents", type=Path, help="Seed a new run from previously evaluated genomes")
    p.add_argument("--auto-replay", action="store_true")
    p.add_argument("--generations", type=int, default=None)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--max-frames", type=int, default=102400)
    p.add_argument("--stall-frames", type=int, default=180)
    p.add_argument("--repeat", type=int, default=6)
    p.add_argument("--speed", type=int, default=0)
    p.add_argument("--seed", type=int, default=7231)
    p.add_argument("--run", default=None)
    p.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    p.add_argument("--bizhawk", type=Path, default=DEFAULT_BIZ)
    p.add_argument("--port", type=int, default=43871)
    p.add_argument("--rate", type=float, default=0.06)
    p.add_argument("--sigma", type=float, default=0.16)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--no-checkpoints", action="store_true", help="Run each attempt from 1-1")
    p.add_argument("--replay", choices=("crowd", "best"))
    p.add_argument("--playback-speed", type=float, default=2)
    a = p.parse_args()
    if not (
        1 <= a.agents <= 10
        and a.agents <= a.population <= 1000
        and a.population >= 4
        and 1 <= a.repeat <= 12
        and 0 < a.rate <= 1
        and a.sigma > 0
        and (a.hours is None or a.hours > 0)
        and (a.generations is None or a.generations > 0)
        and min(a.max_frames, a.stall_frames, a.playback_speed)
        > 0
    ):
        p.error(
            "Check agents (1..10), population (4..1000), frame limits and mutation settings"
        )
    name = a.run or f"evolution-{a.population}"
    if not name.replace("-", "").replace("_", "").isalnum():
        p.error("Invalid run name")
    cv2.setNumThreads(1)
    folder = ROOT / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    statefile = folder / "population.npz"
    leader_trace = None
    leader_inputs = None
    atlas = Atlas(folder)
    if a.replay:
        if not (folder / "completed.json").exists():
            p.error("No completed generation yet. Wait for the first generation.")
        report = json.loads((folder / "completed.json").read_text())
        display = Race("Повтор")
        if a.replay == "crowd":
            history = Reel()
            for path in report["waves"]:
                history.load(folder / path)
            display.playback(
                atlas, history, report["generation"], report["repeat"], a.playback_speed
            )
        else:
            display.champion(
                folder / report["film"],
                report["generation"],
                report["repeat"],
                a.playback_speed,
            )
        return
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg.update(repeat=a.repeat, max_frames=a.max_frames, stall_frames=a.stall_frames)
    info = verify(a.rom.resolve(), a.bizhawk.resolve())
    settings = dict(
        objective="speed-v1",
        agents=a.agents,
        population=a.population,
        repeat=a.repeat,
        max_frames=a.max_frames,
        stall_frames=a.stall_frames,
        rom=info["sha256"],
        rate=a.rate,
        sigma=a.sigma,
        seed=a.seed,
    )
    rng = np.random.default_rng(a.seed)
    if statefile.exists():
        with np.load(statefile, allow_pickle=False) as data:
            genes = data["genes"]
            state = json.loads(str(data["state"]))
            if "leader_trace" in data:
                leader_trace = data["leader_trace"]
            if "leader_inputs" in data:
                leader_inputs = data["leader_inputs"]
        if settings != state["settings"]:
            raise ValueError(
                "This population uses different settings. Use a new --run."
            )
        rng.bit_generator.state = state["rng"]
    else:
        genes = population(rng, a.population)
        lineage = None
        if a.parents:
            with np.load(a.parents, allow_pickle=False) as previous:
                old = json.loads(str(previous["state"]))
                if old["settings"]["rom"] != info["sha256"]:
                    raise ValueError("Parent ROM does not match")
                scores = old["results"]
                if len(scores) < a.population:
                    raise ValueError("Not enough evaluated parents in the source checkpoint")
                indices = sorted(range(len(scores)), key=lambda i: quality(scores[i]),
                                 reverse=True)[:a.population]
                genes[:] = previous["genes"][indices]
                lineage = dict(source=str(a.parents), indices=indices, sha256=digest(genes))
                print("Imported parents", lineage, flush=True)
        state = dict(
            lineage=lineage,
            generation=1,
            settings=settings,
            results=[],
            waves=[],
            rng=rng.bit_generator.state,
            record=None,
        )
        commit(statefile, genes=genes, state=json.dumps(state))
    if state["results"] and state["results"][0].get("vision_version") != 3:
        # Re-evaluate the same genomes without credit for enemy movement.
        state.update(results=[], waves=[])
        state.pop("elite_actions", None)
        leader_trace = None
        leader_inputs = None
        for plan in state.get("focused", []):
            plan.pop("actual_frame", None)
            plan.pop("verified", None)
    if state["record"] and state["record"].get("vision_version") != 3:
        state["pre_vision_record"] = state.pop("record")
        state["recent_changes"] = []
        state["record"] = None
    if "stagnant" not in state:
        records = [int(f.stem.split("-")[-1]) for f in folder.glob("record-*.npz")]
        state["stagnant"] = max(0, state["generation"] - 1 - max(records, default=0))
    print(
        name,
        describe(),
        "generation",
        state["generation"],
        "evaluated",
        len(state["results"]),
        flush=True,
    )
    if resources()[1] < a.agents * 175 + 175:
        raise MemoryError(
            "Insufficient commit. Close unused apps or start another --run with fewer --agents"
        )
    deadline = None if a.hours is None else time.monotonic() + 3600 * a.hours
    autosave = Autosave(folder, commit)
    display = None
    routes = None if a.no_checkpoints else Routes(folder, settings, a.bizhawk)
    shortcuts = Shortcuts(folder, commit) if a.population == 30 else None
    with pool(a.agents, a.rom.resolve(), a.bizhawk.resolve(), a.port, a.speed) as ws:
        if not a.headless:
            display = Race()
        for _ in (count() if a.generations is None else range(a.generations)):
            gen = state["generation"]
            results = state["results"]
            history = Reel()
            for file in state["waves"]:
                history.load(folder / file)
            while len(results) < len(genes):
                if deadline is not None and time.monotonic() >= deadline:
                    return
                if resources()[1] < 180 or resources()[2] < 300:
                    raise MemoryError(describe())
                start = len(results)
                print("generation", gen, "wave", start + 1, "/", len(genes), flush=True)
                full_run = start == 0 and state.get("verify_start", False)
                scores, reel, film, idx, traces, inputs = wave(
                    ws[:len(genes) - start], genes, start, cfg, gen, atlas, history, display,
                    routes, shortcuts, full_run, autosave
                )
                state.pop("verify_start", None)
                if start == 0:
                    state["elite_actions"] = traces[0][:, -1].astype(int).tolist()
                for plan in state.get("focused", []) + state.get("ledge", []):
                    local = plan["slot"] - start
                    if 0 <= local < len(scores):
                        actual = traces[local][:, -1]
                        original = (state["ledge_actions"] if plan.get("ledge")
                                    else state["elite_actions"])
                        n = min(len(actual), len(original))
                        diff = np.flatnonzero(actual[:n] != original[:n])
                        first = int(diff[0]) if len(diff) else None
                        plan["actual_frame"] = first * a.repeat if first is not None else None
                        plan["verified"] = bool(
                            plan["actual_frame"] == plan["frame"]
                            and actual[first] == plan["action"]
                        )
                batchfile = f"wave-{gen % 2}-{start}.npz"
                reel.save(folder / batchfile)
                history.load(folder / batchfile)
                atlas.save()
                if not results or quality(scores[idx]) > max(map(quality, results)):
                    leader_trace = traces[idx]
                    leader_inputs = inputs
                    target = f"leader-{gen % 2}-{(start // a.agents) % 2}.zip"
                    temp = folder / "leader.tmp"
                    with zipfile.ZipFile(
                        temp, "w", compression=zipfile.ZIP_STORED
                    ) as z:
                        for k, png in enumerate(film):
                            z.writestr(f"{k:06}.png", png)
                    os.replace(temp, folder / target)
                    state["film"] = target
                    state["film_frames"] = len(film)
                results.extend(scores)
                state["waves"].append(batchfile)
                extra = {} if leader_trace is None else {"leader_trace": leader_trace}
                if leader_inputs is not None:
                    extra["leader_inputs"] = leader_inputs
                commit(statefile, genes=genes, state=json.dumps(state), **extra)
                print(
                    "saved",
                    len(results),
                    "best",
                    max(results, key=quality),
                    describe(),
                    flush=True,
                )
                del film
            winner = max(range(len(genes)), key=lambda i: quality(results[i]))
            best = results[winner]
            if not state["record"] or quality(best) > quality(state["record"]):
                state["record"] = best
                state["stagnant"] = 0
                commit(
                    folder / f"record-{gen:06}.npz",
                    genome=genes[winner],
                    result=json.dumps(best),
                )
            else:
                state["stagnant"] += 1
            next_genes = breed(genes, results, rng, a.rate, a.sigma)
            # A different winning network can produce a different outcome
            # for the same decision. Only skip attempts for the same parent.
            parent_id = digest(genes[winner])
            recent = state.get("recent_changes", []) if state.get("focus_parent") == parent_id else []
            focused = focus_mutations(
                next_genes, leader_trace, best, a.repeat, state["stagnant"], rng,
                inputs=leader_inputs, recent=[tuple(pair) for pair in recent],
            )
            ledge = []
            path = ledge_path(folder, best["route"])
            state.pop("ledge_actions", None)
            if best["reason"] == "pit" and path.exists() and len(genes) in (20, 30):
                with np.load(path, allow_pickle=False) as data:
                    ledge = ledge_children(
                        next_genes, data["genome"], data["inputs"], data["actions"],
                        json.loads(str(data["result"])), best, a.repeat, rng,
                    )
                    if ledge:
                        state["ledge_actions"] = data["actions"].tolist()
                for plan in ledge:
                    plan["ledge"] = True
                taken = {plan["slot"] for plan in ledge}
                focused = [plan for plan in focused if plan["slot"] not in taken]
            discovery = (shortcuts.children(next_genes, best, a.repeat, rng, state)
                         if shortcuts else [])
            reserved = {p["slot"] for p in discovery}
            focused = [p for p in focused if p["slot"] not in reserved]
            pace = pace_children(next_genes, leader_inputs, leader_trace, best, a.repeat, rng)
            focused.extend(dict(plan, pace=True) for plan in pace)
            changes = [[p["frame"] // a.repeat, p["action"]] for p in focused]
            state["focus_parent"] = parent_id
            state["recent_changes"] = (recent + changes)[-112:]
            alternate = routes.alternate_parent(best["route"], gen) if routes else None
            if alternate is not None:
                # The last slot is outside the elite and focused offspring.
                next_genes[-1] = alternate[1]
            if not np.array_equal(next_genes[0], genes[winner]) or np.array_equal(
                genes, next_genes
            ):
                raise RuntimeError("Selection or mutation failed")
            report = dict(
                generation=gen,
                repeat=a.repeat,
                agents=a.agents,
                population=len(genes),
                winner=winner + 1,
                stagnant=state["stagnant"],
                focused=state.get("focused", []),
                ledge=state.get("ledge", []),
                shortcuts=state.get("shortcuts", []),
                next_shortcuts=len(discovery),
                next_pace=len(pace),
                next_ledge=len(ledge),
                next_focused=len(focused),
                alternate=alternate[0] if alternate else None,
                best=best,
                mean=float(np.mean([r["reward"] for r in results])),
                parent_sha256=digest(genes),
                offspring_sha256=digest(next_genes),
                waves=state["waves"],
                film=state["film"],
                film_frames=state["film_frames"],
                episodes=results,
            )
            tmp = folder / "completed.tmp"
            tmp.write_text(json.dumps(report, indent=2))
            os.replace(tmp, folder / "completed.json")
            with (ROOT / "logs" / (name + ".jsonl")).open("a") as out:
                out.write(json.dumps(report) + "\n")
            state.pop("elite_actions", None)
            state.update(
                focused=focused,
                shortcuts=discovery,
                ledge=ledge,
                generation=gen + 1, results=[], waves=[], rng=rng.bit_generator.state
            )
            leader_trace = None
            leader_inputs = None
            genes = next_genes
            commit(statefile, genes=genes, state=json.dumps(state))
            print("Bred generation", gen + 1, "winner", winner + 1, best, flush=True)
            if display and a.auto_replay:
                display.playback(
                    atlas,
                    history,
                    gen,
                    a.repeat,
                    a.playback_speed,
                    ROOT / "logs" / "crowd.png",
                )
                display.champion(
                    folder / report["film"], gen, a.repeat, a.playback_speed
                )


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for retry in range(3):
            try:
                main()
                break
            except (TimeoutError, ConnectionError) as error:
                if retry == 2:
                    raise
                print("IPC interrupted, restarting the saved wave:", error, flush=True)
                pg.quit()
                time.sleep(2)
    except KeyboardInterrupt:
        print("Stopped. Resume from the latest save.")
    finally:
        pg.quit()
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
