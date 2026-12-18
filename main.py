import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import argparse
import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import yaml

from emulator.pool import ACTIONS, DEFAULT_BIZ, DEFAULT_ROM, ROOT, pool, verify
from resources_win import describe, resources


def parse():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        nargs="?",
        default="train",
        choices=["train", "speedrun", "speedtrain", "doctor", "compare"],
    )
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--rom", type=Path, default=DEFAULT_ROM)
    p.add_argument("--bizhawk", type=Path, default=DEFAULT_BIZ)
    p.add_argument("--display", choices=["grid", "overlay", "none"], default="overlay")
    p.add_argument("--generations", type=int)
    p.add_argument(
        "--hours",
        type=float,
        help="Stop at a generation boundary after this many hours",
    )
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--confirm-unknown", action="store_true")
    p.add_argument("--run", default=None)
    for k in (
        "agents",
        "speed",
        "repeat",
        "port",
        "max-frames",
        "stall-frames",
        "rollout-steps",
    ):
        p.add_argument("--" + k, type=int)
    args = p.parse_args()
    if args.checkpoint:
        args.checkpoint = args.checkpoint.resolve()
    if args.other:
        args.other = args.other.resolve()
    args.rom = args.rom.resolve()
    args.bizhawk = args.bizhawk.resolve()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    for k in cfg:
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    if not 1 <= cfg["agents"] <= 10 or not 1 <= cfg["repeat"] <= 12 or cfg["speed"] < 0:
        p.error("agents 1..10, repeat 1..12, speed >= 0")
    if (
        min(
            cfg[k]
            for k in [
                "max_frames",
                "stall_frames",
                "rollout_steps",
                "threads",
                "epochs",
                "batch_size",
            ]
        )
        < 1
    ):
        p.error("frame, training and thread counts must be positive")
    if args.generations is not None and args.generations < 1:
        p.error("positive generations required")
    if args.hours is not None and not 0 < args.hours < float("inf"):
        p.error("positive hours required")
    if args.fresh and (args.checkpoint or args.mode != "train"):
        p.error("--fresh only for training from scratch")
    return args, cfg


def atomic_copy(src, dest):
    tmp = dest.with_suffix(".pending")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def log(path, data):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")
        f.flush()


def run():
    args, cfg = parse()
    os.chdir(ROOT)
    count = cfg["agents"]
    speed = args.mode.startswith("speed")
    evaluation = args.mode == "speedrun"
    name = args.run or ("main" if count == 10 else f"test-{count}")
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid run name")
    if args.fresh:
        name += "-" + time.strftime("%Y%m%d-%H%M%S")
    base = ROOT / "checkpoints" / name
    folder = base / "speed" if args.mode == "speedtrain" else base
    folder.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    last = folder / "latest.pt"
    previous = folder / "previous.pt"
    best = folder / "best.pt"
    source = (
        args.checkpoint.resolve()
        if args.checkpoint
        else (
            base / "speed/best.pt"
            if evaluation and (base / "speed/best.pt").exists()
            else base / "best.pt"
            if evaluation or (speed and not last.exists())
            else last
        )
    )
    print("Run", name, args.mode, describe(), flush=True)
    if args.mode == "compare":
        import torch

        for path in (source, args.other or best):
            data = torch.load(path, map_location="cpu", weights_only=False)
            print(path, data["generation"], data["statistics"])
        return
    rom, exe = args.rom.resolve(), args.bizhawk.resolve()
    cfg["rom_sha256"] = verify(rom, exe, args.confirm_unknown)["sha256"]
    cfg["actions"] = list(ACTIONS)
    poolargs = (rom, exe, cfg["port"], cfg["speed"], args.confirm_unknown)
    if args.mode == "doctor":
        from ai.rewards import Tracker
        from emulator.pool import np, reset, step

        for n in sorted({1, min(2, count), count}):
            with pool(n, *poolargs) as ws:
                frames = reset(ws)
                tracks = [Tracker(f, cfg) for f in frames]
                for _ in range(50):
                    samples = step(ws, {i: (2 if i == 0 else 0, 6) for i in range(n)})
                    for i, f in samples.items():
                        tracks[i].observe(f, 6, 3200, 420)
                    if tracks[0].done:
                        break
                assert tracks[0].frontier > 100 and tracks[0].done == "death"
                assert all(t.frontier < 4 and not t.done for t in tracks[1:])
                assert np.array_equal(reset(ws)[0], frames[0])
                print(
                    "Verified", n, "workers", tracks[0].result(), describe(), flush=True
                )
        return
    import numpy as np
    import torch

    from ai import checkpoints
    from ai.model import ActorCritic
    from ai.ppo import update
    from dashboard.interface import Display
    from train import collect, fingerprint, rank, summarize

    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model = ActorCritic(len(ACTIONS)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    generators = [torch.Generator().manual_seed(seed + i + 1) for i in range(count)]
    stats = dict(
        updates=0,
        episodes=0,
        level="1-1",
        distance=0,
        score=0,
        mean=0.0,
        deaths=0,
        clears=0,
        time=None,
        delta=0.0,
        rank=[],
    )
    gen = 0
    if source.exists():
        state = checkpoints.load(source, model, optimizer, generators, device)
        if any(state["config"].get(k) != cfg[k] for k in ("actions", "rom_sha256")):
            raise ValueError("Checkpoint does not match ROM or actions")
        gen = state["generation"]
        for group in optimizer.param_groups:
            group["lr"] = cfg["learning_rate"]
        stats = state["statistics"]
        print("Restored", source, gen, fingerprint(model), flush=True)
        if source != last and not evaluation:
            if last.exists():
                raise ValueError("Use a new --run to branch from this checkpoint")
            stats["rank"] = []
        if evaluation:
            # Evaluation must not simply replay the original training seeds.
            for g in generators:
                g.seed()
        del state
    elif evaluation or speed or args.checkpoint:
        raise FileNotFoundError(source)
    if not evaluation and not last.exists():
        checkpoints.save(last, model, optimizer, gen, cfg, stats, generators)
    print("1 CNN / 1 Adam", device, count, "agents", describe(), flush=True)
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    path = logs / (name + "-" + args.mode + ".jsonl")
    total = args.generations or (1 if evaluation else sys.maxsize)
    deadline = time.monotonic() + args.hours * 3600 if args.hours else float("inf")
    display = None
    completed = failures = 0
    try:
        while completed < total:
            if resources()[1] < count * 175 + 175:
                raise MemoryError(
                    "Insufficient commit headroom. Close unused apps or run doctor --agents 2"
                )
            try:
                with pool(count, *poolargs) as ws:
                    if args.display != "none" and display is None:
                        display = Display(args.display, count)
                    while completed < total:
                        if time.monotonic() >= deadline:
                            print("Time budget reached. Last checkpoint", last)
                            return
                        if resources()[2] < 300 or resources()[1] < 150:
                            raise MemoryError(
                                "Low disk or memory, stopped at checkpoint"
                            )
                        print("Collecting", gen + 1, describe(), flush=True)
                        batch, results, meta = collect(
                            ws,
                            model,
                            generators,
                            cfg,
                            gen + 1,
                            stats,
                            display,
                            speed,
                            evaluation,
                        )
                        summary = summarize(results)
                        record = dict(
                            generation=gen + 1, episodes=results, **meta, **summary
                        )
                        if evaluation:
                            assert fingerprint(model) == meta["policy"]
                            record.update(
                                generation=gen,
                                update=False,
                                attempt_group=completed + 1,
                            )
                            recordfile = folder / "evaluation.json"
                            if not recordfile.exists() or rank(summary) > rank(
                                json.loads(recordfile.read_text())
                            ):
                                atomic_copy(source, folder / "evaluation.pt")
                                recordfile.write_text(json.dumps(record, indent=2))
                        else:
                            model.train()
                            before = [p.detach().clone() for p in model.parameters()]
                            update(
                                model,
                                optimizer,
                                *batch.tensors(device),
                                epochs=cfg["epochs"],
                                batch_size=cfg["batch_size"],
                                clip=cfg["clip"],
                                entropy_coef=cfg["entropy_coef"],
                            )
                            delta = (
                                sum(
                                    (p.detach() - b).square().sum().item()
                                    for p, b in zip(model.parameters(), before)
                                )
                                ** 0.5
                            )
                            if not 0 < delta < float("inf"):
                                raise RuntimeError("Invalid parameter update")
                            del before
                            if rank(summary) > stats["rank"]:
                                # The policy which played this generation earned the result.
                                stats["rank"] = rank(summary)
                                archive = folder / f"best-g{gen:07}.pt"
                                if not archive.exists():
                                    atomic_copy(last, archive)
                                atomic_copy(archive, best)
                            gen += 1
                            stats.update(
                                updates=stats["updates"] + 1,
                                episodes=stats["episodes"] + count,
                                mean=summary["mean"],
                                delta=round(delta, 7),
                            )
                            for k in ("deaths", "clears"):
                                stats[k] += summary[k]
                            for k in ("score", "distance", "level"):
                                stats[k] = max(stats[k], summary[k])
                            if summary["time"]:
                                stats["time"] = min(
                                    stats["time"] or sys.maxsize, summary["time"]
                                )
                            record.update(
                                update=True,
                                delta=delta,
                                new_policy=fingerprint(model),
                                stats=stats.copy(),
                            )
                            atomic_copy(last, previous)
                            checkpoints.save(
                                last, model, optimizer, gen, cfg, stats, generators
                            )
                        log(path, record)
                        print(
                            "Finished",
                            record["generation"],
                            summary,
                            "L2",
                            record.get("delta"),
                            "checkpoint",
                            source if evaluation else last,
                            flush=True,
                        )
                        completed += 1
                        failures = 0
                        del batch
            except (ConnectionError, TimeoutError) as err:
                failures += 1
                print(
                    "IPC error",
                    err,
                    "discarding unfinished rollout",
                    failures,
                    flush=True,
                )
                if failures >= 3:
                    raise
                if not evaluation:
                    restored = checkpoints.load(
                        last, model, optimizer, generators, device
                    )
                    stats = restored["statistics"]
                    gen = restored["generation"]
                    del restored
                time.sleep(2)
    finally:
        if display:
            display.close()
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("Stopped. The last committed generation is safe.")
    except Exception:
        print(describe(), file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
