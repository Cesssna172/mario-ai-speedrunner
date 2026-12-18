"""Live chart viewer; also supports non-interactive export."""

import argparse
import json
from pathlib import Path

import matplotlib

p = argparse.ArgumentParser()
p.add_argument(
    "--log", type=Path, default=Path(__file__).parent / "logs/main-train.jsonl"
)
p.add_argument("--export", type=Path)
args = p.parse_args()
if args.export:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.style.use("dark_background")
fig, axes = plt.subplots(3, 2, figsize=(11, 7), layout="constrained")
fig.patch.set_facecolor("#0a101d")
fig.canvas.manager.set_window_title("NES / PPO history")
fields = [
    ("mean", "Mean reward"),
    ("distance", "Furthest progress, px"),
    ("death_frames", "Mean frames to death"),
    ("time", "Best full game, frames"),
    ("success", "Episodes clearing a level, %"),
    ("delta", "Policy update, L2"),
]


def draw():
    rows = []
    if args.log.exists():
        for line in args.log.read_text(encoding="utf8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    for ax, (key, title) in zip(axes.flat, fields):
        ax.clear()
        ax.set_facecolor("#101b2c")
        ax.set_title(title, loc="left", fontsize=11)
        pairs = [
            (
                r["generation"],
                r.get("stats", r).get(key) if key == "time" else r.get(key),
            )
            for r in rows
        ]
        if any(v is not None for x, v in pairs):
            ax.plot(
                [x for x, v in pairs],
                [v * 100 if key == "success" else v for x, v in pairs],
                color="#66e5ce",
                marker="." if len(pairs) < 100 else None,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "No observations yet",
                transform=ax.transAxes,
                ha="center",
                color="#94a9c5",
            )
        if key == "success":
            ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.12)
        ax.tick_params(labelsize=8)
    fig.suptitle(
        "Training history    /    generation "
        + str(rows[-1]["generation"] if rows else 0)
    )
    fig.canvas.draw_idle()


draw()
if args.export:
    fig.savefig(args.export, dpi=130)
else:
    timer = fig.canvas.new_timer(interval=5000)
    timer.add_callback(draw)
    timer.start()
    plt.show()
