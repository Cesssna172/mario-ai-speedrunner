"""Export a compact preview of the last completed group and its actual winner."""

import os

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import json
from pathlib import Path

import pygame as pg
from PIL import Image

from dashboard.race import Atlas, Race, Reel


def export(folder, out):
    report = json.loads((folder / "completed.json").read_text())
    atlas = Atlas(folder)
    reel = Reel()
    for file in report["waves"]:
        reel.load(folder / file)
    display = Race()
    display.hide = True
    frames = []

    def capture():
        if len(frames) >= 240:
            return
        surface = pg.transform.scale(display.canvas, (832, 468))
        frames.append(
            Image.frombytes(
                "RGB", surface.get_size(), pg.image.tobytes(surface, "RGB")
            ).convert("P", palette=Image.Palette.ADAPTIVE, colors=96)
        )

    display.present = capture
    gen = report["generation"]
    display.playback(atlas, reel, gen, report["repeat"], 1000)
    display.champion(folder / report["film"], gen, report["repeat"], 1000)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=round(1000 * report["repeat"] / 60),
        optimize=True,
    )
    pg.quit()
    print(out, len(frames), "samples")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("checkpoints/evolution-20"))
    p.add_argument("--out", type=Path, default=Path("logs/preview.gif"))
    args = p.parse_args()
    export(args.folder, args.out)
