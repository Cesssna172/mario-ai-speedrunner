"""Recheck actions learned locally against the original NesHawk from reset."""

import argparse
from itertools import groupby

import numpy as np

from emulator.ipc_server import send
from emulator.pool import ACTIONS, pool, reset
from emulator.quick import MASKS, Quick
from sprint import OUT, hud, load_node


def verify_run(path):
    node = load_node(path)
    actions = node["actions"]
    w = Quick()
    try:
        w.reset()
        with pool(1, port=44188) as ws:
            reset(ws)
            for i in range(0, len(actions), 120):
                chunk = actions[i : i + 120]
                commands = []
                for action, group in groupby(chunk):
                    length = sum(1 for _ in group)
                    w.advance(MASKS[action], length)
                    commands.append(f"{length}:{ACTIONS[action]};")
                send(ws[0].sock, "verify " + "".join(commands))
                actual = ws[0].read(len(chunk))
                if not np.array_equal(actual, w.screen()):
                    raise RuntimeError(f"Core mismatch by frame {i + len(chunk)}")
                if i % 2400 == 0:
                    print(i + len(chunk), hud(actual), flush=True)
            if not np.array_equal(actual, node["a"]):
                raise RuntimeError("Archived screen differs from uninterrupted run")
            print("Validated", len(actions), hud(actual), flush=True)
    finally:
        w.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str)
    verify_run(OUT / parser.parse_args().checkpoint)
