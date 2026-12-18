import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys

import cv2
import numpy as np

from emulator.pool import pool, reset, step
from resources_win import describe

n = int(sys.argv[1])
with pool(n) as ws:
    start = reset(ws)
    print("start", ws[0].frame, describe(), flush=True)
    cv2.imwrite("data/start.png", start[0])
    for j in range(90):
        images = step(ws, {i: (2 if i == 0 else 0, 6) for i in range(n)})
        if j % 5 == 0:
            cv2.imwrite(f"data/probe{j}.png", images[0])
    print("independent", len({f.tobytes() for f in images.values()}), describe())
    if n > 1:
        assert not np.array_equal(images[0], images[1])
    assert np.array_equal(reset(ws)[0], start[0])
    print("reset OK")
