"""Convert real emulator screenshots to a stack of four grayscale frames."""

from collections import deque

import cv2
import numpy as np


class FrameStack:
    def __init__(self):
        self.frames = deque(maxlen=4)

    def reset(self, frame):
        image = self._convert(frame)
        self.frames.clear()
        self.frames.extend(image.copy() for _ in range(4))
        return np.stack(self.frames)

    def step(self, frame):
        if not self.frames:
            raise RuntimeError("reset the stack before step")
        self.frames.append(self._convert(frame))
        return np.stack(self.frames)

    @staticmethod
    def _convert(frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected BGR screenshot")
        return cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (84, 84),
            interpolation=cv2.INTER_AREA,
        )
