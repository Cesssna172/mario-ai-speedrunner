import zlib

import numpy as np
import torch

from ai.rollout_buffer import Rollout


def test_stacks_and_returns_do_not_cross_workers():
    b = Rollout()
    cfg = {"gamma": 0.9, "gae_lambda": 1.0}

    def record(n):
        return (0, -1.0, 0.0, 1.0, zlib.compress(np.full((84, 84), n, np.uint8)))

    b.append_episode([record(1), record(2)], 42, True, cfg)
    b.append_episode([record(3)], 2, False, cfg)
    obs, _, _, _, ret = b.tensors("cpu")
    assert torch.allclose(ret, torch.tensor([1.9, 1, 2.8]))
    actual = obs[torch.tensor([2, 1])][:, :, 0, 0].tolist()
    assert actual == [[3, 3, 3, 3], [1, 1, 1, 2]]
