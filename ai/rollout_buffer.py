"""Store each observation plane once. Rebuild only a minibatch of stacks."""

import zlib

import numpy as np
import torch

from .ppo import gae


class Rollout:
    def __init__(self):
        self.planes = []
        self.indices = []
        self.actions = []
        self.logp = []
        self.advantages = []
        self.returns = []

    def append_episode(self, records, bootstrap, terminal, cfg):
        actions, logp, values, rewards, planes = zip(*records)
        start = len(self.planes)
        self.planes.extend(planes)
        self.indices.extend(
            [
                [max(start, i - j) for j in (3, 2, 1, 0)]
                for i in range(start, len(self.planes))
            ]
        )
        self.actions.extend(actions)
        self.logp.extend(logp)
        n = len(records)
        ends = torch.zeros(n, dtype=torch.bool)
        ends[-1] = True
        term = ends & terminal
        # Trace through the whole episode, including across storage chunks.
        adv, ret = gae(
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(values),
            torch.tensor((*values[1:], float(bootstrap))),
            term,
            ends,
            cfg["gamma"],
            cfg["gae_lambda"],
        )
        self.advantages.append(adv)
        self.returns.append(ret)

    def __getitem__(self, ids):
        planes = b"".join(
            zlib.decompress(self.planes[j])
            for i in ids.tolist()
            for j in self.indices[i]
        )
        return torch.from_numpy(
            np.frombuffer(planes, np.uint8).reshape(-1, 4, 84, 84).copy()
        ).to(self.device)

    def tensors(self, device):
        self.device = device
        return (
            self,
            torch.tensor(self.actions, device=device),
            torch.tensor(self.logp, device=device),
            torch.cat(self.returns).to(device),
            torch.cat(self.advantages).to(device),
        )
