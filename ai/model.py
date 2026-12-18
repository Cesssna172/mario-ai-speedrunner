"""Shared visual actor-critic for discrete actions."""

from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, actions=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, 8, 4),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(1568, 128),
            nn.ReLU(),
        )
        self.actor = nn.Linear(128, actions)
        self.critic = nn.Linear(128, 1)

    def forward(self, frames):
        features = self.encoder(frames.float() / 255.0)
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(
            -1
        )
