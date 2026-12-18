"""PPO update on a complete, frozen-policy rollout."""

import torch
from torch import nn


def update(
    model,
    optimizer,
    observations,
    actions,
    old_logp,
    returns,
    advantages,
    *,
    epochs=4,
    batch_size=64,
    clip=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
):
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )
    count = len(actions)
    if not count:
        raise ValueError("empty rollout")
    for _ in range(epochs):
        for ids in torch.randperm(count, device=actions.device).split(batch_size):
            distribution, value = model(observations[ids])
            ratio = (distribution.log_prob(actions[ids]) - old_logp[ids]).exp()
            objective = torch.minimum(
                ratio * advantages[ids],
                ratio.clamp(1 - clip, 1 + clip) * advantages[ids],
            )
            loss = (
                -objective.mean()
                + value_coef * (value - returns[ids]).square().mean()
                - entropy_coef * distribution.entropy().mean()
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()


def gae(rewards, values, next_values, terminated, boundaries, gamma=0.99, lam=0.95):
    """Time-major tensors; bootstrap truncations but stop GAE at all episode boundaries."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = (
            rewards[t]
            + gamma * next_values[t] * (1 - terminated[t].float())
            - values[t]
        )
        carry = delta + gamma * lam * (1 - boundaries[t].float()) * carry
        advantage[t] = carry
    return advantage, advantage + values
