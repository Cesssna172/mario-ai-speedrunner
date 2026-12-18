import torch

from ai.model import ActorCritic
from ai.ppo import gae, update


def test_ppo_changes_weights():
    torch.manual_seed(1)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    obs = torch.randint(0, 256, (4, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        dist, values = model(obs)
        actions = dist.sample()
        logp = dist.log_prob(actions)
    before = model.actor.weight.detach().clone()
    update(
        model,
        optimizer,
        obs,
        actions,
        logp,
        values + torch.tensor([1.0, -1.0, 2.0, -2.0]),
        torch.tensor([1.0, -1.0, 2.0, -2.0]),
        epochs=1,
        batch_size=4,
    )
    assert not torch.equal(before, model.actor.weight)


def test_truncation_bootstraps_without_leaking_next_episode():
    r = torch.tensor([[1.0], [100.0]])
    v = torch.zeros_like(r)
    nv = torch.tensor([[2.0], [0.0]])
    terminated = torch.tensor([[False], [True]])
    boundaries = torch.tensor([[True], [True]])
    adv, _ = gae(r, v, nv, terminated, boundaries, gamma=0.9)
    assert torch.allclose(adv[0], torch.tensor([2.8]))
