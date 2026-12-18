import torch

from ai.checkpoints import load, save
from ai.model import ActorCritic


def test_checkpoint_restores_model_optimizer_and_rng(tmp_path):
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters())
    agents = [torch.Generator().manual_seed(i) for i in range(2)]
    path = tmp_path / "generation.pt"
    expected = model.actor.weight.detach().clone()
    save(path, model, optimizer, 3, {"agents": 2}, {"rewards": []}, agents)
    expected_random = torch.rand(3, generator=agents[0])
    with torch.no_grad():
        model.actor.weight.add_(1)
    state = load(path, model, optimizer, agents)
    assert state["generation"] == 3
    assert torch.equal(expected, model.actor.weight)
    assert torch.equal(expected_random, torch.rand(3, generator=agents[0]))
