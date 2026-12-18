import json

import pytest
import torch

from ai.model import ActorCritic
from emulator.pool import ACTIONS, ROOT
from train import fingerprint


def test_real_first_generation():
    file = ROOT / "checkpoints/main/generation-0000001.pt"
    log = ROOT / "logs/main-train.jsonl"
    if not file.exists() or not log.exists():
        pytest.skip("Requires the original local training run")
    state = torch.load(file, map_location="cpu", weights_only=False)
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    model = ActorCritic(len(ACTIONS))
    model.load_state_dict(state["model"])
    assert state["generation"] == 1 and state["optimizer"]["state"]
    assert len(state["agent_rngs"]) == 10 and len(rows[0]["episodes"]) == 10
    assert fingerprint(model) == rows[0]["new_policy"] != rows[0]["policy"]
    if len(rows) > 1:
        assert rows[1]["policy"] == fingerprint(model)
