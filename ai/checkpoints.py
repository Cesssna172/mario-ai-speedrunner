"""Checkpoint shared model and optimizer at generation boundaries."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def save(path, model, optimizer, generation, config, statistics, agent_rngs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "generation": generation,
        "config": config,
        "statistics": statistics,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
        "agent_rngs": [generator.get_state() for generator in agent_rngs],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, model, optimizer, agent_rngs, device="cpu"):
    # Checkpoints are executable pickle data: load only files you trust.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if len(state["agent_rngs"]) != len(agent_rngs):
        raise ValueError("checkpoint agent count differs")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    for generator, saved in zip(agent_rngs, state["agent_rngs"]):
        generator.set_state(saved.cpu())
    return state
