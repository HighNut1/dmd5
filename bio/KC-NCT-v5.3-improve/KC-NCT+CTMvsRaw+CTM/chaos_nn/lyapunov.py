from __future__ import annotations

import numpy as np
import torch


def trajectory_growth(states_a: list[torch.Tensor], states_b: list[torch.Tensor], eps: float = 1e-6) -> np.ndarray:
    if len(states_a) != len(states_b):
        raise ValueError("state trajectories must have the same length")
    if len(states_a) < 2:
        return np.zeros(states_a[0].shape[0], dtype=np.float32)

    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    deltas = torch.linalg.norm(stack_a - stack_b, dim=-1).clamp_min(eps)
    growth = torch.log(deltas[:, 1:] / deltas[:, :-1].clamp_min(eps)).mean(dim=1)
    return growth.detach().cpu().numpy().astype(np.float32)


def trajectory_distance(states_a: list[torch.Tensor], states_b: list[torch.Tensor]) -> np.ndarray:
    if len(states_a) != len(states_b):
        raise ValueError("state trajectories must have the same length")
    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    return torch.linalg.norm(stack_a - stack_b, dim=-1).detach().cpu().numpy().astype(np.float32)

