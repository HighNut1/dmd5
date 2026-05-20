from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelForward:
    q: torch.Tensor
    tau: torch.Tensor


class IdentityThresholdModel(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, z: torch.Tensor) -> ModelForward:
        tau = torch.zeros_like(z)
        return ModelForward(q=z, tau=tau)


class GlobalThresholdModel(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.raw_tau = nn.Parameter(torch.zeros(int(dim), dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> ModelForward:
        tau = self.raw_tau.unsqueeze(0).expand_as(z)
        return ModelForward(q=z - tau, tau=tau)

    def global_tau(self) -> torch.Tensor:
        return self.raw_tau


class ReliabilityAwareThresholdModel(nn.Module):
    def __init__(self, feature_matrix: torch.Tensor, max_abs_tau: float = 0.25) -> None:
        super().__init__()
        if feature_matrix.ndim != 2:
            raise ValueError(f"feature_matrix must be 2-D, got {feature_matrix.shape}")
        self.register_buffer("feature_matrix", feature_matrix.float())
        self.max_abs_tau = float(max_abs_tau)
        self.coeffs = nn.Parameter(torch.zeros(6, dtype=torch.float32))

    def _tau_vector(self) -> torch.Tensor:
        raw_tau = self.coeffs[0] + torch.matmul(self.feature_matrix, self.coeffs[1:])
        return self.max_abs_tau * torch.tanh(raw_tau)

    def forward(self, z: torch.Tensor) -> ModelForward:
        tau_vec = self._tau_vector()
        tau = tau_vec.unsqueeze(0).expand_as(z)
        return ModelForward(q=z - tau, tau=tau)

    def global_tau(self) -> torch.Tensor:
        return self._tau_vector()


class WeakSampleAdaptiveThresholdModel(nn.Module):
    def __init__(self, dim: int, delta: float, hidden_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.delta = float(delta)
        self.net = nn.Sequential(
            nn.Linear(int(dim), int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(dim)),
        )

    def forward(self, z: torch.Tensor) -> ModelForward:
        tau = self.delta * torch.tanh(self.net(z))
        return ModelForward(q=z - tau, tau=tau)


def build_model(
    model_type: str,
    dim: int,
    *,
    feature_matrix: torch.Tensor | None = None,
    delta: float = 0.0,
) -> nn.Module:
    kind = str(model_type)
    if kind == "identity":
        return IdentityThresholdModel(dim)
    if kind == "global_threshold":
        return GlobalThresholdModel(dim)
    if kind == "reliability_aware":
        if feature_matrix is None:
            raise ValueError("reliability-aware model requires feature_matrix")
        return ReliabilityAwareThresholdModel(feature_matrix=feature_matrix)
    if kind == "sample_adaptive":
        return WeakSampleAdaptiveThresholdModel(dim=dim, delta=float(delta))
    raise KeyError(f"unknown model_type: {kind}")
