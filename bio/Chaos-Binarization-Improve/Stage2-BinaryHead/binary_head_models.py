from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class ModelForward:
    q: torch.Tensor
    delta: torch.Tensor
    state: torch.Tensor | None


def _zero_init_linear(layer: nn.Linear, std: float = 0.0) -> None:
    if std > 0.0:
        nn.init.normal_(layer.weight, mean=0.0, std=float(std))
        if layer.bias is not None:
            nn.init.normal_(layer.bias, mean=0.0, std=float(std))
    else:
        nn.init.zeros_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class IdentityBinaryHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.state_dim = int(dim)

    def forward(self, z: torch.Tensor) -> ModelForward:
        delta = torch.zeros_like(z)
        return ModelForward(q=z, delta=delta, state=None)


class LinearResidualBinaryHead(nn.Module):
    def __init__(self, dim: int, rho: float) -> None:
        super().__init__()
        self.dim = int(dim)
        self.state_dim = int(dim)
        self.rho = float(rho)
        self.proj = nn.Linear(int(dim), int(dim))
        _zero_init_linear(self.proj, std=0.0)

    def forward(self, z: torch.Tensor) -> ModelForward:
        delta = self.proj(z)
        q = z + self.rho * delta
        return ModelForward(q=q, delta=delta, state=None)


class MLPResidualBinaryHead(nn.Module):
    def __init__(self, dim: int, rho: float, dropout: float = 0.1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.state_dim = int(dim)
        self.rho = float(rho)
        self.norm = nn.LayerNorm(int(dim))
        self.fc1 = nn.Linear(int(dim), int(dim))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.fc2 = nn.Linear(int(dim), int(dim))
        _zero_init_linear(self.fc2, std=0.0)

    def forward(self, z: torch.Tensor) -> ModelForward:
        h = self.norm(z)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        delta = self.fc2(h)
        q = z + self.rho * delta
        return ModelForward(q=q, delta=delta, state=None)


class ChaosBinaryHead(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        rho: float,
        T: int,
        alpha: float,
        state_dim: int,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.state_dim = int(state_dim)
        self.rho = float(rho)
        self.T = int(T)
        self.alpha = float(alpha)

        self.wz = nn.Linear(int(dim), int(state_dim))
        self.wr = nn.Linear(int(state_dim), int(state_dim))
        self.ur = nn.Linear(int(state_dim), int(state_dim), bias=False)
        self.mu_raw = nn.Parameter(torch.zeros(int(state_dim), dtype=torch.float32))
        self.wq = nn.Linear(int(state_dim), int(dim))
        _zero_init_linear(self.wq, std=0.0)

    def forward(self, z: torch.Tensor) -> ModelForward:
        s_t = torch.sigmoid(self.wz(z))
        mu = 3.6 + 0.4 * torch.sigmoid(self.mu_raw)
        for _ in range(self.T):
            u_t = mu.unsqueeze(0) * s_t * (1.0 - s_t)
            r_t = torch.tanh(self.wr(s_t) + self.ur(u_t))
            s_t = (1.0 - self.alpha) * s_t + self.alpha * r_t
        delta = self.wq(s_t)
        q = z + self.rho * delta
        return ModelForward(q=q, delta=delta, state=s_t)


def build_model(
    *,
    model_type: str,
    dim: int,
    rho: float = 0.0,
    T: int = 0,
    alpha: float = 0.0,
    state_dim: int | None = None,
    dropout: float = 0.1,
) -> nn.Module:
    kind = str(model_type)
    if kind == "identity":
        return IdentityBinaryHead(dim=dim)
    if kind == "linear_residual":
        return LinearResidualBinaryHead(dim=dim, rho=float(rho))
    if kind == "mlp_residual":
        return MLPResidualBinaryHead(dim=dim, rho=float(rho), dropout=float(dropout))
    if kind == "chaos_binary_head":
        return ChaosBinaryHead(
            dim=dim,
            rho=float(rho),
            T=int(T),
            alpha=float(alpha),
            state_dim=int(state_dim if state_dim is not None else dim),
        )
    raise KeyError(f"unknown model_type: {kind}")

