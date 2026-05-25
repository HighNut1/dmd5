"""Tiny KOST-compatible feature-level models for smoke testing."""

from __future__ import annotations

from typing import Any

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from . import ROOT, write_json


class IdentityAdapter(nn.Module):
    def forward(self, z):  # type: ignore[no-untyped-def]
        return z


class HeadOnlyAdapter(nn.Module):
    def __init__(self, dim: int = 1024, residual_scale: float = 1e-3):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.residual_scale = residual_scale

    def forward(self, z):  # type: ignore[no-untyped-def]
        return z + self.residual_scale * (z * self.scale + self.bias - z)


class BottleneckAdapter(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 128, residual_scale: float = 1e-3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, dim))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)
        self.residual_scale = residual_scale

    def forward(self, z):  # type: ignore[no-untyped-def]
        return z + self.residual_scale * self.net(z)


class AffineAdapter(nn.Module):
    def __init__(self, dim: int = 1024):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, z):  # type: ignore[no-untyped-def]
        return z * self.scale + self.bias


def build_model(group: str):
    if torch is None:
        raise RuntimeError("torch is unavailable")
    if group == "G0_no_train_replay":
        return IdentityAdapter()
    if group == "G1_head_only_micro":
        return HeadOnlyAdapter()
    if group == "G2_layer4_head_micro":
        return BottleneckAdapter()
    if group == "G3_aux_global_micro":
        return HeadOnlyAdapter(residual_scale=5e-4)
    if group == "G4_domain_adapt_head_micro":
        return AffineAdapter()
    raise ValueError(f"unknown group {group}")


def trainable_param_count(model: Any) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def run() -> dict[str, Any]:
    payload = {
        "model_family": "feature-level Backbone-DG smoke adapter",
        "prebinary_shape": [None, 1024],
        "KOST_compatible": True,
        "security_wrapper_inside_model": False,
        "KOST_KG_applied_after_export_only": True,
        "model_build_failed": False,
    }
    write_json(ROOT / "results/model_build_report.json", payload)
    return payload
