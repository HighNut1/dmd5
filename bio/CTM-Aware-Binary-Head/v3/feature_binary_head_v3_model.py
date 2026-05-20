from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class CTMAwareFeatureBinaryHead(nn.Module):
    """Frozen backbone feature -> z_base + residual delta, reliability and threshold."""

    def __init__(
        self,
        *,
        feature_dim: int = 512,
        hash_dim: int = 1024,
        num_classes: int = 100,
        tau_max: float = 0.05,
        beta: float = 1.0,
        alpha_init: float = 0.0,
        alpha_mode: str = "scalar",
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.hash_dim = int(hash_dim)
        self.num_classes = int(num_classes)
        self.tau_max = float(tau_max)
        self.beta = float(beta)
        self.alpha_mode = str(alpha_mode)
        self.original_hash_head = nn.Linear(self.feature_dim, self.hash_dim)
        self.residual_adapter = nn.Linear(self.feature_dim, self.hash_dim)
        self.reliability_head = nn.Linear(self.feature_dim, self.hash_dim)
        self.classifier = nn.Linear(self.hash_dim, self.num_classes)
        if self.alpha_mode == "per_dim":
            self.alpha_param = nn.Parameter(torch.full((self.hash_dim,), float(alpha_init), dtype=torch.float32))
        else:
            self.alpha_param = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.tau_param = nn.Parameter(torch.zeros(self.hash_dim, dtype=torch.float32))

    def tau(self, *, tau_disabled: bool = False) -> torch.Tensor:
        if tau_disabled:
            return torch.zeros_like(self.tau_param)
        return float(self.tau_max) * torch.tanh(self.tau_param)

    def alpha(self, *, delta_disabled: bool = False) -> torch.Tensor:
        if delta_disabled:
            return torch.zeros_like(self.alpha_param)
        return self.alpha_param

    def forward_from_features(
        self,
        features: torch.Tensor,
        *,
        z_base_anchor: torch.Tensor | None = None,
        beta: float | None = None,
        tau_disabled: bool = False,
        delta_disabled: bool = False,
    ) -> dict[str, torch.Tensor]:
        beta_value = self.beta if beta is None else float(beta)
        z_base_model = self.original_hash_head(features)
        z_base = z_base_anchor.to(device=features.device, dtype=features.dtype) if z_base_anchor is not None else z_base_model
        raw_delta = self.residual_adapter(features)
        delta_z = torch.zeros_like(raw_delta) if delta_disabled else raw_delta
        alpha = self.alpha(delta_disabled=delta_disabled)
        z_raw = z_base + alpha * delta_z
        tau = self.tau(tau_disabled=tau_disabled)
        z_shifted = z_raw - tau
        soft_binary = torch.tanh(beta_value * z_shifted)
        hard_binary = torch.where(z_shifted >= 0.0, torch.ones_like(z_shifted), -torch.ones_like(z_shifted))
        reliability_logits = self.reliability_head(features)
        reliability = torch.sigmoid(reliability_logits)
        logits = self.classifier(soft_binary)
        return {
            "feature": features,
            "z_base": z_base,
            "z_base_model": z_base_model,
            "delta_z": delta_z,
            "alpha": alpha,
            "z_raw": z_raw,
            "tau": tau,
            "z_shifted": z_shifted,
            "soft_binary": soft_binary,
            "hard_binary": hard_binary,
            "reliability": reliability,
            "reliability_logits": reliability_logits,
            "logits": logits,
        }

    def forward(self, images: torch.Tensor, *, beta: float | None = None, tau_disabled: bool = False, delta_disabled: bool = False) -> dict[str, torch.Tensor]:
        if self.backbone is None:
            raise RuntimeError("forward(images) requires a backbone; use forward_from_features for cached features")
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        return self.forward_from_features(features, beta=beta, tau_disabled=tau_disabled, delta_disabled=delta_disabled)


def architecture_audit(model: CTMAwareFeatureBinaryHead, *, initialized_from_original: bool | None = None) -> dict[str, Any]:
    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    return {
        "model_name": "CTMAwareFeatureBinaryHead",
        "feature_dim": int(model.feature_dim),
        "hash_dim": int(model.hash_dim),
        "num_classes": int(model.num_classes),
        "has_backbone_wrapper": model.backbone is not None,
        "backbone_structure_changed": False,
        "original_hash_head": "Linear(feature_dim, 1024), copied from aligned checkpoint hash_layer.fc",
        "residual_adapter": "Linear(feature_dim, 1024), zero initialized",
        "alpha": f"{model.alpha_mode} learnable alpha, initialized near zero",
        "reliability_head": "Linear(feature_dim, 1024) + sigmoid",
        "threshold": "global learnable per-bit tau_i = tau_max * tanh(tau_param_i)",
        "z_formula": "z_raw = z_base + alpha * delta_z",
        "z_base_anchor": "baseline-aligned original z_prebinary cache used for strict Z0 reproducibility",
        "tau_max": float(model.tau_max),
        "beta": float(model.beta),
        "sample_specific_tau": False,
        "per_bit_beta": False,
        "original_hash_head_initialized_from_original": initialized_from_original,
        "num_total_params": int(total_params),
        "num_trainable_params_at_audit": int(trainable_params),
    }
