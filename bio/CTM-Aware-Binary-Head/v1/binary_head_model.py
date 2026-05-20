from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class CTMAwareBinaryHead(nn.Module):
    """Backbone feature -> z, reliability and global per-bit threshold."""

    def __init__(
        self,
        *,
        feature_dim: int = 512,
        hash_dim: int = 1024,
        num_classes: int = 100,
        tau_max: float = 0.05,
        beta: float = 1.0,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = int(feature_dim)
        self.hash_dim = int(hash_dim)
        self.num_classes = int(num_classes)
        self.tau_max = float(tau_max)
        self.beta = float(beta)
        self.z_head = nn.Linear(self.feature_dim, self.hash_dim)
        self.reliability_head = nn.Linear(self.feature_dim, self.hash_dim)
        self.classifier = nn.Linear(self.hash_dim, self.num_classes)
        self.tau_param = nn.Parameter(torch.zeros(self.hash_dim, dtype=torch.float32))

    def tau(self, *, tau_disabled: bool = False) -> torch.Tensor:
        if tau_disabled:
            return torch.zeros_like(self.tau_param)
        return float(self.tau_max) * torch.tanh(self.tau_param)

    def forward_from_features(
        self,
        features: torch.Tensor,
        *,
        beta: float | None = None,
        tau_disabled: bool = False,
    ) -> dict[str, torch.Tensor]:
        beta_value = self.beta if beta is None else float(beta)
        z_raw = self.z_head(features)
        tau = self.tau(tau_disabled=tau_disabled)
        z_shifted = z_raw - tau
        soft_binary = torch.tanh(beta_value * z_shifted)
        hard_binary = torch.where(z_shifted >= 0.0, torch.ones_like(z_shifted), -torch.ones_like(z_shifted))
        reliability_logits = self.reliability_head(features)
        reliability = torch.sigmoid(reliability_logits)
        logits = self.classifier(soft_binary)
        return {
            "z_raw": z_raw,
            "tau": tau,
            "z_shifted": z_shifted,
            "soft_binary": soft_binary,
            "hard_binary": hard_binary,
            "reliability": reliability,
            "reliability_logits": reliability_logits,
            "logits": logits,
        }

    def forward(self, images: torch.Tensor, *, beta: float | None = None, tau_disabled: bool = False) -> dict[str, torch.Tensor]:
        if self.backbone is None:
            raise RuntimeError("forward(images) requires a backbone; use forward_from_features for cached features")
        features = self.backbone(images)
        features = features.view(features.size(0), -1)
        outputs = self.forward_from_features(features, beta=beta, tau_disabled=tau_disabled)
        outputs["features"] = features
        return outputs

    def head_state_dict(self) -> dict[str, torch.Tensor]:
        keys = ("z_head.", "reliability_head.", "classifier.", "tau_param")
        return {key: value.detach().cpu() for key, value in self.state_dict().items() if key == "tau_param" or key.startswith(keys[:3])}


def architecture_audit(model: CTMAwareBinaryHead, *, initialized_from_original: bool | None = None) -> dict[str, Any]:
    total_params = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable_params = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    return {
        "model_name": "CTMAwareBinaryHead",
        "feature_dim": int(model.feature_dim),
        "hash_dim": int(model.hash_dim),
        "num_classes": int(model.num_classes),
        "has_backbone_wrapper": model.backbone is not None,
        "backbone_structure_changed": False,
        "z_head": "Linear(feature_dim, 1024)",
        "reliability_head": "Linear(feature_dim, 1024) + sigmoid",
        "threshold": "global learnable per-bit tau_i = tau_max * tanh(tau_param_i)",
        "tau_max": float(model.tau_max),
        "tau_init": 0.0,
        "beta": float(model.beta),
        "sample_specific_tau": False,
        "per_bit_beta": False,
        "forward_returns": [
            "z_raw",
            "tau",
            "z_shifted",
            "soft_binary",
            "hard_binary",
            "reliability",
            "reliability_logits",
        ],
        "z_head_initialized_from_original": initialized_from_original,
        "num_total_params": int(total_params),
        "num_trainable_params_at_audit": int(trainable_params),
    }
