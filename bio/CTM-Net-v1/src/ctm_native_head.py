"""CTM-Net-v1 hash head variants.

The classes in this module operate on backbone features and return a common
dictionary containing prebinary logits, soft binary codes, hard binary codes,
and compatibility aliases for the older hash-eval pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn


IMPLEMENTED = True


@dataclass
class HashHeadConfig:
    variant: str = "ctm_native_bank_head"
    in_features: int = 512
    hash_bits: int = 1024
    num_classes: Optional[int] = None
    projection_dim: int = 512
    dropout: float = 0.0
    use_ste: bool = True
    use_layernorm: bool = True
    projection_activation: str = "gelu"
    bank_bits: Mapping[str, int] = field(
        default_factory=lambda: {
            "stable_bank": 256,
            "discriminative_bank": 512,
            "guard_bank": 256,
        }
    )


class TanhHashLayerReplay(nn.Module):
    """Original hash layer shape with an ``fc`` child for checkpoint replay."""

    def __init__(self, in_features: int, hash_bits: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bits)

    def forward(self, features: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
        return torch.tanh(beta * self.fc(features))


def flatten_backbone_features(features: torch.Tensor) -> torch.Tensor:
    """Accept [B, C], [B, C, 1, 1], or spatial maps and return [B, C]."""

    if features.ndim == 2:
        return features
    if features.ndim == 4:
        if features.shape[-2:] != (1, 1):
            features = torch.nn.functional.adaptive_avg_pool2d(features, output_size=(1, 1))
        return features.flatten(1)
    return features.reshape(features.shape[0], -1)


def sign_no_zero(z: torch.Tensor) -> torch.Tensor:
    return torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))


def hard_binary_from_logits(z: torch.Tensor, soft_binary: torch.Tensor, use_ste: bool) -> torch.Tensor:
    hard = sign_no_zero(z)
    if not use_ste:
        return hard
    return hard.detach() - soft_binary.detach() + soft_binary


def _compat_output(
    *,
    head_variant: str,
    z: torch.Tensor,
    soft_binary: torch.Tensor,
    hard_binary: torch.Tensor,
    logits: Optional[torch.Tensor],
    bank_outputs: Dict[str, Dict[str, Any]],
    bank_slices: Dict[str, Dict[str, int]],
    beta: float,
) -> Dict[str, Any]:
    return {
        "head_variant": head_variant,
        "prebinary_logits": z,
        "prebinary": z,
        "z": z,
        "soft_binary": soft_binary,
        "hash_code": soft_binary,
        "hard_binary": hard_binary,
        "binary_hash": hard_binary,
        "logits": logits,
        "classifier_logits": logits,
        "bank_outputs": bank_outputs,
        "bank_slices": bank_slices,
        "beta": beta,
        "hash_bits": int(z.shape[1]),
    }


class OriginalHashHeadReplay(nn.Module):
    """H0: original hash head replay.

    This preserves the old ``hash_layer.fc`` layout so older checkpoints can be
    mapped with minimal key surgery when later phases add loading.
    """

    variant_name = "original_hash_head_replay"

    def __init__(
        self,
        in_features: int = 512,
        hash_bits: int = 1024,
        num_classes: Optional[int] = None,
        use_ste: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hash_bits = hash_bits
        self.use_ste = use_ste
        self.hash_layer = TanhHashLayerReplay(in_features, hash_bits)
        self.classifier = nn.Linear(hash_bits, num_classes) if num_classes is not None else None

    def forward(self, features: torch.Tensor, beta: float = 1.0) -> Dict[str, Any]:
        flat = flatten_backbone_features(features)
        z = self.hash_layer.fc(flat)
        soft_binary = torch.tanh(beta * z)
        hard_binary = hard_binary_from_logits(z, soft_binary, self.use_ste)
        logits = self.classifier(soft_binary) if self.classifier is not None else None
        bank_outputs = {
            "full_hash_head": {
                "prebinary_logits": z,
                "soft_binary": soft_binary,
                "hard_binary": hard_binary,
            }
        }
        bank_slices = {"full_hash_head": {"start": 0, "end": self.hash_bits, "bits": self.hash_bits}}
        return _compat_output(
            head_variant=self.variant_name,
            z=z,
            soft_binary=soft_binary,
            hard_binary=hard_binary,
            logits=logits,
            bank_outputs=bank_outputs,
            bank_slices=bank_slices,
            beta=beta,
        )


class CTMNativeBankHead(nn.Module):
    """H1: CTM-native bit-bank head with global 1024-bit output."""

    variant_name = "ctm_native_bank_head"

    def __init__(
        self,
        in_features: int = 512,
        hash_bits: int = 1024,
        num_classes: Optional[int] = None,
        projection_dim: int = 512,
        bank_bits: Optional[Mapping[str, int]] = None,
        dropout: float = 0.0,
        use_ste: bool = True,
        use_layernorm: bool = True,
        projection_activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hash_bits = hash_bits
        self.use_ste = use_ste
        self.bank_bits = dict(
            bank_bits
            or {
                "stable_bank": 256,
                "discriminative_bank": 512,
                "guard_bank": 256,
            }
        )
        total_bank_bits = sum(self.bank_bits.values())
        if total_bank_bits != hash_bits:
            raise ValueError(f"Bank bits sum to {total_bank_bits}, expected hash_bits={hash_bits}")

        layers = [nn.Linear(in_features, projection_dim)]
        if use_layernorm:
            layers.append(nn.LayerNorm(projection_dim))
        activation = str(projection_activation).lower()
        if activation in {"gelu", "geglu"}:
            layers.append(nn.GELU())
        elif activation in {"relu"}:
            layers.append(nn.ReLU(inplace=False))
        elif activation in {"identity", "none", "linear"}:
            pass
        else:
            raise ValueError(f"Unknown projection_activation: {projection_activation}")
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.shared_projection = nn.Sequential(*layers)
        self.bank_heads = nn.ModuleDict(
            {name: nn.Linear(projection_dim, bits) for name, bits in self.bank_bits.items()}
        )
        self.classifier = nn.Linear(hash_bits, num_classes) if num_classes is not None else None

    def forward(self, features: torch.Tensor, beta: float = 1.0) -> Dict[str, Any]:
        flat = flatten_backbone_features(features)
        projected = self.shared_projection(flat)

        z_parts = []
        soft_parts = []
        hard_parts = []
        bank_outputs: Dict[str, Dict[str, Any]] = {}
        bank_slices: Dict[str, Dict[str, int]] = {}
        start = 0
        for name, head in self.bank_heads.items():
            bank_z = head(projected)
            bank_soft = torch.tanh(beta * bank_z)
            bank_hard = hard_binary_from_logits(bank_z, bank_soft, self.use_ste)
            end = start + bank_z.shape[1]
            bank_outputs[name] = {
                "prebinary_logits": bank_z,
                "soft_binary": bank_soft,
                "hard_binary": bank_hard,
                "start": start,
                "end": end,
                "bits": bank_z.shape[1],
            }
            bank_slices[name] = {"start": start, "end": end, "bits": bank_z.shape[1]}
            z_parts.append(bank_z)
            soft_parts.append(bank_soft)
            hard_parts.append(bank_hard)
            start = end

        z = torch.cat(z_parts, dim=1)
        soft_binary = torch.cat(soft_parts, dim=1)
        hard_binary = torch.cat(hard_parts, dim=1)
        logits = self.classifier(soft_binary) if self.classifier is not None else None
        output = _compat_output(
            head_variant=self.variant_name,
            z=z,
            soft_binary=soft_binary,
            hard_binary=hard_binary,
            logits=logits,
            bank_outputs=bank_outputs,
            bank_slices=bank_slices,
            beta=beta,
        )
        output["shared_projection"] = projected
        return output


def build_hash_head(config: Optional[Mapping[str, Any]] = None, **overrides: Any) -> nn.Module:
    payload: Dict[str, Any] = dict(config or {})
    payload.update({key: value for key, value in overrides.items() if value is not None})
    cfg = HashHeadConfig(**{key: value for key, value in payload.items() if key in HashHeadConfig.__annotations__})
    variant = cfg.variant.lower()
    if variant in {"h0", "original_hash_head_replay", "original"}:
        return OriginalHashHeadReplay(
            in_features=cfg.in_features,
            hash_bits=cfg.hash_bits,
            num_classes=cfg.num_classes,
            use_ste=cfg.use_ste,
        )
    if variant in {"h1", "ctm_native_bank_head", "bank"}:
        return CTMNativeBankHead(
            in_features=cfg.in_features,
            hash_bits=cfg.hash_bits,
            num_classes=cfg.num_classes,
            projection_dim=cfg.projection_dim,
            bank_bits=cfg.bank_bits,
            dropout=cfg.dropout,
            use_ste=cfg.use_ste,
            use_layernorm=cfg.use_layernorm,
            projection_activation=cfg.projection_activation,
        )
    raise ValueError(f"Unknown hash head variant: {cfg.variant}")
