"""CTM-native loss components for Phase 2 framework smoke tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


IMPLEMENTED = True


@dataclass
class CTMLossConfig:
    lambda_cls: float = 1.0
    lambda_binary: float = 0.01
    lambda_balance: float = 0.01
    lambda_selected_same: float = 0.2
    lambda_selected_impostor: float = 0.2
    lambda_soft_hamming: float = 0.1
    lambda_full_guard: float = 0.5
    lambda_bank_decor: float = 0.05
    lambda_mask_diversity: float = 0.0
    positive_target: float = 0.18
    negative_target: float = 0.36
    rab_corrected_fa_weight: float = 0.5
    selector_min_entropy: float = 0.05


class CTMNativeLoss(nn.Module):
    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__()
        payload = dict(config or {})
        self.config = CTMLossConfig(
            **{key: value for key, value in payload.items() if key in CTMLossConfig.__annotations__}
        )

    def forward(
        self,
        model_outputs: Mapping[str, Any],
        labels: Optional[torch.Tensor] = None,
        selector_outputs: Optional[Mapping[str, Any]] = None,
        pair_batch: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        soft_binary = model_outputs["soft_binary"]
        selected_soft = (
            selector_outputs.get("selected_soft_binary")
            if selector_outputs is not None
            else soft_binary
        )
        device = soft_binary.device
        total = torch.zeros((), dtype=soft_binary.dtype, device=device)
        components: Dict[str, Optional[torch.Tensor]] = {}
        weighted_components: Dict[str, Optional[torch.Tensor]] = {}
        skipped = []
        unavailable = []

        def add_component(name: str, value: Optional[torch.Tensor], weight: float, skip_reason: Optional[str] = None) -> None:
            nonlocal total
            components[name] = value
            if value is None:
                weighted_components[name] = None
                if skip_reason:
                    skipped.append({"name": name, "reason": skip_reason})
                    unavailable.append({"metric": name, "value": None, "reason": skip_reason})
                return
            weighted = value * weight
            weighted_components[name] = weighted
            total = total + weighted

        logits = model_outputs.get("logits")
        if logits is not None and labels is not None:
            add_component("cls", F.cross_entropy(logits, labels.long()), self.config.lambda_cls)
        else:
            add_component("cls", None, self.config.lambda_cls, "logits or labels unavailable")

        add_component("binary_approx", torch.mean((torch.abs(soft_binary) - 1.0) ** 2), self.config.lambda_binary)
        add_component("bit_balance", self._bit_balance(soft_binary, selected_soft), self.config.lambda_balance)

        pair_indices = _pair_indices(pair_batch, device)
        pair_labels = _pair_labels(pair_batch, device)
        pair_weights = _pair_weights(pair_batch, device)
        pair_types = list(pair_batch.get("pair_types", [])) if pair_batch is not None else []
        selected_dist = _soft_hamming_for_pairs(selected_soft, pair_indices) if pair_indices is not None else None

        if selected_dist is None or pair_labels is None:
            add_component("selected_genuine", None, self.config.lambda_selected_same, "pair labels/indices unavailable")
            add_component("selected_impostor", None, self.config.lambda_selected_impostor, "pair labels/indices unavailable")
            add_component("soft_hamming_tail", None, self.config.lambda_soft_hamming, "pair labels/indices unavailable")
        else:
            genuine_mask = pair_labels > 0.5
            impostor_mask = ~genuine_mask
            add_component(
                "selected_genuine",
                _mean_or_none(F.relu(selected_dist[genuine_mask] - self.config.positive_target) ** 2),
                self.config.lambda_selected_same,
                "no genuine pairs available",
            )
            add_component(
                "selected_impostor",
                _mean_or_none(F.relu(self.config.negative_target - selected_dist[impostor_mask]) ** 2),
                self.config.lambda_selected_impostor,
                "no impostor pairs available",
            )
            add_component(
                "soft_hamming_tail",
                self._soft_hamming_tail(selected_dist, pair_labels, pair_types, pair_weights),
                self.config.lambda_soft_hamming,
                "no hard-tail pair types available",
            )

        full_guard = self._full1024_guard(soft_binary, pair_indices, pair_batch)
        add_component(
            "full1024_guard",
            full_guard,
            self.config.lambda_full_guard,
            "R0/reference full1024 pair distances unavailable; skipped without fabricating guard target.",
        )

        add_component(
            "bank_decorrelation",
            self._bank_decorrelation(model_outputs.get("bank_outputs")),
            self.config.lambda_bank_decor,
            "bank outputs unavailable or batch too small",
        )
        selector_div = self._selector_diversity(selector_outputs)
        add_component(
            "selector_diversity",
            selector_div,
            self.config.lambda_mask_diversity,
            "selector diversity applies only to soft_ctm_selector_probe",
        )

        return {
            "source": "CTM-Net-v1 CTMNativeLoss.forward",
            "total_loss": total,
            "components": components,
            "weighted_components": weighted_components,
            "component_weights": self.weights_dict(),
            "skipped": skipped,
            "unavailable": unavailable,
            "diagnostics": {
                "num_pairs": int(pair_indices.shape[0]) if pair_indices is not None else 0,
                "selected_bits": int(selected_soft.shape[1]),
                "full_bits": int(soft_binary.shape[1]),
            },
        }

    def weights_dict(self) -> Dict[str, float]:
        return {
            "cls": self.config.lambda_cls,
            "binary_approx": self.config.lambda_binary,
            "bit_balance": self.config.lambda_balance,
            "selected_genuine": self.config.lambda_selected_same,
            "selected_impostor": self.config.lambda_selected_impostor,
            "soft_hamming_tail": self.config.lambda_soft_hamming,
            "full1024_guard": self.config.lambda_full_guard,
            "bank_decorrelation": self.config.lambda_bank_decor,
            "selector_diversity": self.config.lambda_mask_diversity,
        }

    def _bit_balance(self, full_soft: torch.Tensor, selected_soft: torch.Tensor) -> torch.Tensor:
        full_balance = torch.mean(torch.mean(full_soft, dim=0) ** 2)
        selected_balance = torch.mean(torch.mean(selected_soft, dim=0) ** 2)
        return 0.5 * (full_balance + selected_balance)

    def _soft_hamming_tail(
        self,
        selected_dist: torch.Tensor,
        pair_labels: torch.Tensor,
        pair_types: list[str],
        pair_weights: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not pair_types:
            return None
        losses = []
        weights = []
        for idx, pair_type in enumerate(pair_types):
            lower = pair_type.lower()
            is_pull = any(token in lower for token in ["high_tail", "false_reject", "hard_positive", "fr"])
            is_push = any(token in lower for token in ["low_tail", "false_accept", "new_fa", "hard_negative", "fa"])
            if not is_pull and not is_push:
                continue
            dist = selected_dist[idx]
            if is_pull or pair_labels[idx] > 0.5:
                loss = F.relu(dist - self.config.positive_target) ** 2
            else:
                loss = F.relu(self.config.negative_target - dist) ** 2
            weight = pair_weights[idx] if pair_weights is not None else torch.ones_like(loss)
            if "rab_corrected_fa" in lower:
                weight = weight * self.config.rab_corrected_fa_weight
            losses.append(loss)
            weights.append(weight)
        if not losses:
            return None
        loss_tensor = torch.stack(losses)
        weight_tensor = torch.stack(weights).to(loss_tensor.device).clamp_min(1e-6)
        return torch.sum(loss_tensor * weight_tensor) / torch.sum(weight_tensor)

    def _full1024_guard(
        self,
        full_soft: torch.Tensor,
        pair_indices: Optional[torch.Tensor],
        pair_batch: Optional[Mapping[str, Any]],
    ) -> Optional[torch.Tensor]:
        if pair_indices is None or pair_batch is None:
            return None
        reference = pair_batch.get("r0_full_distances", pair_batch.get("reference_full_distances"))
        if reference is None:
            return None
        if not isinstance(reference, torch.Tensor):
            reference = torch.tensor(reference, dtype=full_soft.dtype, device=full_soft.device)
        reference = reference.to(device=full_soft.device, dtype=full_soft.dtype).flatten()
        current = _soft_hamming_for_pairs(full_soft, pair_indices)
        if current is None or current.numel() != reference.numel():
            return None
        return F.mse_loss(current, reference)

    def _bank_decorrelation(self, bank_outputs: Optional[Mapping[str, Any]]) -> Optional[torch.Tensor]:
        if not bank_outputs or len(bank_outputs) < 2:
            return None
        banks = []
        for bank in bank_outputs.values():
            soft = bank.get("soft_binary") if isinstance(bank, Mapping) else None
            if isinstance(soft, torch.Tensor):
                banks.append(soft)
        if len(banks) < 2 or banks[0].shape[0] < 2:
            return None
        losses = []
        for i in range(len(banks)):
            x = banks[i] - banks[i].mean(dim=0, keepdim=True)
            for j in range(i + 1, len(banks)):
                y = banks[j] - banks[j].mean(dim=0, keepdim=True)
                cross = x.t().matmul(y) / max(1, x.shape[0] - 1)
                losses.append(torch.mean(cross ** 2))
        return torch.stack(losses).mean() if losses else None

    def _selector_diversity(self, selector_outputs: Optional[Mapping[str, Any]]) -> Optional[torch.Tensor]:
        if not selector_outputs or selector_outputs.get("selector_type") != "soft_ctm_selector_probe":
            return None
        mask = selector_outputs.get("selected_mask")
        if not isinstance(mask, torch.Tensor):
            return None
        p = mask.float().clamp(1e-6, 1.0 - 1e-6)
        target = float(selector_outputs.get("selected_indices").numel()) / float(mask.numel())
        entropy = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
        return (p.mean() - target) ** 2 + F.relu(torch.tensor(self.config.selector_min_entropy, device=p.device) - entropy) ** 2


def _pair_indices(pair_batch: Optional[Mapping[str, Any]], device: torch.device) -> Optional[torch.Tensor]:
    if pair_batch is None or pair_batch.get("pair_indices") is None:
        return None
    indices = pair_batch["pair_indices"]
    if not isinstance(indices, torch.Tensor):
        indices = torch.tensor(indices, dtype=torch.long)
    return indices.to(device=device, dtype=torch.long)


def _pair_labels(pair_batch: Optional[Mapping[str, Any]], device: torch.device) -> Optional[torch.Tensor]:
    if pair_batch is None or pair_batch.get("pair_labels") is None:
        return None
    labels = pair_batch["pair_labels"]
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels, dtype=torch.float32)
    return labels.to(device=device, dtype=torch.float32)


def _pair_weights(pair_batch: Optional[Mapping[str, Any]], device: torch.device) -> Optional[torch.Tensor]:
    if pair_batch is None or pair_batch.get("pair_weights") is None:
        return None
    weights = pair_batch["pair_weights"]
    if not isinstance(weights, torch.Tensor):
        weights = torch.tensor(weights, dtype=torch.float32)
    return weights.to(device=device, dtype=torch.float32)


def _soft_hamming_for_pairs(binary: torch.Tensor, pair_indices: torch.Tensor) -> Optional[torch.Tensor]:
    if pair_indices.numel() == 0:
        return None
    a = binary.index_select(0, pair_indices[:, 0])
    b = binary.index_select(0, pair_indices[:, 1])
    return torch.mean((1.0 - a * b) / 2.0, dim=1)


def _mean_or_none(values: torch.Tensor) -> Optional[torch.Tensor]:
    if values.numel() == 0:
        return None
    return values.mean()
