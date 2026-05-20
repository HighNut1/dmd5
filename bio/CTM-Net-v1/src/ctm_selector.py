"""Final-D4 fixed selector and soft CTM selector probe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import json
import torch
import torch.nn as nn


IMPLEMENTED = True


@dataclass
class SelectorConfig:
    selector_type: str = "fixed_final_d4_selector"
    hash_bits: int = 1024
    top_k: int = 768
    temperature: float = 1.0
    ste_topk: bool = True


def indices_to_mask(indices: torch.Tensor, hash_bits: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mask = torch.zeros(hash_bits, dtype=dtype, device=indices.device)
    if indices.numel() > 0:
        mask.scatter_(0, indices.long(), 1.0)
    return mask


def load_selected_bits_from_audit(audit_path: Path) -> Optional[list[int]]:
    """Read Final-D4 selected bits from the Phase 1 audit report."""

    try:
        data = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    candidates = [
        (((data.get("details") or {}).get("final_d4") or {}).get("mask") or {}).get("selected_bits"),
        data.get("selected_bits"),
    ]
    for candidate in candidates:
        if isinstance(candidate, list) and candidate:
            return [int(x) for x in candidate]
    return None


def overlap_stats(
    selected_indices: torch.Tensor,
    selected_mask: torch.Tensor,
    reference_indices: Optional[torch.Tensor] = None,
    reference_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    selected_hard_mask = (selected_mask > 0).float()
    if reference_mask is None and reference_indices is not None:
        reference_mask = indices_to_mask(reference_indices.long().to(selected_mask.device), selected_mask.numel())
    if reference_mask is None:
        return {
            "source": "ctm_selector.overlap_stats",
            "reference_available": False,
            "selected_count": int(selected_hard_mask.sum().item()),
            "reference_count": None,
            "intersection_count": None,
            "jaccard": None,
            "overlap_ratio_selected": None,
            "overlap_ratio_reference": None,
        }

    reference_hard_mask = (reference_mask.to(selected_mask.device) > 0).float()
    intersection = (selected_hard_mask * reference_hard_mask).sum()
    union = ((selected_hard_mask + reference_hard_mask) > 0).float().sum()
    selected_count = selected_hard_mask.sum().clamp_min(1.0)
    reference_count = reference_hard_mask.sum().clamp_min(1.0)
    return {
        "source": "ctm_selector.overlap_stats",
        "reference_available": True,
        "selected_count": int(selected_hard_mask.sum().item()),
        "reference_count": int(reference_hard_mask.sum().item()),
        "intersection_count": int(intersection.item()),
        "jaccard": float((intersection / union.clamp_min(1.0)).item()),
        "overlap_ratio_selected": float((intersection / selected_count).item()),
        "overlap_ratio_reference": float((intersection / reference_count).item()),
    }


class FixedFinalD4Selector(nn.Module):
    """S0: fixed Final-D4 selected-bit selector."""

    selector_name = "fixed_final_d4_selector"

    def __init__(self, selected_indices: Sequence[int], hash_bits: int = 1024) -> None:
        super().__init__()
        if not selected_indices:
            raise ValueError("FixedFinalD4Selector requires non-empty selected_indices")
        indices = torch.as_tensor(list(selected_indices), dtype=torch.long)
        if indices.min().item() < 0 or indices.max().item() >= hash_bits:
            raise ValueError("selected_indices contain values outside hash_bits")
        self.hash_bits = hash_bits
        self.register_buffer("selected_indices", indices, persistent=False)
        self.register_buffer("selected_mask", indices_to_mask(indices, hash_bits), persistent=False)

    def forward(
        self,
        soft_binary: torch.Tensor,
        hard_binary: Optional[torch.Tensor] = None,
        reference_indices: Optional[torch.Tensor] = None,
        reference_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        indices = self.selected_indices.to(soft_binary.device)
        mask = self.selected_mask.to(device=soft_binary.device, dtype=soft_binary.dtype)
        if hard_binary is None:
            hard_binary = torch.where(soft_binary >= 0, torch.ones_like(soft_binary), -torch.ones_like(soft_binary))
        return {
            "selector_type": self.selector_name,
            "selected_soft_binary": soft_binary.index_select(dim=1, index=indices),
            "selected_hard_binary": hard_binary.index_select(dim=1, index=indices),
            "selected_indices": indices,
            "selected_mask": mask,
            "mask_overlap_stats": overlap_stats(indices, mask, reference_indices, reference_mask),
            "deploy_selected_indices": indices,
            "selection_is_deterministic": True,
        }


class SoftCTMSelectorProbe(nn.Module):
    """S1: compact learnable selector probe with deterministic top-k export."""

    selector_name = "soft_ctm_selector_probe"

    def __init__(
        self,
        hash_bits: int = 1024,
        top_k: int = 768,
        temperature: float = 1.0,
        ste_topk: bool = True,
        init_logits: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if top_k <= 0 or top_k > hash_bits:
            raise ValueError("top_k must be in [1, hash_bits]")
        self.hash_bits = hash_bits
        self.top_k = top_k
        self.temperature = temperature
        self.ste_topk = ste_topk
        if init_logits is None:
            init_logits = torch.zeros(hash_bits, dtype=torch.float32)
        self.selector_logits = nn.Parameter(init_logits.float().clone())

    def deterministic_indices(self) -> torch.Tensor:
        return torch.topk(self.selector_logits.detach(), k=self.top_k, largest=True).indices.sort().values

    def forward(
        self,
        soft_binary: torch.Tensor,
        hard_binary: Optional[torch.Tensor] = None,
        reference_indices: Optional[torch.Tensor] = None,
        reference_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if hard_binary is None:
            hard_binary = torch.where(soft_binary >= 0, torch.ones_like(soft_binary), -torch.ones_like(soft_binary))
        probs = torch.sigmoid(self.selector_logits.to(soft_binary.device) / max(self.temperature, 1e-6))
        topk_indices = torch.topk(self.selector_logits.to(soft_binary.device), k=self.top_k, largest=True).indices.sort().values
        hard_mask = indices_to_mask(topk_indices, self.hash_bits, dtype=soft_binary.dtype)
        if self.training and self.ste_topk:
            selected_mask = hard_mask.detach() - probs.detach().to(soft_binary.dtype) + probs.to(soft_binary.dtype)
        else:
            selected_mask = hard_mask

        return {
            "selector_type": self.selector_name,
            "selected_soft_binary": soft_binary.index_select(dim=1, index=topk_indices),
            "selected_hard_binary": hard_binary.index_select(dim=1, index=topk_indices),
            "selected_indices": topk_indices,
            "selected_mask": selected_mask,
            "selector_probabilities": probs,
            "mask_overlap_stats": overlap_stats(topk_indices, hard_mask, reference_indices, reference_mask),
            "deploy_selected_indices": topk_indices,
            "selection_is_deterministic": not self.training or not self.ste_topk,
        }


def build_selector(
    config: Optional[Mapping[str, Any]] = None,
    *,
    selected_indices: Optional[Sequence[int]] = None,
    init_logits: Optional[torch.Tensor] = None,
) -> nn.Module:
    payload = dict(config or {})
    cfg = SelectorConfig(**{key: value for key, value in payload.items() if key in SelectorConfig.__annotations__})
    selector_type = cfg.selector_type.lower()
    if selector_type in {"s0", "fixed_final_d4_selector", "fixed"}:
        if selected_indices is None:
            raise ValueError("selected_indices are required for fixed_final_d4_selector")
        return FixedFinalD4Selector(selected_indices=selected_indices, hash_bits=cfg.hash_bits)
    if selector_type in {"s1", "soft_ctm_selector_probe", "soft"}:
        return SoftCTMSelectorProbe(
            hash_bits=cfg.hash_bits,
            top_k=cfg.top_k,
            temperature=cfg.temperature,
            ste_topk=cfg.ste_topk,
            init_logits=init_logits,
        )
    raise ValueError(f"Unknown selector_type: {cfg.selector_type}")


def deterministic_probe_logits_from_reference(
    reference_indices: Iterable[int],
    hash_bits: int = 1024,
    high_logit: float = 2.0,
    low_logit: float = -2.0,
) -> torch.Tensor:
    logits = torch.full((hash_bits,), low_logit, dtype=torch.float32)
    indices = torch.as_tensor(list(reference_indices), dtype=torch.long)
    if indices.numel() > 0:
        logits.scatter_(0, indices, high_logit)
    return logits
