from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ctm_soft_hamming_v3 import tail_gap_loss, zero_like
from reliability_targets_v3 import reliability_supervision_loss


def high_conf_preserve_loss(outputs: dict[str, torch.Tensor], z_ref: torch.Tensor, *, high_conf_threshold: float = 0.20, beta: float = 1.0) -> tuple[torch.Tensor, dict[str, Any]]:
    mask = torch.abs(z_ref) >= float(high_conf_threshold)
    if not torch.any(mask):
        return zero_like(outputs["z_shifted"]), {"num_high_conf_bits": 0}
    s_ref = torch.tanh(float(beta) * z_ref)
    loss = torch.mean((outputs["soft_binary"][mask] - s_ref[mask]) ** 2)
    return loss, {"num_high_conf_bits": int(torch.sum(mask).detach().cpu().item())}


def selected_high_conf_preserve_loss(
    outputs: dict[str, torch.Tensor],
    z_ref: torch.Tensor,
    selected_indices: torch.Tensor,
    *,
    high_conf_threshold: float = 0.20,
    beta: float = 1.0,
    min_selected_high_conf: int = 16,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if selected_indices.numel() == 0:
        return zero_like(outputs["z_shifted"]), {"num_selected_high_conf_bits": 0, "selected_preserve_fallback_all_selected": True}
    idx = selected_indices.to(device=z_ref.device, dtype=torch.long)
    selected_ref = z_ref[:, idx]
    selected_new = outputs["soft_binary"][:, idx]
    selected_mask = torch.abs(selected_ref) >= float(high_conf_threshold)
    fallback = False
    if int(torch.sum(selected_mask).detach().cpu().item()) < int(min_selected_high_conf):
        selected_mask = torch.ones_like(selected_ref, dtype=torch.bool)
        fallback = True
    s_ref = torch.tanh(float(beta) * selected_ref)
    return torch.mean((selected_new[selected_mask] - s_ref[selected_mask]) ** 2), {
        "num_selected_high_conf_bits": int(torch.sum(selected_mask).detach().cpu().item()),
        "selected_preserve_fallback_all_selected": bool(fallback),
    }


def tau_regularization_loss(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.mean(outputs["tau"] ** 2)


def delta_shift_regularization_loss(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.mean((outputs["z_raw"] - outputs["z_base"]) ** 2)


def compute_loss_bundle(
    *,
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    z_ref: torch.Tensor,
    criterion,
    group_cfg: dict[str, Any],
    pair_info: dict[str, Any],
    q_target: torch.Tensor | None,
    selected_indices: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    beta = float(group_cfg.get("beta", 1.0))
    loss_zero = zero_like(outputs["z_shifted"])
    if bool(group_cfg.get("use_original", True)):
        loss_original, loss_cls, loss_quant, loss_balance = criterion(outputs["soft_binary"], outputs["logits"], labels)
    else:
        loss_original = loss_zero
        loss_cls = loss_zero
        loss_quant = loss_zero
        loss_balance = loss_zero

    if bool(group_cfg.get("use_ctm", False)):
        loss_tail = tail_gap_loss(pair_info["genuine_distances"], pair_info["impostor_distances"], m_gap=float(group_cfg.get("m_gap", 0.10)))
    else:
        loss_tail = loss_zero

    if bool(group_cfg.get("use_reliability_loss", False)) and q_target is not None:
        loss_rel = reliability_supervision_loss(outputs["reliability"], q_target)
    else:
        loss_rel = loss_zero

    loss_tau = tau_regularization_loss(outputs) if float(group_cfg.get("lambda_tau", 0.0)) > 0 else loss_zero
    loss_delta = delta_shift_regularization_loss(outputs) if float(group_cfg.get("lambda_delta", 0.0)) > 0 else loss_zero
    if float(group_cfg.get("lambda_preserve", 0.0)) > 0:
        loss_preserve, preserve_stats = high_conf_preserve_loss(
            outputs,
            z_ref,
            high_conf_threshold=float(group_cfg.get("high_conf_threshold", 0.20)),
            beta=beta,
        )
    else:
        loss_preserve = loss_zero
        preserve_stats = {"num_high_conf_bits": 0}

    if float(group_cfg.get("lambda_selected_preserve", 0.0)) > 0:
        loss_selected, selected_stats = selected_high_conf_preserve_loss(
            outputs,
            z_ref,
            selected_indices,
            high_conf_threshold=float(group_cfg.get("high_conf_threshold", 0.20)),
            beta=beta,
            min_selected_high_conf=int(group_cfg.get("selected_high_conf_min", 16)),
        )
    else:
        loss_selected = loss_zero
        selected_stats = {"num_selected_high_conf_bits": 0, "selected_preserve_fallback_all_selected": False}

    total = (
        loss_original
        + float(group_cfg.get("lambda_ctm", 0.0)) * loss_tail
        + float(group_cfg.get("lambda_rel", 0.0)) * loss_rel
        + float(group_cfg.get("lambda_tau", 0.0)) * loss_tau
        + float(group_cfg.get("lambda_delta", 0.0)) * loss_delta
        + float(group_cfg.get("lambda_preserve", 0.0)) * loss_preserve
        + float(group_cfg.get("lambda_selected_preserve", 0.0)) * loss_selected
    )
    stats = {
        "loss_total": total,
        "loss_original": loss_original,
        "loss_cls": loss_cls,
        "loss_quant": loss_quant,
        "loss_balance": loss_balance,
        "loss_tail_gap": loss_tail,
        "loss_ctm_tail": loss_tail,
        "loss_reliability": loss_rel,
        "loss_tau": loss_tau,
        "loss_delta": loss_delta,
        "loss_preserve": loss_preserve,
        "loss_selected_preserve": loss_selected,
        **preserve_stats,
        **selected_stats,
    }
    return total, stats


def tensor_to_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu().item())
    try:
        return float(value)
    except Exception:
        return float("nan")
