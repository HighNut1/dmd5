from __future__ import annotations

import torch


def high_conf_mask(z_ref: torch.Tensor, *, high_conf_threshold: float = 0.20) -> torch.Tensor:
    return torch.abs(z_ref) >= float(high_conf_threshold)


def high_conf_preserve_loss(
    z_new: torch.Tensor,
    z_ref: torch.Tensor,
    *,
    beta: float = 1.0,
    high_conf_threshold: float = 0.20,
) -> torch.Tensor:
    mask = high_conf_mask(z_ref, high_conf_threshold=high_conf_threshold)
    if not torch.any(mask):
        return z_new.sum() * 0.0
    s_new = torch.tanh(float(beta) * z_new)
    s_ref = torch.tanh(float(beta) * z_ref)
    return torch.mean((s_new[mask] - s_ref[mask]) ** 2)


def selected_high_conf_preserve_loss(
    z_new: torch.Tensor,
    z_ref: torch.Tensor,
    selected_indices: torch.Tensor,
    *,
    beta: float = 1.0,
    high_conf_threshold: float = 0.20,
) -> tuple[torch.Tensor, dict[str, int | bool]]:
    selected = selected_indices.to(device=z_new.device, dtype=torch.long).view(-1)
    if selected.numel() == 0:
        return z_new.sum() * 0.0, {"num_high_conf_bits": int(torch.sum(high_conf_mask(z_ref, high_conf_threshold=high_conf_threshold)).item()), "num_selected_high_conf_bits": 0, "selected_preserve_fallback_all_selected": False}
    selected_z_ref = z_ref.index_select(1, selected)
    selected_mask = high_conf_mask(selected_z_ref, high_conf_threshold=high_conf_threshold)
    num_high_conf = int(torch.sum(high_conf_mask(z_ref, high_conf_threshold=high_conf_threshold)).item())
    num_selected_high_conf = int(torch.sum(selected_mask).item())
    fallback = False
    if not torch.any(selected_mask):
        selected_mask = torch.ones_like(selected_z_ref, dtype=torch.bool)
        num_selected_high_conf = int(selected_mask.numel())
        fallback = True
    s_new = torch.tanh(float(beta) * z_new).index_select(1, selected)
    s_ref = torch.tanh(float(beta) * z_ref).index_select(1, selected)
    return torch.mean((s_new[selected_mask] - s_ref[selected_mask]) ** 2), {
        "num_high_conf_bits": num_high_conf,
        "num_selected_high_conf_bits": num_selected_high_conf,
        "selected_preserve_fallback_all_selected": bool(fallback),
    }
