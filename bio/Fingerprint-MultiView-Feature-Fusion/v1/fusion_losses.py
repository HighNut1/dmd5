from __future__ import annotations

import torch
import torch.nn.functional as F

from binary_regularization_loss_fusion import balance_loss, binary_loss
from branch_diversity_loss import branch_diversity_loss
from ctm_compatible_loss_fusion import ctm_compatible_loss
from geometry_preserve_loss_fusion import geometry_preserve_loss, stability_loss


def _zero_like(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.sum() * 0.0


def compute_fusion_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: dict,
    arcface_loss_module,
    supcon_loss_module,
    selected_bits: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    device = output["z_fused"].device
    labels = batch["label"].to(device).long()
    z_ref = batch["z_ref"].to(device).float()
    logits_fused = output.get("logits_fused")
    loss_ce = F.cross_entropy(logits_fused, labels) if logits_fused is not None else _zero_like(output["z_fused"])
    loss_arc, _ = arcface_loss_module(output["z_fused"], labels) if float(config.get("lambda_arc", 0.0)) > 0 else (_zero_like(output["z_fused"]), None)
    loss_supcon, supcon_active = supcon_loss_module(output["z_fused"], labels) if float(config.get("lambda_supcon", 0.0)) > 0 else (_zero_like(output["z_fused"]), False)
    loss_bin = binary_loss(output["soft_fused"])
    loss_bal = balance_loss(output["soft_fused"])
    aux_terms = []
    if output.get("logits_global") is not None:
        aux_terms.append(F.cross_entropy(output["logits_global"], labels))
    if output.get("logits_local") is not None:
        aux_terms.append(F.cross_entropy(output["logits_local"], labels))
    loss_aux = sum(aux_terms) / max(1, len(aux_terms)) if aux_terms else _zero_like(output["z_fused"])
    loss_div, div_stats = branch_diversity_loss(output.get("z_global"), output.get("z_local"))
    loss_ctm, ctm_stats = ctm_compatible_loss(
        output["soft_fused"],
        labels,
        selected_bits,
        weights,
        margin=float(config.get("ctm_margin", 0.10)),
        topk_positive=int(config.get("topk_positive", 16)),
        topk_negative=int(config.get("topk_negative", 32)),
    ) if float(config.get("lambda_ctm", 0.0)) > 0 else (_zero_like(output["soft_fused"]), {})
    loss_geo = geometry_preserve_loss(output["soft_fused"], z_ref, labels, beta, eps=float(config.get("geometry_eps", 0.005))) if float(config.get("lambda_geo", 0.0)) > 0 else _zero_like(output["soft_fused"])
    loss_stab = stability_loss(output["soft_fused"], z_ref, beta) if float(config.get("lambda_stab", 0.0)) > 0 else _zero_like(output["soft_fused"])
    total = (
        loss_ce
        + float(config.get("lambda_arc", 0.0)) * loss_arc
        + float(config.get("lambda_supcon", 0.0)) * loss_supcon
        + float(config.get("lambda_bin", 0.0)) * loss_bin
        + float(config.get("lambda_bal", 0.0)) * loss_bal
        + float(config.get("lambda_aux", 0.0)) * loss_aux
        + float(config.get("lambda_div", 0.0)) * loss_div
        + float(config.get("lambda_ctm", 0.0)) * loss_ctm
        + float(config.get("lambda_geo", 0.0)) * loss_geo
        + float(config.get("lambda_stab", 0.0)) * loss_stab
    )
    gate = output.get("fusion_gate")
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_ce": float(loss_ce.detach().cpu()),
        "loss_arcface": float(loss_arc.detach().cpu()),
        "loss_supcon": float(loss_supcon.detach().cpu()),
        "loss_binary": float(loss_bin.detach().cpu()),
        "loss_balance": float(loss_bal.detach().cpu()),
        "loss_branch_aux": float(loss_aux.detach().cpu()),
        "loss_diversity": float(loss_div.detach().cpu()),
        "loss_ctm": float(loss_ctm.detach().cpu()),
        "loss_geo": float(loss_geo.detach().cpu()),
        "loss_stability": float(loss_stab.detach().cpu()),
        "supcon_active": bool(supcon_active),
        "fusion_gate_mean": float(gate.detach().mean().cpu()) if gate is not None else float("nan"),
        "fusion_gate_std": float(gate.detach().std(unbiased=False).cpu()) if gate is not None else float("nan"),
        **div_stats,
        **ctm_stats,
    }
    return total, stats

