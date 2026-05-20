from __future__ import annotations

import torch
import torch.nn.functional as F

from binary_regularization_loss import balance_loss, binary_loss
from ctm_compatible_loss import ctm_compatible_loss
from geometry_preserve_loss_repr import geometry_preserve_loss, stability_loss
from hard_mining_loss import hard_mining_loss


def compute_representation_loss(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: dict,
    arcface_loss_module,
    supcon_loss_module,
    selected_bits: torch.Tensor,
    weights: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    labels = batch["label"].to(output["z_prebinary"].device).long()
    z_ref = batch["z_ref"].to(output["z_prebinary"].device).float()
    logits = output.get("identity_logits")
    loss_ce = F.cross_entropy(logits, labels) if logits is not None else output["z_prebinary"].sum() * 0.0
    loss_arc, _ = arcface_loss_module(output["feature"], labels) if float(config.get("lambda_arc", 0.0)) > 0 else (output["feature"].sum() * 0.0, None)
    loss_supcon, supcon_active = supcon_loss_module(output["feature"], labels) if float(config.get("lambda_supcon", 0.0)) > 0 else (output["feature"].sum() * 0.0, False)
    loss_hard_f, hard_f = hard_mining_loss(
        output["feature"],
        labels,
        topk_positive=int(config.get("topk_positive", 16)),
        topk_negative=int(config.get("topk_negative", 32)),
        margin=float(config.get("hard_margin", 0.2)),
    ) if float(config.get("lambda_hard", 0.0)) > 0 else (output["feature"].sum() * 0.0, {})
    loss_hard_z, hard_z = hard_mining_loss(
        output["z_prebinary"],
        labels,
        topk_positive=int(config.get("topk_positive", 16)),
        topk_negative=int(config.get("topk_negative", 32)),
        margin=float(config.get("hard_margin", 0.2)),
    ) if float(config.get("lambda_hard", 0.0)) > 0 else (output["z_prebinary"].sum() * 0.0, {})
    loss_bin = binary_loss(output["soft_binary"])
    loss_bal = balance_loss(output["soft_binary"])
    loss_ctm, ctm_stats = ctm_compatible_loss(
        output["soft_binary"],
        labels,
        selected_bits,
        weights,
        margin=float(config.get("ctm_margin", 0.10)),
        topk_positive=int(config.get("topk_positive", 16)),
        topk_negative=int(config.get("topk_negative", 32)),
    ) if float(config.get("lambda_ctm", 0.0)) > 0 else (output["soft_binary"].sum() * 0.0, {})
    loss_geo = geometry_preserve_loss(output["soft_binary"], z_ref, labels, beta, eps=float(config.get("geometry_eps", 0.005))) if float(config.get("lambda_geo", 0.0)) > 0 else output["soft_binary"].sum() * 0.0
    loss_stab = stability_loss(output["soft_binary"], z_ref, beta) if float(config.get("lambda_stab", 0.0)) > 0 else output["soft_binary"].sum() * 0.0
    total = (
        loss_ce
        + float(config.get("lambda_arc", 0.0)) * loss_arc
        + float(config.get("lambda_supcon", 0.0)) * loss_supcon
        + float(config.get("lambda_hard", 0.0)) * 0.5 * (loss_hard_f + loss_hard_z)
        + float(config.get("lambda_bin", 0.0)) * loss_bin
        + float(config.get("lambda_bal", 0.0)) * loss_bal
        + float(config.get("lambda_ctm", 0.0)) * loss_ctm
        + float(config.get("lambda_geo", 0.0)) * loss_geo
        + float(config.get("lambda_stab", 0.0)) * loss_stab
    )
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_ce": float(loss_ce.detach().cpu()),
        "loss_arcface": float(loss_arc.detach().cpu()),
        "loss_supcon": float(loss_supcon.detach().cpu()),
        "loss_hard_feature": float(loss_hard_f.detach().cpu()),
        "loss_hard_z": float(loss_hard_z.detach().cpu()),
        "loss_binary": float(loss_bin.detach().cpu()),
        "loss_balance": float(loss_bal.detach().cpu()),
        "loss_ctm": float(loss_ctm.detach().cpu()),
        "loss_geo": float(loss_geo.detach().cpu()),
        "loss_stability": float(loss_stab.detach().cpu()),
        "supcon_active": bool(supcon_active),
        "feature_hard_positive_mean": hard_f.get("hard_positive_mean"),
        "feature_hard_negative_mean": hard_f.get("hard_negative_mean"),
        "z_hard_positive_mean": hard_z.get("hard_positive_mean"),
        "z_hard_negative_mean": hard_z.get("hard_negative_mean"),
        "num_genuine_pairs": hard_f.get("num_genuine_pairs", ctm_stats.get("num_genuine_pairs", 0)),
        "num_impostor_pairs": hard_f.get("num_impostor_pairs", ctm_stats.get("num_impostor_pairs", 0)),
        "pair_loss_active": bool(hard_f.get("pair_loss_active", False) or ctm_stats.get("ctm_pair_loss_active", False)),
        **ctm_stats,
    }
    return total, stats
