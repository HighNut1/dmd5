from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from binary_regularization_loss_v2 import balance_loss, binary_loss
from geometry_preserve_loss_repr_v2 import geometry_preserve_loss
from stability_loss_repr_v2 import stability_loss


def pair_indices(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = labels.view(-1)
    same = labels[:, None].eq(labels[None, :])
    triu = torch.triu(torch.ones_like(same, dtype=torch.bool), diagonal=1)
    genuine = same & triu
    impostor = (~same) & triu
    gi, gj = genuine.nonzero(as_tuple=True)
    ii, ij = impostor.nonzero(as_tuple=True)
    return gi, gj, ii, ij


def feature_pair_stats(features: torch.Tensor, labels: torch.Tensor) -> dict[str, float | int | bool]:
    gi, gj, ii, ij = pair_indices(labels)
    if gi.numel() == 0 or ii.numel() == 0:
        return {
            "feature_positive_mean": math.nan,
            "feature_negative_mean": math.nan,
            "num_genuine_pairs": int(gi.numel()),
            "num_impostor_pairs": int(ii.numel()),
            "pair_loss_active": False,
        }
    f = F.normalize(features, dim=1)
    d = (1.0 - torch.matmul(f, f.T)).clamp_min(0.0)
    return {
        "feature_positive_mean": float(d[gi, gj].detach().mean().cpu()),
        "feature_negative_mean": float(d[ii, ij].detach().mean().cpu()),
        "num_genuine_pairs": int(gi.numel()),
        "num_impostor_pairs": int(ii.numel()),
        "pair_loss_active": True,
    }


def compute_representation_loss_v2(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    config: dict,
    arcface_loss_module,
    supcon_loss_module,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    labels = batch["label"].to(output["z_prebinary"].device).long()
    z_ref = batch["z_ref"].to(output["z_prebinary"].device).float()
    logits = output.get("identity_logits")
    loss_ce = F.cross_entropy(logits, labels) if logits is not None else output["z_prebinary"].sum() * 0.0
    loss_arc, _ = arcface_loss_module(output["feature"], labels) if float(config.get("lambda_arc", 0.0)) > 0 else (output["feature"].sum() * 0.0, None)
    loss_supcon, supcon_active = supcon_loss_module(output["feature"], labels) if float(config.get("lambda_supcon", 0.0)) > 0 else (output["feature"].sum() * 0.0, False)
    loss_bin = binary_loss(output["soft_binary"])
    loss_bal = balance_loss(output["soft_binary"])
    loss_geo = geometry_preserve_loss(output["soft_binary"], z_ref, labels, beta, eps=float(config.get("geometry_eps", 0.005))) if float(config.get("lambda_geo", 0.0)) > 0 else output["soft_binary"].sum() * 0.0
    loss_stab = stability_loss(output["soft_binary"], z_ref, beta) if float(config.get("lambda_stab", 0.0)) > 0 else output["soft_binary"].sum() * 0.0
    total = (
        loss_ce
        + float(config.get("lambda_arc", 0.0)) * loss_arc
        + float(config.get("lambda_supcon", 0.0)) * loss_supcon
        + float(config.get("lambda_bin", 0.0)) * loss_bin
        + float(config.get("lambda_bal", 0.0)) * loss_bal
        + float(config.get("lambda_geo", 0.0)) * loss_geo
        + float(config.get("lambda_stab", 0.0)) * loss_stab
    )
    stats = {
        "loss_total": float(total.detach().cpu()),
        "loss_ce": float(loss_ce.detach().cpu()),
        "loss_arcface": float(loss_arc.detach().cpu()),
        "loss_supcon": float(loss_supcon.detach().cpu()),
        "loss_binary": float(loss_bin.detach().cpu()),
        "loss_balance": float(loss_bal.detach().cpu()),
        "loss_geo": float(loss_geo.detach().cpu()),
        "loss_stability": float(loss_stab.detach().cpu()),
        "supcon_active": bool(supcon_active),
        **feature_pair_stats(output["feature"], labels),
    }
    return total, stats
