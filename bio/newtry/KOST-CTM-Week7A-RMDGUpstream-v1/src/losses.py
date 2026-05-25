"""Switchable Week7A loss components."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import ROOT, write_json
from .domain_generalization import coral_loss


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    if not same.any():
        return z.new_tensor(0.0)
    sim = sim.masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -logp[same].mean()


def pair_loss(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.8) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    dist = 1.0 - z @ z.T
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    diff = labels[:, None].ne(labels[None, :])
    loss = z.new_tensor(0.0)
    if same.any():
        loss = loss + dist[same].mean()
    if diff.any():
        loss = loss + F.relu(margin - dist[diff]).mean()
    return loss


def local_consistency(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.numel() == 0 or tokens.size(1) < 2:
        return tokens.new_tensor(0.0)
    return tokens.var(dim=1).mean()


def quant_loss(z: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    return F.relu(margin - z.abs()).mean()


def enhancement_loss(outputs: dict[str, torch.Tensor], images: torch.Tensor) -> torch.Tensor:
    if "enhancement" not in outputs:
        return images.new_tensor(0.0)
    target = F.interpolate((images[:, :1] * 0.5 + 0.5).clamp(0, 1), size=(24, 24), mode="bilinear", align_corners=False)
    return F.mse_loss(outputs["enhancement"], target)


def compute(outputs: dict[str, torch.Tensor], images: torch.Tensor, labels: torch.Tensor, domains: torch.Tensor, weights: dict[str, float], group_name: str) -> dict[str, torch.Tensor]:
    z = outputs["prebinary_z"]
    losses = {
        "id": F.cross_entropy(outputs["logits"], labels) if labels.min() >= 0 else z.new_tensor(0.0),
        "supcon": supcon_loss(z, labels),
        "pair": pair_loss(z, labels),
        "local_consistency": local_consistency(outputs["local_tokens"]),
        "enh": enhancement_loss(outputs, images) if group_name == "G3_rmdg_enh" else z.new_tensor(0.0),
        "seg": z.new_tensor(0.0),
        "ori": z.new_tensor(0.0),
        "minu": z.new_tensor(0.0),
        "coral": coral_loss(z, domains) if group_name in {"G2_rmdg_dg", "G3_rmdg_enh"} else z.new_tensor(0.0),
        "domain_grl": F.cross_entropy(outputs["domain_logits"], domains) if group_name in {"G2_rmdg_dg", "G3_rmdg_enh"} else z.new_tensor(0.0),
        "quant": quant_loss(z),
        "preserve": z.new_tensor(0.0),
    }
    total = z.new_tensor(0.0)
    for name, value in losses.items():
        total = total + float(weights.get(name, 0.0)) * value
    losses["total"] = total
    return losses


def write_loss_manifest(config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "loss_weights_fixed": config.get("loss_weights", {}),
        "components": ["L_id", "L_supcon", "L_pair", "L_local_consistency", "L_enh", "L_seg", "L_ori", "L_minu", "L_coral", "L_domain_grl", "L_quant", "L_preserve"],
        "no_result_based_tuning": True,
    }
    write_json(ROOT / "results/loss_manifest.json", payload)
    return payload

