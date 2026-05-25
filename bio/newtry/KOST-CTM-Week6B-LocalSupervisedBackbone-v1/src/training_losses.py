"""Fixed Week6B loss components."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from . import ROOT, write_json


def supervised_contrastive_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    sim = torch.matmul(z, z.T) / temperature
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    if not same.any():
        return z.new_tensor(0.0)
    sim = sim.masked_fill(eye, -1e4)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -log_prob[same].mean()


def pair_margin_loss(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.8) -> torch.Tensor:
    if z.shape[0] < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    dist = 1.0 - torch.matmul(z, z.T)
    eye = torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    diff = labels[:, None].ne(labels[None, :])
    loss = z.new_tensor(0.0)
    if same.any():
        loss = loss + dist[same].mean()
    if diff.any():
        loss = loss + F.relu(margin - dist[diff]).mean()
    return loss


def quant_margin_loss(prebinary_z: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    return F.relu(margin - prebinary_z.abs()).mean()


def domain_mmd_lite(z: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    vals = []
    for d in domains.unique():
        mask = domains == d
        if mask.sum() > 1:
            vals.append(z[mask].mean(dim=0))
    if len(vals) < 2:
        return z.new_tensor(0.0)
    return torch.mean((vals[0] - vals[1]) ** 2)


def local_consistency_loss(local_tokens: torch.Tensor) -> torch.Tensor:
    if local_tokens.numel() == 0 or local_tokens.shape[1] < 2:
        return local_tokens.new_tensor(0.0)
    return local_tokens.var(dim=1).mean()


def active_overlap_loss(z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    same = labels[:, None].eq(labels[None, :])
    if same.sum() <= len(labels):
        return z.new_tensor(0.0)
    soft = torch.tanh(z)
    overlap = torch.matmul(soft, soft.T) / soft.shape[1]
    target = same.float()
    return F.mse_loss((overlap + 1.0) / 2.0, target)


def compute_losses(outputs: dict[str, torch.Tensor], labels: torch.Tensor, domains: torch.Tensor, weights: dict[str, float], candidate_name: str) -> dict[str, torch.Tensor]:
    z = outputs["prebinary_z"]
    logits = outputs["logits"]
    losses = {
        "id": F.cross_entropy(logits, labels),
        "supcon": supervised_contrastive_loss(z, labels),
        "pair": pair_margin_loss(z, labels),
        "quant": quant_margin_loss(z),
        "preserve": z.new_tensor(0.0),
        "domain": domain_mmd_lite(z, domains) if candidate_name.startswith("B3") else z.new_tensor(0.0),
        "active": active_overlap_loss(z, labels) if candidate_name.startswith("B4") else z.new_tensor(0.0),
        "local_consistency": local_consistency_loss(outputs["local_tokens"]) if outputs["local_tokens"].numel() else z.new_tensor(0.0),
    }
    total = z.new_tensor(0.0)
    for name, value in losses.items():
        total = total + float(weights.get(name, 0.0)) * value
    losses["total"] = total
    return losses


def write_loss_manifest(config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "loss_weights_fixed": config.get("loss_weights", {}),
        "components": ["L_id", "L_supcon", "L_pair", "L_quant", "L_preserve", "L_domain", "L_active", "L_local_consistency"],
        "no_result_based_tuning": True,
    }
    write_json(ROOT / "results/loss_manifest.json", payload)
    return payload

