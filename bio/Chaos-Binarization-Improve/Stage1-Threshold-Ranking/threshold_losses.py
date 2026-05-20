from __future__ import annotations

import torch


def linear_beta_schedule(epoch: int, epochs: int, beta_start: float, beta_end: float) -> float:
    if int(epochs) <= 1:
        return float(beta_end)
    ratio = float(max(0, min(int(epoch), int(epochs) - 1))) / float(int(epochs) - 1)
    return float(beta_start) + ratio * float(beta_end - beta_start)


def soft_binary(q_values: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.tanh(float(beta) * q_values)


def soft_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.mean((a - b) ** 2, dim=1) / 4.0


def _threshold_reg_term(tau_tensors: list[torch.Tensor]) -> torch.Tensor:
    pieces = []
    for tau in tau_tensors:
        if tau.ndim == 1:
            pieces.append(torch.mean(tau ** 2))
        else:
            pieces.append(torch.mean(tau ** 2))
    if not pieces:
        return torch.zeros((), dtype=torch.float32)
    return torch.mean(torch.stack(pieces))


def compute_stage1_loss(
    q_anchor: torch.Tensor,
    q_positive: torch.Tensor,
    q_negative: torch.Tensor,
    tau_anchor: torch.Tensor,
    tau_positive: torch.Tensor,
    tau_negative: torch.Tensor,
    *,
    beta: float,
    lambda_quant: float,
    margin_rank: float,
    margin_imp: float,
) -> dict[str, torch.Tensor]:
    soft_anchor = soft_binary(q_anchor, beta)
    soft_positive = soft_binary(q_positive, beta)
    soft_negative = soft_binary(q_negative, beta)

    d_ap = soft_distance(soft_anchor, soft_positive)
    d_an = soft_distance(soft_anchor, soft_negative)

    loss_genuine = torch.mean(d_ap)
    loss_impostor_floor = torch.mean(torch.relu(float(margin_imp) - d_an))
    loss_rank = torch.mean(torch.relu(d_ap - d_an + float(margin_rank)))

    quant_anchor = torch.mean(1.0 - torch.abs(soft_anchor))
    quant_positive = torch.mean(1.0 - torch.abs(soft_positive))
    quant_negative = torch.mean(1.0 - torch.abs(soft_negative))
    loss_quant = torch.mean(torch.stack([quant_anchor, quant_positive, quant_negative]))

    merged_soft = torch.cat([soft_anchor, soft_positive, soft_negative], dim=0)
    loss_balance = torch.mean(torch.mean(merged_soft, dim=0) ** 2)
    loss_threshold_reg = _threshold_reg_term([tau_anchor, tau_positive, tau_negative])

    total = (
        1.0 * loss_rank
        + 0.7 * loss_impostor_floor
        + 0.5 * loss_genuine
        + float(lambda_quant) * loss_quant
        + 0.05 * loss_balance
        + 0.01 * loss_threshold_reg
    )
    return {
        "total": total,
        "loss_rank": loss_rank,
        "loss_impostor_floor": loss_impostor_floor,
        "loss_genuine": loss_genuine,
        "loss_quant": loss_quant,
        "loss_balance": loss_balance,
        "loss_threshold_reg": loss_threshold_reg,
        "d_ap_mean": torch.mean(d_ap),
        "d_an_mean": torch.mean(d_an),
    }
