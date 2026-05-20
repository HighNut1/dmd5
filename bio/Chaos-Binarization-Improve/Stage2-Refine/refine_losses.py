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


def _preserve_term(q_values: list[torch.Tensor], z_values: list[torch.Tensor]) -> torch.Tensor:
    pieces = [torch.mean((q - z) ** 2) for q, z in zip(q_values, z_values, strict=True)]
    return torch.mean(torch.stack(pieces))


def _far_sign_term(q_values: list[torch.Tensor], z_values: list[torch.Tensor], far_threshold: float) -> torch.Tensor:
    pieces = []
    for q_value, z_value in zip(q_values, z_values, strict=True):
        far_mask = (torch.abs(z_value) > float(far_threshold)).to(dtype=q_value.dtype)
        pieces.append(torch.mean(far_mask * torch.relu(-(q_value * z_value))))
    return torch.mean(torch.stack(pieces))


def _decorrelation_term(state: torch.Tensor | None) -> torch.Tensor:
    if state is None or state.numel() == 0:
        device = None if state is None else state.device
        return torch.zeros((), dtype=torch.float32, device=device)
    if state.shape[0] <= 1:
        return torch.zeros((), dtype=state.dtype, device=state.device)
    centered = state - torch.mean(state, dim=0, keepdim=True)
    cov = centered.T @ centered / float(max(1, int(state.shape[0]) - 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    return torch.mean(off_diag ** 2)


def compute_refine_loss(
    q_anchor: torch.Tensor,
    q_positive: torch.Tensor,
    q_negative: torch.Tensor,
    z_anchor: torch.Tensor,
    z_positive: torch.Tensor,
    z_negative: torch.Tensor,
    *,
    beta: float,
    margin_rank: float,
    margin_imp: float,
    lambda_imp: float,
    lambda_genuine: float,
    lambda_preserve: float,
    lambda_far_sign: float,
    far_threshold: float,
    use_decor: bool,
    state_anchor: torch.Tensor | None = None,
    state_positive: torch.Tensor | None = None,
    state_negative: torch.Tensor | None = None,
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
    loss_preserve = _preserve_term([q_anchor, q_positive, q_negative], [z_anchor, z_positive, z_negative])
    loss_far_sign = _far_sign_term([q_anchor, q_positive, q_negative], [z_anchor, z_positive, z_negative], far_threshold=float(far_threshold))

    loss_decor = torch.zeros((), dtype=q_anchor.dtype, device=q_anchor.device)
    if use_decor:
        states = [item for item in (state_anchor, state_positive, state_negative) if item is not None]
        if states:
            loss_decor = _decorrelation_term(torch.cat(states, dim=0))

    total = (
        1.0 * loss_rank
        + float(lambda_imp) * loss_impostor_floor
        + float(lambda_genuine) * loss_genuine
        + 0.1 * loss_quant
        + 0.05 * loss_balance
        + float(lambda_preserve) * loss_preserve
        + float(lambda_far_sign) * loss_far_sign
        + (0.001 * loss_decor if use_decor else 0.0)
    )
    return {
        "total": total,
        "loss_rank": loss_rank,
        "loss_impostor_floor": loss_impostor_floor,
        "loss_genuine": loss_genuine,
        "loss_quant": loss_quant,
        "loss_balance": loss_balance,
        "loss_preserve": loss_preserve,
        "loss_far_sign": loss_far_sign,
        "loss_decor": loss_decor,
        "d_ap_mean": torch.mean(d_ap),
        "d_an_mean": torch.mean(d_an),
    }

