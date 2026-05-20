from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(a, b, dim=1)


def identity_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels.long())


def same_key_loss(c1: torch.Tensor, c2: torch.Tensor) -> torch.Tensor:
    return cosine_distance(c1, c2).mean()


def impostor_triplet_loss(c_anchor: torch.Tensor, c_positive: torch.Tensor, c_negative: torch.Tensor, margin: float) -> torch.Tensor:
    pos = cosine_distance(c_anchor, c_positive)
    neg = cosine_distance(c_anchor, c_negative)
    return F.relu(pos - neg + float(margin)).mean()


def diff_key_loss(c_base: torch.Tensor, c_diff_key: torch.Tensor, margin: float) -> torch.Tensor:
    dist = cosine_distance(c_base, c_diff_key)
    return F.relu(float(margin) - dist).mean()


def key_sensitivity_loss(c_base: torch.Tensor, c_near_key: torch.Tensor, margin: float) -> torch.Tensor:
    dist = cosine_distance(c_base, c_near_key)
    return F.relu(float(margin) - dist).mean()


def pairwise_distance_consistency_loss(z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Keep protected embeddings from destroying the raw embedding neighborhood too early."""
    if z.shape[0] < 3:
        return z.new_zeros(())
    z_norm = F.normalize(z.float(), p=2, dim=1)
    c_norm = F.normalize(c.float(), p=2, dim=1)
    raw_dist = 1.0 - z_norm @ z_norm.T
    protected_dist = 1.0 - c_norm @ c_norm.T
    mask = ~torch.eye(z.shape[0], dtype=torch.bool, device=z.device)
    return F.smooth_l1_loss(protected_dist[mask], raw_dist.detach()[mask])


def quantization_margin_loss(logits: torch.Tensor, margin: float = 0.15) -> torch.Tensor:
    penalty = F.relu(float(margin) - torch.abs(logits))
    return torch.mean(penalty ** 2)


def variance_floor_loss(codes: torch.Tensor, floor: float = 0.02) -> torch.Tensor:
    if codes.shape[0] < 2:
        return codes.new_zeros(())
    variance = torch.var(codes, dim=0, unbiased=False)
    return F.relu(float(floor) - variance).mean()


def ste_sign(values: torch.Tensor) -> torch.Tensor:
    hard = torch.where(values >= 0.0, torch.ones_like(values), -torch.ones_like(values))
    return values + (hard - values).detach()


def binary_hamming_ste(a_logits: torch.Tensor, b_logits: torch.Tensor) -> torch.Tensor:
    a = ste_sign(torch.tanh(a_logits))
    b = ste_sign(torch.tanh(b_logits))
    similarity = torch.mean(a * b, dim=1)
    return 0.5 * (1.0 - similarity)


def binary_same_key_loss(a_logits: torch.Tensor, b_logits: torch.Tensor) -> torch.Tensor:
    return binary_hamming_ste(a_logits, b_logits).mean()


def soft_binary_distance(a_logits: torch.Tensor, b_logits: torch.Tensor, gamma: float) -> torch.Tensor:
    a = torch.tanh(float(gamma) * a_logits)
    b = torch.tanh(float(gamma) * b_logits)
    similarity = torch.mean(a * b, dim=1)
    return 0.5 * (1.0 - similarity)


def soft_binary_same_key_loss(a_logits: torch.Tensor, b_logits: torch.Tensor, gamma: float) -> torch.Tensor:
    return soft_binary_distance(a_logits, b_logits, gamma=gamma).mean()


def soft_binary_same_margin_loss(
    a_logits: torch.Tensor,
    b_logits: torch.Tensor,
    gamma: float,
    margin: float,
) -> torch.Tensor:
    dist = soft_binary_distance(a_logits, b_logits, gamma=gamma)
    return F.relu(dist - float(margin)).mean()


def soft_binary_impostor_floor_loss(
    anchor_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    gamma: float,
    margin: float,
) -> torch.Tensor:
    dist = soft_binary_distance(anchor_logits, negative_logits, gamma=gamma)
    return F.relu(float(margin) - dist).mean()


def quant_protected_sign_alignment_loss(
    quant_logits: torch.Tensor,
    protected_embedding: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    if quant_logits.shape != protected_embedding.shape:
        raise ValueError(
            f"quant/protected shape mismatch: {tuple(quant_logits.shape)} vs {tuple(protected_embedding.shape)}"
        )
    q = torch.tanh(float(gamma) * quant_logits)
    p = torch.tanh(float(gamma) * protected_embedding.detach())
    similarity = torch.mean(q * p, dim=1)
    return (0.5 * (1.0 - similarity)).mean()


def quant_output_variance_floor_loss(
    quant_logits: torch.Tensor,
    gamma: float,
    var_min: float,
) -> torch.Tensor:
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    q = torch.tanh(float(gamma) * quant_logits)
    var = torch.var(q, dim=0, unbiased=False)
    return F.relu(float(var_min) - var).mean()


def _pairwise_soft_hamming_from_soft_bits(bits: torch.Tensor) -> torch.Tensor:
    dim = int(bits.shape[1])
    similarity = bits @ bits.T / float(max(dim, 1))
    return 0.5 * (1.0 - similarity)


def batch_hard_negative_floor_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    margin: float,
    hardk_percent: float = 0.25,
) -> torch.Tensor:
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    labels = labels.reshape(-1)
    q = torch.tanh(float(gamma) * quant_logits)
    dist = _pairwise_soft_hamming_from_soft_bits(q)
    label_diff = labels[:, None] != labels[None, :]
    upper = torch.triu(torch.ones_like(label_diff, dtype=torch.bool), diagonal=1)
    neg_dist = dist[label_diff & upper]
    if neg_dist.numel() == 0:
        return quant_logits.new_zeros(())
    hard_count = max(1, int(torch.ceil(neg_dist.new_tensor(float(hardk_percent) * neg_dist.numel())).item()))
    hard_dist = torch.topk(neg_dist, k=min(hard_count, neg_dist.numel()), largest=False).values
    return F.relu(float(margin) - hard_dist).mean()


def _hard_tail_count(values: torch.Tensor, hardk_percent: float) -> int:
    return max(1, int(torch.ceil(values.new_tensor(float(hardk_percent) * values.numel())).item()))


def _same_label_pair_distances(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    labels = labels.reshape(-1)
    q = torch.tanh(float(gamma) * quant_logits)
    dist = _pairwise_soft_hamming_from_soft_bits(q)
    label_same = labels[:, None] == labels[None, :]
    upper = torch.triu(torch.ones_like(label_same, dtype=torch.bool), diagonal=1)
    return dist[label_same & upper]


def _diff_label_pair_distances(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    labels = labels.reshape(-1)
    q = torch.tanh(float(gamma) * quant_logits)
    dist = _pairwise_soft_hamming_from_soft_bits(q)
    label_diff = labels[:, None] != labels[None, :]
    upper = torch.triu(torch.ones_like(label_diff, dtype=torch.bool), diagonal=1)
    return dist[label_diff & upper]


def hard_positive_tail_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    margin: float,
    hardk_percent: float = 0.25,
) -> torch.Tensor:
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    pos_dist = _same_label_pair_distances(quant_logits, labels, gamma=gamma)
    if pos_dist.numel() == 0:
        return quant_logits.new_zeros(())
    hard_count = _hard_tail_count(pos_dist, hardk_percent)
    hard_pos = torch.topk(pos_dist, k=min(hard_count, pos_dist.numel()), largest=True).values
    return F.relu(hard_pos - float(margin)).mean()


def hard_negative_tail_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    margin: float,
    hardk_percent: float = 0.25,
) -> torch.Tensor:
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    neg_dist = _diff_label_pair_distances(quant_logits, labels, gamma=gamma)
    if neg_dist.numel() == 0:
        return quant_logits.new_zeros(())
    hard_count = _hard_tail_count(neg_dist, hardk_percent)
    hard_neg = torch.topk(neg_dist, k=min(hard_count, neg_dist.numel()), largest=False).values
    return F.relu(float(margin) - hard_neg).mean()


def hard_pair_ranking_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    rank_margin: float,
    hardk_percent: float = 0.25,
) -> torch.Tensor:
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    pos_dist = _same_label_pair_distances(quant_logits, labels, gamma=gamma)
    neg_dist = _diff_label_pair_distances(quant_logits, labels, gamma=gamma)
    if pos_dist.numel() == 0 or neg_dist.numel() == 0:
        return quant_logits.new_zeros(())
    pos_count = _hard_tail_count(pos_dist, hardk_percent)
    neg_count = _hard_tail_count(neg_dist, hardk_percent)
    hard_pos = torch.topk(pos_dist, k=min(pos_count, pos_dist.numel()), largest=True).values
    hard_neg = torch.topk(neg_dist, k=min(neg_count, neg_dist.numel()), largest=False).values
    rank_terms = float(rank_margin) + hard_pos[:, None] - hard_neg[None, :]
    return F.relu(rank_terms).mean()


def _tail_fallback_select(
    distances: torch.Tensor,
    *,
    min_pairs: int,
    fallback_hard_percent: float,
    largest: bool,
) -> tuple[torch.Tensor, bool]:
    if distances.numel() == 0:
        return distances, False
    if int(distances.numel()) >= int(min_pairs):
        return distances, False
    hard_count = _hard_tail_count(distances, fallback_hard_percent)
    selected = torch.topk(
        distances,
        k=min(max(int(min_pairs), hard_count), distances.numel()),
        largest=largest,
    ).values
    return selected, True


def _downsample_rank_terms(rank_terms: torch.Tensor, max_rank_pairs: int) -> torch.Tensor:
    flat = rank_terms.reshape(-1)
    if flat.numel() <= int(max_rank_pairs) or int(max_rank_pairs) <= 0:
        return flat
    return torch.topk(flat, k=int(max_rank_pairs), largest=True).values


def adaptive_tail_ranking_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    rank_margin: float,
    pos_threshold: float,
    neg_threshold: float,
    min_pairs: int,
    fallback_hard_percent: float = 0.25,
    max_rank_pairs: int = 256,
) -> tuple[torch.Tensor, dict[str, float | bool]]:
    zero = quant_logits.new_zeros(())
    diagnostics: dict[str, float | bool] = {
        "adaptive_pos_pair_count": 0.0,
        "adaptive_neg_pair_count": 0.0,
        "adaptive_pos_mean": 0.0,
        "adaptive_neg_mean": 0.0,
        "adaptive_pos_threshold_hit_rate": 0.0,
        "adaptive_neg_threshold_hit_rate": 0.0,
        "adaptive_fallback_pos_used": False,
        "adaptive_fallback_neg_used": False,
    }
    if quant_logits.shape[0] < 2:
        return zero, diagnostics

    pos_all = _same_label_pair_distances(quant_logits, labels, gamma=gamma)
    neg_all = _diff_label_pair_distances(quant_logits, labels, gamma=gamma)
    if pos_all.numel() == 0 or neg_all.numel() == 0:
        return zero, diagnostics

    pos_selected = pos_all[pos_all >= float(pos_threshold)]
    neg_selected = neg_all[neg_all <= float(neg_threshold)]

    diagnostics["adaptive_pos_threshold_hit_rate"] = float(pos_selected.numel() / max(int(pos_all.numel()), 1))
    diagnostics["adaptive_neg_threshold_hit_rate"] = float(neg_selected.numel() / max(int(neg_all.numel()), 1))

    pos_selected, pos_fallback = _tail_fallback_select(
        pos_selected,
        min_pairs=int(min_pairs),
        fallback_hard_percent=float(fallback_hard_percent),
        largest=True,
    )
    if bool(pos_fallback):
        pos_selected = torch.topk(
            pos_all,
            k=min(max(int(min_pairs), _hard_tail_count(pos_all, fallback_hard_percent)), pos_all.numel()),
            largest=True,
        ).values

    neg_selected, neg_fallback = _tail_fallback_select(
        neg_selected,
        min_pairs=int(min_pairs),
        fallback_hard_percent=float(fallback_hard_percent),
        largest=False,
    )
    if bool(neg_fallback):
        neg_selected = torch.topk(
            neg_all,
            k=min(max(int(min_pairs), _hard_tail_count(neg_all, fallback_hard_percent)), neg_all.numel()),
            largest=False,
        ).values

    diagnostics["adaptive_fallback_pos_used"] = bool(pos_fallback)
    diagnostics["adaptive_fallback_neg_used"] = bool(neg_fallback)
    diagnostics["adaptive_pos_pair_count"] = float(pos_selected.numel())
    diagnostics["adaptive_neg_pair_count"] = float(neg_selected.numel())
    diagnostics["adaptive_pos_mean"] = float(pos_selected.mean().item()) if pos_selected.numel() else 0.0
    diagnostics["adaptive_neg_mean"] = float(neg_selected.mean().item()) if neg_selected.numel() else 0.0

    if pos_selected.numel() == 0 or neg_selected.numel() == 0:
        return zero, diagnostics

    rank_terms = float(rank_margin) + pos_selected[:, None] - neg_selected[None, :]
    rank_terms = _downsample_rank_terms(rank_terms, max_rank_pairs=int(max_rank_pairs))
    return F.relu(rank_terms).mean(), diagnostics


def quant_center_inter_loss(
    quant_logits: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
    center_margin: float,
) -> torch.Tensor:
    labels = labels.reshape(-1)
    unique_labels = torch.unique(labels)
    if unique_labels.numel() < 2:
        return quant_logits.new_zeros(())
    q = torch.tanh(float(gamma) * quant_logits)
    centers = []
    for label in unique_labels:
        centers.append(q[labels == label].mean(dim=0))
    center_tensor = torch.stack(centers, dim=0)
    center_dist = _pairwise_soft_hamming_from_soft_bits(center_tensor)
    upper = torch.triu(torch.ones_like(center_dist, dtype=torch.bool), diagonal=1)
    distances = center_dist[upper]
    if distances.numel() == 0:
        return quant_logits.new_zeros(())
    return F.relu(float(center_margin) - distances).mean()


def protected_to_quant_pairwise_distillation_loss(
    quant_logits: torch.Tensor,
    protected_embedding: torch.Tensor,
    labels: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    if quant_logits.shape != protected_embedding.shape:
        raise ValueError(
            f"quant/protected shape mismatch: {tuple(quant_logits.shape)} vs {tuple(protected_embedding.shape)}"
        )
    if quant_logits.shape[0] < 2:
        return quant_logits.new_zeros(())
    labels = labels.reshape(-1)
    q = torch.tanh(float(gamma) * quant_logits)
    p = torch.tanh(float(gamma) * protected_embedding.detach())
    d_quant = _pairwise_soft_hamming_from_soft_bits(q)
    d_protected = _pairwise_soft_hamming_from_soft_bits(p).detach()
    label_diff = labels[:, None] != labels[None, :]
    upper = torch.triu(torch.ones_like(label_diff, dtype=torch.bool), diagonal=1)
    mask = label_diff & upper
    if not bool(mask.any()):
        return quant_logits.new_zeros(())
    return F.relu(d_protected[mask] - d_quant[mask]).mean()


def binary_impostor_triplet_loss(
    anchor_logits: torch.Tensor,
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    pos = binary_hamming_ste(anchor_logits, positive_logits)
    neg = binary_hamming_ste(anchor_logits, negative_logits)
    return F.relu(pos - neg + float(margin)).mean()


def binary_diff_key_loss(a_logits: torch.Tensor, b_logits: torch.Tensor, margin: float) -> torch.Tensor:
    dist = binary_hamming_ste(a_logits, b_logits)
    return F.relu(float(margin) - dist).mean()


def bit_balance_loss(logits: torch.Tensor) -> torch.Tensor:
    soft_bits = torch.tanh(logits)
    return torch.mean(torch.mean(soft_bits, dim=0) ** 2)


def approx_lyapunov_loss(
    states_a: list[torch.Tensor],
    states_b: list[torch.Tensor],
    target: float = 0.02,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(states_a) != len(states_b):
        raise ValueError("state trajectories must have the same length")
    if len(states_a) < 2:
        zero = states_a[0].new_zeros(())
        return zero, zero.detach()

    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    deltas = torch.linalg.norm(stack_a - stack_b, dim=-1).clamp_min(eps)
    growth = torch.log(deltas[:, 1:] / deltas[:, :-1].clamp_min(eps)).mean()
    loss = F.relu(float(target) - growth)
    return loss, growth.detach()


def decorrelation_loss(codes: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if codes.ndim != 2:
        raise ValueError(f"expected 2D tensor, got shape={tuple(codes.shape)}")
    if codes.shape[0] < 2:
        return codes.new_zeros(())

    centered = codes - codes.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / float(max(codes.shape[0] - 1, 1))
    diag = torch.diag(cov).clamp_min(eps)
    inv_std = torch.rsqrt(diag)
    corr = cov * inv_std[:, None] * inv_std[None, :]
    identity = torch.eye(corr.shape[0], device=corr.device, dtype=corr.dtype)
    return torch.mean((corr - identity) ** 2)
