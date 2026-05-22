from __future__ import annotations

import numpy as np


def eer_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_g = int(np.sum(labels == 1))
    n_i = int(np.sum(labels == 0))
    if n_g == 0 or n_i == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    y = labels[order]
    cg = np.cumsum(y == 1)
    ci = np.cumsum(y == 0)
    far = ci / float(n_i)
    frr = (n_g - cg) / float(n_g)
    last = np.r_[s[1:] != s[:-1], True]
    idxs = np.flatnonzero(last)
    best = int(idxs[int(np.argmin(np.abs(far[idxs] - frr[idxs])))])
    return float((far[best] + frr[best]) * 0.5), float(s[best]), float(far[best]), float(frr[best])


def far_frr_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    impostor = scores[labels == 0]
    genuine = scores[labels == 1]
    return float(np.mean(impostor <= threshold)), float(np.mean(genuine > threshold))


def auc_lower_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    # AUC for lower-score-more-genuine: rank negative scores as genuine confidence.
    values = -np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    pos = values[labels == 1]
    neg = values[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    all_values = np.concatenate([pos, neg])
    order = np.argsort(all_values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(all_values) + 1, dtype=float)
    # Average ranks for ties.
    sorted_values = all_values[order]
    start = 0
    while start < len(sorted_values):
        end = start + 1
        while end < len(sorted_values) and sorted_values[end] == sorted_values[start]:
            end += 1
        if end - start > 1:
            ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum_pos = float(np.sum(ranks[: pos.size]))
    return float((rank_sum_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))
