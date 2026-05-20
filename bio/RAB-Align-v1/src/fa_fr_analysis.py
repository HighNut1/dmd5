from __future__ import annotations

from typing import Any

import numpy as np


def roc_eer_auc(genuine: np.ndarray, impostor: np.ndarray, compute_auc: bool = True) -> dict[str, float]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    if g.size == 0 or i.size == 0:
        return {"eer": float("nan"), "auc": float("nan"), "threshold": float("nan"), "far": float("nan"), "frr": float("nan")}
    labels = np.concatenate([np.ones(g.size, dtype=np.int8), np.zeros(i.size, dtype=np.int8)])
    distances = np.concatenate([g, i]).astype(np.float32)
    order = np.argsort(distances, kind="mergesort")
    sorted_dist = distances[order]
    sorted_labels = labels[order]
    last_idx = np.flatnonzero(np.r_[sorted_dist[1:] != sorted_dist[:-1], True])
    cum_g = np.cumsum(sorted_labels == 1)[last_idx].astype(np.float64)
    cum_i = np.cumsum(sorted_labels == 0)[last_idx].astype(np.float64)
    far = cum_i / float(i.size)
    frr = 1.0 - (cum_g / float(g.size))
    idx = int(np.nanargmin(np.abs(far - frr)))
    auc = float("nan")
    if compute_auc:
        sim = -distances
        sim_order = np.argsort(sim, kind="mergesort")
        sim_sorted = sim[sim_order]
        ranks = np.empty(sim.size, dtype=np.float64)
        start = 0
        while start < sim.size:
            end = start + 1
            while end < sim.size and sim_sorted[end] == sim_sorted[start]:
                end += 1
            ranks[sim_order[start:end]] = 0.5 * (start + 1 + end)
            start = end
        pos_rank_sum = float(np.sum(ranks[labels == 1]))
        auc = (pos_rank_sum - g.size * (g.size + 1) / 2.0) / float(g.size * i.size)
    return {
        "eer": float(0.5 * (far[idx] + frr[idx])),
        "auc": float(auc),
        "threshold": float(sorted_dist[last_idx[idx]]),
        "far": float(far[idx]),
        "frr": float(frr[idx]),
    }


def score_summary(labels: np.ndarray, scores: np.ndarray, compute_auc: bool = True) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float32)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    roc = roc_eer_auc(genuine, impostor, compute_auc=compute_auc)
    return {
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
        "threshold": float(roc["threshold"]),
        "genuine_mean": float(np.mean(genuine)) if genuine.size else float("nan"),
        "impostor_mean": float(np.mean(impostor)) if impostor.size else float("nan"),
        "gap": float(np.mean(impostor) - np.mean(genuine)) if genuine.size and impostor.size else float("nan"),
    }


def threshold_errors(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int8)
    pred = np.asarray(scores, dtype=np.float32) <= float(threshold)
    return (labels == 0) & pred, (labels == 1) & ~pred


def movement(labels: np.ndarray, base_pred: np.ndarray, cand_scores: np.ndarray, threshold: float) -> dict[str, int]:
    labels = np.asarray(labels, dtype=np.int8)
    base_pred = np.asarray(base_pred, dtype=np.int8) == 1
    base_fa = (labels == 0) & base_pred
    base_fr = (labels == 1) & ~base_pred
    cand_fa, cand_fr = threshold_errors(labels, cand_scores, threshold)
    return {
        "baseline_FA_count": int(np.sum(base_fa)),
        "baseline_FR_count": int(np.sum(base_fr)),
        "candidate_FA_count": int(np.sum(cand_fa)),
        "candidate_FR_count": int(np.sum(cand_fr)),
        "corrected_FA_count": int(np.sum(base_fa & ~cand_fa)),
        "corrected_FR_count": int(np.sum(base_fr & ~cand_fr)),
        "new_FA_count": int(np.sum(~base_fa & cand_fa)),
        "new_FR_count": int(np.sum(~base_fr & cand_fr)),
        "net_error_change": int(np.sum(cand_fa) + np.sum(cand_fr) - np.sum(base_fa) - np.sum(base_fr)),
        "new_FA_minus_corrected_FA": int(np.sum(~base_fa & cand_fa) - np.sum(base_fa & ~cand_fa)),
    }


def operating_error(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    labels = np.asarray(labels, dtype=np.int8)
    fa, fr = threshold_errors(labels, scores, threshold)
    impostor = labels == 0
    genuine = labels == 1
    far = float(np.mean(fa[impostor])) if impostor.any() else float("nan")
    frr = float(np.mean(fr[genuine])) if genuine.any() else float("nan")
    return float(0.5 * (far + frr))

