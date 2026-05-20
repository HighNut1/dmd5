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
    is_last = np.r_[sorted_dist[1:] != sorted_dist[:-1], True]
    last_idx = np.flatnonzero(is_last)
    cum_g = np.cumsum(sorted_labels == 1)[last_idx].astype(np.float64)
    cum_i = np.cumsum(sorted_labels == 0)[last_idx].astype(np.float64)
    far = cum_i / float(i.size)
    frr = 1.0 - (cum_g / float(g.size))
    best_idx = int(np.nanargmin(np.abs(far - frr)))

    auc = float("nan")
    if compute_auc:
        # AUC for similarity score -distance, using average ranks to handle ties.
        sim = -distances
        sim_order = np.argsort(sim, kind="mergesort")
        sim_sorted = sim[sim_order]
        ranks = np.empty(sim.size, dtype=np.float64)
        start = 0
        while start < sim.size:
            end = start + 1
            while end < sim.size and sim_sorted[end] == sim_sorted[start]:
                end += 1
            avg_rank = 0.5 * (start + 1 + end)
            ranks[sim_order[start:end]] = avg_rank
            start = end
        pos_rank_sum = float(np.sum(ranks[labels == 1]))
        auc = (pos_rank_sum - g.size * (g.size + 1) / 2.0) / float(g.size * i.size)
    return {
        "eer": float(0.5 * (far[best_idx] + frr[best_idx])),
        "auc": float(auc),
        "threshold": float(sorted_dist[last_idx[best_idx]]),
        "far": float(far[best_idx]),
        "frr": float(frr[best_idx]),
    }


def threshold_errors(labels: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int8)
    pred = np.asarray(scores, dtype=np.float32) <= float(threshold)
    fa = (labels == 0) & pred
    fr = (labels == 1) & ~pred
    return fa, fr


def movement(labels: np.ndarray, base_pred: np.ndarray, cand_scores: np.ndarray, cand_threshold: float) -> dict[str, int]:
    labels = np.asarray(labels, dtype=np.int8)
    base_pred = np.asarray(base_pred, dtype=np.int8) == 1
    base_fa = (labels == 0) & base_pred
    base_fr = (labels == 1) & ~base_pred
    cand_fa, cand_fr = threshold_errors(labels, cand_scores, cand_threshold)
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


def pair_id_sets(rows: list[dict[str, Any]], score_key: str, threshold: float) -> dict[str, list[str]]:
    base_fa: set[str] = set()
    base_fr: set[str] = set()
    cand_fa: set[str] = set()
    cand_fr: set[str] = set()
    for row in rows:
        label = int(row["is_genuine"])
        base_pred = int(row["final_d4_pred_at_baseline_threshold"]) == 1
        cand_pred = float(row[score_key]) <= float(threshold)
        pid = str(row["pair_id"])
        if label == 0 and base_pred:
            base_fa.add(pid)
        if label == 1 and not base_pred:
            base_fr.add(pid)
        if label == 0 and cand_pred:
            cand_fa.add(pid)
        if label == 1 and not cand_pred:
            cand_fr.add(pid)
    return {
        "corrected_FA_pair_ids": sorted(base_fa - cand_fa),
        "new_FA_pair_ids": sorted(cand_fa - base_fa),
        "corrected_FR_pair_ids": sorted(base_fr - cand_fr),
        "new_FR_pair_ids": sorted(cand_fr - base_fr),
    }
