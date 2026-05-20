from __future__ import annotations

from typing import Any

import numpy as np

from .eval_metrics import error_change, summarize_scores


def block_quality_to_reliability(quality: dict[str, np.ndarray]) -> np.ndarray:
    block_quality = np.asarray(quality["quality"], dtype=np.float32).mean(axis=1)
    lo = float(np.min(block_quality))
    hi = float(np.max(block_quality))
    if hi - lo < 1e-6:
        return np.full(block_quality.shape, 0.5, dtype=np.float32)
    return ((block_quality - lo) / (hi - lo)).clip(0.05, 0.95).astype(np.float32)


def sample_pair_reliability(q_samples: np.ndarray | None, left: np.ndarray, right: np.ndarray, default_q: np.ndarray) -> np.ndarray:
    if q_samples is None:
        return np.tile(default_q[None, :], (len(left), 1)).astype(np.float32)
    q = np.asarray(q_samples, dtype=np.float32)
    return np.minimum(q[np.asarray(left, dtype=np.int64)], q[np.asarray(right, dtype=np.int64)]).astype(np.float32)


def capped_quorum_fusion(
    matrix: np.ndarray,
    reliability: np.ndarray,
    K: int = 10,
    max_drop: int = 4,
    w_max: float = 0.15,
    center_blocks: set[int] | None = None,
    invalid_distance: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    distances = np.asarray(matrix, dtype=np.float32)
    rel = np.asarray(reliability, dtype=np.float32)
    if rel.ndim == 1:
        rel = np.tile(rel[None, :], (distances.shape[0], 1))
    n = distances.shape[1]
    center_blocks = center_blocks or {5, 6, 9, 10}
    out = np.empty(distances.shape[0], dtype=np.float32)
    effective_counts: list[int] = []
    dropped_counts: list[int] = []
    pass_flags: list[bool] = []
    for idx in range(distances.shape[0]):
        q = np.nan_to_num(rel[idx], nan=0.0, posinf=0.0, neginf=0.0)
        order = np.argsort(q)
        drop_n = min(int(max_drop), max(0, n - int(K)))
        dropped = set(int(x) for x in order[:drop_n])
        active = [b for b in range(n) if b not in dropped and q[b] > 0.0]
        center_present = any(b in active for b in center_blocks)
        passed = len(active) >= int(K) and center_present
        pass_flags.append(bool(passed))
        effective_counts.append(int(len(active)))
        dropped_counts.append(int(len(dropped)))
        if not passed:
            out[idx] = float(invalid_distance)
            continue
        w = q[active].astype(np.float32)
        if float(np.sum(w)) <= 1e-6:
            w = np.ones(len(active), dtype=np.float32)
        w = w / float(np.sum(w))
        w = np.minimum(w, float(w_max))
        w = w / float(np.sum(w) + 1e-6)
        out[idx] = float(np.sum(distances[idx, active] * w))
    meta = {
        "effective_block_count": float(np.mean(effective_counts)) if effective_counts else 0.0,
        "dropped_block_count": float(np.mean(dropped_counts)) if dropped_counts else 0.0,
        "quorum_pass_rate": float(np.mean(pass_flags)) if pass_flags else 0.0,
        "min_effective_block_count": int(min(effective_counts)) if effective_counts else 0,
    }
    return out, meta


def evaluate_fusion_grid(
    global_genuine: np.ndarray,
    global_impostor: np.ndarray,
    block_genuine_matrix: np.ndarray,
    block_impostor_matrix: np.ndarray,
    q_genuine: np.ndarray,
    q_impostor: np.ndarray,
    base_threshold: float,
    alpha_values: list[float],
    K_values: list[int],
    max_drop: int,
    w_max: float,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    cache: dict[str, dict[str, np.ndarray]] = {}
    avg_g = block_genuine_matrix.mean(axis=1)
    avg_i = block_impostor_matrix.mean(axis=1)
    for fusion_type, bg, bi, meta_g, meta_i in [
        ("block_average", avg_g, avg_i, {}, {}),
    ]:
        stats = summarize_scores(bg, bi)
        change = error_change(global_genuine, global_impostor, bg, bi, base_threshold, float(stats["threshold"]))
        row = {"fusion_type": fusion_type, "alpha": 0.0, "K": 0, "max_drop": 0, "w_max": 0.0, **stats, **change}
        rows.append(row)
        cache[fusion_type] = {"genuine": bg, "impostor": bi, "threshold": np.asarray([stats["threshold"]], dtype=np.float32)}
    for alpha in alpha_values:
        bg = float(alpha) * global_genuine + (1.0 - float(alpha)) * avg_g
        bi = float(alpha) * global_impostor + (1.0 - float(alpha)) * avg_i
        stats = summarize_scores(bg, bi)
        change = error_change(global_genuine, global_impostor, bg, bi, base_threshold, float(stats["threshold"]))
        key = f"global_plus_block_average_alpha{alpha:g}"
        rows.append({"fusion_type": "global+block_average", "alpha": float(alpha), "K": 0, "max_drop": 0, "w_max": 0.0, **stats, **change})
        cache[key] = {"genuine": bg, "impostor": bi, "threshold": np.asarray([stats["threshold"]], dtype=np.float32)}
    for K in K_values:
        qg_scores, meta_g = capped_quorum_fusion(block_genuine_matrix, q_genuine, K=K, max_drop=max_drop, w_max=w_max)
        qi_scores, meta_i = capped_quorum_fusion(block_impostor_matrix, q_impostor, K=K, max_drop=max_drop, w_max=w_max)
        stats = summarize_scores(qg_scores, qi_scores)
        change = error_change(global_genuine, global_impostor, qg_scores, qi_scores, base_threshold, float(stats["threshold"]))
        rows.append({"fusion_type": "reliability_quorum_block", "alpha": 0.0, "K": int(K), "max_drop": int(max_drop), "w_max": float(w_max), **stats, **meta_g, **change})
        cache[f"reliability_quorum_block_K{K}"] = {"genuine": qg_scores, "impostor": qi_scores, "threshold": np.asarray([stats["threshold"]], dtype=np.float32)}
        for alpha in alpha_values:
            fg = float(alpha) * global_genuine + (1.0 - float(alpha)) * qg_scores
            fi = float(alpha) * global_impostor + (1.0 - float(alpha)) * qi_scores
            stats = summarize_scores(fg, fi)
            change = error_change(global_genuine, global_impostor, fg, fi, base_threshold, float(stats["threshold"]))
            key = f"global_plus_reliability_quorum_alpha{alpha:g}_K{K}"
            rows.append(
                {
                    "fusion_type": "global+reliability+quorum",
                    "alpha": float(alpha),
                    "K": int(K),
                    "max_drop": int(max_drop),
                    "w_max": float(w_max),
                    **stats,
                    **meta_g,
                    **change,
                }
            )
            cache[key] = {"genuine": fg, "impostor": fi, "threshold": np.asarray([stats["threshold"]], dtype=np.float32)}
    return rows, cache

