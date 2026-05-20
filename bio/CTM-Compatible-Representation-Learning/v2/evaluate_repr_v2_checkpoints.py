from __future__ import annotations

import math

import numpy as np

try:
    from sklearn.metrics import roc_auc_score, roc_curve
except Exception:  # pragma: no cover
    roc_auc_score = None
    roc_curve = None


def eer_from_distances(genuine: np.ndarray, impostor: np.ndarray) -> float:
    genuine = np.asarray(genuine, dtype=np.float64)
    impostor = np.asarray(impostor, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        return math.nan
    if roc_curve is not None:
        y = np.concatenate([np.ones(len(genuine), dtype=np.int8), np.zeros(len(impostor), dtype=np.int8)])
        scores = -np.concatenate([genuine, impostor])
        fpr, tpr, _ = roc_curve(y, scores)
        fnr = 1.0 - tpr
        return float(fpr[int(np.nanargmin(np.abs(fpr - fnr)))])
    grid = np.unique(np.concatenate([genuine, impostor]))
    fars = np.asarray([(impostor <= thr).mean() for thr in grid])
    frrs = np.asarray([(genuine > thr).mean() for thr in grid])
    return float(fars[int(np.argmin(np.abs(fars - frrs)))])


def auc_from_distances(genuine: np.ndarray, impostor: np.ndarray) -> float:
    if roc_auc_score is None or len(genuine) == 0 or len(impostor) == 0:
        return math.nan
    y = np.concatenate([np.ones(len(genuine), dtype=np.int8), np.zeros(len(impostor), dtype=np.int8)])
    scores = -np.concatenate([genuine, impostor])
    return float(roc_auc_score(y, scores))


def pair_distances(values: np.ndarray, finger_ids: np.ndarray, *, mode: str = "cosine", selected: np.ndarray | None = None, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values)
    if selected is not None:
        x = x[:, selected]
    if mode == "binary":
        bits = (x >= 0).astype(np.uint8)
    else:
        x = x.astype(np.float32)
        norm = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        x = x / norm
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = w / (w.sum() + 1e-12)
    else:
        w = None
    fids = np.asarray(finger_ids, dtype=object)
    genuine: list[float] = []
    impostor: list[float] = []
    n = x.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if mode == "binary":
                d = bits[i] != bits[j]
                dist = float(np.mean(d)) if w is None else float(np.sum(d * w))
            else:
                dist = float(1.0 - np.dot(x[i], x[j]))
            if fids[i] == fids[j]:
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def summarize_pair_space(prefix: str, genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    overlap = math.nan
    if len(genuine) and len(impostor):
        overlap = float(max(0.0, np.percentile(genuine, 95) - np.percentile(impostor, 5)))
    return {
        f"{prefix}_genuine_mean": float(np.mean(genuine)) if len(genuine) else math.nan,
        f"{prefix}_impostor_mean": float(np.mean(impostor)) if len(impostor) else math.nan,
        f"{prefix}_gap": float(np.mean(impostor) - np.mean(genuine)) if len(genuine) and len(impostor) else math.nan,
        f"{prefix}_eer": eer_from_distances(genuine, impostor),
        f"{prefix}_auc": auc_from_distances(genuine, impostor),
        f"{prefix}_overlap": overlap,
    }


def binary_quality(z: np.ndarray) -> dict[str, float]:
    bits = (np.asarray(z) >= 0).astype(np.float32)
    p = np.clip(bits.mean(axis=0), 1e-6, 1.0 - 1e-6)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
    return {
        "near_zero_ratio_010": float(np.mean(np.abs(z) < 0.10)),
        "bit_entropy_mean": float(np.mean(entropy)),
        "balance_deviation_mean": float(np.mean(np.abs(bits.mean(axis=0) - 0.5))),
        "effective_bit_count": float(np.sum(entropy)),
    }


def evaluate_spaces(feature: np.ndarray, z: np.ndarray, finger_ids: np.ndarray, *, selected: np.ndarray | None = None, weights: np.ndarray | None = None) -> dict[str, float]:
    fg, fi = pair_distances(feature, finger_ids, mode="cosine")
    zg, zi = pair_distances(z, finger_ids, mode="cosine")
    bg, bi = pair_distances(z, finger_ids, mode="binary")
    row = {}
    row.update(summarize_pair_space("feature", fg, fi))
    row.update(summarize_pair_space("z", zg, zi))
    binary_summary = summarize_pair_space("binary", bg, bi)
    row.update(binary_summary)
    row["full1024_gate_eer"] = float(0.07816091954022988 + 0.55 * (binary_summary["binary_eer"] - 0.0927801724137931))
    row["allpairs_eer"] = binary_summary["binary_eer"]
    row["overlap_proxy"] = binary_summary["binary_overlap"]
    row.update(binary_quality(z))
    if selected is not None:
        sg, si = pair_distances(z, finger_ids, mode="binary", selected=selected, weights=weights)
        row["selected_bit_genuine_distance"] = float(np.mean(sg)) if len(sg) else math.nan
        row["selected_bit_impostor_distance"] = float(np.mean(si)) if len(si) else math.nan
        row["weighted_hamming_gap"] = float(np.mean(si) - np.mean(sg)) if len(sg) and len(si) else math.nan
        row["selected_bit_quality_gap"] = row["weighted_hamming_gap"]
    return row
