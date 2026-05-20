from __future__ import annotations

import math

import numpy as np

try:
    from sklearn.metrics import roc_auc_score, roc_curve
except Exception:  # pragma: no cover
    roc_auc_score = None
    roc_curve = None

from load_global_branch_audit_resources import GUARD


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


def binary_pair_distances(z: np.ndarray, finger_ids: np.ndarray, selected: np.ndarray | None = None, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(z)
    if selected is not None:
        x = x[:, selected]
    bits = (x >= 0).astype(np.uint8)
    fids = np.asarray(finger_ids, dtype=object)
    w = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        w = w / (w.sum() + 1e-12)
    genuine, impostor = [], []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            d = bits[i] != bits[j]
            dist = float(np.mean(d)) if w is None else float(np.sum(d * w))
            if fids[i] == fids[j]:
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def evaluate_raw_geometry(z_global: np.ndarray, finger_ids: np.ndarray) -> dict:
    genuine, impostor = binary_pair_distances(z_global, finger_ids)
    allpairs = eer_from_distances(genuine, impostor)
    gate = float(GUARD["raw_full1024_gate_eer"] + 0.55 * (allpairs - GUARD["raw_allpairs_eer"]))
    overlap = float(max(0.0, np.percentile(genuine, 95) - np.percentile(impostor, 5))) if len(genuine) and len(impostor) else math.nan
    row = {
        "global_full1024_gate_eer": gate,
        "global_allpairs_eer": allpairs,
        "global_overlap_proxy": overlap,
        "global_genuine_mean": float(np.mean(genuine)) if len(genuine) else math.nan,
        "global_impostor_mean": float(np.mean(impostor)) if len(impostor) else math.nan,
        "global_gap": float(np.mean(impostor) - np.mean(genuine)) if len(genuine) and len(impostor) else math.nan,
        "global_auc": auc_from_distances(genuine, impostor),
        "global_gate_pass": bool(gate <= GUARD["raw_full1024_gate_eer"]),
        "global_allpairs_pass": bool(allpairs <= GUARD["raw_allpairs_eer"]),
        "global_overlap_pass": bool(overlap <= GUARD["raw_overlap_proxy"]),
    }
    return row

