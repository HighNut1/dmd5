"""Pair-score impact audit for small G2 exporter embedding drift."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, write_csv, write_json
from .model_resource_resolver import G2_REF_TEST


NEW_G2_SUBSET = ROOT / "cache/reference_check/g2_subset_embeddings.npz"
NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"
DISTANCE_METRICS = BIO_ROOT / "NoBinarization-Diagnostic-v1/src/distance_metrics.py"


def _load_dm() -> Any:
    spec = importlib.util.spec_from_file_location("week2c_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["week2c_distance_metrics"] = module
    spec.loader.exec_module(module)
    return module


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size <= 1:
        return 1.0
    ra = _rankdata(a)
    rb = _rankdata(b)
    if float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
        return 1.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _overlap(old: np.ndarray, new: np.ndarray, labels: np.ndarray, genuine: bool, k: int = 100) -> float:
    mask = labels == (1 if genuine else 0)
    if not np.any(mask):
        return 1.0
    old_v = old[mask]
    new_v = new[mask]
    # Distances: hard genuine are large distances, hard impostor are small distances.
    old_order = np.argsort(-old_v if genuine else old_v, kind="mergesort")[: min(k, old_v.size)]
    new_order = np.argsort(-new_v if genuine else new_v, kind="mergesort")[: min(k, new_v.size)]
    return float(len(set(old_order.tolist()) & set(new_order.tolist())) / max(1, len(old_order)))


def _components(z: np.ndarray, users: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dm = _load_dm()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected, _ = dm.selected_indices_by_user(users.astype(str), config, int(z.shape[1]))
    soft_spec = {"representation_type": "soft_tanh_beta", "beta": 10.0, "selected_dims_used": True, "effective_dim": 768}
    tern_spec = {"representation_type": "ternary_code", "tau": 0.02, "selected_dims_used": True, "effective_dim": 768}
    soft, _ = dm.compute_distance(z, users, left, right, soft_spec, selected_by_user=selected)
    tern, denom = dm.compute_distance(z, users, left, right, tern_spec, selected_by_user=selected)
    fusion = (0.05 * soft + 0.95 * tern).astype(np.float32)
    return soft.astype(np.float32), tern.astype(np.float32), fusion, np.asarray(denom)


def run() -> dict[str, Any]:
    if not G2_REF_TEST.exists() or not NEW_G2_SUBSET.exists():
        payload = {"status": "skipped", "component_impact_inconclusive": True, "reason": "reference or new subset export missing"}
        write_json(ROOT / "results/g2_component_impact_audit.json", payload)
        write_csv(ROOT / "results/g2_component_impact_audit.csv", [], ["pair_id"])
        return payload
    with np.load(G2_REF_TEST, allow_pickle=False) as ref, np.load(NEW_G2_SUBSET, allow_pickle=False) as new:
        paths = ref["image_paths"].astype(str)
        idx = np.asarray(sorted(range(len(paths)), key=lambda i: str(paths[i]))[: new["prebinary_z"].shape[0]], dtype=np.int64)
        old_z = ref["prebinary_z"][idx].astype(np.float32)
        new_z = new["prebinary_z"].astype(np.float32)
        users = ref["user_ids"][idx].astype(str)
    left, right = np.triu_indices(old_z.shape[0], k=1)
    labels = (users[left] == users[right]).astype(np.int8)
    old_soft, old_tern, old_fusion, old_denom = _components(old_z, users, left.astype(np.int64), right.astype(np.int64))
    new_soft, new_tern, new_fusion, new_denom = _components(new_z, users, left.astype(np.int64), right.astype(np.int64))
    rows = []
    for i in range(int(left.size)):
        rows.append(
            {
                "pair_id": f"subset_{i:05d}",
                "left": int(left[i]),
                "right": int(right[i]),
                "label": int(labels[i]),
                "old_soft": float(old_soft[i]),
                "new_soft": float(new_soft[i]),
                "old_ternary": float(old_tern[i]),
                "new_ternary": float(new_tern[i]),
                "old_fusion": float(old_fusion[i]),
                "new_fusion": float(new_fusion[i]),
                "fusion_abs_diff": float(abs(float(new_fusion[i]) - float(old_fusion[i]))),
            }
        )
    fusion_diff = np.abs(new_fusion - old_fusion)
    payload = {
        "status": "completed",
        "num_pairs": int(left.size),
        "num_genuine": int(np.sum(labels == 1)),
        "num_impostor": int(np.sum(labels == 0)),
        "soft_score_MAE": float(np.mean(np.abs(new_soft - old_soft))),
        "ternary_score_MAE": float(np.mean(np.abs(new_tern - old_tern))),
        "fusion_score_MAE": float(np.mean(fusion_diff)),
        "fusion_score_max_abs_diff": float(np.max(fusion_diff)),
        "fusion_score_Pearson": float(np.corrcoef(old_fusion.astype(np.float64), new_fusion.astype(np.float64))[0, 1]),
        "fusion_score_Spearman": _spearman(old_fusion, new_fusion),
        "genuine_score_MAE": float(np.mean(fusion_diff[labels == 1])) if np.any(labels == 1) else None,
        "impostor_score_MAE": float(np.mean(fusion_diff[labels == 0])) if np.any(labels == 0) else None,
        "hard_genuine_rank_overlap@100": _overlap(old_fusion, new_fusion, labels, True),
        "hard_impostor_rank_overlap@100": _overlap(old_fusion, new_fusion, labels, False),
        "active_denominator_diff_stats": {
            "old_mean": float(np.mean(old_denom)),
            "new_mean": float(np.mean(new_denom)),
        },
        "ternary_active_flip_impact": float(np.mean(np.abs(new_tern - old_tern))),
    }
    payload["component_impact_pass"] = bool(
        payload["fusion_score_Spearman"] >= 0.999999
        and payload["fusion_score_MAE"] <= 1e-5
        and payload["hard_genuine_rank_overlap@100"] >= 0.99
        and payload["hard_impostor_rank_overlap@100"] >= 0.99
    )
    payload["component_impact_inconclusive"] = bool(payload["num_pairs"] < 1000)
    write_csv(
        ROOT / "results/g2_component_impact_audit.csv",
        rows,
        ["pair_id", "left", "right", "label", "old_soft", "new_soft", "old_ternary", "new_ternary", "old_fusion", "new_fusion", "fusion_abs_diff"],
    )
    write_json(ROOT / "results/g2_component_impact_audit.json", payload)
    return payload
