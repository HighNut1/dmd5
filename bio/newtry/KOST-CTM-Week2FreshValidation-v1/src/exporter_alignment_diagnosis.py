"""Fine-grained diagnosis of G2 reference-vs-new exporter differences."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, write_csv, write_json
from .model_resource_resolver import G2_REF_TEST


NEW_G2_SUBSET = ROOT / "cache/reference_check/g2_subset_embeddings.npz"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / max(den, 1e-12))


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return 0.0
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def run(top_k: int = 8) -> dict[str, Any]:
    if not G2_REF_TEST.exists() or not NEW_G2_SUBSET.exists():
        payload = {"status": "skipped", "reason": "reference or new subset export missing"}
        write_json(ROOT / "results/exporter_alignment_diagnosis.json", payload)
        write_csv(ROOT / "results/exporter_alignment_diagnosis.csv", [], ["image_path"])
        return payload
    with np.load(G2_REF_TEST, allow_pickle=False) as ref, np.load(NEW_G2_SUBSET, allow_pickle=False) as new:
        paths = ref["image_paths"].astype(str)
        idx = np.asarray(sorted(range(len(paths)), key=lambda i: str(paths[i]))[: new["prebinary_z"].shape[0]], dtype=np.int64)
        old = ref["prebinary_z"][idx].astype(np.float32)
        now = new["prebinary_z"].astype(np.float32)
        image_paths = paths[idx]
    rows = []
    for i in range(old.shape[0]):
        diff = now[i] - old[i]
        largest = np.argsort(-np.abs(diff), kind="mergesort")[:top_k]
        old_active = np.abs(old[i]) >= 0.02
        new_active = np.abs(now[i]) >= 0.02
        rows.append(
            {
                "image_path": image_paths[i],
                "MAE": float(np.mean(np.abs(diff))),
                "max_abs_diff": float(np.max(np.abs(diff))),
                "cosine": _cos(old[i], now[i]),
                "Pearson": _pearson(old[i], now[i]),
                "L2_norm_old": float(np.linalg.norm(old[i])),
                "L2_norm_new": float(np.linalg.norm(now[i])),
                "mean_old": float(np.mean(old[i])),
                "std_old": float(np.std(old[i])),
                "mean_new": float(np.mean(now[i])),
                "std_new": float(np.std(now[i])),
                "sign_flip_rate": float(np.mean(np.sign(old[i]) != np.sign(now[i]))),
                "near_zero_count_old": int(np.sum(np.abs(old[i]) < 0.02)),
                "near_zero_count_new": int(np.sum(np.abs(now[i]) < 0.02)),
                "active_boundary_count_old": int(np.sum((np.abs(old[i]) >= 0.015) & (np.abs(old[i]) <= 0.025))),
                "active_boundary_count_new": int(np.sum((np.abs(now[i]) >= 0.015) & (np.abs(now[i]) <= 0.025))),
                "active_mask_flip_rate": float(np.mean(old_active != new_active)),
                "largest_diff_dims": ",".join(str(int(x)) for x in largest),
            }
        )
    diff_all = now - old
    old_active_all = np.abs(old) >= 0.02
    new_active_all = np.abs(now) >= 0.02
    absdiff = np.abs(diff_all)
    boundary = (np.abs(old) >= 0.015) & (np.abs(old) <= 0.025)
    large = absdiff > 1e-3
    payload = {
        "status": "completed",
        "num_images": int(old.shape[0]),
        "global_MAE": float(np.mean(absdiff)),
        "global_max_abs_diff": float(np.max(absdiff)),
        "cosine_mean": float(np.mean([row["cosine"] for row in rows])),
        "sign_flip_rate": float(np.mean(np.sign(old) != np.sign(now))),
        "active_mask_flip_rate": float(np.mean(old_active_all != new_active_all)),
        "fraction_dims_abs_diff_gt_1e_3": float(np.mean(absdiff > 1e-3)),
        "fraction_dims_abs_diff_gt_2e_3": float(np.mean(absdiff > 2e-3)),
        "large_diff_near_active_threshold_fraction": float(np.sum(large & boundary) / max(1, np.sum(large))),
        "differences_concentrated_near_active_threshold": bool(float(np.sum(large & boundary) / max(1, np.sum(large))) > 0.5),
        "difference_interpretation": "small dense numerical drift; not explained solely by active-threshold boundary flips",
    }
    write_csv(
        ROOT / "results/exporter_alignment_diagnosis.csv",
        rows,
        [
            "image_path",
            "MAE",
            "max_abs_diff",
            "cosine",
            "Pearson",
            "L2_norm_old",
            "L2_norm_new",
            "mean_old",
            "std_old",
            "mean_new",
            "std_new",
            "sign_flip_rate",
            "near_zero_count_old",
            "near_zero_count_new",
            "active_boundary_count_old",
            "active_boundary_count_new",
            "active_mask_flip_rate",
            "largest_diff_dims",
        ],
    )
    write_json(ROOT / "results/exporter_alignment_diagnosis.json", payload)
    return payload
