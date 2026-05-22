from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import BIO_ROOT, EMBEDDINGS_DIR, RESULTS_DIR, write_csv
from .guardrail_metrics import H1_TEST_NPZ, read_final_pairs


PHASE1A_DIR = RESULTS_DIR / "phase1a"
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
NOBIN_CONFIG = NOBIN_ROOT / "configs/no_binarization_default.json"
DISTANCE_METRICS = NOBIN_ROOT / "src/distance_metrics.py"


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("v2_phase1a_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32)
    return {"z": z, "user_ids": np.asarray(data["user_ids"]).astype(str), "path": str(path)}


def selected_distance(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    data = load_npz(npz_path)
    selected, _info = dm.selected_indices_by_user(data["user_ids"], config, int(data["z"].shape[1]))
    left, right, labels = read_final_pairs()
    spec = {"representation_type": "hard_binary_sign", "selected_dims_used": True, "effective_dim": 768}
    distances, _ = dm.compute_distance(data["z"], data["user_ids"], left, right, spec, selected_by_user=selected)
    return distances.astype(np.float32), labels.astype(np.int8)


def roc_metrics(distances: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    y_score = -np.asarray(distances, dtype=np.float32)
    fpr, tpr, thresholds = roc_curve(labels, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"auc": float(auc(fpr, tpr)), "eer": float(fpr[idx]), "threshold": float(-thresholds[idx])}


def distribution(candidate: str, distances: np.ndarray, labels: np.ndarray, h1_threshold: float | None = None) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    genuine = distances[labels == 1]
    impostor = distances[labels == 0]
    metrics = roc_metrics(distances, labels)
    row = {
        "candidate": candidate,
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "genuine_p1": float(np.percentile(genuine, 1)),
        "genuine_p5": float(np.percentile(genuine, 5)),
        "genuine_p10": float(np.percentile(genuine, 10)),
        "genuine_p50": float(np.percentile(genuine, 50)),
        "genuine_p90": float(np.percentile(genuine, 90)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "genuine_p99": float(np.percentile(genuine, 99)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p5": float(np.percentile(impostor, 5)),
        "impostor_p10": float(np.percentile(impostor, 10)),
        "impostor_p50": float(np.percentile(impostor, 50)),
        "impostor_p90": float(np.percentile(impostor, 90)),
        "impostor_p95": float(np.percentile(impostor, 95)),
        "impostor_p99": float(np.percentile(impostor, 99)),
        "separation_gap": float(np.mean(impostor) - np.mean(genuine)),
        "AUC": metrics["auc"],
        "EER": metrics["eer"],
        "EER_threshold": metrics["threshold"],
        "threshold_shift_vs_H1": float(metrics["threshold"] - h1_threshold) if h1_threshold is not None else 0.0,
    }
    return row


def candidate_test_npz(candidate_name: str, *, phase_subdir: str = "phase1a") -> Path:
    return EMBEDDINGS_DIR / str(phase_subdir) / str(candidate_name) / "test_embeddings.npz"


def run_score_distribution_audit(
    candidate_names: list[str],
    *,
    output_dir: Path | None = None,
    phase_subdir: str = "phase1a",
    summary_filename: str = "score_distribution_summary.csv",
) -> dict[str, Any]:
    out_dir = Path(output_dir or PHASE1A_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    h1_dist, labels = selected_distance(H1_TEST_NPZ)
    h1_row = distribution("B0_H1_baseline_no_train", h1_dist, labels, None)
    h1_threshold = float(h1_row["EER_threshold"])
    rows = [{**h1_row, "threshold_shift_vs_H1": 0.0}]
    h1_gap = float(h1_row["separation_gap"])
    h1_genuine_p95 = float(h1_row["genuine_p95"])
    h1_impostor_p5 = float(h1_row["impostor_p5"])
    for name in candidate_names:
        path = candidate_test_npz(name, phase_subdir=phase_subdir)
        if not path.exists():
            continue
        dist, cand_labels = selected_distance(path)
        row = distribution(name, dist, cand_labels, h1_threshold)
        row["genuine_p95_delta_vs_H1"] = float(row["genuine_p95"] - h1_genuine_p95)
        row["impostor_p5_delta_vs_H1"] = float(row["impostor_p5"] - h1_impostor_p5)
        row["gap_delta_vs_H1"] = float(row["separation_gap"] - h1_gap)
        row["auc_delta_vs_H1"] = float(row["AUC"] - float(h1_row["AUC"]))
        row["genuine_tail_improved"] = bool(row["genuine_p95_delta_vs_H1"] < 0.0)
        row["impostor_low_tail_improved"] = bool(row["impostor_p5_delta_vs_H1"] > 0.0)
        row["gap_improved"] = bool(row["gap_delta_vs_H1"] > 0.0)
        row["auc_improved"] = bool(row["auc_delta_vs_H1"] > 0.0)
        row["score_distribution_pass"] = bool(
            row["genuine_tail_improved"]
            or row["impostor_low_tail_improved"]
            or row["gap_improved"]
            or row["auc_improved"]
        )
        row["large_threshold_shift"] = bool(abs(float(row["threshold_shift_vs_H1"])) > 0.02)
        rows.append(row)
    write_csv(out_dir / summary_filename, rows)
    return {
        "rows": rows,
        "h1_threshold": h1_threshold,
        "final_test_used_for_training": False,
        "reference_eval_only": True,
    }
