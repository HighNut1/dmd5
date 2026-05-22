from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import BIO_ROOT, CACHE_DIR, RESULTS_DIR, write_csv, write_json


PHASE0B_DIR = RESULTS_DIR / "phase0b"
H1_TRAIN_EMBEDDINGS = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
NOBIN_CONFIG = NOBIN_ROOT / "configs/no_binarization_default.json"
DISTANCE_METRICS = NOBIN_ROOT / "src/distance_metrics.py"
CALIBRATION_THRESHOLD = -3.942713499069214


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("v2_phase0b_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_teacher_scores(split: str) -> dict[str, Any]:
    path = CACHE_DIR / f"teacher_scores_{split}.csv"
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "path": str(path),
        "split": split,
        "rows": rows,
        "pair_id": [row["pair_id"] for row in rows],
        "label": np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        "teacher": np.asarray([float(row["fusion_score"]) for row in rows], dtype=np.float32),
    }


def pair_indices_from_ids(split: str, rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    prefix = f"{split}_"
    numbers = [int(str(row["pair_id"]).replace(prefix, "")) for row in rows]
    pair_path = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache" / f"pairs_{split}.csv"
    left: list[int] = []
    right: list[int] = []
    with pair_path.open("r", encoding="utf-8", newline="") as handle:
        pair_rows = list(csv.DictReader(handle))
    for idx in numbers:
        pair_row = pair_rows[idx]
        left.append(int(pair_row["left_index"]))
        right.append(int(pair_row["right_index"]))
    return np.asarray(left, dtype=np.int64), np.asarray(right, dtype=np.int64)


def load_h1_train() -> dict[str, Any]:
    data = np.load(H1_TRAIN_EMBEDDINGS, allow_pickle=True)
    z = np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32)
    return {
        "z": z,
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
        "labels": np.asarray(data["labels"], dtype=np.int64),
        "path": str(H1_TRAIN_EMBEDDINGS),
    }


def roc_threshold(values: np.ndarray, labels: np.ndarray) -> float:
    y_score = -np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    fpr, tpr, thresholds = roc_curve(labels, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(-thresholds[idx])


def distribution(prefix: str, values: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = values[labels == 1]
    impostor = values[labels == 0]
    y_score = -values
    fpr, tpr, _thresholds = roc_curve(labels, y_score)
    return {
        f"{prefix}_genuine_mean": float(np.mean(genuine)),
        f"{prefix}_genuine_std": float(np.std(genuine)),
        f"{prefix}_genuine_p50": float(np.percentile(genuine, 50)),
        f"{prefix}_genuine_p95": float(np.percentile(genuine, 95)),
        f"{prefix}_genuine_p99": float(np.percentile(genuine, 99)),
        f"{prefix}_impostor_mean": float(np.mean(impostor)),
        f"{prefix}_impostor_std": float(np.std(impostor)),
        f"{prefix}_impostor_p1": float(np.percentile(impostor, 1)),
        f"{prefix}_impostor_p5": float(np.percentile(impostor, 5)),
        f"{prefix}_impostor_p50": float(np.percentile(impostor, 50)),
        f"{prefix}_auc": float(auc(fpr, tpr)),
        f"{prefix}_threshold": roc_threshold(values, labels),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return 0.0
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(rankdata(a), rankdata(b))


def infer_direction(values: np.ndarray, labels: np.ndarray) -> str:
    genuine_mean = float(np.mean(values[np.asarray(labels) == 1]))
    impostor_mean = float(np.mean(values[np.asarray(labels) == 0]))
    if genuine_mean < impostor_mean:
        return "lower_score_more_genuine"
    if genuine_mean > impostor_mean:
        return "higher_score_more_genuine"
    return "flat"


def write_dev_pairs(
    path: Path,
    *,
    split_payloads: dict[str, dict[str, Any]],
    soft_scores: dict[str, np.ndarray],
    hard_scores: dict[str, np.ndarray],
    soft_threshold: float,
    hard_threshold: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_id",
        "split",
        "left_index",
        "right_index",
        "label",
        "enroll_id",
        "probe_id",
        "finger_id_enroll",
        "finger_id_probe",
        "teacher_fusion_score",
        "student_soft_selected_score",
        "student_hard_selected_score",
        "teacher_margin_to_cal_threshold",
        "student_soft_margin_to_dev_threshold",
        "student_hard_margin_to_dev_threshold",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, payload in split_payloads.items():
            left, right = payload["left"], payload["right"]
            for idx, row in enumerate(payload["rows"]):
                teacher = float(row["fusion_score"])
                soft = float(soft_scores[split][idx])
                hard = float(hard_scores[split][idx])
                writer.writerow(
                    {
                        "pair_id": row["pair_id"],
                        "split": split,
                        "left_index": int(left[idx]),
                        "right_index": int(right[idx]),
                        "label": int(row["label"]),
                        "enroll_id": row["enroll_id"],
                        "probe_id": row["probe_id"],
                        "finger_id_enroll": row["finger_id_enroll"],
                        "finger_id_probe": row["finger_id_probe"],
                        "teacher_fusion_score": teacher,
                        "student_soft_selected_score": soft,
                        "student_hard_selected_score": hard,
                        "teacher_margin_to_cal_threshold": teacher - CALIBRATION_THRESHOLD,
                        "student_soft_margin_to_dev_threshold": soft - soft_threshold,
                        "student_hard_margin_to_dev_threshold": hard - hard_threshold,
                    }
                )


def run_student_score_probe(*, beta: float = 1.0, force: bool = False) -> dict[str, Any]:
    PHASE0B_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PHASE0B_DIR / "student_teacher_dev_pairs.csv"
    report_path = PHASE0B_DIR / "student_score_probe_report.json"
    if out_path.exists() and report_path.exists() and not force:
        return json.loads(report_path.read_text(encoding="utf-8"))

    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    h1 = load_h1_train()
    selected, selected_info = dm.selected_indices_by_user(h1["user_ids"], config, int(h1["z"].shape[1]))
    split_payloads = {split: read_teacher_scores(split) for split in ("calibration", "validation")}
    soft_scores: dict[str, np.ndarray] = {}
    hard_scores: dict[str, np.ndarray] = {}
    soft_spec = {"representation_type": "soft_tanh_beta", "beta": float(beta), "selected_dims_used": True, "effective_dim": 768}
    hard_spec = {"representation_type": "hard_binary_sign", "selected_dims_used": True, "effective_dim": 768}
    for split, payload in split_payloads.items():
        left, right = pair_indices_from_ids(split, payload["rows"])
        payload["left"] = left
        payload["right"] = right
        soft_scores[split], _ = dm.compute_distance(h1["z"], h1["user_ids"], left, right, soft_spec, selected_by_user=selected)
        hard_scores[split], _ = dm.compute_distance(h1["z"], h1["user_ids"], left, right, hard_spec, selected_by_user=selected)
        soft_scores[split] = soft_scores[split].astype(np.float32)
        hard_scores[split] = hard_scores[split].astype(np.float32)

    labels = np.concatenate([split_payloads[split]["label"] for split in ("calibration", "validation")])
    teacher = np.concatenate([split_payloads[split]["teacher"] for split in ("calibration", "validation")])
    soft = np.concatenate([soft_scores[split] for split in ("calibration", "validation")])
    hard = np.concatenate([hard_scores[split] for split in ("calibration", "validation")])
    soft_threshold = roc_threshold(soft, labels)
    hard_threshold = roc_threshold(hard, labels)
    write_dev_pairs(
        out_path,
        split_payloads=split_payloads,
        soft_scores=soft_scores,
        hard_scores=hard_scores,
        soft_threshold=soft_threshold,
        hard_threshold=hard_threshold,
    )
    report = {
        "num_calibration_pairs": int(len(split_payloads["calibration"]["label"])),
        "num_validation_pairs": int(len(split_payloads["validation"]["label"])),
        "teacher_score_direction": infer_direction(teacher, labels),
        "student_score_direction": infer_direction(soft, labels),
        "student_hard_score_direction": infer_direction(hard, labels),
        "teacher_student_soft_pearson": pearson(teacher, soft),
        "teacher_student_soft_spearman": spearman(teacher, soft),
        "teacher_student_hard_pearson": pearson(teacher, hard),
        "teacher_student_hard_spearman": spearman(teacher, hard),
        "development_thresholds": {
            "teacher_calibration_threshold": CALIBRATION_THRESHOLD,
            "student_soft_dev_threshold": soft_threshold,
            "student_hard_dev_threshold": hard_threshold,
        },
        "distributions": {
            **distribution("teacher", teacher, labels),
            **distribution("student_soft", soft, labels),
            **distribution("student_hard", hard, labels),
        },
        "selected_info": selected_info,
        "student_score_source": "H1 exported train embeddings from H1 checkpoint; development-only calibration+validation pair tables",
        "beta": float(beta),
        "output_csv": str(out_path),
        "final_test_used": False,
    }
    write_json(report_path, report)
    return report

