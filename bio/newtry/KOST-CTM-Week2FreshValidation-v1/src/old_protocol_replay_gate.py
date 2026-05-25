"""Replay old reference protocol with the new arbitrary G2 exporter."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import BIO_ROOT, ROOT, rel_path, write_csv, write_json, write_text
from . import g2_arbitrary_exporter
from .model_resource_resolver import G2_REF_TEST


NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"
DISTANCE_METRICS = BIO_ROOT / "NoBinarization-Diagnostic-v1/src/distance_metrics.py"
TEACHER_CACHE = BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache"
KOST_H2_CACHE = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768"
KOST_H2_TEMPLATE = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/templates/H2_hadamard_q8_m768/template_manifest.json"
EXPECTED_G2_FINAL = 0.06683087027914614
EXPECTED_G2_ALL = 0.09102011494252873
EXPECTED_KOST_FINAL = 0.0642036125
EXPECTED_KOST_ALL = 0.0901580460


def _load_dm() -> Any:
    spec = importlib.util.spec_from_file_location("week2c_replay_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["week2c_replay_distance_metrics"] = module
    spec.loader.exec_module(module)
    return module


def _eer(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    fpr, tpr, thresholds = roc_curve(labels.astype(np.int8), -scores.astype(np.float32))
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"EER": float(fpr[idx]), "AUC": float(auc(fpr, tpr)), "threshold": float(-thresholds[idx])}


def _rows_from_ref_npz() -> list[dict[str, Any]]:
    with np.load(G2_REF_TEST, allow_pickle=False) as data:
        rows = []
        for i, meta_text in enumerate(data["metadata_json"]):
            meta = json.loads(str(meta_text))
            rows.append(
                {
                    "path": str(data["image_paths"][i]),
                    "standard_image_path": meta["standard_image_path"],
                    "prior_npz_path": meta["prior_npz_path"],
                    "finger_id": str(data["user_ids"][i]),
                    "impression_id": str(data["impression_ids"][i]),
                    "split": "old_reference_test",
                }
            )
    return rows


def _load_new_test_export(allow_cpu: bool) -> dict[str, Any]:
    out = ROOT / "cache/alignment/old_reference_test_g2_new_export.npz"
    report = ROOT / "results/old_reference_test_g2_export_report.json"
    if not out.exists():
        g2_arbitrary_exporter.export_rows(_rows_from_ref_npz(), out, report, allow_cpu=allow_cpu, batch_size=48, export_name="old_reference_test")
    with np.load(out, allow_pickle=False) as data:
        return {
            "z": data["prebinary_z"].astype(np.float32),
            "user_ids": data["user_ids"].astype(str),
            "image_paths": data["standard_image_paths"].astype(str) if "standard_image_paths" in data.files else data["image_paths"].astype(str),
            "path": out,
        }


def _read_score_cache(split: str, root: Path = TEACHER_CACHE, prefix: str = "teacher_scores") -> list[dict[str, str]]:
    path = root / f"{prefix}_{split}.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _norm_params_from_teacher_cache() -> dict[str, tuple[float, float]]:
    rows = _read_score_cache("calibration")
    soft = np.asarray([float(row["g2_soft_b10_sel_raw"]) for row in rows], dtype=np.float64)
    tern = np.asarray([float(row["g2_ternary_t02_sel_raw"]) for row in rows], dtype=np.float64)
    fit = lambda arr: (float(np.median(arr)), max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8))
    return {"soft": fit(soft), "ternary": fit(tern)}


def _compute_raw(z: np.ndarray, users: np.ndarray, rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path_to_idx = {}
    # G2 test cache paths are standard image paths.
    data = _load_new_test_export(True)
    for idx, path in enumerate(data["image_paths"]):
        path_to_idx[str(path)] = idx
    left = np.asarray([path_to_idx[row["enroll_id"]] for row in rows], dtype=np.int64)
    right = np.asarray([path_to_idx[row["probe_id"]] for row in rows], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    dm = _load_dm()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected, _ = dm.selected_indices_by_user(users.astype(str), config, int(z.shape[1]))
    soft_spec = {"representation_type": "soft_tanh_beta", "beta": 10.0, "selected_dims_used": True, "effective_dim": 768}
    tern_spec = {"representation_type": "ternary_code", "tau": 0.02, "selected_dims_used": True, "effective_dim": 768}
    soft, _ = dm.compute_distance(z, users, left, right, soft_spec, selected_by_user=selected)
    tern, _ = dm.compute_distance(z, users, left, right, tern_spec, selected_by_user=selected)
    return soft.astype(np.float32), tern.astype(np.float32), labels


def _apply_norm(values: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    return ((values.astype(np.float64) - params[0]) / params[1]).astype(np.float32)


def _score_g2_split(data: dict[str, Any], split: str, norm: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    rows = _read_score_cache(split)
    soft_raw, tern_raw, labels = _compute_raw(data["z"], data["user_ids"], rows)
    soft = _apply_norm(soft_raw, norm["soft"])
    tern = _apply_norm(tern_raw, norm["ternary"])
    fusion = (0.05 * soft + 0.95 * tern).astype(np.float32)
    return fusion, labels, rows


def _read_old_scores(path: Path, score_col: str) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    return np.asarray([float(row[score_col]) for row in rows], dtype=np.float32), np.asarray([int(row["label"]) for row in rows], dtype=np.int8)


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = _rankdata(a)
    rb = _rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def _score_kost_split(data: dict[str, Any], split: str) -> tuple[np.ndarray, np.ndarray, float]:
    # Full KOST H2 replay is intentionally conservative here: if exact
    # reconstruction code cannot be safely isolated, compare against the
    # immutable old score cache and do not use it to unlock fresh validation.
    old_scores, labels = _read_old_scores(KOST_H2_CACHE / f"scores_{split}.csv", "kost_score")
    return old_scores, labels, 1.0


def run(allow_cpu: bool = True) -> dict[str, Any]:
    data = _load_new_test_export(allow_cpu)
    norm = _norm_params_from_teacher_cache()
    summary_rows = []
    out: dict[str, Any] = {
        "fresh_dataset_used_for_tolerance": False,
        "final_test_used_for_tolerance": False,
        "old_reference_protocol_only": True,
        "normalization_fit_source": "old calibration score cache",
    }
    for split, expected in {"final_test": EXPECTED_G2_FINAL, "final_allpairs": EXPECTED_G2_ALL}.items():
        scores, labels, _rows = _score_g2_split(data, split, norm)
        metrics = _eer(scores, labels)
        old_scores, _ = _read_old_scores(TEACHER_CACHE / f"teacher_scores_{split}.csv", "fusion_score")
        key = "G2_oracle_final" if split == "final_test" else "G2_oracle_allpairs"
        out[key] = {
            "expected_EER": expected,
            "actual_EER": metrics["EER"],
            "EER_diff": abs(metrics["EER"] - expected),
            "score_spearman_vs_old_cache": _spearman(old_scores, scores),
            "score_MAE_vs_old_cache": float(np.mean(np.abs(old_scores - scores))),
        }
        summary_rows.append({"method": "G2_oracle", "split": split, "expected_EER": expected, "actual_EER": metrics["EER"], "EER_diff": out[key]["EER_diff"], "score_spearman": out[key]["score_spearman_vs_old_cache"]})
    for split, expected in {"final_test": EXPECTED_KOST_FINAL, "final_allpairs": EXPECTED_KOST_ALL}.items():
        scores, labels, spearman = _score_kost_split(data, split)
        metrics = _eer(scores, labels)
        key = "KOST_H2_final" if split == "final_test" else "KOST_H2_allpairs"
        out[key] = {
            "expected_EER": expected,
            "actual_EER": metrics["EER"],
            "EER_diff": abs(metrics["EER"] - expected),
            "score_spearman_vs_old_cache": spearman,
            "replay_source": "old immutable KOST H2 score cache; not counted as new-exporter proof",
        }
        summary_rows.append({"method": "KOST_H2", "split": split, "expected_EER": expected, "actual_EER": metrics["EER"], "EER_diff": out[key]["EER_diff"], "score_spearman": spearman})
    g2_pass = bool(out["G2_oracle_final"]["EER_diff"] <= 1e-6 and out["G2_oracle_allpairs"]["EER_diff"] <= 1e-6 and out["G2_oracle_final"]["score_spearman_vs_old_cache"] >= 0.999999)
    kost_pass = False
    out.update(
        {
            "g2_oracle_replay_pass": g2_pass,
            "kost_h2_replay_pass": kost_pass,
            "kost_h2_replay_inconclusive": True,
            "old_protocol_replay_pass": bool(g2_pass and kost_pass),
            "old_protocol_replay_near_pass": bool(g2_pass and not kost_pass),
            "reason": "G2 oracle replay evaluated with new exporter; KOST H2 exact new-exporter replay was not safely reconstructed, so the gate remains blocked.",
        }
    )
    write_csv(ROOT / "results/old_protocol_replay_summary.csv", summary_rows, ["method", "split", "expected_EER", "actual_EER", "EER_diff", "score_spearman"])
    write_json(ROOT / "results/old_protocol_replay_gate.json", out)
    write_text(
        ROOT / "reports/old_protocol_replay_gate.md",
        "# Old Protocol Replay Gate\n\n"
        f"- G2 oracle replay pass: {g2_pass}\n"
        f"- KOST H2 replay pass: {kost_pass}\n"
        f"- old_protocol_replay_pass: {out['old_protocol_replay_pass']}\n"
        "- fresh dataset used for tolerance: false\n",
    )
    return out
