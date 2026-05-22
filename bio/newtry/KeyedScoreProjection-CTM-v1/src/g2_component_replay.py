from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import (
    ALPHA_SOFT,
    ALPHA_TERNARY,
    BETA_SOFT,
    BIO_ROOT,
    CACHE_DIR,
    EXPECTED_G2_ALLPAIRS_EER,
    EXPECTED_G2_FINAL_EER,
    RESULTS_DIR,
    SELECTED_G,
    TAU_TERNARY,
    write_csv,
    write_json,
)


G2_TRAIN_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"
G2_TEST_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"
PAIR_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"
SOURCE_CACHE = BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache"
NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"
DISTANCE_METRICS = BIO_ROOT / "NoBinarization-Diagnostic-v1/src/distance_metrics.py"
SPLITS = ("calibration", "validation", "final_test", "final_allpairs")


def load_distance_metrics() -> Any:
    spec = importlib.util.spec_from_file_location("ksp_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ksp_distance_metrics"] = module
    spec.loader.exec_module(module)
    return module


def load_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"], dtype=np.float32)
    return {
        "z": z,
        "user_ids": np.asarray(data["user_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str) if "image_paths" in data.files else np.asarray([f"idx_{i}" for i in range(z.shape[0])]),
        "impression_ids": np.asarray(data["impression_ids"], dtype=np.int64) if "impression_ids" in data.files else np.arange(z.shape[0], dtype=np.int64),
    }


def selected_indices(user_ids: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    dm = load_distance_metrics()
    config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
    selected, info = dm.selected_indices_by_user(user_ids.astype(str), config, 1024)
    return {str(k): np.asarray(v, dtype=np.int64) for k, v in selected.items()}, info


def read_pair_table(split: str) -> dict[str, Any]:
    if split == "final_allpairs":
        test = load_npz(G2_TEST_NPZ)
        dm = load_distance_metrics()
        left, right, labels = dm.all_pairs(test["user_ids"])
        return {
            "left": left,
            "right": right,
            "labels": labels,
            "pair_ids": [f"final_allpairs_{i:08d}" for i in range(int(left.size))],
            "left_path": test["image_paths"][left].astype(str).tolist(),
            "right_path": test["image_paths"][right].astype(str).tolist(),
            "left_finger": test["user_ids"][left].astype(str).tolist(),
            "right_finger": test["user_ids"][right].astype(str).tolist(),
        }
    path = PAIR_ROOT / f"pairs_{split}.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline="")))
    return {
        "left": np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        "right": np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        "labels": np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        "pair_ids": [row["pair_id"] for row in rows],
        "left_path": [row["left_path"] for row in rows],
        "right_path": [row["right_path"] for row in rows],
        "left_finger": [row["left_finger_id"] for row in rows],
        "right_finger": [row["right_finger_id"] for row in rows],
    }


def roc_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.size == 0 or np.unique(labels).size < 2:
        return {"EER": None, "AUC": None, "threshold": None, "FAR_at_EER": None, "FRR_at_EER": None}
    fpr, tpr, thresholds = roc_curve(labels, -scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"EER": float(fpr[idx]), "AUC": float(auc(fpr, tpr)), "threshold": float(-thresholds[idx]), "FAR_at_EER": float(fpr[idx]), "FRR_at_EER": float(fnr[idx])}


def robust_fit(values: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.median(arr)), max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8)


def robust_apply(values: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    loc, scale = params
    return ((np.asarray(values, dtype=np.float64) - loc) / scale).astype(np.float32)


def compute_raw_components(split: str) -> dict[str, Any]:
    source = load_npz(G2_TEST_NPZ if split in {"final_test", "final_allpairs"} else G2_TRAIN_NPZ)
    selected, _ = selected_indices(source["user_ids"])
    pairs = read_pair_table(split)
    dm = load_distance_metrics()
    soft_spec = {"representation_type": "soft_tanh_beta", "beta": BETA_SOFT, "selected_dims_used": True, "effective_dim": SELECTED_G}
    tern_spec = {"representation_type": "ternary_code", "tau": TAU_TERNARY, "selected_dims_used": True, "effective_dim": SELECTED_G}
    soft_raw, _ = dm.compute_distance(source["z"], source["user_ids"], pairs["left"], pairs["right"], soft_spec, selected_by_user=selected)
    ternary_raw, _ = dm.compute_distance(source["z"], source["user_ids"], pairs["left"], pairs["right"], tern_spec, selected_by_user=selected)
    return {**pairs, "soft_raw": soft_raw.astype(np.float32), "ternary_raw": ternary_raw.astype(np.float32)}


def write_component_table(split: str, scored: dict[str, Any], norm_params: dict[str, tuple[float, float]]) -> Path:
    soft = robust_apply(scored["soft_raw"], norm_params["soft"])
    ternary = robust_apply(scored["ternary_raw"], norm_params["ternary"])
    fusion = (ALPHA_SOFT * soft + ALPHA_TERNARY * ternary).astype(np.float32)
    rows: list[dict[str, Any]] = []
    for idx in range(int(fusion.size)):
        rows.append(
            {
                "pair_id": scored["pair_ids"][idx],
                "split": split,
                "enroll_id": scored["left_path"][idx],
                "probe_id": scored["right_path"][idx],
                "finger_id_enroll": scored["left_finger"][idx],
                "finger_id_probe": scored["right_finger"][idx],
                "label": int(scored["labels"][idx]),
                "g2_soft_b10_sel": float(soft[idx]),
                "g2_ternary_t02_sel": float(ternary[idx]),
                "fusion_score": float(fusion[idx]),
                "g2_soft_b10_sel_raw": float(scored["soft_raw"][idx]),
                "g2_ternary_t02_sel_raw": float(scored["ternary_raw"][idx]),
            }
        )
    path = CACHE_DIR / f"g2_components_{split}.csv"
    write_csv(path, rows)
    return path


def read_score_table(path: Path, score_col: str = "fusion_score") -> tuple[np.ndarray, np.ndarray]:
    scores: list[float] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scores.append(float(row[score_col]))
            labels.append(int(row["label"]))
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def copy_oracle_cache(force: bool = False) -> None:
    for split in SPLITS:
        src = SOURCE_CACHE / f"teacher_scores_{split}.csv"
        dst = CACHE_DIR / f"oracle_scores_{split}.csv"
        if src.exists() and (force or not dst.exists()):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)


def compare_to_cache(split: str, path: Path) -> dict[str, Any]:
    ref = SOURCE_CACHE / f"teacher_scores_{split}.csv"
    if not ref.exists():
        return {"split": split, "reference_found": False}
    ours_soft: list[float] = []
    ours_tern: list[float] = []
    ours_fusion: list[float] = []
    ref_soft: list[float] = []
    ref_tern: list[float] = []
    ref_fusion: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as a, ref.open("r", encoding="utf-8", newline="") as b:
        for row_a, row_b in zip(csv.DictReader(a), csv.DictReader(b)):
            ours_soft.append(float(row_a["g2_soft_b10_sel_raw"]))
            ours_tern.append(float(row_a["g2_ternary_t02_sel_raw"]))
            ours_fusion.append(float(row_a["fusion_score"]))
            ref_soft.append(float(row_b["g2_soft_b10_sel_raw"]))
            ref_tern.append(float(row_b["g2_ternary_t02_sel_raw"]))
            ref_fusion.append(float(row_b["fusion_score"]))
    return {
        "split": split,
        "reference_found": True,
        "soft_raw_mae": float(np.mean(np.abs(np.asarray(ours_soft) - np.asarray(ref_soft)))),
        "ternary_raw_mae": float(np.mean(np.abs(np.asarray(ours_tern) - np.asarray(ref_tern)))),
        "fusion_mae": float(np.mean(np.abs(np.asarray(ours_fusion) - np.asarray(ref_fusion)))),
    }


def run_component_replay(force_rebuild: bool = False) -> dict[str, Any]:
    copy_oracle_cache(force=force_rebuild)
    cache_paths: dict[str, str] = {}
    if force_rebuild or not (CACHE_DIR / "g2_components_calibration.csv").exists():
        cal_raw = compute_raw_components("calibration")
        norm_params = {"soft": robust_fit(cal_raw["soft_raw"]), "ternary": robust_fit(cal_raw["ternary_raw"])}
        raw_by_split = {"calibration": cal_raw}
        for split in ("validation", "final_test", "final_allpairs"):
            raw_by_split[split] = compute_raw_components(split)
        for split, scored in raw_by_split.items():
            cache_paths[split] = str(write_component_table(split, scored, norm_params))
    else:
        for split in SPLITS:
            cache_paths[split] = str(CACHE_DIR / f"g2_components_{split}.csv")
        cal = read_score_table(CACHE_DIR / "g2_components_calibration.csv")
        norm_params = {"soft": [None, None], "ternary": [None, None], "loaded_from_cache": True}

    split_metrics: dict[str, Any] = {}
    comparisons: list[dict[str, Any]] = []
    for split in SPLITS:
        path = CACHE_DIR / f"g2_components_{split}.csv"
        if not path.exists():
            continue
        scores, labels = read_score_table(path)
        split_metrics[split] = {**roc_metrics(scores, labels), "num_pairs": int(scores.size), "path": str(path)}
        comparisons.append(compare_to_cache(split, path))
    final_actual = split_metrics.get("final_test", {}).get("EER")
    all_actual = split_metrics.get("final_allpairs", {}).get("EER")
    final_diff = abs(float(final_actual) - EXPECTED_G2_FINAL_EER) if final_actual is not None else None
    all_diff = abs(float(all_actual) - EXPECTED_G2_ALLPAIRS_EER) if all_actual is not None else None
    max_component_mae = max(
        [
            float(max(row.get("soft_raw_mae", 0.0), row.get("ternary_raw_mae", 0.0)))
            for row in comparisons
            if row.get("reference_found")
        ]
        or [None]
    )
    payload = {
        "oracle_formula": "0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel",
        "raw_component_formula": {
            "u_i": "tanh(10*z_i)",
            "soft": "mean((1-u_e*u_p)/2) over Final-D4 selected dims",
            "ternary": "mismatch_rate(sign(z)*I(abs(z)>=0.02)) over shared active selected dims",
        },
        "embedding_source": str(G2_TRAIN_NPZ),
        "normalization": "robust median/IQR fitted on calibration only, matching G2 teacher",
        "norm_params": norm_params,
        "splits": split_metrics,
        "cache_paths": cache_paths,
        "cache_comparison": comparisons,
        "component_score_mae_max": max_component_mae,
        "final_eer_expected": EXPECTED_G2_FINAL_EER,
        "final_eer_actual": final_actual,
        "final_eer_diff": final_diff,
        "allpairs_eer_expected": EXPECTED_G2_ALLPAIRS_EER,
        "allpairs_eer_actual": all_actual,
        "allpairs_eer_diff": all_diff,
        "component_replay_pass": bool(final_diff is not None and final_diff <= 1e-6 and (all_diff is None or all_diff <= 1e-6) and (max_component_mae is None or max_component_mae <= 1e-8)),
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "g2_component_replay_report.json", payload)
    return payload

