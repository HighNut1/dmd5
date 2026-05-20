from __future__ import annotations

import csv
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
CW_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1"
RESULTS_DIR = SCHEME_ROOT / "results"

if str(NOBIN_ROOT) not in sys.path:
    sys.path.insert(0, str(NOBIN_ROOT))

from src.distance_metrics import (  # noqa: E402
    all_pairs,
    compute_distance,
    roc_metrics_from_distances,
    selected_indices_by_user,
)


CONFIG = json.loads((NOBIN_ROOT / "configs/no_binarization_default.json").read_text(encoding="utf-8"))
SOURCE_ID = "OFGv1_G2_multichannel_epoch001"
G2_TRAIN_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"
G2_TEST_NPZ = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"

COMPONENT_SPECS = [
    ("g2_w05_full", {"representation_type": "confidence_weighted_hamming", "w_max": 0.5, "selected_dims_used": False, "effective_dim": 1024}),
    ("g2_w05_sel", {"representation_type": "confidence_weighted_hamming", "w_max": 0.5, "selected_dims_used": True, "effective_dim": 768}),
    ("g2_w1_sel", {"representation_type": "confidence_weighted_hamming", "w_max": 1.0, "selected_dims_used": True, "effective_dim": 768}),
    ("g2_w2_sel", {"representation_type": "confidence_weighted_hamming", "w_max": 2.0, "selected_dims_used": True, "effective_dim": 768}),
    ("g2_soft_b10_sel", {"representation_type": "soft_tanh_beta", "beta": 10.0, "selected_dims_used": True, "effective_dim": 768}),
    ("g2_ternary_t02_sel", {"representation_type": "ternary_code", "tau": 0.02, "selected_dims_used": True, "effective_dim": 768}),
]


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def load_split(npz_path: Path) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    z = None
    for key in ("prebinary_z", "embeddings", "z_prebinary", "raw_embeddings"):
        if key in data.files:
            z = np.asarray(data[key], dtype=np.float32)
            break
    if z is None:
        raise RuntimeError(f"no embedding field in {npz_path}")
    users = np.asarray(data["user_ids"]).astype(str)
    impressions = np.asarray(data["impression_ids"], dtype=np.int64) if "impression_ids" in data.files else np.arange(len(users), dtype=np.int64)
    return {"z": z, "user_ids": users, "impression_ids": impressions, "path": str(npz_path)}


def read_pairs(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    path = CW_ROOT / "cache" / f"pairs_{split}.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        [str(row["pair_id"]) for row in rows],
    )


def normalize_fit(values: np.ndarray, mode: str) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "raw":
        return 0.0, 1.0
    if mode == "zscore":
        return float(np.mean(arr)), max(float(np.std(arr)), 1e-8)
    if mode == "robust":
        return float(np.median(arr)), max(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 1e-8)
    raise ValueError(mode)


def normalize_apply(values: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    loc, scale = params
    return ((np.asarray(values, dtype=np.float64) - float(loc)) / float(scale)).astype(np.float32)


def separation(distances: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = distances[labels == 1]
    impostor = distances[labels == 0]
    return {
        "margin_p1_p99": float(np.percentile(impostor, 1) - np.percentile(genuine, 99)),
        "margin_p5_p95": float(np.percentile(impostor, 5) - np.percentile(genuine, 95)),
        "gap_mean": float(np.mean(impostor) - np.mean(genuine)),
        "genuine_p99": float(np.percentile(genuine, 99)),
        "impostor_p1": float(np.percentile(impostor, 1)),
    }


def threshold_eval(distances: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = np.asarray(distances, dtype=np.float32) <= float(threshold)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(pred & impostor))
    fr = int(np.sum((~pred) & genuine))
    return {
        "FAR_at_threshold": float(fa / max(1, int(np.sum(impostor)))),
        "FRR_at_threshold": float(fr / max(1, int(np.sum(genuine)))),
        "FA_count": fa,
        "FR_count": fr,
    }


def eval_record(name: str, distances: np.ndarray, labels: np.ndarray, split: str) -> dict[str, Any]:
    roc = roc_metrics_from_distances(distances, labels)
    sep = separation(distances, labels)
    return {
        "candidate": name,
        "split": split,
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "FAR_at_EER": roc["FAR_at_EER"],
        "FRR_at_EER": roc["FRR_at_EER"],
        **sep,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split(G2_TRAIN_NPZ)
    test = load_split(G2_TEST_NPZ)
    selected_train, selected_info_train = selected_indices_by_user(train["user_ids"], CONFIG, int(train["z"].shape[1]))
    selected_test, selected_info_test = selected_indices_by_user(test["user_ids"], CONFIG, int(test["z"].shape[1]))

    pair_tables = {
        "calibration": read_pairs("calibration"),
        "validation": read_pairs("validation"),
        "final_test": read_pairs("final_test"),
    }
    all_left, all_right, all_y = all_pairs(test["user_ids"])

    component_dist: dict[str, dict[str, np.ndarray]] = {}
    component_rows: list[dict[str, Any]] = []
    for name, spec in COMPONENT_SPECS:
        component_dist[name] = {}
        for split, (left, right, labels, _pair_ids) in pair_tables.items():
            source = test if split == "final_test" else train
            selected = selected_test if split == "final_test" and spec.get("selected_dims_used") else selected_train if spec.get("selected_dims_used") else None
            distances, _effective = compute_distance(source["z"], source["user_ids"], left, right, spec, selected_by_user=selected)
            component_dist[name][split] = distances.astype(np.float32)
            component_rows.append({**eval_record(name, distances, labels, split), "kind": "component", "normalization": "raw"})
        selected = selected_test if spec.get("selected_dims_used") else None
        all_dist, _effective = compute_distance(test["z"], test["user_ids"], all_left, all_right, spec, selected_by_user=selected)
        component_dist[name]["final_allpairs"] = all_dist.astype(np.float32)
        all_metrics = roc_metrics_from_distances(all_dist, all_y)
        component_rows.append(
            {
                "candidate": name,
                "split": "final_allpairs",
                "kind": "component",
                "normalization": "raw",
                "EER": all_metrics["EER"],
                "AUC": all_metrics["AUC"],
                **separation(all_dist, all_y),
            }
        )
        print(f"[component] {name}", flush=True)

    candidates: list[dict[str, Any]] = []
    distance_cache: dict[str, dict[str, np.ndarray]] = {}
    for name in component_dist:
        distance_cache[name] = component_dist[name]
        rec = {
            "candidate": name,
            "kind": "component",
            "normalization": "raw",
            "component_a": name,
            "component_b": "",
            "alpha": 1.0,
            "calibration": eval_record(name, component_dist[name]["calibration"], pair_tables["calibration"][2], "calibration"),
            "validation": eval_record(name, component_dist[name]["validation"], pair_tables["validation"][2], "validation"),
        }
        candidates.append(rec)

    alpha_grid = [round(step * 0.05, 2) for step in range(21)]
    for left_name, right_name in combinations(component_dist.keys(), 2):
        for norm_mode in ("raw", "zscore", "robust"):
            left_fit = normalize_fit(component_dist[left_name]["calibration"], norm_mode)
            right_fit = normalize_fit(component_dist[right_name]["calibration"], norm_mode)
            for alpha in alpha_grid:
                candidate = f"{alpha:.2f}*{left_name}+{1.0 - alpha:.2f}*{right_name}"
                fused_by_split: dict[str, np.ndarray] = {}
                for split in ("calibration", "validation", "final_test", "final_allpairs"):
                    left_values = normalize_apply(component_dist[left_name][split], left_fit)
                    right_values = normalize_apply(component_dist[right_name][split], right_fit)
                    fused_by_split[split] = (float(alpha) * left_values + (1.0 - float(alpha)) * right_values).astype(np.float32)
                distance_cache[candidate] = fused_by_split
                candidates.append(
                    {
                        "candidate": candidate,
                        "kind": "fusion",
                        "normalization": norm_mode,
                        "component_a": left_name,
                        "component_b": right_name,
                        "alpha": float(alpha),
                        "calibration": eval_record(candidate, fused_by_split["calibration"], pair_tables["calibration"][2], "calibration"),
                        "validation": eval_record(candidate, fused_by_split["validation"], pair_tables["validation"][2], "validation"),
                    }
                )
        print(f"[fusion] {left_name} x {right_name}", flush=True)

    grid_rows: list[dict[str, Any]] = []
    for item in candidates:
        cal = item["calibration"]
        val = item["validation"]
        grid_rows.append(
            {
                "candidate": item["candidate"],
                "kind": item["kind"],
                "normalization": item["normalization"],
                "component_a": item["component_a"],
                "component_b": item["component_b"],
                "alpha": item["alpha"],
                "calibration_eer": cal["EER"],
                "calibration_auc": cal["AUC"],
                "calibration_threshold": cal["threshold"],
                "calibration_margin_p1_p99": cal["margin_p1_p99"],
                "validation_eer": val["EER"],
                "validation_auc": val["AUC"],
                "validation_margin_p1_p99": val["margin_p1_p99"],
                "validation_margin_p5_p95": val["margin_p5_p95"],
                "validation_gap_mean": val["gap_mean"],
            }
        )
    write_csv(RESULTS_DIR / "calibrated_fusion_grid.csv", sorted(grid_rows, key=lambda row: (float(row["validation_eer"]), -float(row["validation_margin_p1_p99"]))))
    write_csv(RESULTS_DIR / "component_eval.csv", component_rows)

    def selection_key(item: dict[str, Any]) -> tuple[float, float, float, int]:
        val = item["validation"]
        return (
            float(val["EER"]),
            -float(val["margin_p1_p99"]),
            -float(val["gap_mean"]),
            0 if item["kind"] == "component" else 1,
        )

    selected = min(candidates, key=selection_key)
    selected_name = str(selected["candidate"])
    selected_dist = distance_cache[selected_name]
    cal_labels = pair_tables["calibration"][2]
    val_labels = pair_tables["validation"][2]
    final_labels = pair_tables["final_test"][2]
    all_labels = all_y
    cal_metrics = eval_record(selected_name, selected_dist["calibration"], cal_labels, "calibration")
    val_metrics = eval_record(selected_name, selected_dist["validation"], val_labels, "validation")
    final_metrics = eval_record(selected_name, selected_dist["final_test"], final_labels, "final_test")
    all_metrics = eval_record(selected_name, selected_dist["final_allpairs"], all_labels, "final_allpairs")
    threshold = float(cal_metrics["threshold"])
    final_at_threshold = threshold_eval(selected_dist["final_test"], final_labels, threshold)
    val_at_threshold = threshold_eval(selected_dist["validation"], val_labels, threshold)
    report = {
        "actually_trained": False,
        "source_id": SOURCE_ID,
        "candidate_pool": "OFG_G2_only_score_views_and_pairwise_fusions",
        "selection_rule": "min_validation_eer_then_max_validation_margin_p1_p99_then_max_validation_gap",
        "selected_before_final_test": True,
        "final_test_used_for_config_selection": False,
        "selected_candidate": {
            "candidate": selected_name,
            "kind": selected["kind"],
            "normalization": selected["normalization"],
            "component_a": selected["component_a"],
            "component_b": selected["component_b"],
            "alpha": selected["alpha"],
            "calibration_threshold": threshold,
        },
        "calibration": cal_metrics,
        "validation": val_metrics,
        "validation_at_calibration_threshold": val_at_threshold,
        "final_test": final_metrics,
        "final_test_at_calibration_threshold": final_at_threshold,
        "final_allpairs": all_metrics,
        "sub7_final_eer": bool(float(final_metrics["EER"]) < 0.07),
        "deploy_candidate": False,
        "deploy_blocker": "score-level fusion has no hard-binary security/revocation proof and uses OFG G2 multi-view scores rather than a single deployable HashNet checkpoint",
        "artifacts": {
            "grid": str(RESULTS_DIR / "calibrated_fusion_grid.csv"),
            "component_eval": str(RESULTS_DIR / "component_eval.csv"),
            "selected_config": str(RESULTS_DIR / "selected_frozen_config.json"),
            "decision_report": str(RESULTS_DIR / "ofg_g2_score_fusion_calibrated_report.json"),
        },
        "selected_info_train": selected_info_train,
        "selected_info_test": selected_info_test,
    }
    write_json(RESULTS_DIR / "selected_frozen_config.json", report["selected_candidate"])
    write_json(RESULTS_DIR / "ofg_g2_score_fusion_calibrated_report.json", report)
    write_csv(
        RESULTS_DIR / "final_test_eval.csv",
        [
            {
                "selected_candidate": selected_name,
                "final_test_eer": final_metrics["EER"],
                "final_test_auc": final_metrics["AUC"],
                "final_allpairs_eer": all_metrics["EER"],
                "final_allpairs_auc": all_metrics["AUC"],
                "calibration_threshold": threshold,
                **final_at_threshold,
                "sub7_final_eer": report["sub7_final_eer"],
                "deploy_candidate": report["deploy_candidate"],
            }
        ],
    )
    print(json.dumps(json_safe(report["selected_candidate"]), ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(json_safe(report["final_test"]), ensure_ascii=False, indent=2), flush=True)
    print(json.dumps({"sub7_final_eer": report["sub7_final_eer"], "deploy_candidate": report["deploy_candidate"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
