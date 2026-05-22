from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEME_ROOT = Path(__file__).resolve().parent
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
OFG_SCHEME_ROOT = NEWTRY_ROOT / "OFGG2ScoreFusionCalibrated-v1"
OFG_SCRIPT = OFG_SCHEME_ROOT / "run_ofg_g2_score_fusion_calibrated_v1.py"
RW_CACHE = BIO_ROOT / "ReliabilityWeighted-CTM-v2/cache"
CW_CACHE = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"
RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"

FIXED_CANDIDATE = "0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel"
ALPHA = 0.05
NORMALIZATION = "robust"
HARD_TOP = 20
SEED = 20260521


def _load_ofg_module() -> Any:
    spec = importlib.util.spec_from_file_location("ofg_g2_score_fusion_calibrated_v1", OFG_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {OFG_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ofg = _load_ofg_module()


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


def read_pairs(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        "pair_id": [str(row["pair_id"]) for row in rows],
        "left": np.asarray([int(row["left_index"]) for row in rows], dtype=np.int64),
        "right": np.asarray([int(row["right_index"]) for row in rows], dtype=np.int64),
        "label": np.asarray([int(row["label"]) for row in rows], dtype=np.int8),
        "left_finger_id": [str(row.get("left_finger_id", "")) for row in rows],
        "right_finger_id": [str(row.get("right_finger_id", "")) for row in rows],
        "path": str(path),
    }


def threshold_eval(distances: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = np.asarray(distances, dtype=np.float32) <= float(threshold)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = labels == 1
    impostor = labels == 0
    fa = int(np.sum(pred & impostor))
    fr = int(np.sum((~pred) & genuine))
    n_genuine = int(np.sum(genuine))
    n_impostor = int(np.sum(impostor))
    far = float(fa / max(1, n_impostor))
    frr = float(fr / max(1, n_genuine))
    return {
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced_error_at_threshold": float(0.5 * (far + frr)),
        "FAR_FRR_abs_gap": float(abs(far - frr)),
        "FA_count": fa,
        "FR_count": fr,
        "num_genuine": n_genuine,
        "num_impostor": n_impostor,
    }


def split_metrics(name: str, distances: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    roc = ofg.roc_metrics_from_distances(distances, labels)
    sep = ofg.separation(distances, labels)
    return {
        "split": name,
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "FAR_at_EER": roc["FAR_at_EER"],
        "FRR_at_EER": roc["FRR_at_EER"],
        **sep,
        "num_pairs": int(len(labels)),
        "num_genuine": int(np.sum(np.asarray(labels) == 1)),
        "num_impostor": int(np.sum(np.asarray(labels) == 0)),
    }


def compute_component(source: dict[str, Any], selected: dict[str, Any] | None, pairs: dict[str, Any], component: str) -> np.ndarray:
    specs = {
        "g2_soft_b10_sel": {
            "representation_type": "soft_tanh_beta",
            "beta": 10.0,
            "selected_dims_used": True,
            "effective_dim": 768,
        },
        "g2_ternary_t02_sel": {
            "representation_type": "ternary_code",
            "tau": 0.02,
            "selected_dims_used": True,
            "effective_dim": 768,
        },
    }
    distances, _effective = ofg.compute_distance(
        source["z"],
        source["user_ids"],
        pairs["left"],
        pairs["right"],
        specs[component],
        selected_by_user=selected,
    )
    return distances.astype(np.float32)


def stratified_pair_folds(labels: np.ndarray, folds: int = 5) -> list[np.ndarray]:
    rng = np.random.default_rng(SEED)
    labels = np.asarray(labels, dtype=np.int8)
    fold_indices = [[] for _ in range(folds)]
    for label in (0, 1):
        idx = np.where(labels == label)[0]
        rng.shuffle(idx)
        for fold_idx, part in enumerate(np.array_split(idx, folds)):
            fold_indices[fold_idx].extend(int(x) for x in part)
    return [np.asarray(sorted(part), dtype=np.int64) for part in fold_indices]


def nested_threshold_diagnostic(dev_distances: np.ndarray, dev_labels: np.ndarray, folds: int = 5) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fold_rows: list[dict[str, Any]] = []
    thresholds: list[float] = []
    outer_balanced: list[float] = []
    outer_far: list[float] = []
    outer_frr: list[float] = []
    all_idx = np.arange(len(dev_labels), dtype=np.int64)
    for fold_idx, outer_idx in enumerate(stratified_pair_folds(dev_labels, folds)):
        inner_mask = np.ones(len(dev_labels), dtype=bool)
        inner_mask[outer_idx] = False
        inner_idx = all_idx[inner_mask]
        inner_metrics = split_metrics(f"nested_inner_fold{fold_idx}", dev_distances[inner_idx], dev_labels[inner_idx])
        threshold = float(inner_metrics["threshold"])
        outer_eval = threshold_eval(dev_distances[outer_idx], dev_labels[outer_idx], threshold)
        thresholds.append(threshold)
        outer_balanced.append(float(outer_eval["balanced_error_at_threshold"]))
        outer_far.append(float(outer_eval["FAR_at_threshold"]))
        outer_frr.append(float(outer_eval["FRR_at_threshold"]))
        fold_rows.append(
            {
                "fold": fold_idx,
                "inner_threshold": threshold,
                "inner_eer": inner_metrics["EER"],
                "outer_FAR_at_inner_threshold": outer_eval["FAR_at_threshold"],
                "outer_FRR_at_inner_threshold": outer_eval["FRR_at_threshold"],
                "outer_balanced_error_at_inner_threshold": outer_eval["balanced_error_at_threshold"],
                "outer_FA_count": outer_eval["FA_count"],
                "outer_FR_count": outer_eval["FR_count"],
                "outer_num_genuine": outer_eval["num_genuine"],
                "outer_num_impostor": outer_eval["num_impostor"],
                "diagnostic_only": True,
                "final_test_used": False,
            }
        )
    summary = {
        "mode": "development_pair_level_stratified_threshold_transfer",
        "folds": folds,
        "threshold_mean": float(np.mean(thresholds)),
        "threshold_std": float(np.std(thresholds)),
        "outer_balanced_error_mean": float(np.mean(outer_balanced)),
        "outer_balanced_error_std": float(np.std(outer_balanced)),
        "outer_far_mean": float(np.mean(outer_far)),
        "outer_frr_mean": float(np.mean(outer_frr)),
        "diagnostic_only": True,
        "final_test_used": False,
    }
    return fold_rows, summary


def make_report_md(report: dict[str, Any]) -> str:
    primary = report["final_at_frozen_thresholds"][0]
    best_allowed = min(report["final_at_frozen_thresholds"], key=lambda row: row["balanced_error_at_threshold"])
    return "\n".join(
        [
            "# ThresholdTransfer-v1 Report",
            "",
            "## Fixed System",
            "",
            f"- Candidate: `{FIXED_CANDIDATE}`",
            f"- Normalization: `{NORMALIZATION}` fit on calibration only",
            "- Fusion weights changed: `False`",
            "- Final test used for threshold selection: `False`",
            "",
            "## Final Optimal Reference",
            "",
            f"- Final optimal EER: `{report['splits']['final_test']['EER']}`",
            f"- Final optimal threshold: `{report['splits']['final_test']['threshold']}`",
            f"- Final allpairs EER: `{report['splits']['final_allpairs']['EER']}`",
            "",
            "## Primary Frozen Threshold",
            "",
            f"- Source: `{primary['threshold_source']}`",
            f"- Threshold: `{primary['threshold']}`",
            f"- Final FAR: `{primary['FAR_at_threshold']}`",
            f"- Final FRR: `{primary['FRR_at_threshold']}`",
            f"- Final balanced error: `{primary['balanced_error_at_threshold']}`",
            f"- Threshold gap vs final optimal: `{primary['threshold_gap_vs_final_optimal']}`",
            "",
            "## Best Allowed Frozen Threshold Diagnostic",
            "",
            f"- Source: `{best_allowed['threshold_source']}`",
            f"- Threshold: `{best_allowed['threshold']}`",
            f"- Final FAR: `{best_allowed['FAR_at_threshold']}`",
            f"- Final FRR: `{best_allowed['FRR_at_threshold']}`",
            f"- Final balanced error: `{best_allowed['balanced_error_at_threshold']}`",
            "",
            "## Decision",
            "",
            f"- Threshold transfer pass: `{report['threshold_transfer_pass']}`",
            f"- Reason: {report['decision_reason']}",
            "",
            "## Next",
            "",
            "- Do not claim deploy-ready System-A yet.",
            "- If continuing, run `ScoreSystemSecurity-v1` as a risk audit, but the current frozen-threshold result already shows the operating point is not stable.",
            "",
        ]
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train = ofg.load_split(ofg.G2_TRAIN_NPZ)
    test = ofg.load_split(ofg.G2_TEST_NPZ)
    selected_train, selected_info_train = ofg.selected_indices_by_user(train["user_ids"], ofg.CONFIG, int(train["z"].shape[1]))
    selected_test, selected_info_test = ofg.selected_indices_by_user(test["user_ids"], ofg.CONFIG, int(test["z"].shape[1]))

    pair_tables = {
        "calibration_random": read_pairs(CW_CACHE / "pairs_calibration.csv"),
        "validation_random": read_pairs(CW_CACHE / "pairs_validation.csv"),
        "calibration_hard_top20": read_pairs(RW_CACHE / f"pairs_calibration_hard_top{HARD_TOP}.csv"),
        "validation_hard_top20": read_pairs(RW_CACHE / f"pairs_validation_hard_top{HARD_TOP}.csv"),
        "final_test": read_pairs(CW_CACHE / "pairs_final_test.csv"),
    }
    all_left, all_right, all_labels = ofg.all_pairs(test["user_ids"])
    pair_tables["final_allpairs"] = {
        "pair_id": [f"final_allpairs_{i:08d}" for i in range(len(all_labels))],
        "left": all_left,
        "right": all_right,
        "label": all_labels,
        "left_finger_id": [],
        "right_finger_id": [],
        "path": "generated_all_pairs",
    }

    raw_components: dict[str, dict[str, np.ndarray]] = {"g2_soft_b10_sel": {}, "g2_ternary_t02_sel": {}}
    for split, pairs in pair_tables.items():
        source = test if split.startswith("final") else train
        selected = selected_test if split.startswith("final") else selected_train
        for component in raw_components:
            raw_components[component][split] = compute_component(source, selected, pairs, component)

    soft_fit = ofg.normalize_fit(raw_components["g2_soft_b10_sel"]["calibration_random"], NORMALIZATION)
    ternary_fit = ofg.normalize_fit(raw_components["g2_ternary_t02_sel"]["calibration_random"], NORMALIZATION)

    fused: dict[str, np.ndarray] = {}
    for split in pair_tables:
        soft = ofg.normalize_apply(raw_components["g2_soft_b10_sel"][split], soft_fit)
        ternary = ofg.normalize_apply(raw_components["g2_ternary_t02_sel"][split], ternary_fit)
        fused[split] = (ALPHA * soft + (1.0 - ALPHA) * ternary).astype(np.float32)

    split_report = {
        split: split_metrics(split, fused[split], pair_tables[split]["label"])
        for split in pair_tables
    }

    dev_distances = np.concatenate([fused["calibration_random"], fused["validation_random"]])
    dev_labels = np.concatenate([pair_tables["calibration_random"]["label"], pair_tables["validation_random"]["label"]])
    dev_metrics = split_metrics("development_union_random", dev_distances, dev_labels)
    split_report["development_union_random"] = dev_metrics

    nested_rows, nested_summary = nested_threshold_diagnostic(dev_distances, dev_labels)
    write_csv(RESULTS_DIR / "nested_pair_thresholds.csv", nested_rows)

    threshold_candidates = [
        {
            "threshold_source": "calibration_random",
            "threshold": split_report["calibration_random"]["threshold"],
            "source_eer": split_report["calibration_random"]["EER"],
            "source_auc": split_report["calibration_random"]["AUC"],
            "primary_frozen_threshold": True,
        },
        {
            "threshold_source": "validation_random",
            "threshold": split_report["validation_random"]["threshold"],
            "source_eer": split_report["validation_random"]["EER"],
            "source_auc": split_report["validation_random"]["AUC"],
            "primary_frozen_threshold": False,
        },
        {
            "threshold_source": "calibration_hard_top20",
            "threshold": split_report["calibration_hard_top20"]["threshold"],
            "source_eer": split_report["calibration_hard_top20"]["EER"],
            "source_auc": split_report["calibration_hard_top20"]["AUC"],
            "primary_frozen_threshold": False,
        },
        {
            "threshold_source": "validation_hard_top20",
            "threshold": split_report["validation_hard_top20"]["threshold"],
            "source_eer": split_report["validation_hard_top20"]["EER"],
            "source_auc": split_report["validation_hard_top20"]["AUC"],
            "primary_frozen_threshold": False,
        },
        {
            "threshold_source": "development_union_random",
            "threshold": dev_metrics["threshold"],
            "source_eer": dev_metrics["EER"],
            "source_auc": dev_metrics["AUC"],
            "primary_frozen_threshold": False,
        },
        {
            "threshold_source": "nested_pair_threshold_mean",
            "threshold": nested_summary["threshold_mean"],
            "source_eer": nested_summary["outer_balanced_error_mean"],
            "source_auc": "",
            "primary_frozen_threshold": False,
        },
    ]
    write_csv(RESULTS_DIR / "threshold_candidates.csv", threshold_candidates)

    final_optimal_threshold = float(split_report["final_test"]["threshold"])
    final_rows: list[dict[str, Any]] = []
    allpairs_rows: list[dict[str, Any]] = []
    for candidate in threshold_candidates:
        threshold = float(candidate["threshold"])
        final_eval = threshold_eval(fused["final_test"], pair_tables["final_test"]["label"], threshold)
        all_eval = threshold_eval(fused["final_allpairs"], pair_tables["final_allpairs"]["label"], threshold)
        final_rows.append(
            {
                "threshold_source": candidate["threshold_source"],
                "threshold": threshold,
                "threshold_gap_vs_final_optimal": float(abs(threshold - final_optimal_threshold)),
                **final_eval,
            }
        )
        allpairs_rows.append(
            {
                "threshold_source": candidate["threshold_source"],
                "threshold": threshold,
                **all_eval,
            }
        )
    write_csv(RESULTS_DIR / "final_frozen_threshold_eval.csv", final_rows)

    primary = final_rows[0]
    final_optimal_eer = float(split_report["final_test"]["EER"])
    primary_balanced = float(primary["balanced_error_at_threshold"])
    primary_far_frr_gap = float(primary["FAR_FRR_abs_gap"])
    threshold_transfer_pass = bool(
        final_optimal_eer < 0.07
        and primary_balanced <= final_optimal_eer + 0.02
        and primary_far_frr_gap <= 0.10
    )
    if threshold_transfer_pass:
        reason = "primary calibration threshold transfers within the predeclared balanced-error and FAR/FRR gap tolerances"
    else:
        reason = "primary calibration threshold is far from the final optimal threshold and produces a highly imbalanced final operating point"

    report = {
        "actually_trained": False,
        "checkpoint_modified": False,
        "fusion_weight_search": False,
        "final_test_used_for_threshold_selection": False,
        "fixed_candidate": FIXED_CANDIDATE,
        "normalization": NORMALIZATION,
        "normalization_fit_split": "calibration_random",
        "normalization_params": {
            "g2_soft_b10_sel": {"loc": soft_fit[0], "scale": soft_fit[1]},
            "g2_ternary_t02_sel": {"loc": ternary_fit[0], "scale": ternary_fit[1]},
        },
        "hard_top_percent": HARD_TOP,
        "splits": split_report,
        "threshold_candidates": threshold_candidates,
        "nested_pair_threshold_summary": nested_summary,
        "final_at_frozen_thresholds": final_rows,
        "final_allpairs_at_frozen_thresholds": allpairs_rows,
        "threshold_transfer_pass": threshold_transfer_pass,
        "decision_reason": reason,
        "sub7_optimal_final_eer": bool(final_optimal_eer < 0.07),
        "primary_frozen_threshold_balanced_error": primary_balanced,
        "primary_frozen_threshold_far": primary["FAR_at_threshold"],
        "primary_frozen_threshold_frr": primary["FRR_at_threshold"],
        "primary_threshold_gap_vs_final_optimal": primary["threshold_gap_vs_final_optimal"],
        "selected_info_train": selected_info_train,
        "selected_info_test": selected_info_test,
    }

    write_json(RESULTS_DIR / "threshold_transfer_report.json", report)
    (REPORTS_DIR / "threshold_transfer_v1_report.md").write_text(make_report_md(report), encoding="utf-8")
    print(json.dumps(json_safe({
        "final_optimal_eer": split_report["final_test"]["EER"],
        "final_optimal_threshold": split_report["final_test"]["threshold"],
        "primary_frozen_threshold": primary["threshold"],
        "primary_balanced_error": primary_balanced,
        "primary_far": primary["FAR_at_threshold"],
        "primary_frr": primary["FRR_at_threshold"],
        "threshold_transfer_pass": threshold_transfer_pass,
    }), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
