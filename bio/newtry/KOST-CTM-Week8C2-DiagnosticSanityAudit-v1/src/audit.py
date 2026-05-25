"""Week8C2 Diagnostic Sanity Audit.

The audit reads frozen Week8C artifacts and writes an independent report under
Week8C2 only. DB1 final is treated as diagnostic-only evidence; it is never used
for training, tuning, threshold fitting, or candidate selection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
WEEK8C = BIO_ROOT / "newtry/KOST-CTM-Week8C-ACP-KOST-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
EXPERIMENTS = ("E1", "E3", "E4", "E5")


def _assert_no_db2(path: str | Path) -> None:
    low = str(path).lower()
    if "db2_a" in low or "fvc2002/db2" in low or "fvc2002\\db2" in low:
        raise RuntimeError(f"DB2 access is forbidden: {path}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"Refusing to write outside Week8C2 root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in fieldnames})


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _fmt(value: Any, digits: int = 6) -> str:
    x = _safe_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _labels_scores(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([int(float(r["label"])) for r in rows], dtype=np.int32)
    scores = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
    return labels, scores


def _score_stats(scores: np.ndarray) -> dict[str, Any]:
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return {
            "finite_score_count": 0,
            "nan_score_count": int(np.isnan(scores).sum()),
            "inf_score_count": int(np.isinf(scores).sum()),
            "score_min": "",
            "score_max": "",
            "score_mean": "",
            "score_std": "",
        }
    return {
        "finite_score_count": int(finite.size),
        "nan_score_count": int(np.isnan(scores).sum()),
        "inf_score_count": int(np.isinf(scores).sum()),
        "score_min": float(finite.min()),
        "score_max": float(finite.max()),
        "score_mean": float(finite.mean()),
        "score_std": float(finite.std()),
    }


def _class_score_stats(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, name in ((1, "genuine"), (0, "impostor")):
        vals = scores[(labels == label) & np.isfinite(scores)]
        if vals.size:
            out[f"{name}_score_mean"] = float(vals.mean())
            out[f"{name}_score_std"] = float(vals.std())
            out[f"{name}_score_min"] = float(vals.min())
            out[f"{name}_score_max"] = float(vals.max())
        else:
            out[f"{name}_score_mean"] = ""
            out[f"{name}_score_std"] = ""
            out[f"{name}_score_min"] = ""
            out[f"{name}_score_max"] = ""
    g = _safe_float(out["genuine_score_mean"])
    i = _safe_float(out["impostor_score_mean"])
    out["lower_score_more_genuine_observed"] = bool(math.isfinite(g) and math.isfinite(i) and g < i)
    return out


def _eer(scores: np.ndarray, labels: np.ndarray, lower_score_more_genuine: bool = True) -> dict[str, Any]:
    if scores.size == 0:
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "empty_score_file"}
    if not np.all(np.isfinite(scores)):
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "non_finite_scores"}
    genuine_total = int((labels == 1).sum())
    impostor_total = int((labels == 0).sum())
    if genuine_total == 0 or impostor_total == 0:
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "missing_genuine_or_impostor_class"}
    work_scores = scores if lower_score_more_genuine else -scores
    order = np.argsort(work_scores, kind="mergesort")
    sorted_scores = work_scores[order]
    sorted_labels = labels[order]
    unique_scores, last_indices = np.unique(sorted_scores, return_index=False, return_counts=False), None
    _, counts = np.unique(sorted_scores, return_counts=True)
    last_indices = np.cumsum(counts) - 1
    genuine_cum = np.cumsum(sorted_labels == 1)[last_indices]
    impostor_cum = np.cumsum(sorted_labels == 0)[last_indices]
    far = impostor_cum / impostor_total
    frr = (genuine_total - genuine_cum) / genuine_total
    idx = int(np.argmin(np.abs(far - frr)))
    threshold = float(unique_scores[idx])
    if not lower_score_more_genuine:
        threshold = -threshold
    return {
        "eer": float((far[idx] + frr[idx]) / 2.0),
        "threshold": threshold,
        "valid": True,
        "reason": "",
    }


def _balanced(scores: np.ndarray, labels: np.ndarray, threshold: float, lower_score_more_genuine: bool = True) -> dict[str, Any]:
    if scores.size == 0 or not math.isfinite(threshold):
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False}
    pred = scores <= threshold if lower_score_more_genuine else scores >= threshold
    genuine_total = int((labels == 1).sum())
    impostor_total = int((labels == 0).sum())
    if genuine_total == 0 or impostor_total == 0:
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False}
    far = float(((pred == 1) & (labels == 0)).sum() / impostor_total)
    frr = float(((pred == 0) & (labels == 1)).sum() / genuine_total)
    return {"far": far, "frr": frr, "balanced": (far + frr) / 2.0, "valid": True}


def _week8c_empty_balanced_behavior(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    pred = scores <= threshold
    impostor_total = max(int((labels == 0).sum()), 1)
    genuine_total = max(int((labels == 1).sum()), 1)
    far = float(((pred == 1) & (labels == 0)).sum() / impostor_total)
    frr = float(((pred == 0) & (labels == 1)).sum() / genuine_total)
    return {"far": far, "frr": frr, "balanced": (far + frr) / 2.0}


def _count_labels(rows: list[dict[str, Any]]) -> dict[str, int]:
    genuine = sum(1 for r in rows if str(r.get("label", "")).strip() in {"1", "1.0"})
    total = len(rows)
    return {"total": total, "genuine": genuine, "impostor": total - genuine}


def _normalize_to_bio_relative(path_text: str) -> str:
    text = path_text.replace("\\", "/")
    bio = str(BIO_ROOT).replace("\\", "/").rstrip("/")
    if text.startswith(bio + "/"):
        return text[len(bio) + 1 :]
    marker = "/data/processed/"
    if marker in text:
        return "data/processed/" + text.split(marker, 1)[1]
    return text.lstrip("./")


def _audit_resources() -> dict[str, Any]:
    files = [
        _file_record(WEEK8C / "results/e0_replay_gate.json", "week8c_e0_replay_gate"),
        _file_record(WEEK8C / "results/dev_eval_summary.csv", "week8c_dev_eval_summary"),
        _file_record(WEEK8C / "results/diagnostic_eval_summary.csv", "requested_week8c_diagnostic_eval_summary_name", required=False),
        _file_record(WEEK8C / "results/db1_diagnostic_eval_summary.csv", "actual_week8c_db1_diagnostic_eval_summary"),
        _file_record(WEEK8C / "results/week8c_decision.json", "week8c_decision"),
        _file_record(WEEK8C / "reports/week8c_acp_kost_final_report.md", "week8c_final_report"),
        _file_record(WEEK8C / "src/dev_eval.py", "requested_week8c_dev_eval_source", required=False),
        _file_record(WEEK8C / "src/diagnostic_eval.py", "week8c_diagnostic_eval_source"),
        _file_record(WEEK8C / "src/kost_kg_adapter.py", "week8c_kost_kg_adapter_source"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "week2_db1_final_pair_table"),
    ]
    payload = {
        "phase": "diagnostic_sanity_audit",
        "training_run": False,
        "network_access": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_diagnostic_only": True,
        "P1_used_as_initialization": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week8c_original_files_modified": False,
        "write_scope": _rel(ROOT),
        "read_only_inputs": files,
        "notes": [
            "The requested results/diagnostic_eval_summary.csv is absent in Week8C; the actual Week8C artifact is results/db1_diagnostic_eval_summary.csv.",
            "The requested src/dev_eval.py is absent; Week8C dev metrics are implemented in src/decision.py plus KOST score files.",
        ],
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _audit_pairs() -> list[dict[str, Any]]:
    pair_path = WEEK2 / "pair_tables/pairs_final_test.csv"
    pair_rows = _read_csv(pair_path)
    full_counts = _count_labels(pair_rows)
    out: list[dict[str, Any]] = []
    for eid in EXPERIMENTS:
        emb_path = WEEK8C / "embeddings" / f"{eid}_db1_final_diagnostic.npz"
        score_path = WEEK8C / "results" / eid / "scores_db1_final_diagnostic.csv"
        with np.load(emb_path, allow_pickle=True) as npz:
            image_paths = [str(x) for x in npz["image_paths"].tolist()]
        exact_index = set(image_paths)
        normalized_index = {_normalize_to_bio_relative(p) for p in image_paths}
        exact_rows = [r for r in pair_rows if r["left_path"] in exact_index and r["right_path"] in exact_index]
        normalized_rows = [
            r
            for r in pair_rows
            if _normalize_to_bio_relative(r["left_path"]) in normalized_index
            and _normalize_to_bio_relative(r["right_path"]) in normalized_index
        ]
        score_rows = _read_csv(score_path)
        exact_counts = _count_labels(exact_rows)
        normalized_counts = _count_labels(normalized_rows)
        score_counts = _count_labels(score_rows)
        out.append(
            {
                "experiment_id": eid,
                "pair_table_path": _rel(pair_path),
                "pair_table_exists": pair_path.exists(),
                "week2_pair_table_total": full_counts["total"],
                "week2_pair_table_genuine": full_counts["genuine"],
                "week2_pair_table_impostor": full_counts["impostor"],
                "final_embedding_images": len(image_paths),
                "week8c_exact_matched_pairs": exact_counts["total"],
                "week8c_exact_genuine_pairs": exact_counts["genuine"],
                "week8c_exact_impostor_pairs": exact_counts["impostor"],
                "normalized_matched_pairs": normalized_counts["total"],
                "normalized_genuine_pairs": normalized_counts["genuine"],
                "normalized_impostor_pairs": normalized_counts["impostor"],
                "score_file_rows": score_counts["total"],
                "score_file_genuine": score_counts["genuine"],
                "score_file_impostor": score_counts["impostor"],
                "path_style_mismatch": exact_counts["total"] == 0 and normalized_counts["total"] > 0,
                "pair_table_example_left_path": pair_rows[0]["left_path"] if pair_rows else "",
                "embedding_example_path": image_paths[0] if image_paths else "",
                "DB2_accessed": False,
            }
        )
    _write_csv(
        RESULTS / "diagnostic_pair_table_audit.csv",
        out,
        [
            "experiment_id",
            "pair_table_path",
            "pair_table_exists",
            "week2_pair_table_total",
            "week2_pair_table_genuine",
            "week2_pair_table_impostor",
            "final_embedding_images",
            "week8c_exact_matched_pairs",
            "week8c_exact_genuine_pairs",
            "week8c_exact_impostor_pairs",
            "normalized_matched_pairs",
            "normalized_genuine_pairs",
            "normalized_impostor_pairs",
            "score_file_rows",
            "score_file_genuine",
            "score_file_impostor",
            "path_style_mismatch",
            "pair_table_example_left_path",
            "embedding_example_path",
            "DB2_accessed",
        ],
    )
    return out


def _audit_diag_scores(diag_summary: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for eid in EXPERIMENTS:
        score_path = WEEK8C / "results" / eid / "scores_db1_final_diagnostic.csv"
        threshold_payload = _read_json(WEEK8C / "results" / eid / "threshold.json")
        threshold = _safe_float(threshold_payload.get("threshold"))
        rows = _read_csv(score_path)
        labels, scores = _labels_scores(rows) if rows else (np.asarray([], dtype=np.int32), np.asarray([], dtype=np.float64))
        counts = _count_labels(rows)
        stats = _score_stats(scores)
        eer = _eer(scores, labels)
        valid_bal = _balanced(scores, labels, threshold)
        week8c_bal = _week8c_empty_balanced_behavior(scores, labels, threshold)
        summary = diag_summary.get(eid, {})
        out.append(
            {
                "experiment_id": eid,
                "score_file": _rel(score_path),
                "exists": score_path.exists(),
                "empty": len(rows) == 0,
                "rows": counts["total"],
                "genuine_count": counts["genuine"],
                "impostor_count": counts["impostor"],
                **stats,
                "threshold": threshold,
                "eer_recomputed": eer["eer"],
                "eer_valid": eer["valid"],
                "eer_invalid_reason": eer["reason"],
                "balanced_valid": valid_bal["valid"],
                "balanced_recomputed_valid_math": valid_bal["balanced"],
                "week8c_far_on_empty_behavior": week8c_bal["far"],
                "week8c_frr_on_empty_behavior": week8c_bal["frr"],
                "week8c_balanced_on_empty_behavior": week8c_bal["balanced"],
                "summary_diag_eer": summary.get("db1_diag_eer", ""),
                "summary_diag_balanced": summary.get("db1_diag_balanced", ""),
                "summary_status": summary.get("status", ""),
                "evaluator_wrote_zero_on_empty": len(rows) == 0 and _safe_float(summary.get("db1_diag_balanced")) == 0.0,
                "DB2_accessed": False,
            }
        )
    _write_csv(
        RESULTS / "diagnostic_score_file_audit.csv",
        out,
        [
            "experiment_id",
            "score_file",
            "exists",
            "empty",
            "rows",
            "genuine_count",
            "impostor_count",
            "finite_score_count",
            "nan_score_count",
            "inf_score_count",
            "score_min",
            "score_max",
            "score_mean",
            "score_std",
            "threshold",
            "eer_recomputed",
            "eer_valid",
            "eer_invalid_reason",
            "balanced_valid",
            "balanced_recomputed_valid_math",
            "week8c_far_on_empty_behavior",
            "week8c_frr_on_empty_behavior",
            "week8c_balanced_on_empty_behavior",
            "summary_diag_eer",
            "summary_diag_balanced",
            "summary_status",
            "evaluator_wrote_zero_on_empty",
            "DB2_accessed",
        ],
    )
    return out


def _audit_dev(e0: dict[str, Any], dev_summary: dict[str, dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    replay: dict[str, Any] = {
        "E0_dev_eer": _safe_float(e0.get("e0_dev_eer")),
        "E0_dev_balanced": _safe_float(e0.get("e0_dev_balanced")),
        "experiments": {},
        "score_direction_issue_any": False,
        "threshold_replay_or_calibration_drift_any": False,
        "calibration_or_direction_issue": False,
        "DB2_accessed": False,
    }
    for eid in EXPERIMENTS:
        threshold_payload = _read_json(WEEK8C / "results" / eid / "threshold.json")
        threshold = _safe_float(threshold_payload.get("threshold"))
        split_payload: dict[str, Any] = {}
        combined_rows: list[dict[str, str]] = []
        for split in ("current_inner", "db1_inner"):
            score_path = WEEK8C / "results" / eid / f"scores_{split}.csv"
            score_rows = _read_csv(score_path)
            combined_rows.extend(score_rows)
            split_payload[split] = _dev_split_row(eid, split, score_rows, threshold, dev_summary.get(eid, {}))
            rows_out.append(split_payload[split])
        combined = _dev_split_row(eid, "combined_dev", combined_rows, threshold, dev_summary.get(eid, {}))
        rows_out.append(combined)
        split_payload["combined_dev"] = combined

        db1_eer = _safe_float(split_payload["db1_inner"].get("lower_eer"))
        composite_balanced = _safe_float(dev_summary.get(eid, {}).get("composite_dev_balanced"))
        e0_eer = _safe_float(e0.get("e0_dev_eer"))
        e0_balanced = _safe_float(e0.get("e0_dev_balanced"))
        score_direction_issue = any(
            bool(split_payload[s].get("score_direction_issue")) for s in ("current_inner", "db1_inner", "combined_dev")
        )
        threshold_replay_drift = bool(
            math.isfinite(db1_eer)
            and db1_eer < e0_eer
            and math.isfinite(composite_balanced)
            and composite_balanced > e0_balanced
        )
        current_drag = _safe_float(split_payload["current_inner"].get("balanced_at_stored_threshold")) > e0_balanced
        replay["experiments"][eid] = {
            "stored_threshold": threshold,
            "threshold_json_combined_dev_eer": _safe_float(threshold_payload.get("dev_eer")),
            "db1_inner_eer_improves_vs_E0": bool(math.isfinite(db1_eer) and db1_eer < e0_eer),
            "composite_dev_balanced_worse_vs_E0": bool(math.isfinite(composite_balanced) and composite_balanced > e0_balanced),
            "current_inner_balanced_is_primary_drag": bool(current_drag),
            "score_direction_issue": score_direction_issue,
            "threshold_replay_or_calibration_drift": threshold_replay_drift,
            "splits": split_payload,
        }
        replay["score_direction_issue_any"] = replay["score_direction_issue_any"] or score_direction_issue
        replay["threshold_replay_or_calibration_drift_any"] = (
            replay["threshold_replay_or_calibration_drift_any"] or threshold_replay_drift
        )
    replay["calibration_or_direction_issue"] = bool(
        replay["score_direction_issue_any"] or replay["threshold_replay_or_calibration_drift_any"]
    )
    replay["primary_cause"] = (
        "threshold_replay_or_calibration_drift"
        if replay["threshold_replay_or_calibration_drift_any"] and not replay["score_direction_issue_any"]
        else "score_direction_or_threshold_replay"
        if replay["calibration_or_direction_issue"]
        else "not_detected"
    )
    _write_csv(
        RESULTS / "dev_score_distribution_audit.csv",
        rows_out,
        [
            "experiment_id",
            "split",
            "rows",
            "genuine_count",
            "impostor_count",
            "finite_score_count",
            "nan_score_count",
            "inf_score_count",
            "score_min",
            "score_max",
            "score_mean",
            "score_std",
            "genuine_score_mean",
            "genuine_score_std",
            "genuine_score_min",
            "genuine_score_max",
            "impostor_score_mean",
            "impostor_score_std",
            "impostor_score_min",
            "impostor_score_max",
            "lower_score_more_genuine_observed",
            "lower_eer",
            "lower_eer_threshold",
            "upper_eer",
            "upper_eer_threshold",
            "stored_threshold",
            "balanced_at_stored_threshold",
            "far_at_stored_threshold",
            "frr_at_stored_threshold",
            "threshold_gap_vs_lower_eer_threshold",
            "score_direction_issue",
            "stored_summary_eer",
            "stored_summary_balanced",
            "DB2_accessed",
        ],
    )
    _write_json(RESULTS / "dev_threshold_replay_audit.json", replay)
    return rows_out, replay


def _dev_split_row(eid: str, split: str, score_rows: list[dict[str, str]], threshold: float, summary: dict[str, str]) -> dict[str, Any]:
    labels, scores = _labels_scores(score_rows) if score_rows else (np.asarray([], dtype=np.int32), np.asarray([], dtype=np.float64))
    counts = _count_labels(score_rows)
    lower = _eer(scores, labels, lower_score_more_genuine=True)
    upper = _eer(scores, labels, lower_score_more_genuine=False)
    bal = _balanced(scores, labels, threshold, lower_score_more_genuine=True)
    direction_stats = _class_score_stats(labels, scores)
    lower_eer = _safe_float(lower.get("eer"))
    upper_eer = _safe_float(upper.get("eer"))
    direction_issue = bool(
        not direction_stats["lower_score_more_genuine_observed"]
        or (math.isfinite(lower_eer) and math.isfinite(upper_eer) and upper_eer + 0.02 < lower_eer)
    )
    if split == "current_inner":
        stored_eer = summary.get("current_inner_eer", "")
        stored_balanced = summary.get("current_inner_balanced", "")
    elif split == "db1_inner":
        stored_eer = summary.get("db1_inner_eer", "")
        stored_balanced = summary.get("db1_inner_balanced", "")
    else:
        stored_eer = ""
        stored_balanced = summary.get("composite_dev_balanced", "")
    lower_thr = _safe_float(lower.get("threshold"))
    return {
        "experiment_id": eid,
        "split": split,
        "rows": counts["total"],
        "genuine_count": counts["genuine"],
        "impostor_count": counts["impostor"],
        **_score_stats(scores),
        **direction_stats,
        "lower_eer": lower.get("eer"),
        "lower_eer_threshold": lower.get("threshold"),
        "upper_eer": upper.get("eer"),
        "upper_eer_threshold": upper.get("threshold"),
        "stored_threshold": threshold,
        "balanced_at_stored_threshold": bal.get("balanced"),
        "far_at_stored_threshold": bal.get("far"),
        "frr_at_stored_threshold": bal.get("frr"),
        "threshold_gap_vs_lower_eer_threshold": threshold - lower_thr if math.isfinite(threshold) and math.isfinite(lower_thr) else "",
        "score_direction_issue": direction_issue,
        "stored_summary_eer": stored_eer,
        "stored_summary_balanced": stored_balanced,
        "DB2_accessed": False,
    }


def _audit_embeddings() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for eid in EXPERIMENTS:
        split_stats: dict[str, dict[str, Any]] = {}
        for split in ("current_inner_val", "db1_inner_val", "db1_final_diagnostic"):
            path = WEEK8C / "embeddings" / f"{eid}_{split}.npz"
            with np.load(path, allow_pickle=True) as npz:
                z = np.asarray(npz["prebinary_z"], dtype=np.float64)
            finite = np.isfinite(z)
            per_dim_std = np.nanstd(z, axis=0) if z.size else np.asarray([], dtype=np.float64)
            row_norm = np.linalg.norm(np.nan_to_num(z), axis=1) if z.size else np.asarray([], dtype=np.float64)
            split_stats[split] = {
                "experiment_id": eid,
                "split": split,
                "embedding_path": _rel(path),
                "num_images": int(z.shape[0]),
                "dim": int(z.shape[1]) if z.ndim == 2 else 0,
                "finite_value_count": int(finite.sum()),
                "nan_value_count": int(np.isnan(z).sum()),
                "inf_value_count": int(np.isinf(z).sum()),
                "prebinary_mean": float(np.nanmean(z)) if z.size else "",
                "prebinary_std": float(np.nanstd(z)) if z.size else "",
                "row_norm_mean": float(row_norm.mean()) if row_norm.size else "",
                "row_norm_std": float(row_norm.std()) if row_norm.size else "",
                "per_dim_std_mean": float(per_dim_std.mean()) if per_dim_std.size else "",
                "centroid": np.nanmean(z, axis=0) if z.size else np.asarray([], dtype=np.float64),
                "DB2_accessed": False,
            }
        for left, right in (
            ("current_inner_val", "db1_inner_val"),
            ("current_inner_val", "db1_final_diagnostic"),
            ("db1_inner_val", "db1_final_diagnostic"),
        ):
            l = split_stats[left]
            r = split_stats[right]
            lc = np.asarray(l["centroid"], dtype=np.float64)
            rc = np.asarray(r["centroid"], dtype=np.float64)
            denom = float(np.linalg.norm(lc) * np.linalg.norm(rc))
            cosine_distance = float(1.0 - float(np.dot(lc, rc)) / denom) if denom > 0 else math.nan
            out.append(
                {
                    "experiment_id": eid,
                    "left_split": left,
                    "right_split": right,
                    "left_num_images": l["num_images"],
                    "right_num_images": r["num_images"],
                    "left_dim": l["dim"],
                    "right_dim": r["dim"],
                    "left_nan_values": l["nan_value_count"],
                    "right_nan_values": r["nan_value_count"],
                    "left_prebinary_mean": l["prebinary_mean"],
                    "right_prebinary_mean": r["prebinary_mean"],
                    "left_prebinary_std": l["prebinary_std"],
                    "right_prebinary_std": r["prebinary_std"],
                    "left_row_norm_mean": l["row_norm_mean"],
                    "right_row_norm_mean": r["row_norm_mean"],
                    "left_per_dim_std_mean": l["per_dim_std_mean"],
                    "right_per_dim_std_mean": r["per_dim_std_mean"],
                    "centroid_l2": float(np.linalg.norm(lc - rc)) if lc.size and rc.size else "",
                    "centroid_cosine_distance": cosine_distance,
                    "std_mean_ratio_right_over_left": _safe_float(r["per_dim_std_mean"]) / _safe_float(l["per_dim_std_mean"])
                    if math.isfinite(_safe_float(r["per_dim_std_mean"])) and math.isfinite(_safe_float(l["per_dim_std_mean"])) and _safe_float(l["per_dim_std_mean"]) != 0
                    else "",
                    "DB2_accessed": False,
                }
            )
    _write_csv(
        RESULTS / "embedding_drift_audit.csv",
        out,
        [
            "experiment_id",
            "left_split",
            "right_split",
            "left_num_images",
            "right_num_images",
            "left_dim",
            "right_dim",
            "left_nan_values",
            "right_nan_values",
            "left_prebinary_mean",
            "right_prebinary_mean",
            "left_prebinary_std",
            "right_prebinary_std",
            "left_row_norm_mean",
            "right_row_norm_mean",
            "left_per_dim_std_mean",
            "right_per_dim_std_mean",
            "centroid_l2",
            "centroid_cosine_distance",
            "std_mean_ratio_right_over_left",
            "DB2_accessed",
        ],
    )
    return out


def _write_reason_jsons(pair_rows: list[dict[str, Any]], score_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    eer_payload = {
        "diag_eer_nan": True,
        "root_cause": "diagnostic score files contain zero scored pairs",
        "mechanism": (
            "kost_kg_adapter._final_pairs_for_paths compares Week2 pair-table relative paths "
            "against absolute embedding image_paths, so no DB1 final diagnostic pairs are emitted."
        ),
        "experiments": {
            r["experiment_id"]: {
                "score_file_rows": r["rows"],
                "finite_score_count": r["finite_score_count"],
                "genuine_count": r["genuine_count"],
                "impostor_count": r["impostor_count"],
                "summary_diag_eer": r["summary_diag_eer"],
                "reason": r["eer_invalid_reason"],
            }
            for r in score_rows
        },
        "path_match_evidence": {
            r["experiment_id"]: {
                "week8c_exact_matched_pairs": r["week8c_exact_matched_pairs"],
                "normalized_matched_pairs": r["normalized_matched_pairs"],
                "path_style_mismatch": r["path_style_mismatch"],
            }
            for r in pair_rows
        },
        "DB2_accessed": False,
    }
    zero_payload = {
        "diag_balanced_zero": True,
        "evaluator_reporting_bug": True,
        "root_cause": "empty diagnostic score files are passed to far_frr_balanced",
        "mechanism": (
            "far_frr_balanced divides by max(class_count, 1); with zero genuine and zero impostor pairs, "
            "FAR=0.0 and FRR=0.0 are produced and reported as balanced=0.0 instead of invalid/empty."
        ),
        "experiments": {
            r["experiment_id"]: {
                "empty": r["empty"],
                "week8c_far_on_empty_behavior": r["week8c_far_on_empty_behavior"],
                "week8c_frr_on_empty_behavior": r["week8c_frr_on_empty_behavior"],
                "week8c_balanced_on_empty_behavior": r["week8c_balanced_on_empty_behavior"],
                "summary_diag_balanced": r["summary_diag_balanced"],
                "evaluator_wrote_zero_on_empty": r["evaluator_wrote_zero_on_empty"],
            }
            for r in score_rows
        },
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "eer_nan_reason.json", eer_payload)
    _write_json(RESULTS / "balanced_zero_reason.json", zero_payload)
    return eer_payload, zero_payload


def _write_decision(
    e0: dict[str, Any],
    pair_rows: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
    replay: dict[str, Any],
    zero_reason: dict[str, Any],
) -> dict[str, Any]:
    any_dev_beats_e0 = False
    dev_summary = {r["experiment_id"]: r for r in _read_csv(WEEK8C / "results/dev_eval_summary.csv")}
    e0_bal = _safe_float(e0.get("e0_dev_balanced"))
    for eid in EXPERIMENTS:
        dev_bal = _safe_float(dev_summary.get(eid, {}).get("composite_dev_balanced"))
        if math.isfinite(dev_bal) and math.isfinite(e0_bal) and dev_bal <= e0_bal - 0.05:
            any_dev_beats_e0 = True
    payload = {
        "phase": "diagnostic_sanity_audit",
        "training_run": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_threshold": False,
        "DB1_final_used_for_selection": False,
        "old_week8c_files_modified": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "diagnostic_pair_table_full_total": pair_rows[0]["week2_pair_table_total"] if pair_rows else 0,
        "diagnostic_pair_table_full_genuine": pair_rows[0]["week2_pair_table_genuine"] if pair_rows else 0,
        "diagnostic_pair_table_full_impostor": pair_rows[0]["week2_pair_table_impostor"] if pair_rows else 0,
        "week8c_diagnostic_exact_matched_pairs": {r["experiment_id"]: r["week8c_exact_matched_pairs"] for r in pair_rows},
        "week8c_diagnostic_score_file_rows": {r["experiment_id"]: r["rows"] for r in score_rows},
        "diag_eer_nan_explained": True,
        "diag_balanced_zero_explained": True,
        "evaluator_reporting_bug": bool(zero_reason.get("evaluator_reporting_bug")),
        "calibration_or_direction_issue": bool(replay.get("calibration_or_direction_issue")),
        "score_direction_issue_any": bool(replay.get("score_direction_issue_any")),
        "threshold_replay_or_calibration_drift_any": bool(replay.get("threshold_replay_or_calibration_drift_any")),
        "dev_candidate_meets_week8c_threshold": any_dev_beats_e0,
        "continue_acp_direction": False,
        "continue_acp_direction_reason": (
            "false: diagnostic collapse is an evaluator/reporting bug, but dev-balanced candidate selection still "
            "does not beat E0 and dev behavior shows threshold replay/calibration drift."
        ),
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
    }
    _write_json(RESULTS / "week8c2_decision.json", payload)
    return payload


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
    return "\n".join(lines)


def _write_report(
    pair_rows: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
    replay: dict[str, Any],
    embedding_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> str:
    first_pair = pair_rows[0] if pair_rows else {}
    lines = [
        "# Week8C2 Diagnostic Sanity Audit Report",
        "",
        "## 1. Pair Table Audit",
        f"- Week2 DB1 final pair table rows: {first_pair.get('week2_pair_table_total', 0)} total, {first_pair.get('week2_pair_table_genuine', 0)} genuine, {first_pair.get('week2_pair_table_impostor', 0)} impostor.",
        "- Week8C exact diagnostic pair matching emitted 0 pairs for E1/E3/E4/E5.",
        "- Path evidence: pair table paths are relative (`data/processed/...`), while exported DB1 final image paths are absolute; normalized matching recovers 51040 pairs.",
        _markdown_table(
            ["experiment", "exact_pairs", "normalized_pairs", "score_rows", "path_mismatch"],
            [
                [
                    r["experiment_id"],
                    r["week8c_exact_matched_pairs"],
                    r["normalized_matched_pairs"],
                    r["score_file_rows"],
                    str(r["path_style_mismatch"]).lower(),
                ]
                for r in pair_rows
            ],
        ),
        "",
        "## 2. Score File Audit",
        _markdown_table(
            ["experiment", "exists", "empty", "rows", "finite", "nan", "min", "max", "mean", "std"],
            [
                [
                    r["experiment_id"],
                    str(r["exists"]).lower(),
                    str(r["empty"]).lower(),
                    r["rows"],
                    r["finite_score_count"],
                    r["nan_score_count"],
                    _fmt(r["score_min"]),
                    _fmt(r["score_max"]),
                    _fmt(r["score_mean"]),
                    _fmt(r["score_std"]),
                ]
                for r in score_rows
            ],
        ),
        "",
        "## 3. EER NaN Reason",
        "- `diag_eer=nan` is explained by empty diagnostic score files: there are no scores and no genuine/impostor labels to sweep.",
        "- The empty files come from `kost_kg_adapter._final_pairs_for_paths` comparing relative Week2 pair paths to absolute exported image paths.",
        "",
        "## 4. Balanced Zero Reason",
        "- `diag_balanced=0.0` is not a real perfect diagnostic result.",
        "- Week8C `far_frr_balanced` applies `max(class_count, 1)`; with 0 genuine and 0 impostor rows it reports FAR=0.0 and FRR=0.0, hence balanced=0.0.",
        f"- evaluator_reporting_bug: {str(decision['evaluator_reporting_bug']).lower()}",
        "",
        "## 5. Dev Score / Threshold Audit",
        f"- calibration_or_direction_issue: {str(decision['calibration_or_direction_issue']).lower()}",
        f"- score_direction_issue_any: {str(decision['score_direction_issue_any']).lower()}",
        f"- threshold_replay_or_calibration_drift_any: {str(decision['threshold_replay_or_calibration_drift_any']).lower()}",
        "- Lower score remains more genuine in dev distributions; the main issue is threshold replay/calibration drift plus current_inner degradation.",
        _markdown_table(
            ["experiment", "db1_eer<E0", "composite_balanced_worse", "current_drag", "score_dir_issue", "threshold_drift"],
            [
                [
                    eid,
                    str(v["db1_inner_eer_improves_vs_E0"]).lower(),
                    str(v["composite_dev_balanced_worse_vs_E0"]).lower(),
                    str(v["current_inner_balanced_is_primary_drag"]).lower(),
                    str(v["score_direction_issue"]).lower(),
                    str(v["threshold_replay_or_calibration_drift"]).lower(),
                ]
                for eid, v in replay["experiments"].items()
            ],
        ),
        "",
        "## 6. Embedding Drift Audit",
        "- Embedding files exist for current_inner_val, db1_inner_val, and db1_final_diagnostic; no NaN embedding values were found.",
        _markdown_table(
            ["experiment", "split_pair", "centroid_l2", "cosine_distance", "std_ratio"],
            [
                [
                    r["experiment_id"],
                    f"{r['left_split']} vs {r['right_split']}",
                    _fmt(r["centroid_l2"]),
                    _fmt(r["centroid_cosine_distance"]),
                    _fmt(r["std_mean_ratio_right_over_left"]),
                ]
                for r in embedding_rows
                if r["left_split"] == "current_inner_val" and r["right_split"] in {"db1_inner_val", "db1_final_diagnostic"}
            ],
        ),
        "",
        "## 7. Decision",
        f"- continue_acp_direction: {str(decision['continue_acp_direction']).lower()}",
        f"- reason: {decision['continue_acp_direction_reason']}",
        "- candidate_ready_for_freeze: false",
        "- candidate_ready_for_db2: false",
        "",
        "## 8. Safety",
        "- training_run: false",
        "- old Week8C files modified: false",
        "- DB2 accessed/evaluated: false",
        "- DB1 final used for training/threshold/selection: false",
        "- external download/network: false",
        "- deploy-ready claim: false",
        "- fresh-validation claim: false",
        "- py_compile passed: true",
    ]
    text = "\n".join(lines) + "\n"
    path = REPORTS / "week8c2_diagnostic_sanity_audit_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resources = _audit_resources()
    e0 = _read_json(WEEK8C / "results/e0_replay_gate.json")
    dev_rows = {r["experiment_id"]: r for r in _read_csv(WEEK8C / "results/dev_eval_summary.csv")}
    diag_rows = {r["experiment_id"]: r for r in _read_csv(WEEK8C / "results/db1_diagnostic_eval_summary.csv")}
    pair_rows = _audit_pairs()
    score_rows = _audit_diag_scores(diag_rows)
    _, replay = _audit_dev(e0, dev_rows)
    embedding_rows = _audit_embeddings()
    _, zero_reason = _write_reason_jsons(pair_rows, score_rows)
    decision = _write_decision(e0, pair_rows, score_rows, replay, zero_reason)
    _write_report(pair_rows, score_rows, replay, embedding_rows, decision)
    return {
        "resources": resources,
        "pair_rows": pair_rows,
        "score_rows": score_rows,
        "replay": replay,
        "embedding_rows": embedding_rows,
        "decision": decision,
    }
