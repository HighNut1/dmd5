from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


METHOD_FIELDS = [
    "category",
    "method_id",
    "source_method_id",
    "source_experiment",
    "source_family",
    "checkpoint_tag",
    "representation_type",
    "beta",
    "tau",
    "w_max",
    "selected_dims_used",
    "EER",
    "AUC",
    "allpairs_eer",
    "overlap_proxy",
    "diagnostic_only",
    "deploy_candidate",
]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _f(value: Any, default: float = 999.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(rows, key=lambda row: _f(row.get("EER")))


def _row_for(category: str, row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {"category": category}
    return {"category": category, **row, "diagnostic_only": True, "deploy_candidate": False}


def _is_selected(row: dict[str, Any]) -> bool:
    value = row.get("selected_dims_used")
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"true", "1", "yes"}


def compare_methods(config: dict[str, Any], rows: list[dict[str, Any]], resource_audit: dict[str, Any]) -> dict[str, Any]:
    anchors = config["anchors"]
    continuous_rows = [r for r in rows if r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"}]
    soft_rows = [r for r in rows if r.get("representation_type") == "soft_tanh_beta"]
    ternary_rows = [r for r in rows if r.get("representation_type") == "ternary_code"]
    weighted_rows = [r for r in rows if r.get("representation_type") == "confidence_weighted_hamming"]
    selected_continuous_rows = [r for r in continuous_rows if _is_selected(r)]
    r0_rows = [r for r in rows if r.get("source_family") == "r0"]
    ofg_rows = [r for r in rows if r.get("source_family") == "ofg_v1"]
    external_rows = [r for r in rows if r.get("source_family") == "external_v1"]
    best_overall = _best(rows)
    best_continuous = _best(continuous_rows)
    best_soft = _best(soft_rows)
    best_ternary = _best(ternary_rows)
    best_weighted = _best(weighted_rows)
    best_selected_continuous = _best(selected_continuous_rows)
    best_r0 = _best(r0_rows)
    best_ofg = _best(ofg_rows)
    best_external = _best(external_rows)
    r0_cont = _best([r for r in continuous_rows if r.get("source_family") == "r0"])
    r0_hard = _best([r for r in r0_rows if r.get("representation_type") == "hard_binary_sign" and not _is_selected(r)])
    comparison_rows = [
        _row_for("best_overall_continuous", best_continuous),
        _row_for("best_soft", best_soft),
        _row_for("best_ternary", best_ternary),
        _row_for("best_weighted", best_weighted),
        _row_for("best_selected_continuous", best_selected_continuous),
        _row_for("best_R0_only", best_r0),
        _row_for("best_OFG_checkpoint", best_ofg),
        _row_for("best_external_checkpoint", best_external),
        _row_for("best_overall_any", best_overall),
    ]
    path = Path(config["experiment_root"]) / "results" / "method_comparison.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METHOD_FIELDS)
        writer.writeheader()
        for row in comparison_rows:
            writer.writerow({key: row.get(key, "") for key in METHOD_FIELDS})

    hard_final = float(anchors["hard_final_d4_eer"])
    hard_full = float(anchors["hard_full1024_eer"])
    continuous_helpful = bool(best_continuous and _f(best_continuous.get("EER")) < hard_final)
    soft_helpful = bool(best_soft and _f(best_soft.get("EER")) < hard_final)
    ternary_helpful = bool(best_ternary and _f(best_ternary.get("EER")) < hard_final)
    weighted_helpful = bool(best_weighted and _f(best_weighted.get("EER")) < hard_final)
    selected_continuous_helpful = bool(best_selected_continuous and _f(best_selected_continuous.get("EER")) < hard_final)
    ofg_continuous = _best([r for r in continuous_rows if r.get("source_family") == "ofg_v1"])
    external_continuous = _best([r for r in continuous_rows if r.get("source_family") == "external_v1"])
    ofg_continuous_recovers_failure = bool(ofg_continuous and _f(ofg_continuous.get("EER")) < hard_final)
    external_continuous_recovers_failure = bool(external_continuous and _f(external_continuous.get("EER")) < hard_final)
    recommend_soft = bool(soft_helpful)
    recommend_ternary = bool(ternary_helpful)
    recommend_weighted = bool(weighted_helpful)
    stop_no_bin = not any([continuous_helpful, soft_helpful, ternary_helpful, weighted_helpful, selected_continuous_helpful])
    next_exp = "stop_no_binarization"
    if recommend_weighted:
        next_exp = "Confidence-weighted CTM diagnostic"
    elif recommend_ternary:
        next_exp = "Ternary-CTM diagnostic with erasure-aware selected masks"
    elif recommend_soft:
        next_exp = "Soft-CTM diagnostic with checkpoint-specific security design"
    elif continuous_helpful:
        next_exp = "continuous upper-bound analysis only; design protected-template security before deploy"
    elif stop_no_bin:
        next_exp = "return_to_raw_representation_learning"
    decision = {
        "actually_trained": False,
        "actually_evaluated": True,
        "r0_embedding_available": resource_audit.get("r0_embedding_available", False),
        "ofg_embeddings_available": resource_audit.get("ofg_embeddings_available", False),
        "external_embeddings_available": resource_audit.get("external_embeddings_available", False),
        "best_method": None if best_overall is None else best_overall.get("method_id"),
        "best_source_checkpoint": None if best_overall is None else best_overall.get("checkpoint_tag"),
        "best_representation_type": None if best_overall is None else best_overall.get("representation_type"),
        "best_eer": None if best_overall is None else _f(best_overall.get("EER"), default=None),
        "best_auc": None if best_overall is None else _f(best_overall.get("AUC"), default=None),
        "best_allpairs_eer": None if best_overall is None else _f(best_overall.get("allpairs_eer"), default=None),
        "best_overlap_proxy": None if best_overall is None else _f(best_overall.get("overlap_proxy"), default=None),
        "r0_hard_final_d4_eer": hard_final,
        "r0_hard_full1024_eer": None if r0_hard is None else _f(r0_hard.get("EER"), default=None),
        "r0_best_continuous_eer": None if r0_cont is None else _f(r0_cont.get("EER"), default=None),
        "soft_helpful": soft_helpful,
        "ternary_helpful": ternary_helpful,
        "weighted_helpful": weighted_helpful,
        "continuous_helpful": continuous_helpful,
        "selected_continuous_helpful": selected_continuous_helpful,
        "ofg_continuous_recovers_failure": ofg_continuous_recovers_failure,
        "external_continuous_recovers_failure": external_continuous_recovers_failure,
        "diagnostic_upper_bound": bool(best_overall is not None),
        "deploy_candidate": False,
        "security_eval_mode": "reused_anchor_for_reference_only",
        "recommend_soft_ctm": recommend_soft,
        "recommend_ternary_ctm": recommend_ternary,
        "recommend_confidence_weighted_ctm": recommend_weighted,
        "recommend_stop_no_binarization": stop_no_bin,
        "recommend_return_to_raw_representation_learning": stop_no_bin,
        "recommend_next_experiment": next_exp,
        "stop_reason": "No continuous/soft/ternary/weighted diagnostic exceeded the R0 hard Final-D4 baseline." if stop_no_bin else "",
    }
    write_json(Path(config["experiment_root"]) / "results" / "no_binarization_decision_report.json", decision)
    return decision
