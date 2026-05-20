from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_margin_v2_resources import RESULTS_DIR, parse_float, write_csv, write_json


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "lr",
    "margin",
    "selected_margin",
    "lambda_margin",
    "lambda_sel_margin",
    "lambda_decorr",
    "lambda_preserve",
    "high_conf_threshold",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "z_cosine_mean_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "bit_balance_deviation_mean",
    "bit_entropy_mean",
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]


ROLE_PRIORITY = {
    "deploy_margin_candidate": 0,
    "deploy_tie_candidate": 1,
    "safe_margin_quality_improvement": 2,
    "ctm_favorable_but_gate_failed": 3,
    "preservation_only_not_candidate": 4,
    "near_zero_only_not_candidate": 5,
    "not_candidate": 6,
    "unstable_margin_candidate": 7,
    "security_failed": 8,
}


def _candidate_status(row: dict[str, Any]) -> str:
    if str(row.get("group_name")) in {"R0_eval", "Z0_no_train_export"}:
        return "reference"
    if str(row.get("eval_status", "ok")) != "ok":
        return "eval_failed"
    role = str(row.get("bqct_role", "not_candidate"))
    if role in {"deploy_margin_candidate", "deploy_tie_candidate", "safe_margin_quality_improvement"}:
        return "candidate"
    if role in {"unstable_margin_candidate", "security_failed"}:
        return "rejected"
    return "diagnostic_only"


def _score(row: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    return (
        ROLE_PRIORITY.get(role, 9),
        -int(bool(row.get("deploy_feasible", False))),
        -int(bool(row.get("safe_feasible", False))),
        parse_float(row.get("selected_bit_near_zero_ratio_010", math.inf)),
        -parse_float(row.get("selected_bit_quality_gap", -math.inf)),
        -parse_float(row.get("weighted_hamming_gap", -math.inf)),
        parse_float(row.get("bit_flip_vs_R0", math.inf)),
        parse_float(row.get("unknown_key_eer", math.inf)),
        -parse_float(row.get("revocation", -math.inf)),
        parse_float(row.get("full1024_gate_eer", math.inf)),
        parse_float(row.get("allpairs_eer", math.inf)),
        parse_float(row.get("overlap_proxy", math.inf)),
        parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
    )


def build_margin_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for row in rows:
        item = {field: row.get(field, "") for field in SUMMARY_FIELDS}
        item["candidate_status"] = _candidate_status(row)
        summary.append(item)
    return summary


def select_best_candidate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_rows = [
        row
        for row in rows
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
        and str(row.get("eval_status", "ok")) == "ok"
    ]
    if not candidate_rows:
        return {
            "available": False,
            "group_name": None,
            "checkpoint_tag": None,
            "bqct_role": None,
            "reason": "no evaluated margin checkpoint",
        }
    best = sorted(candidate_rows, key=_score)[0]
    return {
        "available": True,
        "group_name": best.get("group_name"),
        "checkpoint_tag": best.get("checkpoint_tag"),
        "batch_idx": best.get("batch_idx"),
        "bqct_role": best.get("bqct_role"),
        "candidate_status": _candidate_status(best),
        "safe_feasible": best.get("safe_feasible"),
        "deploy_feasible": best.get("deploy_feasible"),
        "full1024_gate_eer": best.get("full1024_gate_eer"),
        "allpairs_eer": best.get("allpairs_eer"),
        "overlap_proxy": best.get("overlap_proxy"),
        "frozen_ctm_stolen_key_eer": best.get("frozen_ctm_stolen_key_eer"),
        "unknown_key_eer": best.get("unknown_key_eer"),
        "revocation": best.get("revocation"),
        "bit_flip_vs_R0": best.get("bit_flip_vs_R0"),
        "near_zero_ratio_010": best.get("near_zero_ratio_010"),
        "selected_bit_near_zero_ratio_010": best.get("selected_bit_near_zero_ratio_010"),
        "selected_bit_quality_gap": best.get("selected_bit_quality_gap"),
        "weighted_hamming_gap": best.get("weighted_hamming_gap"),
        "selection_rule": "guardrail-first role priority plus selected-bit quality, weighted Hamming, stability and security tie-breaks",
    }


def write_candidate_outputs(rows: list[dict[str, Any]], *, results_dir: str | Path = RESULTS_DIR) -> dict[str, Any]:
    root = Path(results_dir)
    summary = build_margin_summary(rows)
    best = select_best_candidate(rows)
    write_csv(root / "v2_margin_retrain_summary.csv", summary, fieldnames=SUMMARY_FIELDS)
    write_json(root / "v2_best_candidate.json", best)
    pareto_rows = [
        {
            "method_id": f"bqct_margin_v2::{row.get('group_name')}::{row.get('checkpoint_tag')}",
            "method_family": "BQCT-Guided-Margin-Retrain-v2",
            "group_name": row.get("group_name"),
            "checkpoint_tag": row.get("checkpoint_tag"),
            "full1024_gate_eer": row.get("full1024_gate_eer"),
            "allpairs_eer": row.get("allpairs_eer"),
            "overlap_proxy": row.get("overlap_proxy"),
            "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer"),
            "unknown_key_eer": row.get("unknown_key_eer"),
            "revocation": row.get("revocation"),
            "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
            "selected_bit_quality_gap": row.get("selected_bit_quality_gap"),
            "weighted_hamming_gap": row.get("weighted_hamming_gap"),
            "safe_feasible": row.get("safe_feasible"),
            "deploy_feasible": row.get("deploy_feasible"),
            "bqct_role": row.get("bqct_role"),
        }
        for row in rows
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
    ]
    write_csv(root / "v2_pareto_append.csv", pareto_rows)
    return {"summary": summary, "best": best, "pareto_rows": pareto_rows}
