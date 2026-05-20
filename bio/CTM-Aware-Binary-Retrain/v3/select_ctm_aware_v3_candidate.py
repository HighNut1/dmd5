from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_ctm_aware_v3_resources import RESULTS_DIR, parse_float, write_csv, write_json


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "lr",
    "lambda_g",
    "lambda_i",
    "lambda_tail",
    "lambda_preserve",
    "lambda_selected_preserve",
    "m_gap",
    "topK_genuine",
    "topK_impostor",
    "num_genuine_pairs_mean",
    "num_impostor_pairs_mean",
    "num_hard_genuine_mean",
    "num_hard_impostor_mean",
    "pair_loss_active_ratio",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "selected_bit_genuine_distance",
    "selected_bit_impostor_distance",
    "selected_bit_quality_gap",
    "weighted_hamming_genuine_mean",
    "weighted_hamming_impostor_mean",
    "weighted_hamming_gap",
    "hard_genuine_mean",
    "hard_impostor_mean",
    "genuine_p90",
    "impostor_p10",
    "tail_gap",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "distance_to_gate_guardrail",
    "distance_to_allpairs_guardrail",
    "distance_to_overlap_guardrail",
    "distance_to_deploy_guardrail",
    "notes",
]

ROLE_PRIORITY = {
    "ctm_aware_v3_strong_candidate": 0,
    "deploy_hardtail_repaired_candidate": 1,
    "deploy_tie_guardrail_repaired": 2,
    "safe_guardrail_repair_progress": 3,
    "ctm_compatibility_retained_but_guardrail_failed": 4,
    "preserve_too_strong_loss_of_ctm_gain": 5,
    "no_preserve_tradeoff_confirmed": 6,
    "not_candidate": 7,
    "unstable": 8,
    "security_failed": 9,
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
        and str(row.get("eval_status", "ok")) == "ok"
    ]


def _candidate_status(role: str, group_name: str, eval_status: str = "ok") -> str:
    if group_name in {"R0_eval", "Z0_no_train_export"}:
        return "reference"
    if eval_status != "ok":
        return "eval_failed"
    if role in {"ctm_aware_v3_strong_candidate", "deploy_hardtail_repaired_candidate", "deploy_tie_guardrail_repaired", "safe_guardrail_repair_progress"}:
        return "candidate"
    if role == "preserve_too_strong_loss_of_ctm_gain":
        return "guardrail_repaired_no_weighted_gain"
    if role in {"unstable", "security_failed"}:
        return "rejected"
    return "diagnostic_only"


def _pair_aggregate(pair_rows: list[dict[str, Any]], group_name: str, batch_idx: int) -> dict[str, Any]:
    selected = [
        row
        for row in pair_rows
        if str(row.get("group_name")) == str(group_name)
        and parse_float(row.get("batch_idx")) <= float(batch_idx)
    ]
    if not selected:
        return {
            "num_genuine_pairs_mean": math.nan,
            "num_impostor_pairs_mean": math.nan,
            "num_hard_genuine_mean": math.nan,
            "num_hard_impostor_mean": math.nan,
            "pair_loss_active_ratio": math.nan,
        }
    return {
        "num_genuine_pairs_mean": float(sum(parse_float(row.get("num_genuine_pairs")) for row in selected) / len(selected)),
        "num_impostor_pairs_mean": float(sum(parse_float(row.get("num_impostor_pairs")) for row in selected) / len(selected)),
        "num_hard_genuine_mean": float(sum(parse_float(row.get("num_hard_genuine")) for row in selected) / len(selected)),
        "num_hard_impostor_mean": float(sum(parse_float(row.get("num_hard_impostor")) for row in selected) / len(selected)),
        "pair_loss_active_ratio": float(sum(1.0 if _as_bool(row.get("pair_loss_active")) else 0.0 for row in selected) / len(selected)),
    }


def build_ctm_aware_summary(rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for row in rows:
        batch_idx_float = parse_float(row.get("batch_idx"))
        batch_idx = int(batch_idx_float) if not math.isnan(batch_idx_float) else 0
        item = {field: row.get(field, "") for field in SUMMARY_FIELDS}
        item.update(_pair_aggregate(pair_rows, str(row.get("group_name")), batch_idx))
        item["candidate_status"] = _candidate_status(str(item.get("bqct_role", "not_candidate")), str(item.get("group_name")), str(row.get("eval_status", "ok")))
        summary.append(item)
    return summary


def _best_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    return (
        ROLE_PRIORITY.get(role, 99),
        -int(_as_bool(row.get("deploy_feasible"))),
        -int(_as_bool(row.get("safe_feasible"))),
        -parse_float(row.get("weighted_hamming_gap", -math.inf)),
        -parse_float(row.get("selected_bit_quality_gap", -math.inf)),
        parse_float(row.get("distance_to_deploy_guardrail", math.inf)),
        parse_float(row.get("distance_to_gate_guardrail", math.inf)),
        parse_float(row.get("distance_to_allpairs_guardrail", math.inf)),
        parse_float(row.get("distance_to_overlap_guardrail", math.inf)),
        -parse_float(row.get("tail_gap", -math.inf)),
        parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
        parse_float(row.get("bit_flip_vs_R0", math.inf)),
        parse_float(row.get("high_conf_bit_flip_020", math.inf)),
        -parse_float(row.get("pair_loss_active_ratio", -math.inf)),
    )


def select_best_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = _candidate_rows(summary_rows)
    if not candidates:
        return {
            "available": False,
            "group_name": None,
            "checkpoint_tag": None,
            "bqct_role": None,
            "reason": "no evaluated CTM-aware checkpoint",
        }
    best = sorted(candidates, key=_best_sort_key)[0]
    payload = {key: best.get(key) for key in SUMMARY_FIELDS}
    payload.update(
        {
            "available": True,
            "selection_rule": "role priority, deploy/safe feasibility, weighted gap, selected-bit quality, CTM EER, raw gate/allpairs/overlap, security, stability and pair-loss activity",
        }
    )
    return payload


def write_candidate_outputs(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    pair_rows: list[dict[str, Any]] | None = None,
    results_dir: str | Path = RESULTS_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(results_dir)
    pair_rows = pair_rows or []
    summary = build_ctm_aware_summary(rows, pair_rows)
    best = select_best_candidate(summary)
    write_csv(root / "ctm_aware_v3_summary.csv", summary, fieldnames=SUMMARY_FIELDS)
    write_json(root / "best_ctm_aware_v3_candidate.json", best)
    pareto_rows = [
        {
            "method_id": f"ctm_aware_v3::{row.get('group_name')}::{row.get('checkpoint_tag')}",
            "group_name": row.get("group_name"),
            "checkpoint_tag": row.get("checkpoint_tag"),
            "full1024_gate_eer": row.get("full1024_gate_eer"),
            "allpairs_eer": row.get("allpairs_eer"),
            "overlap_proxy": row.get("overlap_proxy"),
            "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer"),
            "unknown_key_eer": row.get("unknown_key_eer"),
            "revocation": row.get("revocation"),
            "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
            "weighted_hamming_gap": row.get("weighted_hamming_gap"),
            "selected_bit_quality_gap": row.get("selected_bit_quality_gap"),
            "tail_gap": row.get("tail_gap"),
            "distance_to_deploy_guardrail": row.get("distance_to_deploy_guardrail"),
            "safe_feasible": row.get("safe_feasible"),
            "deploy_feasible": row.get("deploy_feasible"),
            "bqct_role": row.get("bqct_role"),
        }
        for row in summary
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
    ]
    write_csv(root / "pareto_append_ctm_aware_v3.csv", pareto_rows)
    return summary, best
