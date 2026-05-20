from __future__ import annotations

import math
from typing import Any

from load_binary_head_resources import RESULTS_DIR, parse_float, write_csv, write_json


ROLE_PRIORITY = {
    "binary_head_strong_candidate": 1,
    "deploy_binary_head_candidate": 2,
    "ctm_compatibility_improved_guardrail_failed": 3,
    "reliability_success_no_eer_gain": 4,
    "tau_unstable": 5,
    "reliability_collapse": 6,
    "not_candidate": 7,
    "unstable": 8,
    "security_failed": 8,
    "r0_reference": 9,
}


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "trainable_parts",
    "z_head_lr",
    "reliability_head_lr",
    "tau_lr",
    "lambda_ctm",
    "lambda_rel",
    "lambda_tau",
    "lambda_preserve",
    "lambda_selected_preserve",
    "tau_max",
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
    "tau_abs_mean",
    "tau_abs_max",
    "tau_std",
    "tau_selected_abs_mean",
    "reliability_mean",
    "reliability_std",
    "reliability_selected_mean",
    "reliability_quality_corr",
    "reliability_ctm_weight_corr",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]


def _score_tuple(row: dict[str, Any], config: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    deploy = bool(row.get("deploy_feasible"))
    safe = bool(row.get("safe_feasible"))
    return (
        ROLE_PRIORITY.get(role, 99),
        -int(deploy),
        -int(safe),
        parse_float(row.get("frozen_ctm_stolen_key_eer")),
        -parse_float(row.get("weighted_hamming_gap")),
        -parse_float(row.get("selected_bit_quality_gap")),
        -parse_float(row.get("reliability_quality_corr")),
        -parse_float(row.get("reliability_ctm_weight_corr")),
        parse_float(row.get("tau_abs_mean")),
        parse_float(row.get("tau_abs_max")),
        parse_float(row.get("full1024_gate_eer")),
        parse_float(row.get("allpairs_eer")),
        parse_float(row.get("overlap_proxy")),
        parse_float(row.get("bit_flip_vs_R0")),
        parse_float(row.get("high_conf_bit_flip_020")),
    )


def select_best_candidate(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    candidates = [row for row in rows if str(row.get("group_name")) != "B0_R0_Z0" and str(row.get("eval_status", "ok")) != "eval_failed"]
    if not candidates:
        return {"available": False, "selection_rule": "no evaluated Binary Head checkpoint"}
    best = sorted(candidates, key=lambda row: _score_tuple(row, config))[0]
    out = {key: best.get(key) for key in SUMMARY_FIELDS if key in best}
    out.update(
        {
            "available": True,
            "selection_rule": "role priority, deploy/safe feasibility, CTM EER, weighted gap, selected-bit quality, reliability correlations, tau stability, gate/allpairs/overlap and bit drift",
        }
    )
    return out


def write_selection_outputs(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    best = select_best_candidate(rows, config)
    summary_rows = [{field: row.get(field) for field in SUMMARY_FIELDS} for row in rows]
    write_csv(RESULTS_DIR / "ctm_aware_binary_head_v1_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_binary_head_v1.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_json(RESULTS_DIR / "best_binary_head_candidate.json", best)
    return best
