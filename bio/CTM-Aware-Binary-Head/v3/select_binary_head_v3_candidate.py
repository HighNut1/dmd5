from __future__ import annotations

from typing import Any

from load_binary_head_v3_resources import RESULTS_DIR, parse_float, write_csv, write_json


ROLE_PRIORITY = {
    "strong_binary_head_candidate": 1,
    "deploy_binary_head_candidate": 2,
    "reliability_new_ranking_candidate": 3,
    "tau_effective_candidate": 4,
    "ctm_improved_guardrail_failed": 5,
    "structure_upper_bound_diagnostic": 6,
    "not_candidate": 7,
    "unstable": 8,
    "security_failed": 8,
    "reliability_collapse": 8,
    "r0_reference": 9,
}


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "trainable_parts",
    "hash_head_lr",
    "residual_adapter_lr",
    "alpha_lr",
    "reliability_head_lr",
    "tau_lr",
    "lambda_ctm",
    "lambda_rel",
    "lambda_tau",
    "lambda_delta",
    "lambda_preserve",
    "lambda_selected_preserve",
    "alpha_init",
    "tau_max",
    "full1024_gate_eer",
    "allpairs_eer",
    "genuine_p95",
    "impostor_p5",
    "overlap_proxy",
    "auc",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "z_cosine_mean_vs_R0",
    "z_cosine_mean_vs_zbase",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "selected_bit_drift",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "abs_z_shifted_mean",
    "bit_balance_deviation_mean",
    "bit_entropy_mean",
    "effective_bit_count",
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
    "delta_z_abs_mean",
    "delta_z_abs_max",
    "z_shift_abs_mean",
    "alpha_mean",
    "alpha_abs_max",
    "tau_abs_mean",
    "tau_abs_max",
    "tau_std",
    "tau_selected_abs_mean",
    "reliability_mean",
    "reliability_std",
    "reliability_selected_mean",
    "reliability_quality_corr",
    "reliability_ctm_weight_corr",
    "reliability_collapse_status",
    "tau_drift_status",
    "delta_drift_status",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]


def _score_tuple(row: dict[str, Any], config: dict[str, Any]) -> tuple[Any, ...]:
    del config
    role = str(row.get("bqct_role", "not_candidate"))
    deploy = bool(row.get("deploy_feasible"))
    safe = bool(row.get("safe_feasible"))
    return (
        ROLE_PRIORITY.get(role, 99),
        -int(deploy),
        -int(safe),
        parse_float(row.get("frozen_ctm_stolen_key_eer")),
        parse_float(row.get("recomputed_ctm_stolen_key_eer")),
        -parse_float(row.get("weighted_hamming_gap")),
        -parse_float(row.get("selected_bit_quality_gap")),
        parse_float(row.get("bit_flip_vs_R0")),
        parse_float(row.get("full1024_gate_eer")),
        parse_float(row.get("overlap_proxy")),
        -parse_float(row.get("delta_z_abs_mean")),
        parse_float(row.get("tau_abs_mean")),
    )


def select_best_candidate(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    candidates = [
        row
        for row in rows
        if str(row.get("group_name")) != "G0_R0_Z0" and str(row.get("eval_status", "ok")) != "eval_failed"
    ]
    if not candidates:
        return {"available": False, "selection_rule": "no evaluated V3 Binary Head checkpoint"}
    best = sorted(candidates, key=lambda row: _score_tuple(row, config))[0]
    out = {key: best.get(key) for key in SUMMARY_FIELDS if key in best}
    out.update(
        {
            "available": True,
            "selection_rule": "role priority, deploy/safe feasibility, frozen/recomputed CTM, weighted gap, selected quality, structure movement, raw guardrails, security and bit drift",
        }
    )
    return out


def write_selection_outputs(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    best = select_best_candidate(rows, config)
    summary_rows = [{field: row.get(field) for field in SUMMARY_FIELDS} for row in rows]
    write_csv(RESULTS_DIR / "binary_head_v3_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_binary_head_v3.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_json(RESULTS_DIR / "best_binary_head_v3_candidate.json", best)
    return best
