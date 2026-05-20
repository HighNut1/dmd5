from __future__ import annotations

from typing import Any

from load_binary_head_v2_resources import RESULTS_DIR, parse_float, write_csv, write_json


ROLE_PRIORITY = {
    "feature_head_strong_candidate": 1,
    "feature_head_deploy_candidate": 2,
    "recomputed_ctm_promising": 3,
    "feature_head_safe_progress": 4,
    "ctm_compatibility_improved_guardrail_failed": 5,
    "reliability_learning_success_no_eer_gain": 6,
    "tau_unstable": 7,
    "delta_unstable": 8,
    "reliability_collapse": 9,
    "not_candidate": 10,
    "unstable": 11,
    "security_failed": 11,
    "r0_reference": 12,
}


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "trainable_parts",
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
    "delta_z_abs_mean",
    "delta_z_abs_max",
    "z_shift_abs_mean",
    "z_cosine_mean_vs_zbase",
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
        parse_float(row.get("recomputed_ctm_stolen_key_eer")),
        -parse_float(row.get("weighted_hamming_gap")),
        -parse_float(row.get("selected_bit_quality_gap")),
        -parse_float(row.get("reliability_quality_corr")),
        -parse_float(row.get("reliability_ctm_weight_corr")),
        parse_float(row.get("tau_abs_mean")),
        parse_float(row.get("delta_z_abs_mean")),
        -parse_float(row.get("z_cosine_mean_vs_zbase")),
        parse_float(row.get("full1024_gate_eer")),
        parse_float(row.get("allpairs_eer")),
        parse_float(row.get("overlap_proxy")),
        parse_float(row.get("bit_flip_vs_R0")),
        parse_float(row.get("high_conf_bit_flip_020")),
    )


def _maybe_promote_recomputed(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    frozen = parse_float(out.get("frozen_ctm_stolen_key_eer"))
    recomputed = parse_float(out.get("recomputed_ctm_stolen_key_eer"))
    if (
        bool(out.get("safe_feasible"))
        and recomputed < frozen
        and str(out.get("bqct_role")) not in {"feature_head_strong_candidate", "feature_head_deploy_candidate"}
    ):
        out["bqct_role"] = "recomputed_ctm_promising"
        out["candidate_status"] = "candidate"
    return out


def select_best_candidate(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    candidates = [
        _maybe_promote_recomputed(row)
        for row in rows
        if str(row.get("group_name")) != "B0_R0_Z0" and str(row.get("eval_status", "ok")) != "eval_failed"
    ]
    if not candidates:
        return {"available": False, "selection_rule": "no evaluated feature-level Binary Head checkpoint"}
    best = sorted(candidates, key=lambda row: _score_tuple(row, config))[0]
    out = {key: best.get(key) for key in SUMMARY_FIELDS if key in best}
    out.update(
        {
            "available": True,
            "selection_rule": "role priority, deploy/safe feasibility, frozen and recomputed CTM EER, weighted gap, selected-bit quality, reliability correlations, tau/delta stability, raw guardrails and bit drift",
        }
    )
    return out


def write_selection_outputs(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    promoted_rows = [_maybe_promote_recomputed(row) for row in rows]
    best = select_best_candidate(promoted_rows, config)
    summary_rows = [{field: row.get(field) for field in SUMMARY_FIELDS} for row in promoted_rows]
    write_csv(RESULTS_DIR / "ctm_aware_binary_head_v2_summary.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_csv(RESULTS_DIR / "pareto_append_binary_head_v2.csv", summary_rows, fieldnames=SUMMARY_FIELDS)
    write_json(RESULTS_DIR / "best_binary_head_v2_candidate.json", best)
    return best
