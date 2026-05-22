from __future__ import annotations

from typing import Any

from . import (
    METHOD_NAME,
    NOTICE,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    as_bool,
    as_float,
    first_row,
    load_json,
    read_csv,
    write_csv,
    write_json,
)


def _max_metric(rows: list[dict[str, Any]], key: str, reliable_only: bool) -> float | None:
    vals = []
    for row in rows:
        if reliable_only and as_bool(row.get("sample_size_warning"), False):
            continue
        value = as_float(row.get(key), None)
        if value is not None:
            vals.append(value)
    return max(vals) if vals else None


def run() -> dict[str, Any]:
    final_eval = load_json(PHASE2D_RESULTS / "final_confirm_eval.json")
    security = load_json(PHASE2D_RESULTS / "security_confirm_summary.json")
    bootstrap = load_json(PHASE2D_RESULTS / "bootstrap_stability.json")
    decision = load_json(PHASE2D_RESULTS / "phase2d_decision.json")
    fresh = load_json(PHASE2D_RESULTS / "fresh_protocol_feasibility.json")
    threshold_replay = first_row(PHASE2D_RESULTS / "threshold_replay_summary.csv")
    subgroup_rows = read_csv(PHASE2D_RESULTS / "subgroup_stability.csv")

    metrics = {
        "notice": NOTICE,
        "method": METHOD_NAME,
        "performance": {
            "reference_eer": final_eval.get("final_reference_eer"),
            "allpairs": final_eval.get("allpairs_eer"),
            "final_far_at_frozen_threshold": final_eval.get("final_far"),
            "final_frr_at_frozen_threshold": final_eval.get("final_frr"),
            "balanced_error": final_eval.get("final_balanced_error"),
            "far_frr_gap": final_eval.get("final_far_frr_gap"),
        },
        "threshold": {
            "threshold": final_eval.get("threshold"),
            "protocol": final_eval.get("threshold_protocol"),
            "target_dev_far": 0.010,
            "dev_far": as_float(threshold_replay.get("dev_far"), 0.010),
            "dev_frr": as_float(threshold_replay.get("dev_frr"), 0.000051),
            "threshold_transfer_pass": final_eval.get("threshold_transfer_pass"),
        },
        "security": {
            "unknown_pass": security.get("unknown_pass"),
            "stolen_sub7": security.get("stolen_sub7"),
            "revocation_pass": security.get("revocation_pass"),
            "leakage_improved": security.get("leakage_improved"),
            "no_key_nn_top1": security.get("no_key_NN_top1"),
            "revocation": security.get("revocation"),
        },
        "stability": {
            "bootstrap_balanced_CI95": bootstrap.get("balanced_CI95"),
            "bootstrap_far_CI95": bootstrap.get("FAR_CI95"),
            "bootstrap_frr_CI95": bootstrap.get("FRR_CI95"),
            "bootstrap_stability_pass": bootstrap.get("bootstrap_stability_pass"),
            "subgroup_reliable_worst_far": _max_metric(subgroup_rows, "FAR", reliable_only=True),
            "subgroup_reliable_worst_frr": _max_metric(subgroup_rows, "FRR", reliable_only=True),
            "subgroup_worst_far_all": _max_metric(subgroup_rows, "FAR", reliable_only=False),
            "subgroup_worst_frr_all": _max_metric(subgroup_rows, "FRR", reliable_only=False),
        },
        "limitations": {
            "formal_deploy_claim_allowed": decision.get("formal_deploy_claim_allowed"),
            "fresh_protocol_available": fresh.get("fresh_protocol_available"),
            "with_key_invertibility_risk_remains": True,
            "small_finger_subgroup_warnings": True,
        },
    }
    write_json(RESULTS_DIR / "final_candidate_metrics.json", metrics)

    row = {
        "method": METHOD_NAME,
        "reference_eer": metrics["performance"]["reference_eer"],
        "allpairs": metrics["performance"]["allpairs"],
        "final_far": metrics["performance"]["final_far_at_frozen_threshold"],
        "final_frr": metrics["performance"]["final_frr_at_frozen_threshold"],
        "balanced_error": metrics["performance"]["balanced_error"],
        "far_frr_gap": metrics["performance"]["far_frr_gap"],
        "threshold": metrics["threshold"]["threshold"],
        "threshold_protocol": metrics["threshold"]["protocol"],
        "dev_far": metrics["threshold"]["dev_far"],
        "dev_frr": metrics["threshold"]["dev_frr"],
        "threshold_transfer_pass": metrics["threshold"]["threshold_transfer_pass"],
        "unknown_pass": metrics["security"]["unknown_pass"],
        "stolen_sub7": metrics["security"]["stolen_sub7"],
        "revocation_pass": metrics["security"]["revocation_pass"],
        "leakage_improved": metrics["security"]["leakage_improved"],
        "no_key_nn_top1": metrics["security"]["no_key_nn_top1"],
        "bootstrap_stability_pass": metrics["stability"]["bootstrap_stability_pass"],
        "formal_deploy_claim_allowed": metrics["limitations"]["formal_deploy_claim_allowed"],
        "fresh_protocol_available": metrics["limitations"]["fresh_protocol_available"],
    }
    write_csv(RESULTS_DIR / "final_candidate_metrics.csv", [row])
    return metrics
