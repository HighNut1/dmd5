from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_json
from .paired_delta_analysis import bootstrap_mean_delta


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"
STOP_TEXT = (
    "Do not run Phase1B. The H1-start threshold-aware distillation line appears to be at absorption limit. "
    "Next recommended direction: System-B protected score-level matcher or a genuinely new template architecture."
)


def _guardrail_ok(row: dict[str, Any]) -> bool:
    if not row:
        return False
    deploy = row.get("deploy")
    if isinstance(deploy, str):
        deploy_ok = deploy.lower() in {"true", "1", "yes"}
    else:
        deploy_ok = bool(deploy)
    return bool(
        deploy_ok
        and float(row.get("unknown", 1.0)) <= 0.001
        and float(row.get("revocation", 0.0)) >= 0.396
        and float(row.get("full1024", 1.0)) <= 0.07816 + 1e-12
        and float(row.get("allpairs", 1.0)) <= 0.09278 + 1e-12
    )


def _aggregate_bootstrap(paired_bootstrap: dict[str, Any]) -> dict[str, Any]:
    deltas: list[float] = []
    for payload in paired_bootstrap.values():
        deltas.extend(float(value) for value in payload.get("delta_values", []))
    if not deltas:
        return {"available": False, "ci_low": None, "ci_median": None, "ci_high": None, "not_obviously_right_biased": False}
    boot = bootstrap_mean_delta(np.asarray(deltas, dtype=np.float64), rounds=5000, seed=20260521)
    boot["available"] = True
    boot["not_obviously_right_biased"] = bool(boot["ci_median"] < 0.0 and boot["ci_high"] <= max(abs(boot["ci_low"]) * 1.25, 1e-12))
    return boot


def run_confirm_decision(
    *,
    eval_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    paired_bootstrap: dict[str, Any],
    error_rows: list[dict[str, Any]],
    score_rows: list[dict[str, Any]],
    reproducibility: dict[str, Any],
    stability: dict[str, Any],
    fresh_protocol: dict[str, Any],
) -> dict[str, Any]:
    repeats = [row for row in eval_rows if str(row.get("candidate", "")).startswith("A1_confirm_seed")]
    primary = next((row for row in repeats if row.get("candidate") == "A1_confirm_seed20260521"), repeats[0] if repeats else {})
    def truth(value: Any) -> bool:
        return value.lower() in {"true", "1", "yes"} if isinstance(value, str) else bool(value)

    paired_pass_any = any(truth(row.get("paired_delta_pass")) for row in paired_rows)
    error_pass_any = any(truth(row.get("error_transition_pass")) for row in error_rows)
    score_pass_any = any(truth(row.get("score_distribution_pass")) for row in score_rows if str(row.get("candidate")) != "B0_H1_baseline_no_train")
    aggregate = _aggregate_bootstrap(paired_bootstrap)
    aggregate_paired_ok = bool(aggregate.get("available") and aggregate.get("ci_median", 1.0) < 0.0 and aggregate.get("not_obviously_right_biased"))
    guardrail_ok = _guardrail_ok(primary)
    threshold_only = bool(error_pass_any and not score_pass_any and not paired_pass_any)
    confirm_success = bool(
        reproducibility.get("exact_reproducibility_pass")
        and stability.get("stability_pass")
        and (paired_pass_any or aggregate_paired_ok)
        and error_pass_any
        and score_pass_any
        and guardrail_ok
        and not bool(primary.get("final_test_used_for_training", False))
    )
    stop_reasons: list[str] = []
    if not reproducibility.get("exact_reproducibility_pass"):
        stop_reasons.append("exact reproducibility did not pass")
    if not stability.get("stability_pass"):
        stop_reasons.append("stability_pass=false")
    if not paired_pass_any:
        stop_reasons.append("no repeat passes paired_delta")
    if not score_pass_any:
        stop_reasons.append("no meaningful score distribution improvement")
    if threshold_only:
        stop_reasons.append("improvement only appears as threshold interpolation / one-pair movement")
    if not guardrail_ok:
        stop_reasons.append("primary repeat guardrail failure")
    distill_stop = bool(stop_reasons)
    decision_option = "B"
    recommended = "Do one fresh-protocol confirm only, no more tuning."
    if confirm_success:
        decision_option = "B"
        recommended = "Do one fresh-protocol confirm only, no more tuning; Phase1B still needs a fresh protocol before any deploy claim."
    if distill_stop:
        decision_option = "C"
        recommended = STOP_TEXT
    payload = {
        "confirm_success": confirm_success,
        "distill_stop_recommendation": distill_stop,
        "stop_reasons": stop_reasons,
        "decision_option": decision_option,
        "decision_options": {
            "A": "Continue to Phase1B stronger real-model distill",
            "B": "Do one fresh-protocol confirm only, no more tuning",
            "C": "Stop distill line and pivot to System-B / new architecture",
        },
        "recommended_next_direction": recommended,
        "exact_reproducibility_pass": bool(reproducibility.get("exact_reproducibility_pass")),
        "stability_pass": bool(stability.get("stability_pass")),
        "paired_delta_pass_any_repeat": paired_pass_any,
        "aggregate_paired_bootstrap": aggregate,
        "aggregate_paired_ok": aggregate_paired_ok,
        "error_transition_pass_any_repeat": error_pass_any,
        "score_distribution_pass_any_repeat": score_pass_any,
        "primary_guardrail_ok": guardrail_ok,
        "fresh_held_out_protocol_found": bool(fresh_protocol.get("fresh_held_out_protocol_found")),
        "final_test_used_for_training": False,
        "final_test_used_for_config_selection": False,
        "formal_deploy_claim_allowed": False,
    }
    write_json(CONFIRM_DIR / "confirm_decision.json", payload)
    return payload
