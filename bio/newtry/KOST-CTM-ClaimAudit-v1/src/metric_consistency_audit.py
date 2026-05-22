from __future__ import annotations

from typing import Any

from . import (
    CANONICAL,
    FINAL_PAPER,
    FINAL_REPORTS,
    FINAL_RESULTS,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    as_bool,
    as_float,
    contains_number,
    load_json,
    read_csv,
    text_files,
    write_csv,
    write_json,
)


def _num_check(name: str, canonical: float, values: dict[str, Any], tolerance: float = 5e-7) -> dict[str, Any]:
    diffs = {}
    ok = True
    for source, value in values.items():
        observed = as_float(value, None)
        diff = None if observed is None else abs(observed - canonical)
        diffs[source] = diff
        if observed is None or diff is None or diff > tolerance:
            ok = False
    return {"metric": name, "canonical": canonical, "observed": values, "diffs": diffs, "status": "pass" if ok else "fail"}


def run() -> dict[str, Any]:
    registry = load_json(FINAL_RESULTS / "final_candidate_registry.json")
    metrics = load_json(FINAL_RESULTS / "final_candidate_metrics.json")
    decision = load_json(FINAL_RESULTS / "final_decision.json")
    phase2d_final = load_json(PHASE2D_RESULTS / "final_confirm_eval.json")
    phase2d_security = load_json(PHASE2D_RESULTS / "security_confirm_summary.json")

    rows: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []
    checks.append({"metric": "method_name", "canonical": CANONICAL["method_name"], "observed": {"registry": registry.get("method_name"), "decision": decision.get("final_candidate_name")}, "status": "pass" if registry.get("method_name") == CANONICAL["method_name"] and decision.get("final_candidate_name") == CANONICAL["method_name"] else "fail"})
    checks.extend([
        _num_check("reference_eer", CANONICAL["reference_eer"], {"final_metrics": metrics["performance"]["reference_eer"], "phase2d": phase2d_final["final_reference_eer"]}),
        _num_check("allpairs", CANONICAL["allpairs"], {"final_metrics": metrics["performance"]["allpairs"], "phase2d": phase2d_final["allpairs_eer"]}),
        _num_check("final_far", CANONICAL["final_far"], {"final_metrics": metrics["performance"]["final_far_at_frozen_threshold"], "phase2d": phase2d_final["final_far"]}),
        _num_check("final_frr", CANONICAL["final_frr"], {"final_metrics": metrics["performance"]["final_frr_at_frozen_threshold"], "phase2d": phase2d_final["final_frr"]}),
        _num_check("balanced", CANONICAL["balanced"], {"final_metrics": metrics["performance"]["balanced_error"], "phase2d": phase2d_final["final_balanced_error"]}),
        _num_check("threshold", CANONICAL["threshold"], {"registry": registry["threshold"], "phase2d": phase2d_final["threshold"]}, tolerance=1e-12),
        _num_check("no_key_nn_top1", CANONICAL["no_key_nn_top1"], {"final_metrics": metrics["security"]["no_key_nn_top1"], "phase2d_security": phase2d_security["no_key_NN_top1"]}, tolerance=5e-7),
    ])
    bool_checks = {
        "threshold_transfer_pass": (CANONICAL["threshold_transfer_pass"], [metrics["threshold"]["threshold_transfer_pass"], phase2d_final["threshold_transfer_pass"]]),
        "unknown_pass": (CANONICAL["unknown_pass"], [metrics["security"]["unknown_pass"], phase2d_security["unknown_pass"]]),
        "stolen_sub7": (CANONICAL["stolen_sub7"], [metrics["security"]["stolen_sub7"], phase2d_security["stolen_sub7"]]),
        "revocation_pass": (CANONICAL["revocation_pass"], [metrics["security"]["revocation_pass"], phase2d_security["revocation_pass"]]),
        "leakage_improved": (CANONICAL["leakage_improved"], [metrics["security"]["leakage_improved"], phase2d_security["leakage_improved"]]),
        "formal_deploy_claim_allowed": (CANONICAL["formal_deploy_claim_allowed"], [decision["formal_deploy_claim_allowed"], metrics["limitations"]["formal_deploy_claim_allowed"]]),
        "fresh_validation_required": (CANONICAL["fresh_validation_required"], [decision["fresh_validation_required"]]),
    }
    for name, (canonical, values) in bool_checks.items():
        ok = all(as_bool(value) == canonical for value in values)
        checks.append({"metric": name, "canonical": canonical, "observed": values, "status": "pass" if ok else "fail"})

    text = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in text_files([FINAL_REPORTS, FINAL_PAPER]))
    text_warnings = []
    for key in ("reference_eer", "allpairs", "final_far", "final_frr", "balanced"):
        if not contains_number(text, float(CANONICAL[key]), digits=6):
            text_warnings.append(f"{key} not found in report/paper text with expected rounding")

    for check in checks:
        rows.append({"metric": check["metric"], "canonical": check["canonical"], "status": check["status"], "observed": check["observed"]})

    failures = [row["metric"] for row in rows if row["status"] == "fail"]
    payload = {
        "canonical_metrics_all_consistent": not failures,
        "checks": checks,
        "warnings": text_warnings,
        "failures": failures,
    }
    write_csv(RESULTS_DIR / "metric_consistency_audit.csv", rows)
    write_json(RESULTS_DIR / "metric_consistency_audit.json", payload)
    return payload
