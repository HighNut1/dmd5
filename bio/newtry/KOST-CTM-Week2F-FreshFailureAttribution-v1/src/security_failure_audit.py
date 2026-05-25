"""Attribution for fresh security diagnostic failures."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, read_json, write_csv, write_json


def run() -> dict[str, Any]:
    security = read_json(WEEK2 / "results/fresh_security_summary.json", {})
    final_eval = read_json(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_eval.json", {})
    unknown = security.get("unknown_key", {})
    stolen = security.get("stolen_key", {})
    revocation = security.get("revocation", {})
    leakage = security.get("leakage", {})
    rows = [
        {
            "diagnostic": "unknown_key",
            "status": "pass" if unknown.get("unknown_key_pass") else "fail",
            "failure_type": "not_failed",
            "attribution": "strict key/tag rejection still rejects wrong-key access; this is an assumption-backed diagnostic.",
        },
        {
            "diagnostic": "stolen_key",
            "status": "fail" if not stolen.get("stolen_sub7") else "pass",
            "failure_type": "performance_driven",
            "attribution": "stolen-key EER follows the correct-key biometric matcher and rises with fresh EER.",
        },
        {
            "diagnostic": "revocation",
            "status": "unavailable_or_fail",
            "failure_type": "adapter_limitation_or_unconfirmed_failure",
            "attribution": "Week2E adapter did not separately replay versioned revocation keys; pass cannot be claimed.",
        },
        {
            "diagnostic": "leakage",
            "status": "unavailable_or_fail",
            "failure_type": "metric_unavailable_or_unconfirmed_failure",
            "attribution": "no-key NN top-k was not computed by the adapter; leakage-improved cannot be claimed.",
        },
    ]
    write_csv(ROOT / "results/security_failure_summary.csv", rows, ["diagnostic", "status", "failure_type", "attribution"])
    payload: dict[str, Any] = {
        "unknown_key": {
            "pass": unknown.get("unknown_key_pass") is True,
            "why_it_still_passes": "strict reject mode is governed by key/tag validation rather than score separability",
            "caveat": unknown.get("caveat"),
        },
        "stolen_key": {
            "stolen_key_EER": stolen.get("stolen_key_EER"),
            "stolen_sub7": stolen.get("stolen_sub7") is True,
            "performance_driven_failure": True,
            "because_final_fresh_EER_is_high": final_eval.get("fresh_reference_EER"),
        },
        "revocation": {
            "revocation_pass": revocation.get("revocation_pass") is True,
            "metric_unavailable": revocation.get("revocation_metric") is None,
            "classification": "adapter_limitation_or_unconfirmed_failure",
        },
        "leakage": {
            "leakage_improved": leakage.get("leakage_improved") is True,
            "no_key_NN_top1": leakage.get("no_key_NN_top1"),
            "metric_unavailable": leakage.get("no_key_NN_top1") is None,
            "classification": "metric_unavailable_or_unconfirmed_failure",
        },
        "security_failure_type": "mixed: unknown-key passes; stolen-key is performance-driven; revocation/leakage are unavailable or unconfirmed failures",
        "security_guardrails_pass": security.get("security_guardrails_pass") is True,
    }
    write_json(ROOT / "results/security_failure_audit.json", payload)
    return payload

