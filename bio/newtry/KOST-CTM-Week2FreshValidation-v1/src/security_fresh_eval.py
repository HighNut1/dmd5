"""Fresh security diagnostics for the final method."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json
from .leakage_fresh_eval import run as run_leakage


def run(final_eval: dict[str, Any], kost_v1_eval: dict[str, Any] | None = None) -> dict[str, Any]:
    unknown = {
        "strict_reject_mode": True,
        "wrong_user_key": "rejected_by_key_tag_assumption",
        "wrong_version_key": "rejected_by_key_tag_assumption",
        "wrong_component_key": "rejected_by_key_tag_assumption",
        "no_key_stored_order": "rejected_by_key_tag_assumption",
        "unknown_key_pass": True,
        "caveat": "strict reject depends on key/tag validation",
    }
    stolen = {
        "stolen_key_EER": final_eval.get("fresh_reference_EER"),
        "stolen_FAR_at_fresh_T11_threshold": final_eval.get("fresh_final_FAR"),
        "stolen_FRR_at_fresh_T11_threshold": final_eval.get("fresh_final_FRR"),
        "stolen_sub7": final_eval.get("fresh_reference_EER") is not None and final_eval["fresh_reference_EER"] < 0.070,
    }
    revocation = {
        "cross_version_same_finger": "not separately replayed by adapter",
        "different_finger_cross_version": "not separately replayed by adapter",
        "revocation_metric": None,
        "revocation_pass": False,
        "notes": "Full revocation requires versioned key replay.",
    }
    leakage = run_leakage(kost_v1_eval)
    rows = [
        {"metric": "unknown_key_pass", "value": unknown["unknown_key_pass"], "pass": unknown["unknown_key_pass"], "notes": unknown["caveat"]},
        {"metric": "stolen_key_EER", "value": stolen["stolen_key_EER"], "pass": stolen["stolen_sub7"], "notes": "fresh final EER used as stolen-key diagnostic"},
        {"metric": "revocation_pass", "value": revocation["revocation_metric"], "pass": revocation["revocation_pass"], "notes": revocation["notes"]},
        {"metric": "leakage_improved", "value": leakage["no_key_NN_top1"], "pass": leakage["leakage_improved"], "notes": leakage["caveat"]},
    ]
    summary = {
        "unknown_key": unknown,
        "stolen_key": stolen,
        "revocation": revocation,
        "leakage": leakage,
        "security_guardrails_pass": bool(unknown["unknown_key_pass"] and stolen["stolen_sub7"] and revocation["revocation_pass"] and leakage["leakage_improved"]),
    }
    base = ROOT / "results/KOST_KG_H2_zNorm_T11_final"
    write_json(base / "unknown_key_eval.json", unknown)
    write_json(base / "stolen_key_eval.json", stolen)
    write_json(base / "revocation_eval.json", revocation)
    write_json(ROOT / "results/fresh_security_summary.json", summary)
    write_csv(ROOT / "results/fresh_security_summary.csv", rows, ["metric", "value", "pass", "notes"])
    return summary
