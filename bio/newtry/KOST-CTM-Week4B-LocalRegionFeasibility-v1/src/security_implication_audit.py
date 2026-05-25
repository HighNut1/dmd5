"""Security implications of local-region routes."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_csv_dicts, write_json, write_text


def run() -> dict[str, Any]:
    dev = read_csv_dicts(ROOT / "results/local_region_dev_eval_summary.csv")
    best = dev[0] if dev else {}
    token_type = best.get("token_type", "")
    if "24x32" in token_type:
        multiplier = 24
    elif "12x64" in token_type:
        multiplier = 12
    elif "16x64" in token_type:
        multiplier = 16
    else:
        multiplier = None
    payload: dict[str, Any] = {
        "best_token_type": token_type,
        "storage_multiplier_estimate": multiplier,
        "KG_wrapper_applicable_per_token": True,
        "requires_token_level_key_gated_storage": True,
        "leakage_risk": "higher_surface_area_than_single_global_template; requires per-token key gating, permutation, and leakage audit",
        "quorum_matching_changes_assumptions": True,
        "unknown_key_assumption": "strict key/tag rejection must apply to every token and aggregation metadata",
        "stolen_key_assumption": "still performance-driven; local tokens do not solve weak biometric separation by themselves",
        "revocation_implication": "requires per-token versioned salts/keys and cross-version region unlinkability audit",
        "security_implications_manageable": bool(multiplier is not None and multiplier <= 24),
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/security_implication_audit.json", payload)
    text = "# Security Implication Audit\n\n"
    text += f"- Storage multiplier estimate: `{multiplier}`\n"
    text += "- KG wrapper applicable per token: `true`\n"
    text += f"- Leakage risk: {payload['leakage_risk']}\n"
    text += f"- Revocation implication: {payload['revocation_implication']}\n"
    write_text(ROOT / "reports/security_implication_audit.md", text)
    return payload
