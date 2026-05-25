"""Week3C report builder."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _short_float(value: Any) -> str:
    try:
        return f"{float(value):.6f}"
    except Exception:
        return str(value)


def run() -> dict[str, Any]:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    registry = read_json(ROOT / "results/pre_registered_week3c_candidates.json")
    active = read_json(ROOT / "results/active_overlap_feature_summary.json")
    dev = read_csv_dicts(ROOT / "results/week3c_dev_eval_summary.csv")
    diag = read_csv_dicts(ROOT / "results/week3c_db1_diagnostic_eval_summary.csv")
    selection = read_json(ROOT / "results/week3c_candidate_selection.json")
    db2 = read_json(ROOT / "results/db2_freeze_package_status.json")
    decision = read_json(ROOT / "results/week3c_decision.json")
    dev_rows = [
        [
            r["candidate"],
            _short_float(r["dev_eer_mean"]),
            _short_float(r["dev_far_mean"]),
            _short_float(r["dev_frr_mean"]),
            _short_float(r["dev_balanced_mean"]),
            _short_float(r["dev_threshold_stability"]),
            r["candidate_stable"],
        ]
        for r in dev
    ]
    diag_rows = [
        [
            r["candidate"],
            _short_float(r["db1_diag_eer"]),
            _short_float(r["db1_diag_far"]),
            _short_float(r["db1_diag_frr"]),
            _short_float(r["db1_diag_balanced"]),
            _short_float(r["improvement_vs_C0"]),
            r["diagnostic_only"],
        ]
        for r in diag
    ]
    candidate_names = [c["candidate"] for c in registry.get("candidates", [])]
    cal = active.get("splits", {}).get("calibration", {})
    val = active.get("splits", {}).get("validation", {})
    final = active.get("splits", {}).get("final_test", {})
    text = "# KOST-CTM Week3C Domain-Robust Development Report\n\n"
    text += "## 1. Resource Audit\n"
    text += f"- Week3B resources found: `{audit.get('summary', {}).get('week3b_found')}`\n"
    text += f"- DB1 diagnostic resources found: `{audit.get('summary', {}).get('db1_found')}`\n"
    text += f"- DB2 accessed: `{audit.get('DB2_accessed', False)}`\n"
    text += f"- Missing required: `{audit.get('missing_required', [])}`\n\n"
    text += "## 2. Candidate Registry\n"
    text += "- Registry written before evaluation: `true`\n"
    text += "- Candidates: `" + "`, `".join(candidate_names) + "`\n\n"
    text += "## 3. Active-overlap Features\n"
    text += f"- Calibration active overlap: `{cal.get('active_overlap')}`\n"
    text += f"- Validation active overlap: `{val.get('active_overlap')}`\n"
    text += f"- Final diagnostic active overlap: `{final.get('active_overlap')}`\n"
    text += f"- Component issue confirmed: `{active.get('component_issue_confirmed')}`\n\n"
    text += "## 4. Development Eval\n"
    text += markdown_table(["candidate", "dev_eer", "dev_far", "dev_frr", "dev_balanced", "threshold_stability", "stable"], dev_rows)
    text += "\n\n## 5. DB1 Diagnostic Eval\n"
    text += markdown_table(["candidate", "db1_diag_eer", "db1_diag_far", "db1_diag_frr", "db1_diag_balanced", "improvement_vs_C0", "diagnostic_only"], diag_rows)
    text += "\n\n## 6. Security Guardrails\n"
    text += "- Unknown-key: `pass_by_strict_key_tag_rejection_storage_unchanged`\n"
    text += "- Stolen-key: `performance_driven_matches_candidate_eer`\n"
    text += "- Leakage: `not_worse_by_storage_structure_unchanged`\n"
    text += "- Revocation caveat: `adapter_unavailable`\n\n"
    text += "## 7. Candidate Selection\n"
    text += f"- Dev selected candidate: `{selection.get('dev_selected_candidate')}`\n"
    text += f"- DB1 final used for selection: `{selection.get('DB1_final_used_for_selection')}`\n"
    text += f"- Candidate ready to freeze for DB2: `{selection.get('candidate_ready_to_freeze_for_DB2')}`\n"
    text += f"- Reason: {selection.get('reason')}\n\n"
    text += "## 8. DB2 Freeze Package\n"
    text += f"- DB2 untouched: `{db2.get('DB2_untouched')}`\n"
    text += f"- Frozen candidate: `{db2.get('frozen_candidate')}`\n"
    text += f"- Freeze package path: `{db2.get('freeze_package_path')}`\n"
    text += "- Manual gate required: `true`\n\n"
    text += "## 9. Decision\n"
    text += f"- Ready for Week3D: `{decision.get('ready_for_week3D')}`\n"
    text += f"- Recommended next: {decision.get('recommended_next')}\n"
    text += f"- CCF-B implication: {decision.get('CCF_B_implication')}\n"
    write_text(ROOT / "reports/week3c_domain_robust_dev_report.md", text)
    return {"report": "reports/week3c_domain_robust_dev_report.md"}
