"""Final Week8C report."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text, yes


def run(config: dict[str, Any], phase: str) -> str:
    resources = read_json(ROOT / "results/resource_audit.json")
    assets = read_json(ROOT / "results/approved_asset_gate.json")
    e0 = read_json(ROOT / "results/e0_replay_gate.json")
    registry = read_csv_dicts(ROOT / "results/experiment_registry.csv")
    dev = read_csv_dicts(ROOT / "results/dev_eval_summary.csv")
    diag = read_csv_dicts(ROOT / "results/db1_diagnostic_eval_summary.csv")
    security = read_json(ROOT / "results/security_audit_summary.json")
    decision = read_json(ROOT / "results/week8c_decision.json")
    lines = [
        "# ACP-KOST-v1 Week8C Final Report",
        "",
        "## Goal",
        f"- week8c_goal: {config['decision']['week8c_goal']}",
        "- week8c_not_required_to_beat_p1: true",
        "- p1_role: frozen absolute anchor only",
        "",
        "## Resource / Safety",
        f"- phase: {phase}",
        f"- blocking issue: {yes(resources.get('blocking_issue'))}",
        f"- approved assets: {assets.get('approved_asset_count', 0)}",
        f"- DeepPrint/flx approved: {yes(assets.get('deepprint_flx_approved'))}",
        f"- DB2 accessed: {yes(decision.get('DB2_accessed'))}",
        f"- DB1 final used for training: {yes(decision.get('DB1_final_used_for_training'))}",
        f"- DB1 final used for selection: {yes(decision.get('DB1_final_used_for_selection'))}",
        f"- P1 used as initialization: {yes(decision.get('P1_used_as_initialization'))}",
        f"- network access: {yes(decision.get('network_access'))}",
        "",
        "## E0 Replay Hard Gate",
        f"- e0_replay_pass: {yes(e0.get('e0_replay_pass'))}",
        f"- stop_reason: {e0.get('stop_reason', '')}",
        f"- E0 dev balanced: {fmt_float(e0.get('e0_dev_balanced'))}",
        f"- E0 diagnostic balanced: {fmt_float(e0.get('e0_diag_balanced'))}",
        "",
        "## Experiment Registry",
        markdown_table(["experiment", "name", "status", "training", "max_steps"], [[r.get("experiment_id"), r.get("name"), r.get("status"), r.get("training"), r.get("max_steps")] for r in registry]),
        "",
        "## Dev Evaluation",
        markdown_table(["experiment", "dev_balanced", "improvement_vs_E0", "status"], [[r.get("experiment_id"), fmt_float(r.get("composite_dev_balanced")), fmt_float(r.get("improvement_vs_E0")), r.get("status")] for r in dev]),
        "",
        "## DB1 Diagnostic Evaluation",
        markdown_table(["experiment", "diag_balanced", "diagnostic_only", "status"], [[r.get("experiment_id"), fmt_float(r.get("db1_diag_balanced")), r.get("diagnostic_only"), r.get("status")] for r in diag]),
        "",
        "## Security Audit",
        f"- correct/wrong/no-key outputs written: {yes(security.get('correct_key_wrong_key_no_key_written'))}",
        "- linkability placeholder: non_claim",
        "- MI placeholder: non_claim",
        "",
        "## Decision",
        f"- stop_current_family: {yes(decision.get('stop_current_family'))}",
        f"- stop_reason: {decision.get('stop_reason', '')}",
        f"- dev_overfit_warning_any: {yes(decision.get('dev_overfit_warning_any'))}",
        f"- candidate_ready_for_freeze: {yes(decision.get('candidate_ready_for_freeze'))}",
        f"- candidate_ready_for_db2: {yes(decision.get('candidate_ready_for_db2'))}",
        f"- freeze_candidate: {decision.get('freeze_candidate', '')}",
    ]
    text = "\n".join(lines) + "\n"
    write_text(ROOT / "reports/week8c_acp_kost_final_report.md", text)
    return text
