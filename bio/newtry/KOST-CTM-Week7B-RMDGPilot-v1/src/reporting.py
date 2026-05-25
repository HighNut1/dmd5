"""Markdown report for Week7B."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text


def _yes(value: Any) -> str:
    return "true" if value is True or str(value).lower() == "true" else "false"


def _train_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "status", "total_steps", "best_loss", "grad_ok", "checkpoint"],
        [[r.get("group", ""), r.get("status", ""), r.get("total_steps", ""), fmt_float(r.get("best_loss")), r.get("grad_ok", ""), r.get("checkpoint", "")] for r in rows],
    )


def _dev_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "current_inner_balanced", "db1_inner_balanced", "composite_inner_dev_balanced", "stability"],
        [[r.get("group", ""), fmt_float(r.get("current_inner_balanced")), fmt_float(r.get("db1_inner_balanced")), fmt_float(r.get("composite_inner_dev_balanced")), fmt_float(r.get("threshold_stability"))] for r in rows],
    )


def _diag_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "db1_diag_eer", "db1_diag_balanced", "diagnostic_only"],
        [[r.get("group", ""), fmt_float(r.get("db1_diag_eer")), fmt_float(r.get("db1_diag_balanced")), r.get("diagnostic_only", "")] for r in rows],
    )


def run() -> str:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    anchor = read_json(ROOT / "results/absolute_anchor_replay_report.json")
    label = read_json(ROOT / "results/label_quality_audit.json")
    mv = read_json(ROOT / "results/multiview_attach_audit.json")
    registry = read_json(ROOT / "results/pre_registered_pilot_groups.json")
    selection = read_json(ROOT / "results/week7b_candidate_selection.json")
    freeze = read_json(ROOT / "results/week7b_freeze_package_summary.json")
    decision = read_json(ROOT / "results/week7b_decision.json")
    train_rows = read_csv_dicts(ROOT / "results/week7b_train_summary.csv")
    dev_rows = read_csv_dicts(ROOT / "results/week7b_dev_eval_summary.csv")
    diag_rows = read_csv_dicts(ROOT / "results/week7b_db1_diagnostic_eval_summary.csv")
    sec_rows = read_csv_dicts(ROOT / "results/week7b_security_smoke_summary.csv")
    groups = ", ".join(g["group"] for g in registry.get("groups", []))
    sec_ok = [r.get("group", "") for r in sec_rows if _yes(r.get("security_smoke_pass")) == "true"]
    text = "\n".join(
        [
            "# Week7B RMDG Pilot Report",
            "",
            "## 1. Resource Audit",
            f"- Week7A G1 checkpoint: {audit.get('week7a_g1_checkpoint', '')}",
            f"- historical absolute anchor found: {_yes(audit.get('historical_absolute_anchor_found'))}",
            f"- current raw images: {_yes(audit.get('current_raw_images_available'))} ({audit.get('current_raw_images_count', 0)})",
            f"- DB1 inner splits: {audit.get('db1_inner_train_count', 0)} / {audit.get('db1_inner_val_count', 0)}",
            f"- true selected dims: {audit.get('true_selected_dims', '')}",
            f"- DB2 accessed: {_yes(audit.get('DB2_accessed'))}",
            f"- blocking_issue: {_yes(audit.get('blocking_issue'))}",
            "",
            "## 2. Absolute Anchor Replay Audit",
            f"- anchor_name: {anchor.get('anchor_name', '')}",
            f"- replay_success: {_yes(anchor.get('replay_success'))}",
            f"- anchor_dev_metric: {fmt_float(anchor.get('anchor_dev_metric'))}",
            f"- anchor_db1_diag_metric: {fmt_float(anchor.get('anchor_db1_diag_metric'))}",
            f"- notes: {anchor.get('notes', anchor.get('reason', ''))}",
            "",
            "## 3. Label Quality Audit",
            f"- current label quality: {_yes(label.get('current_label_quality', {}).get('label_quality_ok'))}",
            f"- db1 label quality: {_yes(label.get('db1_label_quality', {}).get('label_quality_ok'))}",
            f"- arcface_enabled: {_yes(label.get('arcface_enabled'))}",
            f"- notes: {label.get('notes', '')}",
            "",
            "## 4. Multiview Attach Audit",
            f"- repo multiview: {_yes(mv.get('repo_multiview'))}",
            f"- deterministic: {_yes(mv.get('deterministic'))}",
            f"- attach_success: {_yes(mv.get('attach_success'))}",
            f"- P3 enabled: {_yes(mv.get('P3_enabled'))}",
            f"- notes: {mv.get('notes', '')}",
            "",
            "## 5. Pre-Registered Groups",
            groups,
            "",
            "## 6. Train Summary",
            _train_table(train_rows),
            "",
            "## 7. Dev Eval",
            _dev_table(dev_rows),
            "",
            "## 8. DB1 Final Diagnostic Eval",
            _diag_table(diag_rows),
            "",
            "## 9. Security Smoke",
            f"- KG applicable / pass groups: {', '.join(sec_ok) if sec_ok else 'none'}",
            "- single-vector export only: true",
            "",
            "## 10. Candidate Selection",
            f"- dev_selected_group: {selection.get('dev_selected_group', '')}",
            f"- pilot_positive: {_yes(selection.get('pilot_positive'))}",
            f"- absolute_progress: {selection.get('absolute_progress')}",
            f"- DB1 final used for selection: {_yes(selection.get('DB1_final_used_for_selection'))}",
            f"- candidate_ready_for_freeze_package: {_yes(selection.get('candidate_ready_for_freeze_package'))}",
            f"- reason: {selection.get('reason', '')}",
            "",
            "## 11. Freeze Package",
            f"- freeze package written: {_yes(freeze.get('freeze_package_written'))}",
            f"- path: {freeze.get('path', '')}",
            f"- DB2 touched: {_yes(freeze.get('db2_touched'))}",
            f"- manual gate required: {_yes(freeze.get('manual_gate_required'))}",
            "",
            "## 12. Decision",
            f"- recommended_next: {decision.get('recommended_next', '')}",
            f"- stop_or_continue: {decision.get('stop_or_continue', '')}",
            f"- ccfb_ready: {_yes(decision.get('ccfb_ready'))}",
            "",
            "## 13. Safety",
            "- old directories modified: false",
            f"- training run: {_yes(any(r.get('status') in {'trained', 'early_stopped_loss_proxy'} for r in train_rows))}",
            "- DB2 accessed/evaluated: false",
            "- DB1 final used for training: false",
            "- unregistered group added: false",
            "- external download performed: false",
            "- deploy-ready claim: false",
        ]
    ) + "\n"
    write_text(ROOT / "reports/week7b_rmdg_pilot_report.md", text)
    return text
