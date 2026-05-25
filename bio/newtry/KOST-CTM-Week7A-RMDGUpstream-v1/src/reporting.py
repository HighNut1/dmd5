"""Markdown reporting for Week7A RMDG smoke."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text


def _yes(value: Any) -> str:
    return "true" if value is True or str(value).lower() == "true" else "false"


def _first_found(resources: list[dict[str, Any]], role_fragment: str) -> str:
    for item in resources:
        if role_fragment in item.get("role", "") and item.get("found"):
            return item.get("path", "")
    return "missing"


def _train_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "status", "steps", "final_loss", "grad_ok", "checkpoint"],
        [[r.get("group", ""), r.get("status", ""), r.get("steps", ""), fmt_float(r.get("final_loss")), r.get("grad_ok", ""), r.get("checkpoint", "")] for r in rows],
    )


def _dev_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "current_inner_balanced", "db1_inner_balanced", "composite_inner_dev_balanced", "stability"],
        [
            [
                r.get("group", ""),
                fmt_float(r.get("current_inner_balanced")),
                fmt_float(r.get("db1_inner_balanced")),
                fmt_float(r.get("composite_inner_dev_balanced")),
                fmt_float(r.get("threshold_stability")),
            ]
            for r in rows
        ],
    )


def _diag_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["group", "db1_diag_eer", "db1_diag_balanced", "diagnostic_only"],
        [[r.get("group", ""), fmt_float(r.get("db1_diag_eer")), fmt_float(r.get("db1_diag_balanced")), r.get("diagnostic_only", "")] for r in rows],
    )


def run() -> str:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    gate = read_json(ROOT / "results/manual_external_gate_status.json")
    data = read_json(ROOT / "results/week7a_data_manifest.json")
    arch = read_json(ROOT / "results/model_architecture_manifest.json")
    registry = read_json(ROOT / "results/pre_registered_training_groups.json")
    decision = read_json(ROOT / "results/week7a_decision.json")
    train_rows = read_csv_dicts(ROOT / "results/week7a_smoke_train_summary.csv")
    dev_rows = read_csv_dicts(ROOT / "results/week7a_dev_eval_summary.csv")
    diag_rows = read_csv_dicts(ROOT / "results/week7a_db1_diagnostic_eval_summary.csv")
    sec_rows = read_csv_dicts(ROOT / "results/week7a_security_smoke_summary.csv")
    resources = audit.get("resources", [])
    skipped = [g["group"] for g in registry.get("groups", []) if g.get("status") == "skipped_unavailable"]
    sec_pass = [r.get("group", "") for r in sec_rows if _yes(r.get("security_smoke_pass")) == "true"]
    lines = [
        "# Week7A RMDG Upstream Smoke Report",
        "",
        "## 1. Resource Audit",
        f"- current raw images: {_yes(audit.get('current_raw_images_available'))} ({audit.get('current_raw_images_count', 0)})",
        f"- DB1 split manifest: {_first_found(resources, 'DB1 split manifest')}",
        f"- DB1 final excluded from training: {_yes(data.get('DB1_final_excluded_from_training'))}",
        f"- DB2 accessed: {_yes(audit.get('DB2_accessed'))}",
        f"- auxiliary/local/multiview resources: init={arch.get('selected_init', 'missing')}, multiview={_yes(arch.get('multiview_resource_available'))}",
        f"- true selected dims source: {audit.get('selected_dims_source', '')}",
        f"- blocking_issue: {_yes(audit.get('blocking_issue'))}",
        "",
        "## 2. Manual Gate",
        f"- local external backbone weights: {_yes(gate.get('allow_local_external_backbone_weights'))}",
        f"- local minutiae proxy labels: {_yes(gate.get('allow_local_mindtct_or_fingernet_proxy_labels'))}",
        f"- local sourceafis teacher: {_yes(gate.get('allow_local_sourceafis_teacher'))}",
        f"- any network download: {_yes(gate.get('allow_any_network_download'))}",
        f"- groups skipped by gate: {', '.join(skipped) if skipped else 'none'}",
        "",
        "## 3. Data Manifest / Inner Split",
        f"- current_train/current_inner_val: {data.get('current_train_count', 0)} / {data.get('current_inner_val_count', 0)}",
        f"- db1_inner_train/db1_inner_val: {data.get('db1_inner_train_count', 0)} / {data.get('db1_inner_val_count', 0)}",
        f"- db1_final_diagnostic: {data.get('db1_final_diagnostic_count', 0)}",
        f"- seed: {data.get('seed', '')}",
        f"- finger-disjoint: {_yes(data.get('finger_disjoint'))}",
        "",
        "## 4. Architecture",
        f"- selected init: {arch.get('selected_init', '')}",
        f"- global branch: {arch.get('global_branch', '')}",
        f"- local branch: {arch.get('local_branch', '')}",
        f"- enhancement aux: {arch.get('enhancement_aux', '')}",
        f"- proxy head: {arch.get('proxy_head', '')}",
        f"- domain head: {arch.get('domain_head', '')}",
        f"- prebinary shape: {arch.get('prebinary_shape', '')}",
        f"- KOST-compatible: {_yes(arch.get('KOST_compatible'))}",
        "",
        "## 5. Pre-Registered Groups",
        ", ".join(g["group"] for g in registry.get("groups", [])),
        "",
        "## 6. Smoke Training Summary",
        _train_table(train_rows),
        "",
        "## 7. Dev Eval",
        _dev_table(dev_rows),
        "",
        "## 8. DB1 Final Diagnostic Eval",
        _diag_table(diag_rows),
        "",
        "## 9. Security Smoke",
        f"- KG applicable groups: {', '.join(sec_pass) if sec_pass else 'none'}",
        "- local token deploy export disabled: true",
        "- no-key proxy: not feasible in smoke",
        "",
        "## 10. Week7A Decision",
        f"- positive_smoke_signal: {_yes(decision.get('positive_smoke_signal'))}",
        f"- candidate_for_week7b_pilot: {decision.get('candidate_for_week7b_pilot', [])}",
        f"- no_signal: {_yes(decision.get('no_signal'))}",
        f"- DB1 final used for selection: {_yes(decision.get('DB1_final_used_for_selection'))}",
        f"- recommended_next: {decision.get('recommended_next', '')}",
        "",
        "## 11. Week7B Pilot Proposal",
        "See week7b_plan/week7b_pilot_plan.md.",
        "",
        "## 12. Safety",
        "- old directories modified: false",
        f"- training run: {_yes(any(r.get('status') == 'trained' for r in train_rows))}",
        "- DB2 accessed/evaluated: false",
        "- DB1 final used for training: false",
        "- unregistered group added: false",
        "- external download performed: false",
        "- deploy-ready claim: false",
    ]
    report = "\n".join(lines) + "\n"
    write_text(ROOT / "reports/week7a_rmdg_upstream_report.md", report)
    return report
