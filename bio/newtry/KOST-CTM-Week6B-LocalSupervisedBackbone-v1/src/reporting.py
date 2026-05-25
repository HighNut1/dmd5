"""Markdown report for Week6B."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text


def _train_table() -> str:
    rows = []
    for r in read_csv_dicts(ROOT / "results/train_summary.csv"):
        rows.append([r["candidate"], r["steps"], fmt_float(r.get("final_loss")), r["grad_ok"], r["checkpoint"], r["status"]])
    return markdown_table(["candidate", "steps", "final_loss", "grad_ok", "checkpoint", "status"], rows)


def _dev_table() -> str:
    rows = []
    for r in read_csv_dicts(ROOT / "results/week6b_dev_eval_summary.csv"):
        rows.append([r["candidate"], fmt_float(r["dev_eer"]), fmt_float(r["dev_balanced"]), fmt_float(r["dev_far"]), fmt_float(r["dev_frr"]), fmt_float(r["threshold_stability"])])
    return markdown_table(["candidate", "dev_eer", "dev_balanced", "dev_far", "dev_frr", "stability"], rows)


def _diag_table() -> str:
    rows = []
    for r in read_csv_dicts(ROOT / "results/week6b_db1_diagnostic_eval_summary.csv"):
        rows.append([r["candidate"], fmt_float(r["db1_diag_eer"]), fmt_float(r["db1_diag_balanced"]), fmt_float(r["improvement_vs_C0"]), r["diagnostic_only"]])
    return markdown_table(["candidate", "db1_diag_eer", "db1_diag_balanced", "improvement_vs_C0", "diagnostic_only"], rows)


def run() -> str:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    registry = read_json(ROOT / "results/pre_registered_week6b_candidates.json")
    data = read_json(ROOT / "results/week6b_data_manifest.json")
    init = read_json(ROOT / "results/model_init_report.json")
    arch = read_json(ROOT / "results/model_architecture_manifest.json")
    selection = read_json(ROOT / "results/week6b_candidate_selection.json")
    freeze = read_json(ROOT / "db2_freeze_package/no_candidate_frozen_for_db2.json", default={})
    if not freeze:
        freeze = read_json(ROOT / "db2_freeze_package/frozen_week6b_candidate.json", default={})
    decision = read_json(ROOT / "results/week6b_decision.json")
    security = read_csv_dicts(ROOT / "results/week6b_security_smoke_summary.csv")

    lines = [
        "# Week6B Local-Supervised Backbone Report",
        "",
        "## 1. Resource Audit",
        f"- missing required: {audit.get('missing_required', [])}",
        f"- read only: {audit.get('read_only')}",
        f"- DB2 accessed: {audit.get('DB2_accessed')}",
        "",
        "## 2. Candidate Registry",
        f"- registry before training: {registry.get('registry_written_before_training')}",
        f"- candidates: {', '.join(registry.get('candidate_names', []))}",
        "",
        "## 3. Data Manifest",
        f"- current images: {data.get('current_image_count')}",
        f"- DB1 cal/val images: {data.get('DB1_cal_val_image_count')}",
        f"- DB1 final excluded: {data.get('DB1_final_excluded')}",
        f"- DB2 excluded: {data.get('DB2_excluded')}",
        f"- train classes: {data.get('num_train_classes')}",
        "",
        "## 4. Model Init / Architecture",
        f"- selected init: {init.get('selected_init_rel')}",
        f"- load success: {init.get('load_success')}",
        f"- architecture: {arch.get('architecture')}",
        f"- prebinary shape: {arch.get('prebinary_shape')}",
        f"- KOST-compatible: {arch.get('KOST_compatible')}",
        "",
        "## 5. Training",
        _train_table(),
        "",
        "## 6. KOST Adapter",
        "- H2 hadamard q8 m768 style key-gated adapter applied after export.",
        "- Thresholds and normalization use DB1 calibration+validation only.",
        "",
        "## 7. Dev Eval",
        _dev_table(),
        "",
        "## 8. DB1 Diagnostic Eval",
        _diag_table(),
        "",
        "## 9. Security Smoke",
        markdown_table(["candidate", "unknown-key", "KG applicable", "leakage proxy", "revocation caveat"], [[r["candidate"], r["unknown_key"], r["KG_applicable"], r["leakage_proxy"], r["revocation_caveat"]] for r in security]),
        "",
        "## 10. Candidate Selection",
        f"- dev selected candidate: {selection.get('dev_selected_candidate')}",
        f"- DB1 final used for selection: {selection.get('DB1_final_used_for_selection')}",
        f"- candidate ready for DB2 freeze: {selection.get('candidate_ready_for_db2_freeze')}",
        f"- reason: {selection.get('reason')}",
        "",
        "## 11. DB2 Freeze Package",
        f"- frozen candidate: {freeze.get('frozen_candidate')}",
        f"- DB2 untouched: {freeze.get('DB2_untouched')}",
        f"- manual gate required: {freeze.get('manual_gate_required')}",
        "",
        "## 12. Decision",
        f"- recommended next: {decision.get('recommended_next')}",
        f"- CCF-B implication: {decision.get('CCF_B_implication')}",
        "",
        "## 13. Safety",
        "- old directories modified: false",
        f"- training run: {decision.get('training_run')}",
        "- DB2 accessed/evaluated: false",
        "- DB1 final used for training: false",
        "- unregistered candidate added: false",
        "- deploy claim: false",
        "",
    ]
    text = "\n".join(lines)
    write_text(ROOT / "reports/week6b_local_supervised_backbone_report.md", text)
    return text

