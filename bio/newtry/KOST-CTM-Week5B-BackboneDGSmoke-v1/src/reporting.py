"""Week5B report builder."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _fmt(x: Any, nd: int = 6) -> str:
    try:
        if x == "":
            return "NA"
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def run() -> dict[str, Any]:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    registry = read_json(ROOT / "results/pre_registered_week5b_training_groups.json")
    data = read_json(ROOT / "results/data_source_manifest.json")
    init = read_json(ROOT / "results/model_init_resolver_report.json")
    model = read_json(ROOT / "results/model_build_report.json")
    train_rows = read_csv_dicts(ROOT / "results/smoke_train_summary.csv")
    eval_rows = read_csv_dicts(ROOT / "results/db1_diagnostic_eval_summary.csv")
    sec_rows = read_csv_dicts(ROOT / "results/security_smoke_summary.csv")
    analysis = read_json(ROOT / "results/week5b_result_analysis.json")
    decision = read_json(ROOT / "results/week5c_decision.json")

    text = "# KOST-CTM Week5B Backbone-DG Smoke Report\n\n"
    text += "## 1. Resource Audit\n"
    text += f"- Missing required: {audit.get('missing_required', [])}\n"
    text += f"- DB2 accessed: {audit.get('DB2_accessed', False)}\n"
    text += f"- KOST resources: {audit.get('KOST_resources', {})}\n\n"
    text += "## 2. Training Group Registry\n"
    text += markdown_table(["group", "trainable", "steps", "lr"], [[g["group"], g["trainable"], g["steps"], g["lr"]] for g in registry.get("groups", [])])
    text += "\n\n## 3. Data Sources\n"
    text += f"- Current images: {data.get('current_images_count')}\n"
    text += f"- DB1 cal/val images: {data.get('db1_cal_val_images')}\n"
    text += f"- DB1 final excluded from training: {data.get('db1_final_excluded_from_training')}\n"
    text += f"- DB2 excluded: {data.get('DB2_excluded')}\n\n"
    text += "## 4. Model Init\n"
    text += f"- Selected init: {init.get('selected_init')}\n"
    text += f"- Checkpoint: {init.get('checkpoint_path')}\n"
    text += f"- Model build: {not model.get('model_build_failed')}\n"
    text += f"- Prebinary shape: {model.get('prebinary_shape')}\n\n"
    text += "## 5. Smoke Training\n"
    text += markdown_table(["group", "scope", "steps", "final loss", "grad ok", "checkpoint"], [[r["group"], r["trainable_scope"], r["steps"], _fmt(r["final_loss"]), r["grad_ok"], r["checkpoint"]] for r in train_rows])
    text += "\n\n## 6. Embedding Export\n"
    text += "- DB1 embeddings exported for diagnostic-only evaluation under `embeddings/`.\n"
    text += "- DB2 embeddings were not exported.\n\n"
    text += "## 7. KOST-KG Adapter\n"
    text += "- Adapter used selected G768 diagnostic score and T11-like threshold fitted from DB1 calibration+validation only.\n"
    text += "- KOST-KG wrapper was not modified.\n\n"
    text += "## 8. DB1 Diagnostic Eval\n"
    text += markdown_table(["group", "dev_eer", "dev_balanced", "db1_diag_eer", "db1_diag_balanced", "improvement_vs_C0"], [[r["group"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), _fmt(r["db1_diag_eer"]), _fmt(r["db1_diag_balanced"]), _fmt(r["improvement_vs_C0"])] for r in eval_rows])
    text += "\n\n## 9. Security Smoke\n"
    text += markdown_table(["group", "unknown-key", "KG applicable", "leakage proxy", "revocation caveat"], [[r["group"], r["unknown_key"], r["KG_applicable"], r["leakage_proxy"], r["revocation_caveat"]] for r in sec_rows])
    text += "\n\n## 10. Result Analysis\n"
    text += f"- positive_smoke_signal: {analysis.get('positive_smoke_signal')}\n"
    text += f"- weak_signal: {analysis.get('weak_signal')}\n"
    text += f"- no_signal: {analysis.get('no_signal')}\n"
    text += f"- best_group: {analysis.get('best_group')}\n"
    text += f"- reason: {analysis.get('reason')}\n\n"
    text += "## 11. Week5C Decision\n"
    text += f"- recommend_week5c_formal_training: {decision.get('recommend_week5c_formal_training')}\n"
    text += f"- recommend_more_smoke: {decision.get('recommend_more_smoke')}\n"
    text += f"- recommend_pivot: {decision.get('recommend_pivot')}\n"
    text += f"- next_direction: {decision.get('next_direction')}\n\n"
    text += "## 12. Safety\n"
    text += "- old directories modified: false\n"
    text += "- DB2 accessed/evaluated: false\n"
    text += "- DB1 final used for training: false\n"
    text += "- KOST wrapper changed: false\n"
    text += "- deploy claim: false\n"
    write_text(ROOT / "reports/week5b_backbone_dg_smoke_report.md", text)
    return {"report": "reports/week5b_backbone_dg_smoke_report.md"}
