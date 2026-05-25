"""Week5B2 report builder."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _fmt(v: Any, nd: int = 8) -> str:
    try:
        if v == "":
            return "NA"
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def run() -> dict[str, Any]:
    checkpoint_rows = read_csv_dicts(ROOT / "results/checkpoint_delta_audit.csv")
    emb_rows = read_csv_dicts(ROOT / "results/embedding_delta_audit.csv")
    export = read_json(ROOT / "results/export_routing_audit.json")
    score_rows = read_csv_dicts(ROOT / "results/kost_score_delta_audit.csv")
    eval_r = read_json(ROOT / "results/eval_routing_audit.json")
    synth = read_json(ROOT / "results/synthetic_perturbation_check.json")
    decision = read_json(ROOT / "results/week5b2_adapter_effect_decision.json")

    text = "# KOST-CTM Week5B2 Adapter Effect Audit Report\n\n"
    text += "## 1. Resource Audit\n"
    audit = read_json(ROOT / "results/input_resource_audit.json")
    text += f"- Missing required: {audit.get('missing_required', [])}\n"
    text += f"- DB2 accessed: {audit.get('DB2_accessed', False)}\n\n"
    text += "## 2. Checkpoint Delta\n"
    text += markdown_table(["group", "checkpoint_exists", "param_delta_norm", "changed_tensors", "checkpoint_effect_pass"], [[r["group"], r["checkpoint_exists"], _fmt(r["param_delta_norm"]), r["changed_tensors"], r["checkpoint_effect_pass"]] for r in checkpoint_rows])
    text += "\n\n## 3. Embedding Delta\n"
    text += markdown_table(["group", "prebinary_MAE_vs_G0", "selected_MAE_vs_G0", "sign_flip_selected", "embedding_effect_pass"], [[r["group"], _fmt(r["prebinary_MAE"]), _fmt(r["selected_MAE"]), _fmt(r["sign_flip_rate_selected"]), r["embedding_effect_pass"]] for r in emb_rows])
    text += "\n\n## 4. Export Routing\n"
    text += f"- group checkpoints loaded correctly: {export.get('group_checkpoints_loaded_correctly')}\n"
    text += f"- npz metadata correct: {export.get('npz_metadata_correct')}\n"
    text += f"- all groups alias G0: {export.get('all_groups_alias_G0')}\n"
    text += f"- export_routing_pass: {export.get('export_routing_pass')}\n\n"
    text += "## 5. KOST Score Delta\n"
    text += markdown_table(["group", "score_MAE_vs_G0", "threshold_diff", "EER_diff", "score_effect_pass"], [[r["group"], _fmt(r["score_MAE_vs_G0"]), _fmt(r["threshold_diff"]), _fmt(r["EER_diff"]), r["score_effect_pass"]] for r in score_rows])
    text += "\n\n## 6. Eval Routing\n"
    text += f"- score file hashes unique: {eval_r.get('score_file_hashes_unique')}\n"
    text += f"- eval rows use correct files: {eval_r.get('eval_rows_use_correct_files')}\n"
    text += f"- eval_routing_pass: {eval_r.get('eval_routing_pass')}\n\n"
    text += "## 7. Synthetic Perturbation\n"
    text += f"- perturbation changed scores: {synth.get('perturbation_changed_scores')}\n"
    text += f"- perturbation changed metrics: {synth.get('perturbation_changed_metrics')}\n"
    text += f"- evaluator_sensitivity_pass: {synth.get('evaluator_sensitivity_pass')}\n\n"
    text += "## 8. Decision\n"
    for k in ["pipeline_wiring_bug", "true_no_signal", "training_too_small_or_ineffective", "evaluator_bug", "recommended_next"]:
        text += f"- {k}: {decision.get(k)}\n"
    write_text(ROOT / "reports/week5b2_adapter_effect_audit_report.md", text)
    return {"report": "reports/week5b2_adapter_effect_audit_report.md"}
