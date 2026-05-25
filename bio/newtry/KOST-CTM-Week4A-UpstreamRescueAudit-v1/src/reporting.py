"""Build Week4A report."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _fmt(x: Any) -> str:
    try:
        return f"{float(x):.6f}"
    except Exception:
        return str(x)


def _top(path: str, n: int = 6) -> list[dict[str, str]]:
    return read_csv_dicts(ROOT / path)[:n]


def run() -> dict[str, Any]:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    loader = read_json(ROOT / "results/db1_feature_loader_report.json")
    dim = read_json(ROOT / "results/dim_reliability_summary.json")
    upper = read_json(ROOT / "results/week4a_oracle_upper_bound_summary.json")
    decision = read_json(ROOT / "results/week4a_decision.json")
    full_rows = [
        [r["space"], r["score_type"], _fmt(r["cal_eer"]), _fmt(r["val_eer"]), _fmt(r["val_balanced"]), _fmt(r["final_diag_eer"]), _fmt(r["final_diag_balanced"])]
        for r in read_csv_dicts(ROOT / "results/full1024_vs_selected_summary.csv")
        if r.get("score_type") == "fusion"
    ]
    fusion_rows = [[r["space"], r["soft_weight"], _fmt(r["val_eer"]), _fmt(r["val_balanced"]), _fmt(r["final_diag_eer"])] for r in _top("results/fusion_weight_oracle_summary.csv", 8)]
    tau_rows = [[r["tau"], r["mode"], r["soft_weight"], _fmt(r["val_eer"]), _fmt(r["val_balanced"]), _fmt(r["final_diag_eer"])] for r in _top("results/active_threshold_oracle_summary.csv", 8)]
    weight_rows = [[r["space"], r["scheme"], r["score_type"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), _fmt(r["final_diag_eer"])] for r in _top("results/per_dim_weight_oracle_summary.csv", 8)]
    rerank_rows = [[r["K"], r["score_type"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), _fmt(r["final_diag_eer"])] for r in _top("results/selected_dim_rerank_oracle_summary.csv", 8)]
    calib_rows = [[r["method"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), _fmt(r["final_diag_eer"]), r["stable"]] for r in _top("results/feature_calibration_oracle_summary.csv", 8)]
    text = "# KOST-CTM Week4A Upstream Rescue Audit Report\n\n"
    text += "## 1. Resource Audit\n"
    text += f"- DB1 embeddings: `{loader.get('g2_npz_path')}`\n"
    text += f"- Full1024 available: `{loader.get('full1024_available')}`\n"
    text += f"- Selected dims: `{loader.get('selected_dims_count')}` from `{loader.get('selected_dims_source')}`\n"
    text += f"- DB2 accessed: `{audit.get('DB2_accessed')}`\n"
    text += f"- Missing required: `{audit.get('missing_required')}`\n\n"
    text += "## 2. Full1024 vs Selected\n"
    text += markdown_table(["space", "score", "cal_eer", "val_eer", "val_balanced", "final_diag_eer", "final_diag_balanced"], full_rows)
    text += "\n\n## 3. Dim Reliability\n"
    text += f"- Validation correlation: `{_fmt(dim.get('reliability_validation_correlation'))}`\n"
    text += f"- Selected reliability: `{dim.get('selected_reliability')}`\n"
    text += f"- Non-selected reliability: `{dim.get('nonselected_reliability')}`\n\n"
    text += "## 4. Fusion Weight Oracle\n"
    text += markdown_table(["space", "soft_weight", "val_eer", "val_balanced", "final_diag_eer"], fusion_rows)
    text += "\n\n## 5. Active Threshold Oracle\n"
    text += markdown_table(["tau", "mode", "soft_weight", "val_eer", "val_balanced", "final_diag_eer"], tau_rows)
    text += "\n\n## 6. Per-dim Weight Oracle\n"
    text += markdown_table(["space", "scheme", "score", "dev_eer", "dev_balanced", "final_diag_eer"], weight_rows)
    text += "\n\n## 7. Selected Dim Rerank Oracle\n"
    text += markdown_table(["K", "score", "dev_eer", "dev_balanced", "final_diag_eer"], rerank_rows)
    text += "\n\n## 8. Feature Calibration Oracle\n"
    text += markdown_table(["method", "dev_eer", "dev_balanced", "final_diag_eer", "stable"], calib_rows)
    text += "\n\n## 9. DB1 Diagnostic Final\n"
    text += "- DB1 final is observed diagnostic only and was not used for selection.\n\n"
    text += "## 10. Oracle Upper Bound Summary\n"
    text += f"- Best method family: `{upper.get('best_method_family')}`\n"
    text += f"- Best label: `{upper.get('best_label')}`\n"
    text += f"- Best validation EER: `{_fmt(upper.get('best_validation_eer'))}`\n"
    text += f"- Best validation balanced: `{_fmt(upper.get('best_validation_balanced'))}`\n"
    text += f"- Best final diagnostic EER: `{_fmt(upper.get('best_final_diagnostic_eer'))}`\n"
    text += f"- Improvement vs Week3C C0 dev: `{_fmt(upper.get('improvement_vs_week3c_C0_dev'))}`\n"
    text += f"- Score-level rescue potential: `{upper.get('score_level_rescue_potential')}`\n\n"
    text += "## 11. Decision\n"
    text += f"- continue_kost_dg: `{decision.get('continue_kost_dg')}`\n"
    text += f"- pivot_to_upstream_training: `{decision.get('pivot_to_upstream_training')}`\n"
    text += f"- pivot_to_new_backbone_or_local_region: `{decision.get('pivot_to_new_backbone_or_local_region')}`\n"
    text += f"- recommended_next: {decision.get('recommended_next')}\n"
    write_text(ROOT / "reports/week4a_upstream_rescue_audit_report.md", text)
    return {"report": "reports/week4a_upstream_rescue_audit_report.md"}
