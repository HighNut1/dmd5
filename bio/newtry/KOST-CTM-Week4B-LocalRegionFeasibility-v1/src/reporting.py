"""Build Week4B report."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _fmt(x: Any) -> str:
    try:
        return f"{float(x):.6f}"
    except Exception:
        return str(x)


def run() -> dict[str, Any]:
    audit = read_json(ROOT / "results/input_resource_audit.json")
    sanity = read_json(ROOT / "results/selected_dims_sanity_check.json")
    fmap = read_json(ROOT / "results/model_featuremap_audit.json")
    patch = read_json(ROOT / "results/patch_embedding_extractor_report.json")
    fmap_extract = read_json(ROOT / "results/featuremap_token_extractor_report.json")
    block = read_csv_dicts(ROOT / "results/prebinary_block_token_scores.csv")
    dev = read_csv_dicts(ROOT / "results/local_region_dev_eval_summary.csv")
    diag = read_csv_dicts(ROOT / "results/local_region_db1_diagnostic_summary.csv")
    sec = read_json(ROOT / "results/security_implication_audit.json")
    decision = read_json(ROOT / "results/week4b_feasibility_decision.json")
    block_rows = []
    for r in dev[:8]:
        block_rows.append([r["token_type"], r["aggregation"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), "see diagnostic table", _fmt(r["improvement_vs_global_C0"])])
    dev_rows = [[r["token_type"], r["aggregation"], _fmt(r["dev_eer"]), _fmt(r["dev_balanced"]), _fmt(r["stability"]), _fmt(r["improvement_vs_global_C0"]), r["stable"]] for r in dev[:10]]
    diag_rows = [[r["token_type"], r["aggregation"], _fmt(r["db1_diag_eer"]), _fmt(r["db1_diag_balanced"]), _fmt(r["improvement_vs_global_C0"]), r["diagnostic_only"]] for r in diag[:10]]
    text = "# KOST-CTM Week4B Local-Region Feasibility Report\n\n"
    text += "## 1. Resource Audit\n"
    text += f"- DB1 image paths: `{audit.get('DB1_image_paths_available')}`\n"
    text += f"- G2/H1 model resources: G2 `{bool(audit.get('model_resource_hits', {}).get('g2'))}`, H1 `{bool(audit.get('model_resource_hits', {}).get('h1'))}`\n"
    text += f"- Existing region code: `{audit.get('existing_region_code_found')}`\n"
    text += f"- DB2 accessed: `{audit.get('DB2_accessed')}`\n"
    text += f"- Missing required: `{audit.get('missing_required')}`\n\n"
    text += "## 2. Selected Dims Sanity\n"
    text += f"- True Final-D4 dims found: `{sanity.get('true_Final_D4_dims_found')}`\n"
    text += f"- Week4A selected dims caveat: `{sanity.get('Week4A_selected_dim_audits_caveated')}`\n"
    text += f"- Action needed: {sanity.get('action_needed')}\n\n"
    text += "## 3. Feature Map Audit\n"
    text += f"- G2 feature map available: `{fmap.get('g2_layer4_featuremap_available')}`\n"
    text += f"- H1 feature map available: `{fmap.get('h1_layer4_featuremap_available')}`\n"
    text += f"- Recommended layer: `{fmap.get('recommended_feature_layer')}`\n"
    text += f"- Featuremap token feasible: `{fmap.get('featuremap_token_feasible')}`\n\n"
    text += "## 4. Patch Token Feasibility\n"
    text += f"- Patch token feasible: `{patch.get('patch_token_feasible')}`\n"
    text += f"- Featuremap token feasible: `{fmap_extract.get('featuremap_token_feasible')}`\n"
    text += f"- Extracted token files: `{patch.get('token_files', []) + fmap_extract.get('token_files', [])}`\n\n"
    text += "## 5. Prebinary Block Token Baseline\n"
    text += markdown_table(["token_type", "aggregation", "dev_eer", "dev_balanced", "db1_diag_eer", "improvement_vs_global"], block_rows)
    text += "\n\n## 6. Local Region Dev Eval\n"
    text += markdown_table(["token_type", "aggregation", "dev_eer", "dev_balanced", "stability", "improvement_vs_global", "stable"], dev_rows)
    text += "\n\n## 7. DB1 Diagnostic Eval\n"
    text += markdown_table(["token_type", "aggregation", "db1_diag_eer", "db1_diag_balanced", "improvement_vs_global", "diagnostic_only"], diag_rows)
    text += "\n\n## 8. Security Implications\n"
    text += f"- Storage multiplier: `{sec.get('storage_multiplier_estimate')}`\n"
    text += f"- KG wrapper applicable: `{sec.get('KG_wrapper_applicable_per_token')}`\n"
    text += f"- Leakage risk: {sec.get('leakage_risk')}\n"
    text += f"- Revocation implication: {sec.get('revocation_implication')}\n\n"
    text += "## 9. Decision\n"
    text += f"- local_region_potential: `{decision.get('local_region_potential')}`\n"
    text += f"- patch_route_feasible: `{decision.get('patch_route_feasible')}`\n"
    text += f"- featuremap_route_feasible: `{decision.get('featuremap_route_feasible')}`\n"
    text += f"- prebinary_block_route_feasible: `{decision.get('prebinary_block_route_feasible')}`\n"
    text += f"- recommended_next: {decision.get('recommended_next')}\n"
    write_text(ROOT / "reports/week4b_local_region_feasibility_report.md", text)
    return {"report": "reports/week4b_local_region_feasibility_report.md"}
