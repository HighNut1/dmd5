"""Build Week5A audit report."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def run() -> dict[str, Any]:
    inv = read_json(ROOT / "results/existing_local_region_branch_inventory.json")
    rab = read_json(ROOT / "results/rab_branch_audit.json")
    aux = read_json(ROOT / "results/auxiliary_global_audit.json")
    mv = read_json(ROOT / "results/multiview_patch_audit.json")
    backbone = read_json(ROOT / "results/backbone_training_audit.json")
    hook = read_json(ROOT / "results/featuremap_hook_feasibility.json")
    ckpt = read_json(ROOT / "results/checkpoint_availability_audit.json")
    quality = read_json(ROOT / "results/result_quality_audit.json")
    integ = read_json(ROOT / "results/kost_integration_audit.json")
    rank = read_json(ROOT / "results/architecture_option_ranking.json")
    plan = read_json(ROOT / "results/week5b_plan.json")
    text = "# Week5A Local/Region/Backbone Audit Report\n\n"
    text += "## 1. Resource Audit\n"
    text += "- DB2 accessed: `false`\n- Read-only audit: `true`\n\n"
    text += "## 2. Existing Branch Inventory\n"
    text += f"- Branches found: `{inv.get('branches_found')}`\n"
    text += f"- Train scripts: `{inv.get('train_scripts')}`\n"
    text += f"- Eval scripts: `{inv.get('eval_scripts')}`\n"
    text += f"- Checkpoints: `{inv.get('checkpoints')}`\n"
    text += f"- Reports: `{inv.get('reports')}`\n\n"
    text += "## 3. RAB Audit\n"
    text += f"- Code available: `{rab.get('code_available')}`\n"
    text += f"- Best prior result: `{rab.get('best_prior_result')}`\n"
    text += f"- Stability issue: `{rab.get('high_variance_or_bootstrap_instability')}`\n"
    text += f"- KOST integration feasibility: {rab.get('KOST_integration_feasibility')}\n"
    text += f"- Recommendation: {rab.get('recommendation')}\n\n"
    text += "## 4. Auxiliary Global Audit\n"
    text += f"- Aux local branch: `{aux.get('aux_local_branch')}`\n"
    text += f"- Checkpoints: `{aux.get('checkpoints')}`\n"
    text += f"- Feature/token outputs: `{aux.get('feature_token_outputs')}`\n"
    text += f"- Recommendation: {aux.get('recommendation')}\n\n"
    text += "## 5. Multiview Patch Audit\n"
    text += f"- Patch generator: `{mv.get('patch_generator_available')}`\n"
    text += f"- Fusion/train script: `{mv.get('fusion_head_or_train_script')}`\n"
    text += f"- Recommendation: {mv.get('recommendation')}\n\n"
    text += "## 6. Backbone Training Audit\n"
    text += f"- Reusable training scripts: `{backbone.get('reusable_training_scripts')}`\n"
    text += f"- Domain robustness feasibility: {backbone.get('domain_robustness_feasibility')}\n"
    text += f"- Recommendation: {backbone.get('recommendation')}\n\n"
    text += "## 7. Feature-map Hook Feasibility\n"
    text += f"- H1 hook feasible: `{hook.get('H1_hook_feasible')}`\n"
    text += f"- G2 hook feasible: `{hook.get('G2_hook_feasible')}`\n"
    text += f"- Auxiliary hook feasible: `{hook.get('auxiliary_hook_feasible')}`\n"
    text += f"- Recommended layer: `{hook.get('recommended_layer')}`\n"
    text += f"- Token shape: `{hook.get('token_shape')}`\n\n"
    text += "## 8. Checkpoint Availability\n"
    text += f"- Checkpoints found: `{ckpt.get('checkpoint_count')}`\n\n"
    text += "## 9. Result Quality\n"
    quality_rows = [[r.get("branch"), r.get("best_eer"), r.get("cv_std"), r.get("current_status"), r.get("failure_reason")] for r in quality.get("rows", [])[:8]]
    text += markdown_table(["branch", "best_eer", "cv_std", "status", "failure_reason"], quality_rows)
    text += "\n\n## 10. KOST Integration\n"
    integ_rows = [[r.get("option"), r.get("KOST_compatible"), r.get("security_risk"), r.get("storage_cost"), r.get("implementation_complexity")] for r in integ.get("options", [])]
    text += markdown_table(["option", "KOST-compatible", "security risk", "storage cost", "complexity"], integ_rows)
    text += "\n\n## 11. Architecture Ranking\n"
    rank_rows = [[r.get("option"), r.get("rank"), r.get("reason"), r.get("expected_benefit"), r.get("risk")] for r in rank.get("ranking", [])]
    text += markdown_table(["option", "rank", "reason", "expected benefit", "risk"], rank_rows)
    text += "\n\n## 12. Recommended Week5B Plan\n"
    text += f"- Selected direction: `{plan.get('selected_direction')}`\n"
    text += f"- Plan path: `{plan.get('plan_path')}`\n"
    text += f"- Codex prompt draft: `{plan.get('codex_prompt_draft_path')}`\n"
    write_text(ROOT / "reports/week5a_local_backbone_audit_report.md", text)
    return {"report": "reports/week5a_local_backbone_audit_report.md"}
