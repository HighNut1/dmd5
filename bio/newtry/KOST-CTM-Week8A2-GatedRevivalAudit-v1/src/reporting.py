"""Final Week8A2-Plus markdown report."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text, yes


def _candidate_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["asset", "expected_license", "priority", "risk", "approval_needed", "recommended_use"],
        [[r.get("asset_name", ""), r.get("expected_license", ""), r.get("priority", ""), r.get("risk", ""), r.get("needs_manual_approval", ""), r.get("expected_use", "")] for r in rows],
    )


def run() -> str:
    resource = read_json(ROOT / "results/input_resource_audit.json")
    gate = read_json(ROOT / "policies/external_asset_gate_v2.json")
    p1 = read_json(ROOT / "policies/p1_frozen_anchor_policy.json")
    trainable = read_json(ROOT / "policies/trainable_baseline_policy.json")
    a2 = read_json(ROOT / "results/a2_frozen_replay_summary.json")
    local = read_json(ROOT / "results/local_asset_rescan.json")
    candidates = read_json(ROOT / "asset_candidates/external_asset_candidates.json").get("candidates", [])
    license_audit = read_json(ROOT / "results/license_policy_audit.json")
    conflict = read_json(ROOT / "results/license_conflict_audit.json")
    privacy = read_json(ROOT / "results/privacy_ethics_review.json")
    release = read_json(ROOT / "results/release_scope_matrix.json")
    feasibility = read_json(ROOT / "results/baseline_rebuild_feasibility.json")
    decision = read_json(ROOT / "results/week8a2_revival_decision.json")
    lines = [
        "# KOST-CTM Week8A2 Gated Revival Audit Report",
        "",
        "## 1. Resource Audit",
        f"- stages found: {', '.join(resource.get('stages_found', []))}",
        f"- P1 anchor found: {yes(resource.get('p1_anchor_found'))}",
        f"- P1 checkpoint found: {yes(resource.get('p1_checkpoint_found'))}",
        f"- A2 checkpoint found: {yes(resource.get('a2_checkpoint_found'))}",
        f"- DB2 accessed: {yes(resource.get('db2_accessed'))}",
        f"- missing critical: {resource.get('missing_critical', [])}",
        "",
        "## 2. External Gate v2",
        f"- default network download: {yes(gate.get('default_network_download'))}",
        f"- manual approval required: {yes(gate.get('manual_approval_required'))}",
        f"- allowed licenses: {', '.join(gate.get('allowed_license_families_after_approval', []))}",
        f"- weights/data separate approval: {', '.join(gate.get('separate_approval_required_for', []))}",
        f"- unknown license policy: {', '.join(gate.get('rejected_by_default', []))}",
        "",
        "## 3. P1 Frozen Anchor Policy",
        f"- P1 retained: {yes(p1.get('retained'))}",
        f"- P1 role: {p1.get('role')}",
        f"- trainable: {yes(not p1.get('not_trainable'))}",
        f"- overwritten/deleted: {yes(not p1.get('not_overwritten') or not p1.get('not_deleted'))}",
        f"- future use: {p1.get('future_checkpoint_recovery_policy')}",
        "",
        "## 4. Trainable Baseline Policy",
        f"- accepted trainable baseline: {trainable.get('accepted_trainable_baseline')}",
        f"- A2 equals P1: {yes(trainable.get('A2_is_P1_equivalent'))}",
        f"- alternative baseline: {trainable.get('alternative_baseline')}",
        f"- comparison requirements: {', '.join(trainable.get('future_improvements_must_report', []))}",
        "",
        "## A2 Frozen Replay",
        f"- audit status: {a2.get('audit_status')}",
        f"- A2 route status: {a2.get('a2_route_status')}",
        f"- export success: {yes(a2.get('export_success'))}",
        f"- DB1 dev EER / balanced: {fmt_float(a2.get('DB1_dev_eer'))} / {fmt_float(a2.get('DB1_dev_balanced'))}",
        f"- DB1 diagnostic EER / balanced: {fmt_float(a2.get('DB1_diagnostic_eer'))} / {fmt_float(a2.get('DB1_diagnostic_balanced'))}",
        f"- gap vs P1 diagnostic EER: {fmt_float(a2.get('gap_vs_P1_frozen_anchor', {}).get('diagnostic_eer_gap'))}",
        f"- training_run: {yes(a2.get('training_run'))}",
        f"- DB2_accessed: {yes(a2.get('DB2_accessed'))}",
        f"- A2_not_P1_equivalent: {yes(a2.get('A2_not_P1_equivalent'))}",
        "",
        "## 5. Local Asset Rescan",
        f"- local assets found: {local.get('count', 0)}",
        f"- local license files found: {local.get('license_file_count', 0)}",
        f"- DB2 accessed: {yes(local.get('DB2_accessed'))}",
        "",
        "## 6. External Asset Candidates",
        _candidate_table(candidates),
        "",
        "## Asset Manifest Schema",
        "- asset parts: code, weights, data, generated_samples",
        "- approved assets manifest template written: true",
        "- Week8B runtime source: approved manifest only",
        "",
        "## 7. License Policy Audit",
        f"- allowed_after_manual_approval: {len(license_audit.get('allowed_after_manual_approval', []))}",
        f"- needs_separate_approval: {len(license_audit.get('needs_separate_approval', []))}",
        f"- rejected_by_default: {len(license_audit.get('rejected_by_default', []))}",
        f"- unknown: {len(license_audit.get('unknown', []))}",
        "",
        "## License Conflict Resolution",
        f"- written: {yes(conflict.get('license_conflict_resolution_written'))}",
        "- strictest interpretation: true",
        "- repo license does not cover weights/data/generated samples automatically",
        "",
        "## Privacy / Ethics Review",
        f"- privacy_ethics_review_pass: {yes(privacy.get('privacy_ethics_review_pass'))}",
        f"- internal_only: {yes(privacy.get('internal_only'))}",
        f"- release allowed: {yes(privacy.get('release_allowed'))}",
        f"- external API upload allowed: {yes(privacy.get('external_api_upload_allowed'))}",
        "",
        "## Release Scope Matrix",
        f"- release_scope_matrix_written: {yes(release.get('release_scope_matrix_written'))}",
        f"- scopes: {', '.join(release.get('release_scope_enum', []))}",
        f"- redistributable items: {len(release.get('redistributable_items', []))}",
        "",
        "## 8. Baseline Rebuild Feasibility",
        f"- A2 path: {feasibility.get('A_A2_as_trainable_baseline', {}).get('route_status')}",
        f"- rebuild strong baseline path: feasible={yes(feasibility.get('B_rebuild_strong_global_baseline', {}).get('feasible'))}",
        f"- recommended baseline: {feasibility.get('recommended_baseline')}",
        "",
        "## 9. Revival Decision",
        f"- technical_line_reopen_possible: {yes(decision.get('technical_line_reopen_possible'))}",
        f"- recommended_technical_next: {decision.get('recommended_technical_next')}",
        f"- paper_parallel_required: {yes(decision.get('paper_parallel_required'))}",
        f"- recommended_paper_next: {decision.get('recommended_paper_next')}",
        "",
        "## 10. Week8B / Week9A Plans",
        "- Week8B: plans/week8b_gated_asset_audit_plan.md",
        "- Week9A: plans/week9a_parallel_paper_pack_plan.md",
        "",
        "## Safety",
        f"- old directories modified: {yes(decision.get('old_directories_modified'))}",
        f"- DB2 accessed/evaluated: {yes(decision.get('DB2_accessed') or decision.get('DB2_evaluated'))}",
        f"- training run: {yes(decision.get('training_run'))}",
        f"- external download performed: {yes(decision.get('external_download_performed'))}",
        f"- P1 overwritten: {yes(decision.get('P1_overwritten'))}",
        "- deploy-ready claim: false",
    ]
    text = "\n".join(lines) + "\n"
    write_text(ROOT / "reports/week8a2_gated_revival_audit_report.md", text)
    return text
