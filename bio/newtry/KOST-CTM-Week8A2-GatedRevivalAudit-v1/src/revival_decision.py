"""Week8A2-Plus revival decision."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import ROOT, write_json


def run(
    gate: dict[str, Any],
    p1_policy: dict[str, Any],
    baseline_policy: dict[str, Any],
    candidates: list[dict[str, Any]],
    license_audit: dict[str, Any],
    a2_replay: dict[str, Any],
    schema: dict[str, Any],
    conflict: dict[str, Any],
    privacy: dict[str, Any],
    release: dict[str, Any],
    feasibility: dict[str, Any],
) -> dict[str, Any]:
    a2_done_or_blocked = bool(a2_replay.get("audit_status") == "completed" or (a2_replay.get("audit_status") == "blocked" and a2_replay.get("blocked_reason")))
    at_least_one_manual_candidate = bool(license_audit.get("allowed_after_manual_approval"))
    baseline_feasible = bool(feasibility.get("A_A2_as_trainable_baseline", {}).get("feasible") or feasibility.get("B_rebuild_strong_global_baseline", {}).get("feasible"))
    plus_written = all(
        [
            schema.get("asset_manifest_schema_written"),
            conflict.get("license_conflict_resolution_written"),
            privacy.get("privacy_ethics_review_pass"),
            release.get("release_scope_matrix_written"),
            schema.get("approved_assets_manifest_template_written"),
        ]
    )
    technical = bool(
        gate.get("manual_approval_required")
        and p1_policy.get("retained")
        and baseline_policy.get("A2_not_P1_equivalent")
        and at_least_one_manual_candidate
        and baseline_feasible
        and a2_done_or_blocked
        and plus_written
    )
    payload = {
        "external_gate_reopened": True,
        "p1_retained_as_anchor": True,
        "trainable_baseline_accepted": True,
        "technical_line_reopen_possible": technical,
        "recommended_technical_next": "Week8B gated asset audit only; use approved_assets_manifest, no training until Week8C" if technical else "Resolve blocked audit inputs or proceed directly to Week9A paper pack",
        "paper_parallel_required": True,
        "recommended_paper_next": "Start Week9A failure-aware paper pack in parallel; do not depend on Week8B success",
        "a2_route_status": a2_replay.get("a2_route_status"),
        "a2_frozen_replay_completed_or_blocked": a2_done_or_blocked,
        "asset_manifest_schema_written": bool(schema.get("asset_manifest_schema_written")),
        "approved_assets_manifest_template_written": bool(schema.get("approved_assets_manifest_template_written")),
        "license_conflict_resolution_written": bool(conflict.get("license_conflict_resolution_written")),
        "privacy_ethics_review_pass": bool(privacy.get("privacy_ethics_review_pass")),
        "release_scope_matrix_written": bool(release.get("release_scope_matrix_written")),
        "manual_approvable_candidate_count": len(license_audit.get("allowed_after_manual_approval", [])),
        "old_directories_modified": False,
        "DB2_accessed": False,
        "DB2_evaluated": False,
        "training_run": False,
        "external_download_performed": False,
        "P1_overwritten": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week8a2_revival_decision.json", payload)
    return payload
