"""Compare A2 trainable baseline and strong global baseline rebuild routes."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, write_json, write_text


def run(resources: dict[str, Any], baseline_policy: dict[str, Any], a2_replay: dict[str, Any]) -> dict[str, Any]:
    a2_feasible = bool(a2_replay.get("a2_route_status") in {"main_trainable_baseline", "control_only"})
    rebuild_feasible = bool(resources.get("missing_critical_count", 1) == 0)
    payload = {
        "A_A2_as_trainable_baseline": {
            "feasible": a2_feasible,
            "route_status": a2_replay.get("a2_route_status"),
            "pros": ["fastest recoverable checkpoint path", "existing no-train replay/export/eval evidence", "can resume future Week8C training"],
            "cons": ["not P1-equivalent", "large observed gap vs P1/original KOST C0 on DB1 replay metrics", "raw guardrail history remains relevant"],
            "expected_gap_to_P1": a2_replay.get("gap_vs_P1_frozen_anchor", {}),
            "implementation_risk": "medium",
            "fastest_path": True,
        },
        "B_rebuild_strong_global_baseline": {
            "feasible": rebuild_feasible,
            "raw_image_availability": "local current/DB1 resources indicated by prior audits; DB2 remains forbidden",
            "training_cost": "higher than A2 resume; deferred to future Week8C or later",
            "loss_recipe": "strong global baseline with KOST-compatible 1024-d prebinary export and conservative raw/security guardrails",
            "expected_time": "longer than A2 path",
            "risk": "medium_high",
        },
        "recommended_baseline": "A2_local_guided_global_epoch1.5.pth as fastest non-P1-equivalent trainable start; rebuild strong global baseline as fallback",
        "DB2_accessed": False,
        "training_run": False,
    }
    write_json(ROOT / "results/baseline_rebuild_feasibility.json", payload)
    lines = [
        "# Baseline Rebuild Feasibility",
        "",
        "## A. A2-as-trainable-baseline",
        f"- feasible: {str(a2_feasible).lower()}",
        f"- route status: {a2_replay.get('a2_route_status')}",
        f"- gap vs P1 diagnostic EER: {fmt_float(a2_replay.get('gap_vs_P1_frozen_anchor', {}).get('diagnostic_eer_gap'))}",
        "- fastest path: true",
        "",
        "## B. Rebuild-strong-global-baseline",
        f"- feasible: {str(rebuild_feasible).lower()}",
        "- DB2 remains forbidden",
        "- expected time: longer than A2 path",
        "",
        f"- recommended baseline: {payload['recommended_baseline']}",
    ]
    write_text(ROOT / "reports/baseline_rebuild_feasibility.md", "\n".join(lines) + "\n")
    return payload
