"""Week6A decision logic."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, read_csv_dicts, read_json, write_json


def _to_float(row: dict[str, Any], key: str) -> float:
    try:
        return float(row.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def _is_stable(row: dict[str, Any]) -> bool:
    return row.get("stable") is True or str(row.get("stable", "")).lower() == "true"


def run(
    config: dict[str, Any],
    dev_rows: list[dict[str, Any]] | None = None,
    diag_rows: list[dict[str, Any]] | None = None,
    protection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dev_rows = dev_rows or read_csv_dicts(ROOT / "results/week6a_dev_eval_summary.csv")
    diag_rows = diag_rows or read_csv_dicts(ROOT / "results/week6a_db1_diagnostic_eval_summary.csv")
    protection = protection or read_json(ROOT / "results/protection_feasibility_audit.json")
    tool = read_json(ROOT / "results/tool_availability_audit.json")
    kp = read_json(ROOT / "results/opencv_keypoint_extractor_report.json")

    global_dev = next((r for r in dev_rows if r.get("score_name") == "global_KOST"), None)
    local_candidates = [r for r in dev_rows if str(r.get("score_name", "")).startswith("S")]
    stable_candidates = [r for r in local_candidates if _is_stable(r)]
    selection_pool = stable_candidates or local_candidates
    selection_pool = [r for r in selection_pool if math.isfinite(_to_float(r, "dev_balanced"))]
    best_local = min(selection_pool, key=lambda r: _to_float(r, "dev_balanced")) if selection_pool else None

    diag_lookup = {r["score_name"]: r for r in diag_rows if "score_name" in r}
    global_diag = diag_lookup.get("global_KOST")
    best_diag = diag_lookup.get(best_local["score_name"]) if best_local else None

    global_dev_bal = _to_float(global_dev or {}, "dev_balanced")
    best_dev_bal = _to_float(best_local or {}, "dev_balanced")
    global_dev_eer = _to_float(global_dev or {}, "dev_eer")
    best_dev_eer = _to_float(best_local or {}, "dev_eer")
    global_diag_eer = _to_float(global_diag or {}, "db1_diag_eer")
    best_diag_eer = _to_float(best_diag or {}, "db1_diag_eer")

    abs_improve = global_dev_bal - best_dev_bal if math.isfinite(global_dev_bal) and math.isfinite(best_dev_bal) else math.nan
    rel_improve = abs_improve / max(global_dev_bal, 1e-9) if math.isfinite(abs_improve) and math.isfinite(global_dev_bal) else math.nan
    dev_eer_improves = bool(math.isfinite(best_dev_eer) and math.isfinite(global_dev_eer) and best_dev_eer < global_dev_eer - 0.01)
    db1_suggests = bool(math.isfinite(best_diag_eer) and math.isfinite(global_diag_eer) and best_diag_eer < global_diag_eer)
    protection_possible = bool(protection.get("protection_feasibility_not_impossible", False))
    best_stable = bool(best_local and _is_stable(best_local))
    local_descriptor_potential = bool(
        best_local
        and ((math.isfinite(abs_improve) and abs_improve >= 0.05) or (math.isfinite(rel_improve) and rel_improve >= 0.20))
        and dev_eer_improves
        and best_stable
        and db1_suggests
        and protection_possible
    )

    opencv_route = bool(tool.get("opencv_orb_available") and float(kp.get("keypoints_per_image_mean", 0.0)) > 8.0)
    minutiae_tooling_blocked = not opencv_route
    if local_descriptor_potential:
        recommended_next = "A. Week6B ProtectedLocal-KOST prototype"
    elif minutiae_tooling_blocked:
        recommended_next = "B. Week6B Minutiae/descriptor tool integration repair"
    elif best_local is not None:
        recommended_next = "C. Pivot to new backbone/local-supervised training"
    else:
        recommended_next = "D. Stop technical line and write failure-aware paper"

    payload = {
        "local_descriptor_potential": local_descriptor_potential,
        "minutiae_tooling_blocked": minutiae_tooling_blocked,
        "recommended_next": recommended_next,
        "ready_for_week6B": bool(local_descriptor_potential or minutiae_tooling_blocked),
        "best_local_score_by_dev": best_local.get("score_name") if best_local else None,
        "global_dev_balanced": global_dev_bal,
        "best_local_dev_balanced": best_dev_bal,
        "dev_balanced_abs_improvement": abs_improve,
        "dev_balanced_relative_improvement": rel_improve,
        "global_dev_eer": global_dev_eer,
        "best_local_dev_eer": best_dev_eer,
        "dev_eer_improves_meaningfully": dev_eer_improves,
        "best_local_stable": best_stable,
        "global_db1_diag_eer": global_diag_eer,
        "best_local_db1_diag_eer": best_diag_eer,
        "DB1_diagnostic_suggests_improvement": db1_suggests,
        "protection_feasibility_not_impossible": protection_possible,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week6a_decision.json", payload)
    return payload

