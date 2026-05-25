"""Week4A decision logic."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json


def run() -> dict[str, Any]:
    upper = read_json(ROOT / "results/week4a_oracle_upper_bound_summary.json")
    potential = bool(upper.get("score_level_rescue_potential"))
    slight = bool(upper.get("lightweight_oracle_slight_potential"))
    continue_kost_dg = potential
    pivot_upstream = bool((not potential) and slight)
    pivot_local = bool((not potential) and (not slight))
    if continue_kost_dg:
        next_step = "Week4B freeze KOST-DG candidate and prepare DB2 confirm package, still without DB2 evaluation until manual gate."
    elif pivot_upstream:
        next_step = "Week4B upstream feature robustness training on development data only; do not use DB2."
    else:
        next_step = "Pivot to new backbone/local-region protected matcher; lightweight selected-dim/score calibration rescue is not promising."
    payload: dict[str, Any] = {
        "continue_kost_dg": continue_kost_dg,
        "pivot_to_upstream_training": pivot_upstream,
        "pivot_to_new_backbone_or_local_region": pivot_local,
        "recommended_next": next_step,
        "DB2_untouched": True,
        "DB2_accessed": False,
        "DB1_final_used_for_selection": False,
        "new_candidate_frozen_for_DB2": False,
        "no_tuning_violation": True,
    }
    write_json(ROOT / "results/week4a_decision.json", payload)
    return payload
