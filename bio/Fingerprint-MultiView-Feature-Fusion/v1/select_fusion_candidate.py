from __future__ import annotations

import math


ROLE_PRIORITY = {
    "fusion_strong_success": 1,
    "strict_deploy": 2,
    "fusion_effective_progress": 3,
    "fusion_improves_ctm_but_guardrail_failed": 4,
    "fusion_no_benefit": 5,
    "not_candidate": 6,
    "unsafe_progress": 7,
    "z0_no_train": 8,
    "r0_reference": 9,
}


def ffloat(value, default=math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def select_best(rows: list[dict]) -> dict:
    candidates = [
        r
        for r in rows
        if str(r.get("group_name")) not in {"FZ0_R0_Z0", "F0_Global_SingleBranch_ArcFace_SupCon"}
    ]
    if not candidates:
        candidates = [r for r in rows if str(r.get("group_name")) != "FZ0_R0_Z0"]

    def score(row: dict) -> tuple:
        return (
            ROLE_PRIORITY.get(str(row.get("progress_role")), 99),
            ffloat(row.get("fused_recomputed_ctm_eer"), 999.0),
            ffloat(row.get("fused_frozen_ctm_eer"), 999.0),
            ffloat(row.get("fused_gate_eer"), 999.0),
            ffloat(row.get("fused_allpairs_eer"), 999.0),
            ffloat(row.get("fused_overlap"), 999.0),
            0 if bool(row.get("fused_improves_over_global")) else 1,
            0 if bool(row.get("local_nontrivial")) else 1,
            ffloat(row.get("bit_flip_vs_R0"), 999.0),
            -ffloat(row.get("weighted_hamming_gap"), -999.0),
            -ffloat(row.get("selected_bit_quality_gap"), -999.0),
        )

    return sorted(candidates, key=score)[0] if candidates else {}
