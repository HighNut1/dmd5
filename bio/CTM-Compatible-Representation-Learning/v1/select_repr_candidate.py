from __future__ import annotations

import math


ROLE_PRIORITY = {
    "strong_representation_success": 1,
    "moderate_representation_success": 2,
    "strict_deploy": 3,
    "effective_representation_progress": 4,
    "raw_geometry_improved_ctm_not_yet": 5,
    "ctm_improved_but_geometry_failed": 6,
    "not_candidate": 7,
    "unsafe_progress": 8,
    "z0_no_train": 9,
    "r0_reference": 10,
}


def ffloat(value, default=math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def select_best(rows: list[dict]) -> dict:
    candidates = [r for r in rows if str(r.get("group_name")) not in {"G0_R0_Z0"}]
    if not candidates:
        candidates = list(rows)

    def score(row: dict) -> tuple:
        return (
            ROLE_PRIORITY.get(str(row.get("progress_role")), 99),
            ffloat(row.get("recomputed_ctm_stolen_key_eer"), 999.0),
            ffloat(row.get("full1024_gate_eer"), 999.0),
            ffloat(row.get("allpairs_eer"), 999.0),
            ffloat(row.get("bit_flip_vs_R0"), 999.0),
            -ffloat(row.get("weighted_hamming_gap"), -999.0),
        )

    return sorted(candidates, key=score)[0] if candidates else {}
