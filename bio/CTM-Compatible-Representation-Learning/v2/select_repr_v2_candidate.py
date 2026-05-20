from __future__ import annotations

import math


ROLE_PRIORITY = {
    "strong_repair_success": 1,
    "moderate_repair_success": 2,
    "strict_deploy": 3,
    "effective_repair_progress": 4,
    "ctm_retained_but_guardrail_failed": 5,
    "strict_deploy_but_ctm_regressed": 6,
    "tradeoff_confirmed": 7,
    "not_candidate": 8,
    "unsafe_progress": 9,
    "z0_no_train": 10,
    "r0_reference": 11,
}


def ffloat(value, default=math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def select_best(rows: list[dict]) -> dict:
    candidates = [r for r in rows if str(r.get("group_name")) != "G0_R0_Z0"]
    if not candidates:
        candidates = list(rows)

    def score(row: dict) -> tuple:
        role = str(row.get("progress_role", "not_candidate"))
        return (
            ROLE_PRIORITY.get(role, 99),
            ffloat(row.get("recomputed_ctm_stolen_key_eer"), 999.0),
            0 if bool(row.get("gate_repaired_vs_v1")) else 1,
            0 if bool(row.get("allpairs_repaired_vs_v1")) else 1,
            ffloat(row.get("bit_flip_vs_R0"), 999.0),
        )

    return sorted(candidates, key=score)[0] if candidates else {}
