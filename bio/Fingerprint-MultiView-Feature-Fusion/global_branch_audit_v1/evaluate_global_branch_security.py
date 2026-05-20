from __future__ import annotations

import math

from load_global_branch_audit_resources import GUARD


def evaluate_security(ctm_row: dict) -> dict:
    unknown = float(ctm_row.get("global_unknown_key_eer", math.nan))
    revocation = float(ctm_row.get("global_revocation", math.nan))
    return {
        "global_unknown_key_eer": unknown,
        "global_fixed_unknown_far": ctm_row.get("global_fixed_unknown_far", math.nan),
        "global_revocation": revocation,
        "global_security_metrics_complete": not (math.isnan(unknown) or math.isnan(revocation)),
        "global_unknown_pass": bool(not math.isnan(unknown) and unknown <= GUARD["unknown_guardrail"]),
        "global_revocation_pass": bool(not math.isnan(revocation) and revocation >= GUARD["revocation_guardrail"]),
    }

