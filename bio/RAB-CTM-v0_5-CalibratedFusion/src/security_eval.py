from __future__ import annotations

import math
from typing import Any

from .reporting import BASELINE_REVOCATION, BASELINE_UNKNOWN, ROOT, write_csv, write_json


def run_security_eval(pair_score_audit: dict[str, Any], best_eval: dict[str, Any]) -> dict[str, Any]:
    # RAB-v0.5 is calibrated score fusion over unkeyed Final-D4/block distances.
    # It has no block-wise key/version score table, so unknown/revocation cannot be
    # evaluated honestly for the candidate.
    available = False
    row = {
        "candidate": "RAB-v0.5-CalibratedFusion",
        "security_eval_available": available,
        "unknown_key_eer": math.nan,
        "revocation": math.nan,
        "cross_version_distance": math.nan,
        "baseline_unknown_key_eer": BASELINE_UNKNOWN,
        "baseline_revocation": BASELINE_REVOCATION,
        "deploy_candidate_allowed": False,
        "reason": "pair-level block scores are unkeyed and do not contain key/version templates; unknown-key and revocation must be evaluated after keyed block-score support is added.",
    }
    report = {
        **row,
        "pair_score_audit_rebuilt": pair_score_audit.get("pair_score_table_rebuilt"),
        "best_calibrated_test_eer": best_eval.get("test_eer"),
        "guardrails": {"unknown_key_eer_max": 0.001, "revocation_min": 0.396},
    }
    write_csv(ROOT / "results" / "security_eval.csv", [row])
    write_json(ROOT / "results" / "security_eval_report.json", report)
    return report

