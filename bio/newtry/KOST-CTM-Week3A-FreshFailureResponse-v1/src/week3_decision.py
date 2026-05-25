"""Week3A decision logic."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run() -> dict[str, Any]:
    payload = {
        "ready_for_ccfb_submission_now": False,
        "reason": [
            "first fresh validation failed",
            "no trusted H1 fresh baseline",
            "cross-dataset generalization not established",
            "threshold transfer failed on fresh",
        ],
        "recommended_next_phase": [
            "Week3B: repair trusted H1 baseline and prepare domain-generalization development protocol",
            "Week3C: develop pre-registered domain-robust feature/threshold strategy on development data only",
            "Week3D: run new reserved fresh confirm dataset",
        ],
        "paper_options": {
            "A": "Submit current-protocol + fresh failure analysis as a modest/failure-aware paper.",
            "B": "Delay CCF-B submission until new fresh confirm passes.",
            "C": "Pivot paper to failure-aware protected matcher design and domain shift analysis.",
        },
        "recommendation": {
            "for_CCFB_target": "B",
            "for_lower_risk_workshop_or_technical_report": "A",
            "if_domain_shift_analysis_becomes_central": "C",
        },
        "deploy_claim_allowed": False,
    }
    write_json(ROOT / "results/week3a_decision.json", payload)
    return payload

