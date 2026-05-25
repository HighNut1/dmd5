"""Freeze venue strategy without claiming venue fit or acceptance readiness."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, now_iso, write_json, write_text


VENUES = [
    {
        "venue": "Computers & Security",
        "category": "Primary CCF-B journal",
        "why_fit": "Template protection, biometric security diagnostics, and risk-aware evaluation match the journal scope.",
        "extra_work_required": "Fresh validation, real citations, final figures, ethics/security note, and careful framing as current-protocol evidence.",
        "risk_level": "medium",
        "recommended_manuscript_framing": "Failure-driven cancelable fingerprint authentication with frozen diagnostic results and fresh validation requirement.",
    },
    {
        "venue": "Pattern Recognition",
        "category": "Secondary journal",
        "why_fit": "The score-preserving transform and biometric matching angle can fit a recognition-methods audience.",
        "extra_work_required": "Stronger comparative baselines, clearer dataset protocol, and fresh validation.",
        "risk_level": "medium-high",
        "recommended_manuscript_framing": "Pattern-recognition method for protected matching, emphasizing score geometry preservation.",
    },
    {
        "venue": "ACM TOPS",
        "category": "Security backup journal",
        "why_fit": "Biometric template protection and threat-model caveats are security-relevant.",
        "extra_work_required": "More security analysis, stronger attacker model discussion, and likely extra validation.",
        "risk_level": "high",
        "recommended_manuscript_framing": "Security engineering study with diagnostic guardrails, not a security proof paper.",
    },
    {
        "venue": "Journal of Computer Security",
        "category": "Security backup journal",
        "why_fit": "Cancelable biometrics and protected authentication are in scope if limitations are explicit.",
        "extra_work_required": "Fresh validation, literature grounding, and threat model expansion.",
        "risk_level": "high",
        "recommended_manuscript_framing": "Protected biometric authentication under a clear non-deployment research setting.",
    },
    {
        "venue": "ACSAC",
        "category": "CCF-B conference backup",
        "why_fit": "Applied security framing can work if the contribution is positioned as system-oriented template protection.",
        "extra_work_required": "Shorter paper framing, stronger threat model, figures, and fresh validation if possible.",
        "risk_level": "high",
        "recommended_manuscript_framing": "Applied protected authentication pipeline with pre-registered validation plan.",
    },
    {
        "venue": "ESORICS",
        "category": "CCF-B conference backup",
        "why_fit": "Security/privacy angle is relevant, but reviewers may expect deeper proof or threat modeling.",
        "extra_work_required": "Sharper security story, related work, and fresh held-out evidence.",
        "risk_level": "high",
        "recommended_manuscript_framing": "Cancelable biometric template protection with transparent limitations.",
    },
    {
        "venue": "IEEE TIFS",
        "category": "Stretch target",
        "why_fit": "Strong biometric security venue with direct template-protection relevance.",
        "extra_work_required": "Substantial fresh/external validation, polished comparisons, and a more complete security evaluation.",
        "risk_level": "very high",
        "recommended_manuscript_framing": "Robust biometric template protection with multi-dataset validation.",
    },
]


def run() -> dict[str, Any]:
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "strategy_only": True,
        "not_claiming_venue_readiness": True,
        "current_version_note": "The current version still needs fresh validation for stronger claims and is not deploy-ready.",
        "venues": VENUES,
    }
    write_json(ROOT / "results/venue_strategy_lock.json", payload)
    rows = [
        (v["venue"], v["category"], v["risk_level"], v["why_fit"], v["extra_work_required"])
        for v in VENUES
    ]
    md = f"""# Venue Strategy

This is a frozen submission strategy, not a claim that the manuscript already satisfies any venue.

The current version is a paper-ready current-protocol package, but fresh validation is still required for stronger claims and it is not deploy-ready.

{markdown_table(["Venue", "Category", "Risk", "Why fit", "Extra work required"], rows)}
"""
    write_text(ROOT / "reports/venue_strategy.md", md)
    return payload
