"""Risk register update after fresh failure."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run() -> dict[str, Any]:
    risks = [
        ("first fresh validation failed", "high", "FVC2002_DB1_A primary_success=false", "lock failure and update claims", "new confirm required"),
        ("fresh EER > 12%", "high", "final fresh EER=0.1241", "domain-generalization roadmap", "develop and validate new version"),
        ("threshold FRR > 50%", "high", "FRR=0.5143", "threshold-transfer research only under new protocol", "pre-register robust threshold policy"),
        ("no trusted H1 fresh baseline", "high", "H1 old replay failed", "repair H1 exporter/baseline", "Week3B H1 repair"),
        ("G2 oracle diagnostic caveat", "medium", "raw G2 exact replay failed/caveated", "do not use as primary success lane", "keep caveat"),
        ("CCF-B acceptance risk increased", "high", "fresh failure and incomplete baselines", "delay or reframe", "new confirm or failure-aware paper"),
        ("method depends on source feature generalization", "high", "G2/KOST v1 fresh EER=0.1268", "upstream robustness work", "new domain-robust source network"),
        ("DB1_A no longer fresh confirm", "high", "DB1 final observed", "reserve new fresh dataset", "manual gate and preregistration"),
        ("accidental post-hoc tuning on DB1_A", "high", "DB1 diagnostics available", "no-tuning guardrail", "separate development and confirm evidence"),
    ]
    payload = {
        "risks": [
            {"item": item, "severity": sev, "evidence": ev, "mitigation": mit, "required_next_step": step}
            for item, sev, ev, mit, step in risks
        ]
    }
    write_json(ROOT / "results/risk_register_after_fresh_failure.json", payload)
    md = "# Risk Register After Fresh Failure\n\n"
    for risk in payload["risks"]:
        md += f"## {risk['item']}\n\n"
        md += f"- severity: {risk['severity']}\n- evidence: {risk['evidence']}\n- mitigation: {risk['mitigation']}\n- required next step: {risk['required_next_step']}\n\n"
    write_text(ROOT / "reports/risk_register_after_fresh_failure.md", md)
    return payload

