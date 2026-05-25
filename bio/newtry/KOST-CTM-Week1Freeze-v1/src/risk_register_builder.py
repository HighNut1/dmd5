"""Build the reviewer and validation risk register."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, now_iso, write_json, write_text


RISKS = [
    {
        "risk": "final reference already observed",
        "severity": "high",
        "mitigation": "Frame all current results as current-protocol frozen diagnostic evidence.",
        "current_status": "Acknowledged in claim audit and manuscript limitations.",
        "required_next_action": "Run the pre-registered fresh validation protocol before stronger claims.",
    },
    {
        "risk": "no fresh held-out validation yet",
        "severity": "high",
        "mitigation": "Freeze protocol before running any fresh evaluation.",
        "current_status": "Fresh validation required.",
        "required_next_action": "Acquire or confirm unused data and run frozen harness later.",
    },
    {
        "risk": "strict reject depends on key/tag validation",
        "severity": "high",
        "mitigation": "State strict key/tag rejection assumption wherever unknown-key pass is discussed.",
        "current_status": "Caveated in manuscript polish and submission assembly.",
        "required_next_action": "Add a threat-model box and implementation note.",
    },
    {
        "risk": "with-key invertibility risk remains",
        "severity": "high",
        "mitigation": "Do not claim protection against a correct-key adversary.",
        "current_status": "Recorded as a limitation.",
        "required_next_action": "Discuss key compromise and revocation scope.",
    },
    {
        "risk": "subgroup small-sample warnings",
        "severity": "medium",
        "mitigation": "Report subgroup warnings and avoid broad demographic claims.",
        "current_status": "Bootstrap/stability artifacts exist but are diagnostic.",
        "required_next_action": "Use larger fresh data if possible.",
    },
    {
        "risk": "zNorm/T11 discovered before Phase2D",
        "severity": "medium-high",
        "mitigation": "Pre-register the next fresh protocol and report all failures.",
        "current_status": "Current pass is frozen diagnostic rather than fresh validation.",
        "required_next_action": "Do not tune T11 or the cohort after fresh results.",
    },
    {
        "risk": "no formal security proof",
        "severity": "medium-high",
        "mitigation": "Position the method as empirical template-protection research with diagnostic guardrails.",
        "current_status": "No proof claim is made.",
        "required_next_action": "Add threat model and security analysis, but do not present it as a proof.",
    },
    {
        "risk": "external dataset availability uncertain",
        "severity": "medium",
        "mitigation": "Inventory local data and prepare an external-data protocol template.",
        "current_status": "Data inventory completed without evaluation.",
        "required_next_action": "Confirm licensing and freshness before running validation.",
    },
    {
        "risk": "baseline implementation fairness",
        "severity": "medium",
        "mitigation": "Freeze the evaluation matrix and report baseline source artifacts.",
        "current_status": "H1/G2/QCTF/KSP/KOST v1 artifacts are hash-audited.",
        "required_next_action": "Keep baselines under identical fresh splits and metrics.",
    },
    {
        "risk": "venue mismatch risk",
        "severity": "medium",
        "mitigation": "Use a primary CCF-B journal strategy with security and recognition backups.",
        "current_status": "Venue strategy frozen.",
        "required_next_action": "Adapt framing and formatting after adviser decision.",
    },
]


def run() -> dict[str, Any]:
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "risks": RISKS,
        "high_risk_items": [r for r in RISKS if r["severity"].startswith("high")],
    }
    write_json(ROOT / "results/risk_register.json", payload)
    md = f"""# Risk Register

{markdown_table(["Risk", "Severity", "Mitigation", "Current status", "Required next action"], [(r["risk"], r["severity"], r["mitigation"], r["current_status"], r["required_next_action"]) for r in RISKS])}
"""
    write_text(ROOT / "reports/risk_register.md", md)
    return payload
