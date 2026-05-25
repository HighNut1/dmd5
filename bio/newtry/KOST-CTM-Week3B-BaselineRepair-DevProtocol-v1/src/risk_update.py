"""Week3B risk update."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run(replay: dict[str, Any]) -> dict[str, Any]:
    h1_status = "resolved" if replay.get("h1_replay_repaired_pass") else "unresolved"
    risks = [
        {"risk": "H1 baseline gap", "status": h1_status, "mitigation": "repair exact Final-D4 adapter or use caveated alternative baseline"},
        {"risk": "DB1 diagnostic-only", "status": "locked", "mitigation": "never report DB1 as fresh confirm"},
        {"risk": "DB2 contamination", "status": "guardrail required", "mitigation": "no split/eval/development access before one-shot confirm"},
        {"risk": "source feature generalization", "status": "high", "mitigation": "Week3C upstream robustness development"},
        {"risk": "threshold transfer", "status": "high", "mitigation": "pre-registered robust calibration research only"},
        {"risk": "CCF-B submission delay", "status": "high", "mitigation": "delay until trusted baseline and new fresh confirm"},
    ]
    payload = {"risks": risks, "h1_baseline_gap_status": h1_status}
    write_json(ROOT / "results/week3b_risk_update.json", payload)
    md = "# Week3B Risk Update\n\n"
    for r in risks:
        md += f"- {r['risk']}: {r['status']} | mitigation: {r['mitigation']}\n"
    write_text(ROOT / "reports/week3b_risk_update.md", md)
    return payload

