"""Plan for repairing trusted H1 fresh baseline without tuning KOST."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, read_json, write_json, write_text


def run() -> dict[str, Any]:
    h1 = read_json(WEEK2 / "results/h1_old_protocol_replay_gate.json", {})
    payload: dict[str, Any] = {
        "h1_replay_issue": {
            "h1_replay_pass": h1.get("h1_replay_pass") is True,
            "expected_EER": h1.get("expected", {}).get("EER", 0.07242364532019703),
            "actual_EER": h1.get("actual", {}).get("EER", 0.07569786535303777),
            "expected_allpairs": h1.get("expected", {}).get("allpairs", 0.09170258620689656),
            "actual_allpairs": h1.get("actual", {}).get("allpairs", 0.09181034482758621),
            "reason": h1.get("reason", "H1 old protocol replay failed exact tolerance"),
        },
        "repair_steps": [
            "Reproduce H1 exporter on old protocol reference images.",
            "Diagnose preprocessing, checkpoint, tensor stage, selected dims, and distance metric ordering.",
            "Restore trusted H1 old-protocol replay before reporting H1 fresh baseline.",
            "Do not use H1 repair to tune KOST, zNorm, T11, or any protected candidate.",
            "Once H1 replay passes, compute H1 fresh baseline on the same frozen FVC2002_DB1 split only as a baseline report, not tuning.",
            "If H1 cannot be repaired, use an alternative trusted baseline and mark the caveat.",
        ],
        "fresh_baseline_impact": "secondary_success vs H1 remains non-evaluable until trusted H1 replay is repaired",
        "do_not_tune_KOST": True,
    }
    write_json(ROOT / "results/h1_baseline_repair_plan.json", payload)
    md = "# H1 Baseline Repair Plan\n\n"
    issue = payload["h1_replay_issue"]
    md += f"- expected / actual EER: {issue['expected_EER']} / {issue['actual_EER']}\n"
    md += f"- expected / actual allpairs: {issue['expected_allpairs']} / {issue['actual_allpairs']}\n"
    md += "\n## Steps\n\n" + "\n".join(f"- {step}" for step in payload["repair_steps"]) + "\n"
    write_text(ROOT / "reports/h1_baseline_repair_plan.md", md)
    return payload

