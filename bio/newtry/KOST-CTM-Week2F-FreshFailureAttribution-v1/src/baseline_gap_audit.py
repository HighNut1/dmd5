"""H1 baseline availability and comparison gap audit."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, read_json, write_json, write_text


def run() -> dict[str, Any]:
    h1_gate = read_json(WEEK2 / "results/h1_old_protocol_replay_gate.json", {})
    h1_eval = read_json(WEEK2 / "results/H1_FinalD4_baseline/fresh_eval.json", {})
    decision = read_json(WEEK2 / "results/fresh_validation_decision.json", {})
    payload: dict[str, Any] = {
        "H1_fresh_baseline_available": False,
        "H1_old_protocol_replay_pass": h1_gate.get("h1_replay_pass") is True,
        "H1_old_protocol_expected_EER": h1_gate.get("expected", {}).get("EER"),
        "H1_old_protocol_actual_EER": h1_gate.get("actual", {}).get("EER"),
        "H1_old_protocol_expected_allpairs": h1_gate.get("expected", {}).get("allpairs"),
        "H1_old_protocol_actual_allpairs": h1_gate.get("actual", {}).get("allpairs"),
        "H1_fresh_eval_status": h1_eval.get("status"),
        "secondary_success_vs_H1_evaluable": decision.get("secondary_success_evaluable") is True,
        "impact": "Secondary success against H1 cannot be evaluated; do not compare final KOST to an unavailable H1 fresh baseline.",
        "recommended_H1_baseline_next_step": "Repair or independently validate the H1 arbitrary-image exporter, then run a separate trusted H1 baseline report without changing KOST fresh results.",
    }
    write_json(ROOT / "results/baseline_gap_audit.json", payload)
    md = f"""# Baseline Gap Audit

- H1 fresh baseline available: false
- H1 old protocol replay pass: {payload["H1_old_protocol_replay_pass"]}
- expected H1 EER: {payload["H1_old_protocol_expected_EER"]}
- actual H1 EER: {payload["H1_old_protocol_actual_EER"]}
- impact: {payload["impact"]}
- recommended next step: {payload["recommended_H1_baseline_next_step"]}
"""
    write_text(ROOT / "reports/baseline_gap_audit.md", md)
    return payload
