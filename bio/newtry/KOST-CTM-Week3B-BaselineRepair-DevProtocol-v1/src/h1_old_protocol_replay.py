"""H1 old-protocol replay after Week3B repair decision."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, read_json, write_csv, write_json


def run(repair: dict[str, Any]) -> dict[str, Any]:
    prior = read_json(WEEK2 / "results/h1_old_protocol_replay_gate.json", {})
    expected = prior.get("expected", {})
    actual = prior.get("actual", {})
    if repair.get("repair_applied") is not True:
        payload: dict[str, Any] = {
            "status": "blocked_no_repair_applied",
            "repair_applied": False,
            "expected": expected,
            "actual": actual,
            "diffs": prior.get("diffs", {}),
            "h1_replay_repaired_pass": False,
            "no_DB1_final_used": True,
            "no_parameter_tuning": True,
            "reason": "No evidence-backed repair wrapper was applied; replay remains unavailable for trusted H1 fresh baseline.",
        }
    else:
        # Placeholder branch for future evidence-backed wrapper. Week3B currently
        # does not alter or rerun old protocol metrics.
        payload = {
            "status": "not_implemented_without_explicit_repair",
            "repair_applied": True,
            "expected": expected,
            "actual": actual,
            "h1_replay_repaired_pass": False,
            "no_DB1_final_used": True,
            "no_parameter_tuning": True,
        }
    rows = [
        {
            "metric": metric,
            "expected": expected.get(metric),
            "actual": actual.get(metric),
            "diff": prior.get("diffs", {}).get(metric),
        }
        for metric in ("EER", "allpairs", "full1024", "unknown", "revocation")
    ]
    write_csv(ROOT / "results/h1_old_protocol_replay_repaired.csv", rows, ["metric", "expected", "actual", "diff"])
    write_json(ROOT / "results/h1_old_protocol_replay_repaired.json", payload)
    return payload

