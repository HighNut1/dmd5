"""H1 DB1 diagnostic baseline gate."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json


def run(replay: dict[str, Any], skip: bool = False) -> dict[str, Any]:
    if skip:
        reason = "skip requested"
    elif replay.get("h1_replay_repaired_pass") is not True:
        reason = "H1 old-protocol replay is not repaired; DB1 diagnostic H1 baseline cannot be trusted."
    else:
        reason = ""
    if reason:
        payload = {
            "status": "not_run",
            "reason": reason,
            "diagnostic_caveat": "DB1_A is observed diagnostic data, not fresh confirm.",
            "h1_db1_diagnostic_available": False,
            "used_for_tuning": False,
            "used_for_fresh_success_claim": False,
        }
        write_json(ROOT / "baselines/h1_db1_diagnostic_baseline.json", payload)
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            write_csv(
                ROOT / "baselines" / f"h1_db1_diagnostic_scores_{split}.csv",
                [],
                ["pair_id", "left_index", "right_index", "label", "score", "split"],
            )
        return payload
    payload = {
        "status": "not_implemented_in_week3b_without_repaired_exporter",
        "h1_db1_diagnostic_available": False,
        "diagnostic_caveat": "diagnostic_only_observed_db1",
    }
    write_json(ROOT / "baselines/h1_db1_diagnostic_baseline.json", payload)
    return payload

