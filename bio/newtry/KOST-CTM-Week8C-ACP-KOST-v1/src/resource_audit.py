"""Resource audit for Week8C ACP-KOST."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import AUX, ROOT, WEEK2, WEEK7A, WEEK8A2, file_record, project_path, read_json, write_json


def run(config: dict[str, Any], no_network: bool) -> dict[str, Any]:
    a2 = project_path(config["paths"]["a2_checkpoint"])
    records = [
        file_record(a2, "A2 recoverable baseline checkpoint", True),
        file_record(WEEK8A2 / "results/a2_frozen_replay_summary.json", "Week8A2 A2 replay evidence", True),
        file_record(WEEK8A2 / "policies/p1_frozen_anchor_policy.json", "P1 frozen anchor policy", True),
        file_record(WEEK8A2 / "policies/external_asset_gate_v2.json", "external gate v2", True),
        file_record(WEEK7A / "results/week7a_dev_eval_summary.csv", "A2/G0 existing dev replay", True),
        file_record(WEEK7A / "results/week7a_db1_diagnostic_eval_summary.csv", "A2/G0 existing diagnostic replay", True),
        file_record(WEEK7A / "results/embedding_export_summary.csv", "A2/G0 existing export summary", True),
        file_record(WEEK2 / "results/fresh_split_manifest.csv", "DB1 split manifest", True),
        file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "DB1 diagnostic pair table", True),
        file_record(AUX / "results/global_checkpoint_eval.csv", "A2 direct aux eval", False),
    ]
    missing = [r["path"] for r in records if r["required"] and not r["found"]]
    payload = {
        "resources": records,
        "missing_required": missing,
        "blocking_issue": bool(missing),
        "no_network": bool(no_network),
        "network_access": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "P1_used_as_initialization": False,
        "week8a2_decision": read_json(WEEK8A2 / "results/week8a2_revival_decision.json"),
    }
    write_json(ROOT / "results/resource_audit.json", payload)
    return payload
