"""Reserve the next fresh confirm candidate without evaluating it."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK1, read_json, write_json, write_text

PRIORITY = [
    ("FVC2002_DB2_A", "data/processed/FVC2002/DB2_A"),
    ("FVC2002_DB3_A", "data/processed/FVC2002/DB3_A"),
    ("FVC2002_DB4_A", "data/processed/FVC2002/DB4_A"),
]


def run() -> dict[str, Any]:
    inv = read_json(WEEK1 / "results/fresh_data_inventory.json", {})
    candidates = inv.get("candidate_datasets", [])
    selected = None
    for name, path in PRIORITY:
        matches = [c for c in candidates if c.get("path") == path and c.get("clearly_unused_candidate") is True]
        if matches:
            selected = (name, sorted(matches, key=lambda c: c.get("path", ""))[0])
            break
    if selected is None:
        unused = [
            c
            for c in candidates
            if c.get("clearly_unused_candidate") is True and "DB1_A" not in str(c.get("path", ""))
        ]
        if unused:
            c = sorted(unused, key=lambda x: (x.get("priority_bucket", ""), x.get("path", "")))[0]
            selected = (c.get("dataset_id", "other_unused_fvc_like_dataset"), c)
    dataset_name, data = selected if selected else ("external_required", {})
    payload: dict[str, Any] = {
        "reserved_dataset": dataset_name,
        "reserved_dataset_path": data.get("path"),
        "reason": "deterministic priority after excluding observed FVC2002_DB1_A",
        "not_evaluated": True,
        "not_used_for_tuning": True,
        "FVC2002_DB1_status": "diagnostic_observed_not_fresh",
        "manual_gate_required_before_run": True,
        "protocol_must_be_pre_registered_before_eval": True,
        "selection_used_performance": False,
        "reservation_only_no_split_no_eval": True,
        "inventory_record": data,
    }
    write_json(ROOT / "protocol_reservations/next_fresh_confirm_reservation.json", payload)
    md = f"""# Next Fresh Dataset Reservation

- reserved dataset: {payload["reserved_dataset"]}
- reserved path: {payload["reserved_dataset_path"]}
- reason: {payload["reason"]}
- not evaluated: true
- not used for tuning: true
- manual gate required before run: true
- protocol must be pre-registered before evaluation: true
- FVC2002_DB1_A status: diagnostic_observed_not_fresh
"""
    write_text(ROOT / "reports/next_fresh_dataset_reservation.md", md)
    return payload

