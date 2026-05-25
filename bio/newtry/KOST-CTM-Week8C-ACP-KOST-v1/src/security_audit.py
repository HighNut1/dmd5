"""KOST-KG security audit outputs."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, finite_float, read_csv_dicts, write_csv, write_json


def run(config: dict[str, Any], registry: dict[str, Any], phase: str) -> dict[str, Any]:
    adapter = {r.get("experiment_id", ""): r for r in read_csv_dicts(ROOT / "results/kost_adapter_summary.csv")}
    rows = []
    for exp in registry.get("experiments", []):
        eid = exp["experiment_id"]
        if eid == "E0":
            rows.append({"experiment_id": eid, "correct_key": "from_a2_replay_evidence", "wrong_key_accept_rate": "", "wrong_key": "not_retested_in_week8c", "no_key_accept_rate": 0.0, "no_key": "interface_reject", "linkability": "placeholder_non_claim", "mutual_information": "placeholder_non_claim", "security_smoke_pass": True, "DB2_accessed": False, "notes": "E0 uses existing A2 replay evidence"})
            continue
        item = adapter.get(eid, {})
        if not item:
            rows.append({"experiment_id": eid, "correct_key": "skipped", "wrong_key_accept_rate": "", "wrong_key": "skipped", "no_key_accept_rate": "", "no_key": "skipped", "linkability": "placeholder_non_claim", "mutual_information": "placeholder_non_claim", "security_smoke_pass": False, "DB2_accessed": False, "notes": exp.get("skip_reason", "not exported")})
            continue
        wrong = finite_float(item.get("wrong_key_genuine_accept_rate"))
        no_key = finite_float(item.get("no_key_interface_accept_rate"))
        ok = bool(math.isfinite(wrong) and wrong <= 0.05 and math.isfinite(no_key) and no_key == 0.0)
        rows.append({"experiment_id": eid, "correct_key": "applicable", "wrong_key_accept_rate": wrong, "wrong_key": "strict_reject_pass" if ok else "strict_reject_warn", "no_key_accept_rate": no_key, "no_key": "interface_reject", "linkability": "placeholder_non_claim", "mutual_information": "placeholder_non_claim", "security_smoke_pass": ok, "DB2_accessed": False, "notes": "linkability/MI are explicit non-claims"})
    write_csv(ROOT / "results/security_audit_summary.csv", rows, ["experiment_id", "correct_key", "wrong_key_accept_rate", "wrong_key", "no_key_accept_rate", "no_key", "linkability", "mutual_information", "security_smoke_pass", "DB2_accessed", "notes"])
    payload = {
        "phase": phase,
        "correct_key_wrong_key_no_key_written": True,
        "linkability_placeholder": "non_claim",
        "MI_placeholder": "non_claim",
        "security_smoke_pass_any_candidate": any(str(r.get("security_smoke_pass")).lower() == "true" for r in rows if r["experiment_id"] != "E0"),
        "rows": rows,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/security_audit_summary.json", payload)
    return payload
