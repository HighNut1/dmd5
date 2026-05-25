"""Dev-only candidate selection and readiness audit."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, write_json


def _stable(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def run(config: dict[str, Any], dev_rows: list[dict[str, Any]], diag_rows: list[dict[str, Any]], security_rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_bal = float(config.get("selection", {}).get("baseline_dev_balanced", 0.10864634646962235))
    baseline_eer = float(config.get("selection", {}).get("baseline_dev_eer", 0.10476062192118227))
    min_abs = float(config.get("selection", {}).get("min_abs_dev_balanced_improvement", 0.05))
    min_rel = float(config.get("selection", {}).get("min_relative_dev_balanced_improvement", 0.20))
    sec = {r["candidate"]: r for r in security_rows}
    diag = {r["candidate"]: r for r in diag_rows}
    eligible = []
    for row in dev_rows:
        bal = float(row["dev_balanced"])
        eer = float(row["dev_eer"])
        abs_improve = baseline_bal - bal
        rel_improve = abs_improve / max(baseline_bal, 1e-9)
        dev_improves = (abs_improve >= min_abs) or (rel_improve >= min_rel)
        eer_improves = eer < baseline_eer - 0.01
        security_pass = sec.get(row["candidate"], {}).get("security_smoke_pass") is True or str(sec.get(row["candidate"], {}).get("security_smoke_pass", "")).lower() == "true"
        diag_supports = float(diag.get(row["candidate"], {}).get("improvement_vs_C0", -999.0)) > 0
        ready = bool(dev_improves and eer_improves and _stable(row.get("stable")) and security_pass and diag_supports)
        item = {
            "candidate": row["candidate"],
            "dev_balanced": bal,
            "dev_eer": eer,
            "dev_balanced_abs_improvement": abs_improve,
            "dev_balanced_relative_improvement": rel_improve,
            "dev_improves": dev_improves,
            "dev_eer_improves": eer_improves,
            "stable": _stable(row.get("stable")),
            "security_pass": security_pass,
            "DB1_diagnostic_supports_trend": diag_supports,
            "ready": ready,
        }
        eligible.append(item)
    dev_sorted = sorted(eligible, key=lambda r: r["dev_balanced"])
    selected = dev_sorted[0] if dev_sorted else None
    ready_items = [r for r in dev_sorted if r["ready"]]
    ready_candidate = ready_items[0] if ready_items else None
    reason = "no candidate met dev improvement, stability, security, and diagnostic-support criteria"
    if ready_candidate:
        reason = "candidate met pre-registered readiness criteria"
    payload = {
        "dev_selected_candidate": selected["candidate"] if selected else None,
        "candidate_ready_for_db2_freeze": bool(ready_candidate),
        "ready_candidate": ready_candidate["candidate"] if ready_candidate else None,
        "reason": reason,
        "baseline_dev_balanced_C0": baseline_bal,
        "baseline_dev_eer_C0": baseline_eer,
        "selection_basis": "dev metrics only; DB1 final diagnostic audited separately",
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
        "candidate_audit": eligible,
    }
    write_json(ROOT / "results/week6b_candidate_selection.json", payload)
    return payload

