"""Week7A smoke decision and Week7B pilot proposal."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, finite_float, read_csv_dicts, write_json, write_text


def _row_by_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row.get("group", ""): row for row in rows}


def _boolish(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def _week7b_plan(candidates: list[str], blocking: bool, no_signal: bool) -> str:
    if blocking:
        body = [
            "# Week7B Pilot Plan",
            "",
            "Status: blocked before meaningful pilot.",
            "",
            "Recommended next action: repair current-protocol raw image availability or manifest routing, then rerun Week7A smoke without touching DB2.",
        ]
    elif candidates:
        body = [
            "# Week7B Pilot Plan",
            "",
            "Status: positive Week7A smoke signal on development-only criteria.",
            "",
            "Candidate groups for longer pilot:",
        ]
        body.extend(f"- {name}" for name in candidates)
        body.extend(
            [
                "",
                "Week7B should keep DB2 untouched, extend only pre-registered positive groups, keep threshold/candidate selection on current_inner + db1_inner, and use DB1 final diagnostic only after selection.",
            ]
        )
    elif no_signal:
        body = [
            "# Week7B Pilot Plan",
            "",
            "Status: no positive smoke signal.",
            "",
            "Recommended next action: revise upstream architecture or move to a failure-aware writeup / externally-gated minutiae route. Do not run DB2 confirm.",
        ]
    else:
        body = [
            "# Week7B Pilot Plan",
            "",
            "Status: inconclusive smoke.",
            "",
            "Recommended next action: inspect logs and resource routing before any longer training.",
        ]
    return "\n".join(body) + "\n"


def run(config: dict[str, Any], audit: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    dev_rows = read_csv_dicts(ROOT / "results/week7a_dev_eval_summary.csv")
    train_rows = read_csv_dicts(ROOT / "results/week7a_smoke_train_summary.csv")
    security_rows = read_csv_dicts(ROOT / "results/week7a_security_smoke_summary.csv")
    dev = _row_by_group(dev_rows)
    train = _row_by_group(train_rows)
    security = _row_by_group(security_rows)
    g0 = dev.get("G0_replay", {})
    g0_comp = finite_float(g0.get("composite_inner_dev_balanced"))
    g0_current = finite_float(g0.get("current_inner_balanced"))
    min_improve = float(config.get("decision", {}).get("min_abs_composite_improvement", 0.02))
    max_current_degrade = float(config.get("decision", {}).get("max_current_degradation", 0.01))
    candidates: list[str] = []
    candidate_reasons: dict[str, str] = {}
    evaluated: list[dict[str, Any]] = []
    for group in registry.get("groups", []):
        name = group["group"]
        if name == "G0_replay" or group.get("status") == "skipped_unavailable":
            continue
        row = dev.get(name, {})
        comp = finite_float(row.get("composite_inner_dev_balanced"))
        current = finite_float(row.get("current_inner_balanced"))
        sec_pass = _boolish(security.get(name, {}).get("security_smoke_pass"))
        train_status = train.get(name, {}).get("status", "")
        improvement = g0_comp - comp if math.isfinite(g0_comp) and math.isfinite(comp) else math.nan
        current_degrade = current - g0_current if math.isfinite(g0_current) and math.isfinite(current) else math.nan
        ok = (
            train_status == "trained"
            and math.isfinite(improvement)
            and improvement >= min_improve
            and math.isfinite(current_degrade)
            and current_degrade <= max_current_degrade
            and sec_pass
        )
        reason = (
            f"improvement={improvement:.6f}, current_degrade={current_degrade:.6f}, "
            f"security_pass={sec_pass}, train_status={train_status}"
            if math.isfinite(improvement) and math.isfinite(current_degrade)
            else "metrics unavailable"
        )
        if ok:
            candidates.append(name)
        candidate_reasons[name] = reason
        evaluated.append(
            {
                "group": name,
                "composite_improvement_vs_G0": improvement,
                "current_degradation_vs_G0": current_degrade,
                "security_smoke_pass": sec_pass,
                "train_status": train_status,
                "positive": ok,
            }
        )
    blocking = bool(audit.get("blocking_issue"))
    positive = bool(candidates) and not blocking
    no_signal = not positive and not blocking
    if blocking:
        recommended = "repair current raw image/resource routing, then rerun Week7A smoke; DB2 remains untouched"
    elif positive:
        recommended = "Week7B pilot on development-selected RMDG groups only; DB2 confirm still requires separate manual gate"
    else:
        recommended = "no positive Week7A smoke signal; revise upstream architecture or prepare failure-aware paper / externally-gated minutiae route"
    payload = {
        "positive_smoke_signal": positive,
        "candidate_for_week7b_pilot": candidates,
        "candidate_reasons": candidate_reasons,
        "evaluated_groups": evaluated,
        "no_signal": no_signal,
        "blocking_issue": blocking,
        "blocking_issues": audit.get("blocking_issues", []),
        "G0_composite_inner_dev_balanced": g0_comp,
        "selection_basis": "current_inner_val + db1_inner_val only",
        "DB1_final_used_for_selection": False,
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
        "recommended_next": recommended,
        "ready_for_DB2_confirm": False,
        "deploy_ready_claim": False,
    }
    write_json(ROOT / "results/week7a_decision.json", payload)
    if candidates:
        write_json(
            ROOT / "freeze_package/week7b_pilot_candidates.json",
            {
                "candidate_for_week7b_pilot": candidates,
                "DB2_confirm_not_run": True,
                "manual_gate_required_before_DB2": True,
                "no_deploy_ready_claim": True,
            },
        )
    else:
        write_json(
            ROOT / "freeze_package/no_week7a_freeze_candidate.json",
            {
                "candidate_for_week7b_pilot": [],
                "DB2_confirm_not_run": True,
                "reason": recommended,
            },
        )
    write_text(ROOT / "week7b_plan/week7b_pilot_plan.md", _week7b_plan(candidates, blocking, no_signal))
    return payload
