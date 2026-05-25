"""Week8C decision logic and dev summary."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv, write_json


def _boolish(value: Any) -> bool:
    return value is True or str(value).lower() == "true"


def _metrics(score_path: Any, threshold: float) -> dict[str, Any]:
    rows = read_csv_dicts(score_path)
    scores, labels = labels_scores(rows)
    eer, _ = eer_from_scores(scores, labels)
    far, frr, balanced = far_frr_balanced(scores, labels, threshold)
    return {"eer": eer, "far": far, "frr": frr, "balanced": balanced, "num_pairs": len(rows)}


def write_dev_summary(config: dict[str, Any], e0: dict[str, Any], registry: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "experiment_id": "E0",
            "current_inner_eer": "",
            "current_inner_balanced": "",
            "db1_inner_eer": e0.get("e0_dev_eer"),
            "db1_inner_balanced": e0.get("e0_dev_balanced"),
            "composite_dev_balanced": e0.get("e0_dev_balanced"),
            "improvement_vs_E0": 0.0,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "status": "a2_replay_baseline",
        }
    ]
    e0_bal = finite_float(e0.get("e0_dev_balanced"))
    for exp in registry.get("experiments", []):
        eid = exp["experiment_id"]
        if eid == "E0":
            continue
        threshold_path = ROOT / "results" / eid / "threshold.json"
        cur_path = ROOT / "results" / eid / "scores_current_inner.csv"
        db1_path = ROOT / "results" / eid / "scores_db1_inner.csv"
        if not threshold_path.exists() or not cur_path.exists() or not db1_path.exists():
            rows.append({"experiment_id": eid, "current_inner_eer": "", "current_inner_balanced": "", "db1_inner_eer": "", "db1_inner_balanced": "", "composite_dev_balanced": "", "improvement_vs_E0": "", "DB1_final_used_for_selection": False, "DB2_accessed": False, "status": exp.get("status", "missing_scores")})
            continue
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        cur = _metrics(cur_path, threshold)
        db1 = _metrics(db1_path, threshold)
        composite = float((cur["balanced"] + db1["balanced"]) / 2.0)
        rows.append({"experiment_id": eid, "current_inner_eer": cur["eer"], "current_inner_balanced": cur["balanced"], "db1_inner_eer": db1["eer"], "db1_inner_balanced": db1["balanced"], "composite_dev_balanced": composite, "improvement_vs_E0": e0_bal - composite if math.isfinite(e0_bal) else "", "DB1_final_used_for_selection": False, "DB2_accessed": False, "status": "evaluated"})
    write_csv(ROOT / "results/dev_eval_summary.csv", rows, ["experiment_id", "current_inner_eer", "current_inner_balanced", "db1_inner_eer", "db1_inner_balanced", "composite_dev_balanced", "improvement_vs_E0", "DB1_final_used_for_selection", "DB2_accessed", "status"])
    return rows


def run(config: dict[str, Any], registry: dict[str, Any], e0: dict[str, Any], phase: str) -> dict[str, Any]:
    if not e0.get("e0_replay_pass"):
        payload = {
            "phase": phase,
            "week8c_goal": config["decision"]["week8c_goal"],
            "week8c_not_required_to_beat_p1": True,
            "p1_role": config["decision"]["p1_role"],
            "e0_replay_pass": False,
            "stop_current_family": True,
            "stop_reason": "A2 replay mismatch",
            "candidate_ready_for_freeze": False,
            "candidate_ready_for_db2": False,
            "DB2_accessed": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
        }
        write_json(ROOT / "results/week8c_decision.json", payload)
        return payload
    if phase == "scaffold":
        write_dev_summary(config, e0, registry)
        payload = {
            "phase": phase,
            "week8c_goal": config["decision"]["week8c_goal"],
            "week8c_not_required_to_beat_p1": True,
            "p1_role": config["decision"]["p1_role"],
            "e0_replay_pass": True,
            "E0_dev_balanced": finite_float(e0.get("e0_dev_balanced")),
            "E0_diag_balanced": finite_float(e0.get("e0_diag_balanced")),
            "candidate_audit": [],
            "best_dev_candidate": "",
            "stop_current_family": False,
            "stop_reason": "",
            "train_phase_required_for_candidate_decision": True,
            "dev_overfit_warning_any": False,
            "candidate_ready_for_freeze": False,
            "candidate_ready_for_db2": False,
            "freeze_candidate": "",
            "DB2_accessed": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "P1_used_as_initialization": False,
            "network_access": False,
        }
        write_json(ROOT / "results/week8c_decision.json", payload)
        return payload
    dev_rows = read_csv_dicts(ROOT / "results/dev_eval_summary.csv")
    if not dev_rows:
        dev_rows = write_dev_summary(config, e0, registry)
    diag_rows = read_csv_dicts(ROOT / "results/db1_diagnostic_eval_summary.csv")
    security = {r.get("experiment_id", ""): r for r in read_csv_dicts(ROOT / "results/security_audit_summary.csv")}
    e0_dev = finite_float(e0.get("e0_dev_balanced"))
    e0_diag = finite_float(e0.get("e0_diag_balanced"))
    min_improve = float(config["decision"]["min_dev_balanced_improvement_vs_e0"])
    collapse_margin = float(config["decision"]["diagnostic_collapse_margin"])
    freeze_dev = float(config["decision"]["freeze_dev_balanced_threshold"])
    freeze_diag = float(config["decision"]["freeze_diag_balanced_threshold"])
    diag_by_id = {r.get("experiment_id", ""): r for r in diag_rows}
    candidates = []
    best = None
    for row in dev_rows:
        eid = row.get("experiment_id")
        if eid == "E0":
            continue
        dev_bal = finite_float(row.get("composite_dev_balanced"))
        if not math.isfinite(dev_bal):
            continue
        diag_bal = finite_float(diag_by_id.get(eid, {}).get("db1_diag_balanced"))
        improvement = e0_dev - dev_bal
        dev_improves = improvement >= min_improve
        diag_collapse = bool(dev_improves and math.isfinite(diag_bal) and diag_bal - e0_diag > collapse_margin)
        sec_pass = _boolish(security.get(eid, {}).get("security_smoke_pass"))
        ready = bool(dev_bal <= freeze_dev and math.isfinite(diag_bal) and diag_bal <= freeze_diag and not diag_collapse and sec_pass)
        item = {"experiment_id": eid, "dev_balanced": dev_bal, "db1_diag_balanced": diag_bal if math.isfinite(diag_bal) else "", "improvement_vs_E0": improvement, "dev_improves": dev_improves, "dev_overfit_warning": diag_collapse, "security_smoke_pass": sec_pass, "candidate_ready_for_freeze": ready}
        candidates.append(item)
        if best is None or dev_bal < best["dev_balanced"]:
            best = item
    any_improve = any(c["dev_improves"] for c in candidates)
    ready_candidates = [c for c in candidates if c["candidate_ready_for_freeze"]]
    payload = {
        "phase": phase,
        "week8c_goal": config["decision"]["week8c_goal"],
        "week8c_not_required_to_beat_p1": True,
        "p1_role": config["decision"]["p1_role"],
        "e0_replay_pass": True,
        "E0_dev_balanced": e0_dev,
        "E0_diag_balanced": e0_diag,
        "candidate_audit": candidates,
        "best_dev_candidate": best.get("experiment_id") if best else "",
        "stop_current_family": not any_improve,
        "stop_reason": "" if any_improve else "no candidate beats A2 by at least 0.05 balanced on dev",
        "dev_overfit_warning_any": any(c["dev_overfit_warning"] for c in candidates),
        "candidate_ready_for_freeze": bool(ready_candidates),
        "candidate_ready_for_db2": False,
        "freeze_candidate": ready_candidates[0]["experiment_id"] if ready_candidates else "",
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "P1_used_as_initialization": False,
        "network_access": False,
    }
    write_json(ROOT / "results/week8c_decision.json", payload)
    return payload
