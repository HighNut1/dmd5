from __future__ import annotations

import math
from typing import Any

from build_multimask_templates import REFERENCE_VALUES, ROOT, write_json, write_csv


ROLE_PRIORITY = {
    "ideal_multimask_candidate": 1,
    "strong_multimask_candidate": 2,
    "quality_aware_success": 3,
    "effective_multimask_progress": 4,
    "security_risk_improved_eer": 5,
    "no_multimask_benefit": 6,
    "not_candidate": 7,
}


def _best_by(rows: list[dict[str, Any]], predicate) -> dict[str, Any] | None:
    cand = [row for row in rows if predicate(row) and math.isfinite(float(row.get("stolen_key_eer", math.nan)))]
    return min(cand, key=lambda r: float(r["stolen_key_eer"])) if cand else None


def _same_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (int(row["K"]), int(row["G"]), row["fusion_method"], row["distance_weighting"])


def _quality_aware_success(row: dict[str, Any], merged: list[dict[str, Any]]) -> bool:
    if "quality" not in row["mask_type"] and "objective" not in row["mask_type"]:
        return False
    same = _same_key(row)
    random_rows = [r for r in merged if r["mask_type"] == "random_multimask" and _same_key(r) == same]
    qsingle = [
        r
        for r in merged
        if r["mask_type"] == "quality_single"
        and int(r["G"]) == int(row["G"])
        and r["distance_weighting"] == row["distance_weighting"]
    ]
    if not random_rows or not qsingle:
        return False
    return float(row["stolen_key_eer"]) < min(float(r["stolen_key_eer"]) for r in random_rows) and float(row["stolen_key_eer"]) < min(
        float(r["stolen_key_eer"]) for r in qsingle
    )


def assign_role(row: dict[str, Any], merged: list[dict[str, Any]], finald4_eer: float, quality_single_eer: float, random_multimask_eer: float) -> str:
    stolen = float(row["stolen_key_eer"])
    unknown_ok = bool(row.get("unknown_guardrail_passed"))
    rev_ok = bool(row.get("revocation_guardrail_passed"))
    guard = bool(row.get("security_guardrails_passed"))
    K = int(row["K"])
    cost = str(row["security_cost_level"])
    if stolen <= 0.070 and unknown_ok and rev_ok and K <= 5 and cost in ["low", "medium"]:
        return "ideal_multimask_candidate"
    if stolen < REFERENCE_VALUES["representation_v1_best_eer"] and unknown_ok and rev_ok and K <= 5 and cost in ["low", "medium"]:
        return "strong_multimask_candidate"
    if _quality_aware_success(row, merged):
        return "quality_aware_success"
    if stolen < REFERENCE_VALUES["ctm_aware_retrain_v3_eer"] and guard and (cost == "high" or float(row["union_coverage_ratio"]) > 0.90):
        return "effective_multimask_progress"
    if stolen < finald4_eer and (not guard or cost == "high"):
        return "security_risk_improved_eer"
    if stolen >= min(finald4_eer, quality_single_eer):
        return "no_multimask_benefit"
    return "not_candidate"


def select_multimask_candidate(eval_rows: list[dict[str, Any]], security_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    security_by_key = {
        (row["config_name"], row["distance_weighting"], row["fusion_method"]): row
        for row in security_rows
    }
    merged: list[dict[str, Any]] = []
    for row in eval_rows:
        sec = security_by_key.get((row["config_name"], row["distance_weighting"], row["fusion_method"]))
        if sec is None:
            continue
        merged.append({**row, **sec})
    finald4 = _best_by(merged, lambda r: r["config_name"] == "B0_FinalD4_single")
    quality_single = _best_by(merged, lambda r: r["mask_type"] == "quality_single")
    random_multi = _best_by(merged, lambda r: r["mask_type"] == "random_multimask")
    finald4_eer = float(finald4["stolen_key_eer"]) if finald4 else REFERENCE_VALUES["main_ctm_eer"]
    quality_single_eer = float(quality_single["stolen_key_eer"]) if quality_single else math.inf
    random_multimask_eer = float(random_multi["stolen_key_eer"]) if random_multi else math.inf
    for row in merged:
        row["candidate_role"] = assign_role(row, merged, finald4_eer, quality_single_eer, random_multimask_eer)
        row["beats_FinalD4_single"] = bool(float(row["stolen_key_eer"]) < finald4_eer)
        row["beats_random_multimask"] = bool(float(row["stolen_key_eer"]) < random_multimask_eer)
        row["beats_quality_single"] = bool(float(row["stolen_key_eer"]) < quality_single_eer)
    multimask_rows = [row for row in merged if int(row["K"]) > 1]
    deployable = [
        row
        for row in multimask_rows
        if row["candidate_role"] in ["ideal_multimask_candidate", "strong_multimask_candidate"]
        and row["security_guardrails_passed"]
        and row["security_cost_level"] in ["low", "medium"]
    ]
    if deployable:
        best = min(deployable, key=lambda r: (ROLE_PRIORITY[r["candidate_role"]], float(r["stolen_key_eer"])))
    else:
        pool = multimask_rows if multimask_rows else merged
        best = min(pool, key=lambda r: (ROLE_PRIORITY.get(r["candidate_role"], 99), float(r["stolen_key_eer"]))) if pool else None
    if best is None:
        payload = {"available": False, "selection_rule": "security-constrained quality-aware multi-mask CTM; no model or binary changes"}
    else:
        guard_failed = best.get("guardrail_failed_reasons", "")
        status = "candidate" if best in deployable else ("diagnostic_only" if best["candidate_role"] != "not_candidate" else "not_candidate")
        payload = {
            "available": True,
            "config_name": best["config_name"],
            "mask_type": best["mask_type"],
            "K": int(best["K"]),
            "G": int(best["G"]),
            "fusion_method": best["fusion_method"],
            "distance_weighting": best["distance_weighting"],
            "candidate_role": best["candidate_role"],
            "candidate_status": status,
            "stolen_key_eer": float(best["stolen_key_eer"]),
            "unknown_key_eer": float(best["unknown_key_eer"]),
            "fixed_unknown_far": float(best.get("fixed_unknown_far", math.nan)),
            "revocation": float(best["revocation"]),
            "auc": float(best.get("test_auc", best.get("auc", math.nan))),
            "genuine_mean": float(best["genuine_mean"]),
            "genuine_std": float(best["genuine_std"]),
            "impostor_mean": float(best["impostor_mean"]),
            "impostor_std": float(best["impostor_std"]),
            "gap": float(best["gap"]),
            "average_pairwise_mask_overlap": float(best["average_pairwise_mask_overlap"]),
            "union_coverage_ratio": float(best["union_coverage_ratio"]),
            "security_cost_level": best["security_cost_level"],
            "storage_multiplier": int(best["storage_multiplier"]),
            "exceeds_main_ctm": bool(float(best["stolen_key_eer"]) < REFERENCE_VALUES["main_ctm_eer"]),
            "exceeds_ctm_aware_v3": bool(float(best["stolen_key_eer"]) < REFERENCE_VALUES["ctm_aware_retrain_v3_eer"]),
            "exceeds_representation_v1_best": bool(float(best["stolen_key_eer"]) < REFERENCE_VALUES["representation_v1_best_eer"]),
            "beats_FinalD4_single": bool(best["beats_FinalD4_single"]),
            "beats_random_multimask": bool(best["beats_random_multimask"]),
            "beats_quality_single": bool(best["beats_quality_single"]),
            "security_guardrails_passed": bool(best["security_guardrails_passed"]),
            "guardrail_failed_reasons": guard_failed,
            "selection_rule": "security-constrained quality-aware multi-mask CTM; no model or binary changes",
        }
    write_json(ROOT / "results" / "best_multimask_candidate.json", payload)
    write_csv(ROOT / "results" / "pareto_multimask_security.csv", merged)
    return payload, merged
