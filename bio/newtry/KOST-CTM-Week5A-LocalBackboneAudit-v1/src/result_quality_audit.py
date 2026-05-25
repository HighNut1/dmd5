"""Audit existing result quality across candidate branches."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, as_float, read_csv_dicts, read_json, write_csv, write_json


def run() -> dict[str, Any]:
    rows = []
    rab = read_json(BIO_ROOT / "RAB-CTM/results/rab_decision_report.json")
    if rab:
        rows.append(
            {
                "branch": "RAB-CTM",
                "best_eer": rab.get("best_rab_eer"),
                "allpairs": "",
                "unknown": rab.get("unknown_key_eer"),
                "revocation": rab.get("revocation"),
                "deploy": rab.get("deploy_candidate"),
                "cv_std": "",
                "failure_reason": rab.get("recommend_stop_reason"),
                "current_status": "diagnostic_not_deploy",
                "potential_for_DB1_generalization": "low-medium",
                "notes": "current-protocol RAB diagnostic improved EER but new_FA and security/stability issues remain",
            }
        )
    v06 = read_json(BIO_ROOT / "RAB-CTM-v0_6-StableRegionFusion/results/rab_v0_6_decision_report.json")
    if v06:
        rows.append(
            {
                "branch": "RAB-CTM-v0_6",
                "best_eer": v06.get("nested_cv_mean_eer"),
                "allpairs": "",
                "unknown": "",
                "revocation": "",
                "deploy": False,
                "cv_std": v06.get("nested_cv_std_eer"),
                "failure_reason": v06.get("stop_reason"),
                "current_status": "stopped_high_variance",
                "potential_for_DB1_generalization": "low",
                "notes": "high fold variance and bootstrap weak",
            }
        )
    align = read_json(BIO_ROOT / "RAB-Align-v1/results/rab_align_v1_decision_report.json")
    if align:
        rows.append(
            {
                "branch": "RAB-Align-v1",
                "best_eer": align.get("best_alignment_cv_mean"),
                "allpairs": "",
                "unknown": "",
                "revocation": "",
                "deploy": False,
                "cv_std": align.get("best_alignment_cv_std"),
                "failure_reason": align.get("stop_reason"),
                "current_status": "alignment_not_successful",
                "potential_for_DB1_generalization": "low",
                "notes": "alignment still high variance",
            }
        )
    aux_rows = read_csv_dicts(BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1/results/local_aux_diagnostic.csv")
    valid = [r for r in aux_rows if as_float(r.get("local_gate_eer")) is not None]
    if valid:
        best = min(valid, key=lambda r: as_float(r.get("local_gate_eer"), 999.0))
        rows.append(
            {
                "branch": "Auxiliary-Enhanced-Global-Representation",
                "best_eer": best.get("local_gate_eer"),
                "allpairs": "",
                "unknown": "",
                "revocation": "",
                "deploy": False,
                "cv_std": "",
                "failure_reason": "local branch nontrivial but EER remains high",
                "current_status": "prototype_with_checkpoint",
                "potential_for_DB1_generalization": "medium_if_retrained",
                "notes": "has local branch/checkpoints but prior local EER around 0.1138 gate",
            }
        )
    for name in ["BQCT-Guided-Margin-Retrain-v1", "BQCT-Guided-Margin-Retrain-v2", "BQCT-Guided-Margin-Retrain-v3", "CTM-Aware-Binary-Retrain-v1"]:
        path = BIO_ROOT / name
        if path.exists():
            rows.append(
                {
                    "branch": name,
                    "best_eer": "",
                    "allpairs": "",
                    "unknown": "",
                    "revocation": "",
                    "deploy": False,
                    "cv_std": "",
                    "failure_reason": "requires detailed retrain/fresh protocol; not a current fresh success",
                    "current_status": "retrain_resource_available",
                    "potential_for_DB1_generalization": "medium",
                    "notes": "candidate future backbone/domain robustness input",
                }
            )
    fieldnames = ["branch", "best_eer", "allpairs", "unknown", "revocation", "deploy", "cv_std", "failure_reason", "current_status", "potential_for_DB1_generalization", "notes"]
    write_csv(ROOT / "results/result_quality_audit.csv", rows, fieldnames)
    payload = {"rows": rows, "best_existing_metrics": rows[:5], "major_failure_reasons": ["high variance", "security guardrails unavailable/fail", "local EER still high", "no DB1 fresh success"], "DB2_accessed": False}
    write_json(ROOT / "results/result_quality_audit.json", payload)
    return payload
