"""Read-only resource audit for Week2F attribution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import FINAL, G2_ORACLE, KOST_V1, PHASE2D, ROOT, WEEK1, WEEK2, file_record, write_json


def run() -> dict[str, Any]:
    resources: list[dict[str, Any]] = []
    required = [
        (WEEK2 / "results/fresh_eval_summary.csv", "Week2E eval summary"),
        (WEEK2 / "results/fresh_security_summary.json", "Week2E security summary json"),
        (WEEK2 / "results/fresh_security_summary.csv", "Week2E security summary csv"),
        (WEEK2 / "results/fresh_bootstrap_stability.json", "Week2E bootstrap json"),
        (WEEK2 / "results/fresh_bootstrap_stability.csv", "Week2E bootstrap csv"),
        (WEEK2 / "results/fresh_subgroup_stability.csv", "Week2E subgroup stability"),
        (WEEK2 / "pair_tables/pairs_calibration.csv", "Week2E calibration pairs"),
        (WEEK2 / "pair_tables/pairs_validation.csv", "Week2E validation pairs"),
        (WEEK2 / "pair_tables/pairs_final_test.csv", "Week2E final pairs"),
        (WEEK2 / "pair_tables/pairs_final_allpairs.csv", "Week2E final allpairs"),
        (WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "Week2E G2 fresh embeddings"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_eval.json", "Final method fresh eval"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_threshold.json", "Final method fresh threshold"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_znorm_manifest.json", "Final method zNorm manifest"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "Final method calibration scores"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "Final method validation scores"),
        (WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "Final method final scores"),
        (WEEK2 / f"results/{KOST_V1}/fresh_eval.json", "KOST v1 fresh eval"),
        (WEEK2 / f"results/{G2_ORACLE}/fresh_eval.json", "G2 oracle diagnostic fresh eval"),
        (WEEK1 / "results/success_criteria_lock.json", "Week1 success criteria"),
        (WEEK1 / "results/no_tuning_policy.json", "Week1 no-tuning policy"),
        (WEEK1 / "results/fresh_protocol_preregistration.json", "Week1 fresh protocol preregistration"),
        (WEEK2 / "results/method_specific_exporter_gate.json", "Week2D method-specific exporter gate"),
        (WEEK2 / "results/g2_oracle_caveat.json", "Week2D G2 oracle caveat"),
        (WEEK2 / "results/week2d_decision.json", "Week2D decision"),
    ]
    optional = [
        (FINAL / "results/final_candidate_metrics.json", "FinalCandidate metrics"),
        (PHASE2D / "results/final_confirm_eval.json", "Phase2D final confirm"),
        (PHASE2D / "results/phase2d_decision.json", "Phase2D decision"),
        (WEEK2 / "results/old_protocol_replay_gate.json", "Week2C old protocol replay"),
        (WEEK2 / "results/h1_old_protocol_replay_gate.json", "Week2D H1 replay gate"),
        (WEEK2 / "results/exporter_alignment_decision.json", "Week2C exporter alignment decision"),
    ]
    for path, role in required:
        resources.append(file_record(Path(path), role, True))
    for path, role in optional:
        resources.append(file_record(Path(path), role, False))
    missing_required = [r for r in resources if r["required"] and not r["found"]]
    payload = {
        "resources": resources,
        "required_found": sum(1 for r in resources if r["required"] and r["found"]),
        "required_total": sum(1 for r in resources if r["required"]),
        "optional_missing": [r["path"] for r in resources if not r["required"] and not r["found"]],
        "missing_required": [r["path"] for r in missing_required],
        "blocking_issue": bool(missing_required),
        "read_only": True,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload

