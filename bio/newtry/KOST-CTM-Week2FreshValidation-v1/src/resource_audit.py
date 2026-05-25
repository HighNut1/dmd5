"""Read-only resource audit for Week2 fresh validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, DATASET_PATH, ROOT, file_record, now_iso, write_json


def _p(rel: str) -> Path:
    return BIO_ROOT / rel


def resource_specs() -> list[dict[str, Any]]:
    return [
        # Week1 locks.
        {"role": "Week1 final method lock", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/final_method_lock.json", "required": True},
        {"role": "Week1 fresh protocol preregistration", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/fresh_protocol_preregistration.json", "required": True},
        {"role": "Week1 fresh eval matrix", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/fresh_eval_matrix_lock.json", "required": True},
        {"role": "Week1 success criteria", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/success_criteria_lock.json", "required": True},
        {"role": "Week1 no tuning policy", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/no_tuning_policy.json", "required": True},
        {"role": "Week1 artifact hash audit", "path": "newtry/KOST-CTM-Week1Freeze-v1/results/artifact_hash_audit.json", "required": True},
        # Final method definitions.
        {"role": "Final-D4 config selected dims G768", "path": "CTM-chaotic/Final-D4-Freeze/final_d4_config.json", "required": True},
        {"role": "Final-D4 manifest selected dims G768", "path": "CTM-chaotic/Final-D4-Freeze/final_d4_manifest.json", "required": True},
        {"role": "KOST v1 H2 config", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/configs/kost_ctm_v1_eval.json", "required": True},
        {"role": "KOST v1 H2 template spec", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/template_spec.json", "required": True},
        {"role": "H2 KG wrapper config", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/configs/kost_phase2b_key_gated_storage.json", "required": True},
        {"role": "H2 KG wrapper manifest", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/templates/H2_KG_shuffle_q8/template_manifest.json", "required": True},
        {"role": "Phase2C zNorm/T11 definition", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/pre_registered_threshold_protocols.json", "required": True},
        {"role": "Phase2C cohort manifest", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/cohort_normalization_manifest.json", "required": True},
        {"role": "Phase2D frozen config", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/configs/kost_phase2d_frozen_h2_znorm_t11.json", "required": True},
        # Models / exporters. Checkpoints are required for full validation, but audit-only may still pass.
        {"role": "H1/G2 base checkpoint", "path": "chaotic_system_cui_3_v2_KC-NCT-improve/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth", "required": True},
        {"role": "Embedding exporter source", "path": "chaotic_system_cui_3_v2_KC-NCT-improve/embedding/export_embeddings.py", "required": True},
        {"role": "Candidate embedding exporter source", "path": "chaotic_system_cui_3_v2_KC-NCT-improve/pipeline/export_candidate_embeddings.py", "required": False},
        # Fresh dataset.
        {"role": "Fresh dataset directory", "path": "data/processed/FVC2002/DB1_A", "required": True},
        # Existing baseline/current artifacts.
        {"role": "H1 Final-D4 current baseline", "path": "CTM-chaotic/Final-D4-Freeze/final_d4_results.json", "required": True},
        {"role": "G2 oracle current", "path": "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/g2_score_replay_report.json", "required": True},
        {"role": "KOST v1 H2 current", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768/threshold_metrics.json", "required": True},
        {"role": "FinalCandidate current", "path": "newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json", "required": True},
    ]


def run() -> dict[str, Any]:
    records = [file_record(_p(spec["path"]), spec["role"], spec["required"]) for spec in resource_specs()]
    required_missing = [r for r in records if r["required"] and not r["found"]]
    optional_missing = [r for r in records if not r["required"] and not r["found"]]
    payload = {
        "package": "KOST-CTM Week2FreshValidation-v1",
        "generated_at": now_iso(),
        "read_only": True,
        "records": records,
        "required_total": len([r for r in records if r["required"]]),
        "required_found": len([r for r in records if r["required"] and r["found"]]),
        "required_missing": required_missing,
        "optional_missing": optional_missing,
        "blocking_issue": bool(required_missing),
        "fresh_dataset_path": str(DATASET_PATH.relative_to(BIO_ROOT)),
        "no_training_invoked": True,
        "no_matching_or_eval_invoked_by_audit": True,
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
