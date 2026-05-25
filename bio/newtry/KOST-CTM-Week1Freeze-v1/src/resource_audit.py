"""Read-only input artifact audit for Week1Freeze-v1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, file_record, now_iso, write_json


def _p(rel: str) -> Path:
    return BIO_ROOT / rel


def resource_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        # FinalCandidate-v1.
        {"role": "FinalCandidate registry", "path": "newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_registry.json", "required": True},
        {"role": "FinalCandidate metrics", "path": "newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json", "required": True},
        {"role": "FinalCandidate decision", "path": "newtry/KOST-CTM-FinalCandidate-v1/results/final_decision.json", "required": True},
        {"role": "FinalCandidate report", "path": "newtry/KOST-CTM-FinalCandidate-v1/reports/kost_ctm_final_candidate_report.md", "required": True},
        {"role": "FinalCandidate reproduction script", "path": "newtry/KOST-CTM-FinalCandidate-v1/scripts/reproduce_final_candidate.sh", "required": True},
        {"role": "Fresh validation harness template", "path": "newtry/KOST-CTM-FinalCandidate-v1/configs/fresh_validation_harness_template.json", "required": True},
        # ClaimAudit-v1.
        {"role": "ClaimAudit claim matrix", "path": "newtry/KOST-CTM-ClaimAudit-v1/results/final_claim_matrix.json", "required": True},
        {"role": "ClaimAudit report", "path": "newtry/KOST-CTM-ClaimAudit-v1/reports/kost_ctm_claim_audit_report.md", "required": True},
        # ManuscriptPolish-v1.
        {"role": "ManuscriptPolish manuscript", "path": "newtry/KOST-CTM-ManuscriptPolish-v1/manuscript/kost_ctm_manuscript_polished.md", "required": True},
        {"role": "ManuscriptPolish consistency", "path": "newtry/KOST-CTM-ManuscriptPolish-v1/reports/final_consistency_check.json", "required": True},
        # FigureCitationPrep-v1.
        {"role": "FigureCitationPrep report", "path": "newtry/KOST-CTM-FigureCitationPrep-v1/reports/figure_citation_prep_report.md", "required": True},
        {"role": "FigureCitationPrep todo", "path": "newtry/KOST-CTM-FigureCitationPrep-v1/checklist/final_submission_todo.md", "required": True},
        # Phase2D frozen confirm.
        {"role": "Phase2D decision", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/phase2d_decision.json", "required": True},
        {"role": "Phase2D final confirm", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/final_confirm_eval.json", "required": True},
        {"role": "Phase2D security confirm", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/security_confirm_summary.json", "required": True},
        # Phase2B / Phase2C consistency sources.
        {"role": "Phase2B decision", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/phase2b_decision.json", "required": True},
        {"role": "Phase2B key-gated summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/key_gated_matcher_summary.json", "required": True},
        {"role": "Phase2B unknown summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/unknown_key_summary.csv", "required": True},
        {"role": "Phase2B stolen summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/stolen_key_summary.csv", "required": True},
        {"role": "Phase2B revocation summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/revocation_summary.csv", "required": True},
        {"role": "Phase2B leakage summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/leakage_summary.csv", "required": True},
        {"role": "Phase2B threshold summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/threshold_summary.csv", "required": True},
        {"role": "Phase2C decision", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/phase2c_decision.json", "required": True},
        {"role": "Phase2C cohort manifest", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/cohort_normalization_manifest.json", "required": True},
        {"role": "Phase2C threshold protocols", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/pre_registered_threshold_protocols.json", "required": True},
        {"role": "Phase2C threshold summary", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/threshold_protocol_eval_summary.csv", "required": True},
        # Baseline artifacts.
        {"role": "H1 Final-D4 baseline results", "path": "CTM-chaotic/Final-D4-Freeze/final_d4_results.json", "required": True},
        {"role": "H1 Final-D4 paper summary", "path": "CTM-chaotic/Final-D4-Freeze/frozen_d4_summary_for_paper.json", "required": True},
        {"role": "G2 oracle replay", "path": "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/g2_score_replay_report.json", "required": True},
        {"role": "QCTF-SystemB decision", "path": "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/systemb_decision.json", "required": True},
        {"role": "QCTF-SystemB eval summary", "path": "newtry/OFGG2ProtectedMatcher-SystemB-v1/results/systemb_eval_summary.json", "required": True},
        {"role": "KSP-CTM decision", "path": "newtry/KeyedScoreProjection-CTM-v1/results/ksp_ctm_decision.json", "required": True},
        {"role": "KSP-CTM eval summary", "path": "newtry/KeyedScoreProjection-CTM-v1/results/ksp_eval_summary.json", "required": True},
        {"role": "KOST v1 decision", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/kost_ctm_decision.json", "required": True},
        {"role": "KOST v1 H2 threshold", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768/threshold_metrics.json", "required": True},
        {"role": "KOST v1 H2 score geometry", "path": "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768/score_closeness.json", "required": True},
        # Optional paper-prep context.
        {"role": "SubmissionAssembly report", "path": "newtry/KOST-CTM-SubmissionAssembly-v1/reports/submission_assembly_report.md", "required": False},
        {"role": "SubmissionAssembly final check", "path": "newtry/KOST-CTM-SubmissionAssembly-v1/reports/final_submission_check.json", "required": False},
    ]
    return specs


def run() -> dict[str, Any]:
    records = [file_record(_p(spec["path"]), spec["role"], spec["required"]) for spec in resource_specs()]
    required_missing = [r for r in records if r["required"] and not r["found"]]
    optional_missing = [r for r in records if not r["required"] and not r["found"]]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = rec["role"].split()[0]
        grouped.setdefault(key, []).append(rec)
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "read_only_audit": True,
        "records": records,
        "grouped": grouped,
        "required_missing": required_missing,
        "optional_missing": optional_missing,
        "blocking_issue": bool(required_missing),
        "notes": [
            "This audit hashes existing artifacts only.",
            "No matcher, evaluator, threshold search, model training, or fresh validation is invoked.",
        ],
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
