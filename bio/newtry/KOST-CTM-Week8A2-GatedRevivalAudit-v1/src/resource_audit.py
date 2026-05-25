"""Input resource audit for Week8A2-Plus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    AUX,
    CLAIM_AUDIT,
    FINAL_CANDIDATE,
    ROOT,
    SUBMISSION,
    WEEK2,
    WEEK3B,
    WEEK5A,
    WEEK5B,
    WEEK5B2,
    WEEK6B,
    WEEK7A,
    WEEK7B,
    WEEK8A,
    file_record,
    project_path,
    read_json,
    rel,
    write_json,
)


def _stage_record(name: str, paths: list[Path], required: bool = True) -> dict[str, Any]:
    records = [file_record(p, f"{name} input", required) for p in paths]
    return {
        "stage": name,
        "found": any(r["found"] for r in records),
        "all_expected_found": all(r["found"] for r in records),
        "resources": records,
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    p1_score_files = [
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv",
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv",
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv",
    ]
    p1_checkpoint_candidates = [
        WEEK2 / "checkpoints/G2.pth",
        WEEK2 / "checkpoints/KOST_KG_H2_zNorm_T11_final.pth",
        WEEK7B / "checkpoints/P1_legacy_absolute_anchor_replay/best.pth",
    ]
    a2_checkpoint = project_path(config.get("paths", {}).get("a2_checkpoint", "Auxiliary-Enhanced-Global-Representation/v1/checkpoints/A2_local_guided_global_epoch1.5.pth"))
    stages = [
        _stage_record("Week8A", [WEEK8A / "results/week8a_decision.json", WEEK8A / "reports/week8a_synth_aug_audit_report.md"]),
        _stage_record("Week7B", [WEEK7B / "results/week7b_decision.json", WEEK7B / "reports/week7b_rmdg_pilot_report.md"]),
        _stage_record("Week7A", [WEEK7A / "results/week7a_decision.json", WEEK7A / "reports/week7a_rmdg_upstream_report.md"], required=False),
        _stage_record("Week6B", [WEEK6B / "results/week6b_decision.json", WEEK6B / "reports/week6b_local_supervised_backbone_report.md"], required=False),
        _stage_record("Week5A", [WEEK5A / "reports/week5a_local_backbone_audit_report.md"], required=False),
        _stage_record("Week5B", [WEEK5B / "reports/week5b_backbone_dg_smoke_report.md"], required=False),
        _stage_record("Week5B2", [WEEK5B2 / "reports/week5b2_adapter_effect_audit_report.md"], required=False),
        _stage_record("Week3B DB2 guardrail", [WEEK3B / "protocol_confirm_guardrails/db2_confirm_guardrail.json", WEEK3B / "reports/db2_confirm_guardrail.md"]),
        _stage_record("FinalCandidate", [FINAL_CANDIDATE / "results/final_decision.json", FINAL_CANDIDATE / "reports/kost_ctm_final_candidate_report.md"], required=False),
        _stage_record("ClaimAudit", [CLAIM_AUDIT / "results/claim_audit_summary.json", CLAIM_AUDIT / "reports/kost_ctm_claim_audit_report.md"], required=False),
        _stage_record("SubmissionAssembly", [SUBMISSION / "reports/submission_assembly_report.md"], required=False),
    ]
    p1_anchor_artifacts = [
        file_record(WEEK7B / "results/absolute_anchor_replay_report.json", "P1 absolute anchor replay report", True),
        file_record(WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "P1/G2 DB1 embedding manifest", False),
        *[file_record(p, "P1 score source", True) for p in p1_score_files],
    ]
    p1_checkpoint_records = [file_record(p, "P1 direct checkpoint candidate", False) for p in p1_checkpoint_candidates]
    p1_checkpoint_found = any(r["found"] for r in p1_checkpoint_records)
    a2_record = file_record(a2_checkpoint, "A2_local_guided_global_epoch1.5 trainable baseline checkpoint", True)
    critical_records = [r for s in stages if s["stage"] in {"Week8A", "Week7B", "Week3B DB2 guardrail"} for r in s["resources"] if r["required"]]
    critical_records.extend([r for r in p1_anchor_artifacts if r["required"]])
    critical_records.append(a2_record)
    missing_critical = [r["path"] for r in critical_records if not r["found"]]
    payload = {
        "stages": stages,
        "stages_found": [s["stage"] for s in stages if s["found"]],
        "p1_anchor_found": all(r["found"] for r in p1_anchor_artifacts if r["required"]),
        "p1_checkpoint_found": p1_checkpoint_found,
        "p1_checkpoint_candidates": p1_checkpoint_records,
        "p1_anchor_artifacts": p1_anchor_artifacts,
        "a2_checkpoint_found": a2_record["found"],
        "a2_checkpoint": a2_record,
        "a2_aux_summary_found": (AUX / "results/aux_global_summary.csv").exists(),
        "a2_week7a_replay_found": (WEEK7A / "results/week7a_dev_eval_summary.csv").exists() and (WEEK7A / "results/week7a_db1_diagnostic_eval_summary.csv").exists(),
        "db2_accessed": False,
        "DB2_accessed": False,
        "DB2_image_contents_accessed": False,
        "DB2_evaluated": False,
        "old_directories_modified": False,
        "external_download_performed": False,
        "training_run": False,
        "missing_critical": missing_critical,
        "missing_critical_count": len(missing_critical),
        "read_only_source_roots": [rel(p) for p in [WEEK2, WEEK3B, WEEK5A, WEEK5B, WEEK5B2, WEEK6B, WEEK7A, WEEK7B, WEEK8A, AUX]],
        "week8a_decision": read_json(WEEK8A / "results/week8a_decision.json"),
        "week7b_decision": read_json(WEEK7B / "results/week7b_decision.json"),
    }
    write_json(ROOT / "results/input_resource_audit.json", payload)
    return payload
