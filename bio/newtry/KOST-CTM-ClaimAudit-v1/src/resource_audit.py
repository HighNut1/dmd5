from __future__ import annotations

from typing import Any

from . import (
    FINAL_CONFIGS,
    FINAL_PAPER,
    FINAL_REPORTS,
    FINAL_RESULTS,
    FINAL_SCRIPTS,
    PHASE2B_RESULTS,
    PHASE2C_RESULTS,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    file_record,
    write_json,
)


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    final_required = {
        "final_registry": FINAL_RESULTS / "final_candidate_registry.json",
        "final_metrics": FINAL_RESULTS / "final_candidate_metrics.json",
        "final_decision": FINAL_RESULTS / "final_decision.json",
        "ablation_summary": FINAL_RESULTS / "ablation_summary.csv",
        "security_summary_table": FINAL_RESULTS / "security_summary_table.csv",
        "threshold_summary_table": FINAL_RESULTS / "threshold_summary_table.csv",
        "final_report": FINAL_REPORTS / "kost_ctm_final_candidate_report.md",
        "method_spec": FINAL_REPORTS / "method_spec_kost_kg_h2_znorm_t11.md",
        "failure_history": FINAL_REPORTS / "failure_history.md",
        "reproduce_script": FINAL_SCRIPTS / "reproduce_final_candidate.sh",
        "replay_script": FINAL_SCRIPTS / "replay_final_metrics.sh",
        "repro_readme": FINAL_SCRIPTS / "README_reproduction.md",
        "fresh_harness_config": FINAL_CONFIGS / "fresh_validation_harness_template.json",
        "fresh_harness_script": FINAL_SCRIPTS / "run_fresh_validation_template.sh",
    }
    paper_required = {
        name: FINAL_PAPER / name
        for name in [
            "method_equations.md",
            "table_ablation_methods.md",
            "table_security.md",
            "table_threshold.md",
            "table_failure_history.md",
            "abstract_draft.md",
            "contribution_bullets.md",
            "limitations.md",
        ]
    }
    phase_required = {
        "phase2d_decision": PHASE2D_RESULTS / "phase2d_decision.json",
        "phase2d_final_confirm_json": PHASE2D_RESULTS / "final_confirm_eval.json",
        "phase2d_final_confirm_csv": PHASE2D_RESULTS / "final_confirm_eval.csv",
        "phase2d_bootstrap": PHASE2D_RESULTS / "bootstrap_stability.json",
        "phase2d_security_json": PHASE2D_RESULTS / "security_confirm_summary.json",
        "phase2d_security_csv": PHASE2D_RESULTS / "security_confirm_summary.csv",
        "phase2d_subgroup": PHASE2D_RESULTS / "subgroup_stability.csv",
        "phase2b_unknown": PHASE2B_RESULTS / "unknown_key_summary.csv",
        "phase2b_leakage": PHASE2B_RESULTS / "leakage_summary.csv",
        "phase2b_stolen": PHASE2B_RESULTS / "stolen_key_summary.csv",
        "phase2b_revocation": PHASE2B_RESULTS / "revocation_summary.csv",
        "phase2c_threshold_eval": PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv",
        "phase2c_security_recheck": PHASE2C_RESULTS / "security_recheck_summary.csv",
    }

    resources = {
        "final_candidate": {name: file_record(path, True) for name, path in final_required.items()},
        "paper_assets": {name: file_record(path, True) for name, path in paper_required.items()},
        "phase_artifacts": {name: file_record(path, True) for name, path in phase_required.items()},
    }
    missing = []
    for group, records in resources.items():
        for name, record in records.items():
            if record["critical"] and not record["found"]:
                missing.append(f"{group}.{name}")
    payload = {
        "resources": resources,
        "missing_required": missing,
        "allow_missing_optional": allow_missing_optional,
        "read_only": True,
        "pass": not missing,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    if missing:
        raise FileNotFoundError(f"Missing required resources: {missing}")
    return payload
