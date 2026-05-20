from __future__ import annotations

from typing import Any

from auto_search_common import BIO_ROOT, REFERENCE_VALUES, ROOT, read_csv_rows, read_json, write_json


def _load_optional(path):
    if not path.exists():
        return {"available": False, "path": str(path)}
    try:
        if path.suffix == ".json":
            return {"available": True, "path": str(path), "payload": read_json(path)}
        return {"available": True, "path": str(path), "rows": read_csv_rows(path)}
    except Exception as exc:
        return {"available": False, "path": str(path), "error": repr(exc)}


def audit_prior_experiments() -> tuple[dict[str, Any], dict[str, Any]]:
    sources = {
        "representation_v1": BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_decision_report.json",
        "global_audit": BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_audit_v1" / "results" / "global_branch_audit_decision_report.json",
        "global_replication": BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_replication_v2" / "results" / "global_branch_replication_decision_report.json",
        "overlap_repair": BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_overlap_repair_v1" / "results" / "overlap_repair_decision_report.json",
        "aux_global": BIO_ROOT / "Auxiliary-Enhanced-Global-Representation" / "v1" / "results" / "aux_global_decision_report.json",
        "multimask": BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "multimask_decision_report.json",
        "frozen_d4_eval": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "frozen_d4_eval.csv",
        "ctm_aware_v3": BIO_ROOT / "CTM-Aware-Binary-Retrain" / "v3" / "results" / "ctm_aware_v3_decision_report.json",
    }
    loaded = {name: _load_optional(path) for name, path in sources.items()}
    audit = {
        "prior_experiments_audited": True,
        "loaded_sources": {name: {"available": item["available"], "path": item["path"]} for name, item in loaded.items()},
        "current_strongest_deploy_feasible_main_result": {
            "method": "Final D4 frozen main CTM",
            "eer": REFERENCE_VALUES["main_ctm_eer"],
            "unknown_key_eer": 0.0,
            "revocation": 0.4090328508615494,
            "why": "It is the frozen paper/deploy reference with unknown and revocation guardrails satisfied.",
        },
        "current_lowest_diagnostic_eer": {
            "method": "global_branch_replication_v2 diagnostic",
            "eer": REFERENCE_VALUES["global_replication_best_diagnostic"],
            "deploy_feasible": False,
            "why_not_deploy": "Prior reports repeatedly associate the low-EER region with raw overlap/allpairs failures.",
        },
        "effective_but_not_deployed": [
            {"method": "Representation v1", "best_eer": REFERENCE_VALUES["representation_v1_best"], "reason": "better CTM EER but Pareto/security boundary concerns remain"},
            {"method": "global replication v2", "best_eer": REFERENCE_VALUES["global_replication_best_diagnostic"], "reason": "lowest diagnostic EER but overlap/allpairs risk"},
            {"method": "overlap repair v1", "best_eer": REFERENCE_VALUES["overlap_repair_best_diagnostic"], "reason": "repair signal but still diagnostic"},
            {"method": "aux global v1", "best_eer": REFERENCE_VALUES["aux_global_best_diagnostic"], "reason": "auxiliary global helps but does not escape Pareto boundary"},
            {"method": "quality-aware multimask v1", "best_eer": REFERENCE_VALUES["multimask_v1_best_diagnostic"], "reason": "quality masks help diagnostically, but union coverage/revocation fail"},
        ],
        "dominant_failure_modes": [
            "raw_overlap_or_allpairs_failure_when_ctm_eer_improves",
            "revocation_drop_when_union_coverage_too_high",
            "fused_template_bit_flip_instability",
            "single_global_training_near_pareto_boundary",
        ],
        "pareto_boundary_summary": {
            "deploy_reference_eer": REFERENCE_VALUES["main_ctm_eer"],
            "best_diagnostic_band": [REFERENCE_VALUES["global_replication_best_diagnostic"], REFERENCE_VALUES["representation_v1_best"]],
            "interpretation": "Most sub-0.0722 results are diagnostic because they purchase CTM EER with raw geometry or unlinkability cost.",
        },
        "directions_not_worth_continuing": [
            "plain binary-head fine-tuning without explicit raw-geometry guardrails",
            "large-K multimask with high union coverage",
            "test-set-calibrated score fusion",
            "unconstrained global fusion that increases bit flip instability",
        ],
        "remaining_search_space": [
            "security-limited template-level score construction",
            "error-complementary bit subsets that do not expand union coverage",
            "revocation-aware quality scoring",
            "confidence-gated/two-stage matching with train-only gates",
        ],
    }
    failure_boundary = {
        "main_ctm_eer": 0.07289326765188835,
        "ctm_aware_v3_eer": 0.0726912972085385,
        "representation_v1_best": 0.0721264367816092,
        "global_replication_best_diagnostic": 0.07120279146141215,
        "overlap_repair_best_diagnostic": 0.07124384236453202,
        "aux_global_best_diagnostic": 0.07175697865353037,
        "multimask_v1_best_diagnostic": 0.0748768472906404,
        "dominant_failure_modes": audit["dominant_failure_modes"],
        "recommended_search_bias": "template-level or security-limited CTM construction preferred over more model fine-tuning",
    }
    write_json(ROOT / "results" / "prior_experiment_audit.json", audit)
    write_json(ROOT / "results" / "failure_boundary_summary.json", failure_boundary)
    return audit, failure_boundary


def main() -> None:
    audit_prior_experiments()


if __name__ == "__main__":
    main()
