from __future__ import annotations

from pathlib import Path
from typing import Any

from result_validation_utils import (
    approx_equal,
    choose_existing_path,
    count_status,
    mean_or_none,
    read_csv,
    read_json,
    read_text,
    to_bool,
    to_float,
)


FINAL_CANDIDATE_NAME = "D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100"
MODE_LINE = (
    "CTM-CHAOTIC-PAPER-RESULTS MODE: collect frozen D4 and ablation results "
    "for paper/report; no training; no new evaluation; no old-directory writes."
)

EXPECTED_FINAL_VALUES = {
    "full1024_eer": 0.07816091954022988,
    "stability_large30_stolen_key_eer": 0.07294471811713191,
    "stability_large50_stolen_key_eer": 0.07290311986863711,
    "stability_large100_stolen_key_eer": 0.07289326765188835,
    "unknown_key_eer": 0.0,
    "revocation_unlinkability": 0.4090328508615494,
    "prefix_mean_large100": 0.07300656814449918,
    "prefix_stability_large100": 0.07289326765188835,
    "prefix_alt1_large100": 0.07314121510673235,
    "prefix_alt2_large100": 0.07299671592775041,
    "prefix_alt3_large100": 0.07299507389162561,
}


def _specs(project_root: Path) -> list[dict[str, Any]]:
    def p(*parts: str) -> Path:
        return project_root.joinpath(*parts)

    return [
        {
            "key": "final_d4_config",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_config.json")],
        },
        {
            "key": "final_d4_manifest",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_manifest.json")],
        },
        {
            "key": "final_d4_results_csv",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_results.csv")],
        },
        {
            "key": "final_d4_results_json",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_results.json")],
        },
        {
            "key": "final_d4_reproduction_report",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_reproduction_report.json")],
        },
        {
            "key": "frozen_d4_summary_csv",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "frozen_d4_summary_for_paper.csv")],
        },
        {
            "key": "frozen_d4_summary_json",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "frozen_d4_summary_for_paper.json")],
        },
        {
            "key": "final_d4_selected_bits_audit_csv",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "final_d4_selected_bits_audit.csv")],
        },
        {
            "key": "readme_final_d4",
            "group": "Final-D4-Freeze",
            "required": True,
            "file_type": "text",
            "paths": [p("bio", "CTM-chaotic", "Final-D4-Freeze", "README_Final_D4.md")],
        },
        {
            "key": "kcnct_summary_csv",
            "group": "KC-NCT Effect Retest",
            "required": True,
            "file_type": "csv",
            "paths": [
                p("bio", "KC-NCT_effect_retest", "results", "kcnct_effect_retest_summary.csv"),
                p("bio", "KC-NCT_effect_retest", "kcnct_effect_retest_summary.csv"),
            ],
        },
        {
            "key": "kcnct_summary_json",
            "group": "KC-NCT Effect Retest",
            "required": True,
            "file_type": "json",
            "paths": [
                p("bio", "KC-NCT_effect_retest", "results", "kcnct_effect_retest_summary.json"),
                p("bio", "KC-NCT_effect_retest", "kcnct_effect_retest_summary.json"),
            ],
        },
        {
            "key": "a_summary_csv",
            "group": "CTM-chaotic/A",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "A", "results", "ctm_chaotic_A_summary.csv")],
        },
        {
            "key": "a_summary_json",
            "group": "CTM-chaotic/A",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "A", "results", "ctm_chaotic_A_summary.json")],
        },
        {
            "key": "a_stability_summary_csv",
            "group": "CTM-chaotic/A-stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "A-stability", "results", "ctm_chaotic_A_stability_summary.csv")],
        },
        {
            "key": "a_stability_summary_json",
            "group": "CTM-chaotic/A-stability",
            "required": False,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "A-stability", "results", "ctm_chaotic_A_stability_summary.json")],
        },
        {
            "key": "a_stability_aggregate_csv",
            "group": "CTM-chaotic/A-stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "A-stability", "results", "ctm_chaotic_A_stability_aggregate.csv")],
        },
        {
            "key": "a_stability_aggregate_json",
            "group": "CTM-chaotic/A-stability",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "A-stability", "results", "ctm_chaotic_A_stability_aggregate.json")],
        },
        {
            "key": "b_summary_csv",
            "group": "CTM-chaotic/B",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B", "results", "ctm_chaotic_B_summary.csv")],
        },
        {
            "key": "b_summary_json",
            "group": "CTM-chaotic/B",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B", "results", "ctm_chaotic_B_summary.json")],
        },
        {
            "key": "b_aggregate_csv",
            "group": "CTM-chaotic/B",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B", "results", "ctm_chaotic_B_aggregate.csv")],
        },
        {
            "key": "b_aggregate_json",
            "group": "CTM-chaotic/B",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B", "results", "ctm_chaotic_B_aggregate.json")],
        },
        {
            "key": "b_deploy_summary_csv",
            "group": "CTM-chaotic/B-deploy",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B-deploy", "results", "ctm_chaotic_B_deploy_summary.csv")],
        },
        {
            "key": "b_deploy_summary_json",
            "group": "CTM-chaotic/B-deploy",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy", "results", "ctm_chaotic_B_deploy_summary.json")],
        },
        {
            "key": "b_deploy_aggregate_csv",
            "group": "CTM-chaotic/B-deploy",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B-deploy", "results", "ctm_chaotic_B_deploy_aggregate.csv")],
        },
        {
            "key": "b_deploy_aggregate_json",
            "group": "CTM-chaotic/B-deploy",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy", "results", "ctm_chaotic_B_deploy_aggregate.json")],
        },
        {
            "key": "b_deploy_reliability_audit_json",
            "group": "CTM-chaotic/B-deploy",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy", "results", "reliability_source_audit.json")],
        },
        {
            "key": "random_control_summary_csv",
            "group": "CTM-chaotic/B-deploy-random-control",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B-deploy-random-control", "results", "random_control_stability_summary.csv")],
        },
        {
            "key": "random_control_summary_json",
            "group": "CTM-chaotic/B-deploy-random-control",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy-random-control", "results", "random_control_stability_summary.json")],
        },
        {
            "key": "random_control_aggregate_csv",
            "group": "CTM-chaotic/B-deploy-random-control",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "B-deploy-random-control", "results", "random_control_stability_aggregate.csv")],
        },
        {
            "key": "random_control_aggregate_json",
            "group": "CTM-chaotic/B-deploy-random-control",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy-random-control", "results", "random_control_stability_aggregate.json")],
        },
        {
            "key": "random_control_seed_audit_json",
            "group": "CTM-chaotic/B-deploy-random-control",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "B-deploy-random-control", "results", "random_reliability_seed_audit.json")],
        },
        {
            "key": "rankfusion_sanity_summary_csv",
            "group": "RankFusion-Sanity",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Sanity", "results", "rankfusion_sanity_summary.csv")],
        },
        {
            "key": "rankfusion_sanity_summary_json",
            "group": "RankFusion-Sanity",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Sanity", "results", "rankfusion_sanity_summary.json")],
        },
        {
            "key": "rankfusion_sanity_selected_index_csv",
            "group": "RankFusion-Sanity",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Sanity", "results", "selected_bit_index_analysis.csv")],
        },
        {
            "key": "rankfusion_fix_summary_csv",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "rankfusion_fix_summary.csv")],
        },
        {
            "key": "rankfusion_fix_summary_json",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "rankfusion_fix_summary.json")],
        },
        {
            "key": "rankfusion_fix_aggregate_csv",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "rankfusion_fix_aggregate.csv")],
        },
        {
            "key": "rankfusion_fix_aggregate_json",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "rankfusion_fix_aggregate.json")],
        },
        {
            "key": "tie_fix_ablation_csv",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "tie_fix_ablation.csv")],
        },
        {
            "key": "fixed_deploy_recheck_json",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "fixed_deploy_recheck.json")],
        },
        {
            "key": "selected_bit_analysis_fixed_csv",
            "group": "RankFusion-Fix",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "RankFusion-Fix", "results", "selected_bit_analysis_fixed.csv")],
        },
        {
            "key": "reliability_redesign_summary_csv",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "reliability_redesign_summary.csv")],
        },
        {
            "key": "reliability_redesign_summary_json",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "reliability_redesign_summary.json")],
        },
        {
            "key": "reliability_redesign_aggregate_csv",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "reliability_redesign_aggregate.csv")],
        },
        {
            "key": "best_reliability_candidate_json",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "best_reliability_candidate.json")],
        },
        {
            "key": "reliability_control_audit_csv",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "reliability_control_audit.csv")],
        },
        {
            "key": "reliability_control_audit_json",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "reliability_control_audit.json")],
        },
        {
            "key": "bit_reliability_profile_csv",
            "group": "Reliability-Redesign",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Redesign", "results", "bit_reliability_profile.csv")],
        },
        {
            "key": "reliability_validation_summary_csv",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "reliability_validation_summary.csv")],
        },
        {
            "key": "reliability_validation_summary_json",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "reliability_validation_summary.json")],
        },
        {
            "key": "reliability_validation_aggregate_csv",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "reliability_validation_aggregate.csv")],
        },
        {
            "key": "prefix_stability_report_csv",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "prefix_stability_report.csv")],
        },
        {
            "key": "control_distribution_audit_csv",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "control_distribution_audit.csv")],
        },
        {
            "key": "control_distribution_audit_json",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "control_distribution_audit.json")],
        },
        {
            "key": "best_validated_candidate_json",
            "group": "Reliability-Validation-Stability",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Reliability-Validation-Stability", "results", "best_validated_candidate.json")],
        },
        {
            "key": "best_deploy_refined_candidate_json",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "best_deploy_refined_candidate.json")],
        },
        {
            "key": "deploy_refine_summary_csv",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "deploy_refine_summary.csv")],
        },
        {
            "key": "deploy_refine_summary_json",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "deploy_refine_summary.json")],
        },
        {
            "key": "top_candidates_csv",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "top_candidates.csv")],
        },
        {
            "key": "final_candidate_stability_csv",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "final_candidate_stability.csv")],
        },
        {
            "key": "control_audit_csv",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "control_audit.csv")],
        },
        {
            "key": "control_audit_json",
            "group": "Deploy-Refine",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Deploy-Refine", "results", "control_audit.json")],
        },
        {
            "key": "binarization_summary_csv",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "binarization_ablation_summary.csv")],
        },
        {
            "key": "binarization_summary_json",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "binarization_ablation_summary.json")],
        },
        {
            "key": "full_embedding_comparison_csv",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "full_embedding_comparison.csv")],
        },
        {
            "key": "ctm_binary_vs_continuous_csv",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "ctm_binary_vs_continuous.csv")],
        },
        {
            "key": "soft_binary_beta_sweep_csv",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "csv",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "soft_binary_beta_sweep.csv")],
        },
        {
            "key": "binarization_decision_report_json",
            "group": "Binarization-Ablation",
            "required": True,
            "file_type": "json",
            "paths": [p("bio", "CTM-chaotic", "Binarization-Ablation", "results", "binarization_decision_report.json")],
        },
    ]


def _load_file(path: Path, file_type: str) -> Any:
    if file_type == "json":
        return read_json(path)
    if file_type == "csv":
        return read_csv(path)
    if file_type == "text":
        return read_text(path)
    raise ValueError(f"Unsupported file type: {file_type}")


def _validate_final_d4(loaded: dict[str, Any]) -> dict[str, Any]:
    manifest = loaded["final_d4_manifest"]
    results = loaded["final_d4_results_json"]
    mismatches: list[dict[str, Any]] = []

    checks = {
        "final_candidate_frozen": to_bool(manifest.get("final_candidate_frozen")) is True,
        "proceed_to_paper_results": to_bool(manifest.get("proceed_to_paper_results")) is True,
        "candidate_name": manifest.get("candidate_name") == FINAL_CANDIDATE_NAME,
    }
    if not checks["final_candidate_frozen"]:
        mismatches.append({"field": "final_candidate_frozen", "actual": manifest.get("final_candidate_frozen"), "expected": True})
    if not checks["proceed_to_paper_results"]:
        mismatches.append({"field": "proceed_to_paper_results", "actual": manifest.get("proceed_to_paper_results"), "expected": True})
    if not checks["candidate_name"]:
        mismatches.append({"field": "candidate_name", "actual": manifest.get("candidate_name"), "expected": FINAL_CANDIDATE_NAME})

    for field, expected in EXPECTED_FINAL_VALUES.items():
        actual = results.get(field)
        if not approx_equal(actual, expected):
            mismatches.append({"field": field, "actual": actual, "expected": expected})

    selected_rows = loaded["final_d4_selected_bits_audit_csv"]
    selected_low = mean_or_none(row.get("selected_low_0_255_ratio") for row in selected_rows)
    selected_high = mean_or_none(row.get("selected_high_768_1023_ratio") for row in selected_rows)
    selected_mid = mean_or_none(row.get("selected_mid_256_767_ratio") for row in selected_rows)
    selected_index_mean = mean_or_none(row.get("selected_index_mean") for row in selected_rows)

    return {
        "mode_line": MODE_LINE,
        "candidate_name": results.get("candidate_name"),
        "required_checks": checks,
        "expected_values": EXPECTED_FINAL_VALUES,
        "mismatches": mismatches,
        "paper_results_valid": not mismatches,
        "selected_bits_summary": {
            "num_rows": len(selected_rows),
            "selected_low_ratio_mean": selected_low,
            "selected_mid_ratio_mean": selected_mid,
            "selected_high_ratio_mean": selected_high,
            "selected_index_mean": selected_index_mean,
        },
    }


def collect_sources(project_root: Path) -> dict[str, Any]:
    specs = _specs(project_root)
    loaded: dict[str, Any] = {}
    source_files: dict[str, str | None] = {}
    audit_rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    for spec in specs:
        chosen = choose_existing_path(spec["paths"])
        source_files[spec["key"]] = str(chosen) if chosen else None
        status = "ok" if chosen else "missing"
        audit_rows.append(
            {
                "source_group": spec["group"],
                "logical_key": spec["key"],
                "required": spec["required"],
                "status": status,
                "chosen_path": str(chosen) if chosen else "",
                "candidate_paths": " | ".join(str(path) for path in spec["paths"]),
                "file_type": spec["file_type"],
            }
        )
        if chosen:
            loaded[spec["key"]] = _load_file(chosen, spec["file_type"])
        elif spec["required"]:
            warnings.append(f"Missing required source: {spec['key']}")

    final_validation = _validate_final_d4(loaded) if {"final_d4_manifest", "final_d4_results_json", "final_d4_selected_bits_audit_csv"} <= loaded.keys() else {
        "mode_line": MODE_LINE,
        "candidate_name": None,
        "required_checks": {},
        "expected_values": EXPECTED_FINAL_VALUES,
        "mismatches": [{"field": "final_source_bundle", "actual": "missing", "expected": "present"}],
        "paper_results_valid": False,
        "selected_bits_summary": {},
    }
    if not final_validation["paper_results_valid"]:
        warnings.append("Final D4 validation mismatch detected; final table generation must not proceed as final.")

    source_audit = {
        "total_sources": len(audit_rows),
        "ok_count": count_status(audit_rows, "ok"),
        "missing_count": count_status(audit_rows, "missing"),
        "required_missing_count": sum(1 for row in audit_rows if row["status"] == "missing" and row["required"]),
    }

    return {
        "project_root": str(project_root),
        "mode_line": MODE_LINE,
        "source_files": source_files,
        "source_audit_rows": audit_rows,
        "source_audit": source_audit,
        "warnings": warnings,
        "loaded": loaded,
        "final_validation": final_validation,
    }

