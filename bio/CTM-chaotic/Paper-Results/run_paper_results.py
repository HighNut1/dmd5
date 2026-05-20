from __future__ import annotations

from pathlib import Path

from collect_result_sources import FINAL_CANDIDATE_NAME, MODE_LINE, collect_sources
from latex_table_exporter import export_latex_tables
from markdown_report_builder import build_markdown_report, build_readme
from plot_data_builder import build_plot_data
from result_validation_utils import ensure_dir, write_csv, write_json
from table_builder import build_all_tables


def main() -> None:
    paper_root = Path(__file__).resolve().parent
    project_root = paper_root.parents[2]

    configs_dir = paper_root / "configs"
    results_dir = paper_root / "results"
    tables_dir = paper_root / "tables"
    latex_dir = paper_root / "latex"
    plots_dir = paper_root / "plots_data"

    for directory in [configs_dir, results_dir, tables_dir, latex_dir, plots_dir]:
        ensure_dir(directory)

    print(MODE_LINE)

    collected = collect_sources(project_root)
    write_json(
        configs_dir / "paper_results_config.json",
        {
            "mode_line": MODE_LINE,
            "final_candidate_name": FINAL_CANDIDATE_NAME,
            "output_root": str(paper_root),
            "project_root": str(project_root),
            "write_policy": "Paper-Results only",
            "forbidden_actions": [
                "no training",
                "no embedding recompute",
                "no parameter search",
                "no old-directory writes",
                "no selector redesign",
                "no final-candidate redefinition",
            ],
        },
    )

    write_csv(
        results_dir / "result_source_audit.csv",
        collected["source_audit_rows"],
        ["source_group", "logical_key", "required", "status", "chosen_path", "candidate_paths", "file_type"],
    )
    write_json(results_dir / "result_source_audit.json", collected["source_audit_rows"])

    table_payload = build_all_tables(collected, tables_dir)
    latex_paths = export_latex_tables(table_payload, latex_dir)
    plot_paths = build_plot_data(table_payload, plots_dir)

    output_paths = {
        "results_paper_results_summary_json": str(results_dir / "paper_results_summary.json"),
        "results_paper_results_manifest_json": str(results_dir / "paper_results_manifest.json"),
        "results_result_source_audit_csv": str(results_dir / "result_source_audit.csv"),
        "results_result_source_audit_json": str(results_dir / "result_source_audit.json"),
        "paper_results_report_md": str(paper_root / "paper_results_report.md"),
        "paper_results_report_json": str(paper_root / "paper_results_report.json"),
        "readme": str(paper_root / "README_Paper_Results.md"),
    }
    output_paths.update({f"table_{key}": value for key, value in table_payload["paths"].items()})
    output_paths.update({f"latex_{Path(key).stem}": value for key, value in latex_paths.items()})
    output_paths.update({Path(key).stem: value for key, value in plot_paths.items()})

    report_summary = build_markdown_report(
        collected,
        table_payload,
        paper_root / "paper_results_report.md",
        paper_root / "paper_results_report.json",
        output_paths,
    )
    build_readme(collected, paper_root / "README_Paper_Results.md", output_paths)

    tables = table_payload["tables"]
    final_row = collected["loaded"]["final_d4_results_json"]
    main_rows = tables["main_results"]["rows"]
    method_evolution = tables["method_evolution"]["rows"]
    security_metrics = tables["security_metrics"]["rows"]
    kcnct_rows = tables["kcnct_retest_ablation"]["rows"]
    binarization_rows = tables["binarization_ablation"]["rows"]
    rankfusion_rows = tables["rankfusion_fix_ablation"]["rows"]

    summary_json = {
        "config": {
            "mode_line": MODE_LINE,
            "final_candidate_name": FINAL_CANDIDATE_NAME,
            "output_root": str(paper_root),
            "project_root": str(project_root),
        },
        "source_files": collected["source_files"],
        "source_audit": {
            "summary": collected["source_audit"],
            "rows": collected["source_audit_rows"],
        },
        "final_candidate": {
            "candidate_name": final_row["candidate_name"],
            "short_name": final_row["short_name"],
            "final_validation": collected["final_validation"],
        },
        "main_results": main_rows,
        "method_evolution": method_evolution,
        "security_metrics": security_metrics,
        "ablation_results": {
            "kcnct_retest": kcnct_rows,
            "chaos_selector": tables["chaos_selector_ablation"]["rows"],
            "reliability": tables["reliability_ablation"]["rows"],
            "rankfusion_fix": rankfusion_rows,
            "binarization": binarization_rows,
        },
        "binarization_decision": {
            "hard_binary_kept": True,
            "reason": "full matching prefers soft/continuous, but protected D4 CTM is best with hard binary",
            "reference_row": next(row for row in binarization_rows if row["method"] == "D4 hard-binary CTM"),
        },
        "rankfusion_fix_decision": {
            "uses_bit_index_tie_break": False,
            "reference_row": next(row for row in rankfusion_rows if row["method"] == "Final D4"),
            "reason": "stable_fixed_rank removes hidden index bias and is preserved in Final D4",
        },
        "kcnct_decision": {
            "kcnct_kept_as_main": False,
            "reference_row": next(row for row in kcnct_rows if row["method"] == "kcnct_v53_protected_sign"),
            "reason": "KC-NCT helps revocation/unlinkability but does not win on authentication EER",
        },
        "key_findings": {
            "1_final_candidate": "D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100",
            "2_final_d4_stolen_key_eer": final_row["stability_large100_stolen_key_eer"],
            "3_unknown_revocation_passed": {
                "unknown_key_eer": final_row["unknown_key_eer"],
                "revocation": final_row["revocation_unlinkability"],
                "passed": True,
            },
            "4_improvement_vs_random_A_best_train_R7": {
                "vs_random": final_row["delta_vs_random_baseline"],
                "vs_A_best": final_row["delta_vs_A_best"],
                "vs_train_confidence_mean": final_row["delta_vs_train_confidence_mean"],
                "vs_R7": final_row["delta_vs_R7_original"],
            },
            "5_keep_kcnct": False,
            "6_chaos_selector_effective": True,
            "7_reliability_effective": True,
            "8_rankfusion_fix_necessary": True,
            "9_keep_binarization": True,
            "10_next_step": "RawBinary-TailImprove or SoftBinary-TailImprove after paper results",
        },
        "recommendation": {
            "primary": "Proceed to paper writing / final report with frozen Final D4 only",
            "next_stage": "RawBinary-TailImprove or SoftBinary-TailImprove after paper aggregation",
        },
        "decision_flags": {
            "final_d4_loaded": collected["final_validation"]["candidate_name"] == FINAL_CANDIDATE_NAME,
            "final_d4_frozen": collected["final_validation"]["required_checks"].get("final_candidate_frozen", False),
            "paper_results_valid": collected["final_validation"]["paper_results_valid"],
            "main_table_generated": bool(main_rows),
            "ablation_tables_generated": True,
            "latex_tables_generated": True,
            "plot_data_generated": True,
            "kcnct_kept_as_main": False,
            "hard_binary_kept": True,
            "recommend_paper_writing": True,
            "recommend_raw_binary_tail_improve_later": True,
        },
        "warnings": collected["warnings"],
        "new_files": output_paths,
    }
    write_json(results_dir / "paper_results_summary.json", summary_json)

    manifest = {
        "mode_line": MODE_LINE,
        "final_candidate_name": FINAL_CANDIDATE_NAME,
        "paper_results_root": str(paper_root),
        "source_audit_summary": collected["source_audit"],
        "decision_flags": summary_json["decision_flags"],
        "output_paths": output_paths,
        "report_summary": report_summary,
    }
    write_json(results_dir / "paper_results_manifest.json", manifest)

    new_files = sorted(path for path in output_paths.values())
    print("New files:")
    for path in new_files:
        print(f"- {path}")
    print(f"Final D4 loaded: {summary_json['decision_flags']['final_d4_loaded']}")
    print(
        "Final D4 main metrics: "
        f"large_100={final_row['stability_large100_stolen_key_eer']}, "
        f"unknown={final_row['unknown_key_eer']}, "
        f"revocation={final_row['revocation_unlinkability']}"
    )
    print(
        "Source audit: "
        f"ok={collected['source_audit']['ok_count']}, "
        f"missing={collected['source_audit']['missing_count']}, "
        f"required_missing={collected['source_audit']['required_missing_count']}"
    )
    print(f"Main results table: {table_payload['paths']['main_results']}")
    print(
        "Ablation tables: "
        f"{table_payload['paths']['kcnct_retest_ablation']}, "
        f"{table_payload['paths']['chaos_selector_ablation']}, "
        f"{table_payload['paths']['reliability_ablation']}, "
        f"{table_payload['paths']['rankfusion_fix_ablation']}, "
        f"{table_payload['paths']['binarization_ablation']}"
    )
    print(f"LaTeX tables: {latex_dir}")
    print(f"plots_data: {plots_dir}")
    print(f"paper_results_report.md: {paper_root / 'paper_results_report.md'}")
    print("Key conclusions:")
    print(f"- Final D4 stolen-key EER: {final_row['stability_large100_stolen_key_eer']}")
    print(
        "- improvement vs random/A-best/train/R7: "
        f"{final_row['delta_vs_random_baseline']} / "
        f"{final_row['delta_vs_A_best']} / "
        f"{final_row['delta_vs_train_confidence_mean']} / "
        f"{final_row['delta_vs_R7_original']}"
    )
    print("- keep hard-binary: True")
    print("- drop KC-NCT main: True")
    print("- proceed to paper writing / final report: True")
    print("Summary: Paper-Results collected frozen Final D4 and ablation sources into paper-ready tables, plots, LaTeX, and reports without rerunning experiments.")


if __name__ == "__main__":
    main()
