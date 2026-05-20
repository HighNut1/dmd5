from __future__ import annotations

import subprocess
import sys

from collect_final_results import (
    PROJECT_ROOT,
    clean_local_pycache,
    ensure_dirs,
    load_config,
    load_source_bundle,
    build_final_master_results,
)
from make_latex_tables import make_all_latex_tables
from make_paper_figures import make_all_paper_figures
from make_paper_tables import make_all_paper_tables
from normalize_paper_names import build_method_name_mapping
from write_paper_draft_sections import write_paper_draft_sections
from write_paper_reports import write_reports_and_decision


def _run_py_compile() -> bool:
    command = [
        sys.executable,
        "-m",
        "py_compile",
        "run_paper_results_finalization.py",
        "collect_final_results.py",
        "normalize_paper_names.py",
        "make_paper_tables.py",
        "make_paper_figures.py",
        "make_latex_tables.py",
        "write_paper_reports.py",
        "write_paper_draft_sections.py",
    ]
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return result.returncode == 0


def _existing_files() -> list[str]:
    files = [
        "README_paper_results_finalization.md",
        "run_paper_results_finalization.py",
        "collect_final_results.py",
        "normalize_paper_names.py",
        "make_paper_tables.py",
        "make_paper_figures.py",
        "make_latex_tables.py",
        "write_paper_reports.py",
        "write_paper_draft_sections.py",
        "configs/paper_results_config.json",
        "results/final_result_sources_audit.json",
        "results/paper_method_name_mapping.csv",
        "results/final_master_results.csv",
        "results/final_candidate_table.csv",
        "results/main_ctm_comparison_table.csv",
        "results/pareto_key_points_table.csv",
        "results/unknown_key_audit_table.csv",
        "results/rawbinary_tradeoff_table.csv",
        "results/figure_manifest.csv",
        "results/paper_results_decision_report.json",
        "figures/fig1_method_framework.png",
        "figures/fig2_main_ctm_comparison.png",
        "figures/fig3_auth_vs_unknown_pareto.png",
        "figures/fig4_overlap_vs_ctm_tradeoff.png",
        "figures/fig5_bitflip_vs_ctm.png",
        "latex/table_main_ctm_comparison.tex",
        "latex/table_pareto_key_points.tex",
        "latex/table_unknown_key_audit.tex",
        "latex/table_rawbinary_tradeoff.tex",
        "latex/figure_include_snippets.tex",
        "reports/final_results_report.md",
        "reports/paper_storyline.md",
        "reports/experiment_narrative.md",
        "reports/submission_readiness_checklist.md",
        "paper_draft/paper_outline.md",
        "paper_draft/abstract_draft.md",
        "paper_draft/introduction_draft.md",
        "paper_draft/method_section_draft.md",
        "paper_draft/experiment_section_draft.md",
        "paper_draft/discussion_draft.md",
        "paper_draft/conclusion_draft.md",
    ]
    return [path for path in files if (PROJECT_ROOT / path).exists()]


def main() -> None:
    ensure_dirs()
    config = load_config()
    print(config["mode_line"])

    source_bundle = load_source_bundle(config)
    mapping_df = build_method_name_mapping(source_bundle["dataframes"].get("pareto_master_v1_2_csv"))
    final_master_df = build_final_master_results(source_bundle, mapping_df)
    table_outputs = make_all_paper_tables(final_master_df, config)
    figure_result = make_all_paper_figures(source_bundle, final_master_df, table_outputs)
    latex_result = make_all_latex_tables()
    draft_files = write_paper_draft_sections()
    report_result = write_reports_and_decision(
        source_bundle=source_bundle,
        final_master_df=final_master_df,
        figure_result=figure_result,
        latex_result=latex_result,
        paper_draft_files=draft_files,
    )

    py_compile_passed = _run_py_compile()
    clean_local_pycache()

    decision = report_result["decision_report"]
    loaded_summary = source_bundle["audit"]["sources_loaded"]

    print("new files:")
    for relative_path in _existing_files():
        print(f"- {relative_path}")
    print(
        "loaded sources summary: "
        f"{loaded_summary['loaded_count']}/{loaded_summary['total_configured']} configured sources loaded"
    )
    print(f"missing sources: {source_bundle['audit']['missing_sources']}")
    print(f"num tables generated: {decision['num_tables_generated']}")
    print(f"num figures generated: {decision['num_figures_generated']}")
    print(f"num latex tables generated: {decision['num_latex_tables_generated']}")
    print(f"paper draft sections generated: {decision['paper_draft_sections_generated']}")
    print(f"main method final decision: {decision['main_method']} / main_method")
    print("postlow final decision: informative_but_infeasible")
    print(f"rawbinary tail refine final decision: {decision['rawbinary_tail_refine_status']}")
    print(f"report path: {report_result['final_results_report_path']}")
    print(f"py_compile passed: {str(py_compile_passed).lower()}")
    print(
        "结论: 最终主方法已经固定为 Reliability-aware Chaotic CTM，PostLow 仅保留为反例，"
        "RawBinary tail refine 到此收口，后续应进入论文撰写而不是继续 Tail-v3。"
    )


if __name__ == "__main__":
    main()

