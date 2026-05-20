from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from consistency_checker import run_consistency_checks
from figure_script_builder import build_plot_script
from overleaf_table_checker import build_overleaf_notes
from paper_writing_common import (
    CORE_INPUT_FILES,
    FINAL_D4_REFERENCE,
    MODE_LINE,
    OUTPUT_ROOT,
    TABLE_COPY_KEYS,
    copy_files,
    ensure_output_dirs,
    list_output_files,
    read_json,
    write_json,
)
from ppt_outline_builder import build_ppt_outline
from report_builder_zh import build_reports


MANDATORY_CORE_KEYS = [
    "main_results_csv",
    "method_evolution_csv",
    "security_metrics_csv",
    "stability_prefix_results_csv",
    "paper_results_summary_json",
    "final_d4_results_json",
]


def _path_map() -> dict[str, dict[str, Any]]:
    return {
        key: {"path": str(path), "exists": path.exists()}
        for key, path in CORE_INPUT_FILES.items()
    }


def _copy_tables(output_root: Path) -> list[str]:
    return copy_files(TABLE_COPY_KEYS, output_root / "tables_for_paper")


def _run_plot_script(script_path: Path, output_root: Path) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    completed = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(output_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        warnings.append(
            f"plot_paper_figures.py exited with code {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    report_path = output_root / "results/figure_generation_report.json"
    if report_path.exists():
        return read_json(report_path), warnings
    warnings.append("figure_generation_report.json was not created by plot_paper_figures.py.")
    return {
        "generated_figures": {},
        "skipped_figures": [
            "fig1_main_stolen_eer_bar",
            "fig2_method_evolution",
            "fig3_security_metrics",
            "fig4_prefix_stability",
            "fig5_binarization_ablation",
            "fig6_rankfusion_fix",
        ],
        "warnings": warnings,
        "figures_generated": 0,
    }, warnings


def main() -> None:
    print(MODE_LINE)
    ensure_output_dirs(OUTPUT_ROOT)

    input_files = _path_map()
    core_missing = [key for key in MANDATORY_CORE_KEYS if not CORE_INPUT_FILES[key].exists()]
    paper_results_loaded = all(
        CORE_INPUT_FILES[key].exists()
        for key in [
            "main_results_csv",
            "method_evolution_csv",
            "security_metrics_csv",
            "stability_prefix_results_csv",
            "paper_results_summary_json",
        ]
    )
    final_d4_loaded = CORE_INPUT_FILES["final_d4_results_json"].exists()

    warnings: list[str] = []
    if core_missing:
        warnings.extend([f"Missing core input: {CORE_INPUT_FILES[key]}" for key in core_missing])

    copied_tables = _copy_tables(OUTPUT_ROOT) if not core_missing else []
    consistency_summary = run_consistency_checks(OUTPUT_ROOT) if not core_missing else {
        "numeric_consistency_passed": False,
        "warnings": warnings,
        "report_csv": str(OUTPUT_ROOT / "results/numeric_consistency_report.csv"),
        "report_json": str(OUTPUT_ROOT / "results/numeric_consistency_report.json"),
        "failed_error_check_ids": ["missing_core_inputs"],
        "failed_warning_check_ids": [],
    }
    warnings.extend(consistency_summary.get("warnings", []))

    report_summary = build_reports(OUTPUT_ROOT, consistency_summary=consistency_summary) if not core_missing else {
        "generated_reports": {},
        "key_claims": [],
        "key_claims_path": str(OUTPUT_ROOT / "results/report_key_claims.json"),
    }

    ppt_summary = build_ppt_outline(OUTPUT_ROOT)
    overleaf_summary = build_overleaf_notes(OUTPUT_ROOT) if not core_missing else {
        "latex_snippets": [],
        "overleaf_notes_path": str(OUTPUT_ROOT / "overleaf_table_notes.md"),
    }
    plot_script_summary = build_plot_script(OUTPUT_ROOT)
    figure_report, plot_warnings = _run_plot_script(Path(plot_script_summary["plot_script_path"]), OUTPUT_ROOT)
    warnings.extend(plot_warnings)
    warnings.extend(figure_report.get("warnings", []))

    numeric_consistency_passed = bool(consistency_summary.get("numeric_consistency_passed", False))
    figures_generated = figure_report.get("figures_generated", 0) > 0
    draft_report_generated = Path(report_summary["generated_reports"].get("draft_report_zh", "")).exists()
    ppt_outline_generated = Path(ppt_summary["ppt_outline_path"]).exists()
    overleaf_notes_generated = Path(overleaf_summary["overleaf_notes_path"]).exists()

    writing_prep_valid = not core_missing and not consistency_summary.get("failed_error_check_ids")
    ready_for_teacher_report = (
        writing_prep_valid
        and draft_report_generated
        and ppt_outline_generated
        and overleaf_notes_generated
    )
    ready_for_paper_draft = (
        ready_for_teacher_report
        and Path(report_summary["generated_reports"].get("draft_paper_outline", "")).exists()
        and Path(report_summary["generated_reports"].get("method_description", "")).exists()
        and Path(report_summary["generated_reports"].get("experiment_results_analysis", "")).exists()
        and figures_generated
    )

    decision_flags = {
        "paper_results_loaded": paper_results_loaded,
        "final_d4_loaded": final_d4_loaded,
        "numeric_consistency_passed": numeric_consistency_passed,
        "figures_generated": figures_generated,
        "draft_report_generated": draft_report_generated,
        "ppt_outline_generated": ppt_outline_generated,
        "overleaf_notes_generated": overleaf_notes_generated,
        "writing_prep_valid": writing_prep_valid,
        "ready_for_teacher_report": ready_for_teacher_report,
        "ready_for_paper_draft": ready_for_paper_draft,
    }

    key_claims = report_summary.get("key_claims", [])
    summary_payload = {
        "config": {
            "mode_line": MODE_LINE,
            "output_root": str(OUTPUT_ROOT),
            "paper_results_root": str(CORE_INPUT_FILES["paper_results_summary_json"].parent.parent),
            "final_d4_root": str(CORE_INPUT_FILES["final_d4_results_json"].parent),
            "no_experiments": True,
            "no_old_directory_writes": True,
            "final_candidate_name": FINAL_D4_REFERENCE["candidate_name"],
        },
        "input_files": input_files,
        "numeric_consistency": {
            "numeric_consistency_passed": numeric_consistency_passed,
            "report_csv": consistency_summary.get("report_csv"),
            "report_json": consistency_summary.get("report_json"),
            "failed_error_check_ids": consistency_summary.get("failed_error_check_ids", []),
            "failed_warning_check_ids": consistency_summary.get("failed_warning_check_ids", []),
            "warnings": consistency_summary.get("warnings", []),
        },
        "generated_reports": {
            **report_summary.get("generated_reports", {}),
            "ppt_outline": ppt_summary["ppt_outline_path"],
            "overleaf_table_notes": overleaf_summary["overleaf_notes_path"],
            "plot_script": plot_script_summary["plot_script_path"],
        },
        "generated_figures": figure_report.get("generated_figures", {}),
        "generated_latex_snippets": overleaf_summary.get("latex_snippets", []),
        "generated_tables_for_paper": copied_tables,
        "key_claims": key_claims,
        "warnings": warnings,
        "decision_flags": decision_flags,
    }
    summary_path = OUTPUT_ROOT / "results/writing_prep_summary.json"
    write_json(summary_path, summary_payload)
    summary_payload["new_files"] = list_output_files(OUTPUT_ROOT)
    write_json(summary_path, summary_payload)

    final_metrics = FINAL_D4_REFERENCE["metrics"]
    new_files = summary_payload["new_files"]
    print("New files:")
    for path in new_files:
        print(f"- {path}")
    print(f"numeric_consistency_passed: {numeric_consistency_passed}")
    print(f"draft_report_zh.md: {OUTPUT_ROOT / 'draft_report_zh.md'}")
    print(f"figures_for_paper: {OUTPUT_ROOT / 'figures_for_paper'}")
    print(f"ppt_outline.md: {OUTPUT_ROOT / 'ppt_outline.md'}")
    print(f"overleaf_table_notes.md: {OUTPUT_ROOT / 'overleaf_table_notes.md'}")
    print("Final D4 core metrics:")
    print(
        f"- large_100 stolen-key EER: {final_metrics['large_100_stolen_key_eer']:.17f} "
        f"({final_metrics['large_100_stolen_key_eer'] * 100:.2f}%)"
    )
    print(
        f"- unknown-key EER: {final_metrics['unknown_key_eer']:.1f} "
        f"({final_metrics['unknown_key_eer'] * 100:.2f}%)"
    )
    print(
        f"- revocation unlinkability: {final_metrics['revocation_unlinkability']:.16f} "
        f"(display {final_metrics['revocation_unlinkability']:.3f})"
    )
    print(
        f"- full1024 hard-binary EER: {final_metrics['full1024_eer']:.17f} "
        f"({final_metrics['full1024_eer'] * 100:.2f}%)"
    )
    print("Key conclusions:")
    for claim in key_claims:
        print(f"- {claim}")
    print(f"ready_for_teacher_report: {ready_for_teacher_report}")
    print(
        "One-line summary: frozen Final D4 paper-writing preparation is generated "
        "from read-only Paper-Results inputs without running new experiments."
    )


if __name__ == "__main__":
    main()
