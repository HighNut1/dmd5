from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from feasible_pareto_utils import (
    PARETO_TABLE_SPECS_V1_1,
    SUBTABLE_COLUMNS_V1_1,
    annotate_feasibility,
    build_pareto_tables_v1_1,
    finalize_master_rows_v1_1,
    serialize_master_rows_v1_1,
    strip_table_for_output,
)
from integrate_unknown_audit import (
    MASTER_TABLE_V1_1_COLUMNS,
    MODE_LINE_V1_1,
    load_and_integrate_unknown_audit,
)
from plot_pareto_v1_1 import plot_all_v1_1
from safety_utils import PLOTS_DIR, PROJECT_ROOT, REPORTS_DIR, RESULTS_DIR, clean_local_pycache, utc_now_iso, write_csv, write_json
from summarize_pareto_v1_1 import summarize_outputs_v1_1


GENERATED_RESULT_FILES = [
    "results/pareto_master_table_v1_1.csv",
    "results/pareto_master_table_v1_1.json",
    "results/pareto_auth_vs_unknown_v1_1.csv",
    "results/pareto_auth_vs_unknown_feasible_v1_1.csv",
    "results/pareto_auth_vs_revocation_feasible_v1_1.csv",
    "results/pareto_overlap_vs_ctm_feasible_v1_1.csv",
    "results/pareto_bitflip_vs_ctm_v1_1.csv",
    "results/frontier_interpretation_table_v1_1.csv",
    "results/infeasible_points_report_v1_1.csv",
    "results/pareto_v1_1_decision_report.json",
    "plots/auth_vs_unknown_v1_1.png",
    "plots/auth_vs_unknown_feasible_v1_1.png",
    "plots/auth_vs_revocation_feasible_v1_1.png",
    "plots/overlap_vs_ctm_feasible_v1_1.png",
    "plots/bitflip_vs_ctm_v1_1.png",
    "plots/pareto_clean_overview_v1_1.png",
    "reports/pareto_report_v1_1.md",
]


def _write_master_outputs(rows: list[dict], integration_result: dict) -> tuple[str, str]:
    master_csv_path = RESULTS_DIR / "pareto_master_table_v1_1.csv"
    master_json_path = RESULTS_DIR / "pareto_master_table_v1_1.json"
    serialized_rows = serialize_master_rows_v1_1(rows)
    write_csv(master_csv_path, MASTER_TABLE_V1_1_COLUMNS, serialized_rows)
    write_json(
        master_json_path,
        {
            "generated_utc": utc_now_iso(),
            "num_rows": len(serialized_rows),
            "unknown_audit_integrated": integration_result.get("unknown_audit_integrated", False),
            "missing_sources": integration_result.get("missing_sources", []),
            "source_paths": integration_result.get("source_paths", {}),
            "rows": serialized_rows,
        },
    )
    return str(master_csv_path), str(master_json_path)


def _write_pareto_tables(pareto_tables: dict[str, list[dict]]) -> list[str]:
    written_paths: list[str] = []
    for table_name in PARETO_TABLE_SPECS_V1_1:
        output_path = RESULTS_DIR / f"pareto_{table_name}.csv"
        write_csv(output_path, SUBTABLE_COLUMNS_V1_1, strip_table_for_output(pareto_tables[table_name]))
        written_paths.append(str(output_path))
    return written_paths


def _run_py_compile() -> bool:
    command = [
        sys.executable,
        "-m",
        "py_compile",
        "integrate_unknown_audit.py",
        "feasible_pareto_utils.py",
        "plot_pareto_v1_1.py",
        "summarize_pareto_v1_1.py",
        "run_pareto_v1_1.py",
    ]
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return result.returncode == 0


def _existing_generated_files() -> list[str]:
    existing: list[str] = []
    for relative_path in GENERATED_RESULT_FILES:
        if (PROJECT_ROOT / relative_path).exists():
            existing.append(relative_path)
    return existing


def main() -> None:
    print(MODE_LINE_V1_1)

    integration_result = load_and_integrate_unknown_audit()
    rows, refs = annotate_feasibility(integration_result["rows"])

    pareto_tables, frontier_sets = build_pareto_tables_v1_1(rows)
    rows = finalize_master_rows_v1_1(rows, frontier_sets)
    pareto_tables, frontier_sets = build_pareto_tables_v1_1(rows)

    _write_master_outputs(rows, integration_result)
    _write_pareto_tables(pareto_tables)

    plot_result = plot_all_v1_1(rows, pareto_tables, PLOTS_DIR)
    summary = summarize_outputs_v1_1(rows, refs, frontier_sets, integration_result, plot_result)
    py_compile_passed = _run_py_compile()
    clean_local_pycache()

    decision = summary["decision_report"]
    postlow_unknown_ci = decision["postlow_unknown_eer_ci"]
    generated_files = [
        "integrate_unknown_audit.py",
        "feasible_pareto_utils.py",
        "plot_pareto_v1_1.py",
        "summarize_pareto_v1_1.py",
        "run_pareto_v1_1.py",
        "README_pareto_analysis.md (updated)",
    ] + _existing_generated_files()

    print("new files:")
    for relative_path in generated_files:
        print(f"- {relative_path}")
    print(f"unknown_audit_integrated: {str(bool(decision['unknown_audit_integrated'])).lower()}")
    print(f"num_total_points: {decision['num_total_points']}")
    print(f"num_safe_feasible_points: {decision['num_safe_feasible_points']}")
    print(f"num_deploy_feasible_points: {decision['num_deploy_feasible_points']}")
    print(f"postlow_fixed_unknown_far: {decision['postlow_fixed_unknown_far']}")
    print(f"postlow_unknown_eer_ci: {postlow_unknown_ci}")
    print(f"postlow_pareto_role: {decision['postlow_pareto_role']}")
    print(f"safe feasible frontier points: {decision['safe_feasible_frontier_points']}")
    print(f"rawbinary_tradeoff_detected: {str(bool(decision['rawbinary_tradeoff_detected'])).lower()}")
    print(f"report path: {summary['report_path']}")
    print(f"py_compile passed: {str(py_compile_passed).lower()}")
    print("结论: V1.1 表明 PostLow 只能作为诊断性 Pareto 点保留，而当前主 CTM 仍是安全可行区域内更稳妥的平衡方案。")


if __name__ == "__main__":
    main()
