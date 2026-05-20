from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from feasible_pareto_utils import annotate_feasibility
from merge_tail_v2_append import (
    MASTER_TABLE_V1_2_COLUMNS,
    MODE_LINE_V1_2,
    PARETO_TABLE_SPECS_V1_2,
    SUBTABLE_COLUMNS_V1_2,
    assign_v1_2_roles_and_statuses,
    build_pareto_tables_v1_2,
    load_and_merge_tail_v2,
    serialize_master_rows_v1_2,
    strip_table_for_output_v1_2,
)
from plot_pareto_v1_2 import plot_all_v1_2
from safety_utils import (
    PLOTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    clean_local_pycache,
    utc_now_iso,
    write_csv,
    write_json,
    write_text,
)
from summarize_pareto_v1_2 import summarize_outputs_v1_2


GENERATED_FILES = [
    "merge_tail_v2_append.py",
    "plot_pareto_v1_2.py",
    "summarize_pareto_v1_2.py",
    "run_pareto_v1_2.py",
    "results/pareto_master_table_v1_2.csv",
    "results/pareto_master_table_v1_2.json",
    "results/pareto_v1_2_decision_report.json",
    "results/pareto_v1_2_frontier_summary.csv",
    "results/tail_v2_tradeoff_summary.csv",
    "results/tail_v2_dominated_report.csv",
    "results/final_candidate_table_v1_2.csv",
    "results/pareto_auth_vs_unknown_v1_2.csv",
    "results/pareto_auth_vs_unknown_feasible_v1_2.csv",
    "results/pareto_overlap_vs_ctm_v1_2.csv",
    "results/pareto_overlap_vs_ctm_feasible_v1_2.csv",
    "results/pareto_rawbinary_tail_frontier_v1_2.csv",
    "results/pareto_bitflip_vs_ctm_v1_2.csv",
    "plots/auth_vs_unknown_v1_2.png",
    "plots/overlap_vs_ctm_v1_2.png",
    "plots/bitflip_vs_ctm_v1_2.png",
    "plots/rawbinary_tail_tradeoff_v1_2.png",
    "plots/pareto_clean_overview_v1_2.png",
    "reports/pareto_report_v1_2.md",
    "README_pareto_analysis.md",
]


def _write_master_outputs(rows: list[dict[str, object]], merge_result: dict[str, object]) -> tuple[str, str]:
    master_csv_path = RESULTS_DIR / "pareto_master_table_v1_2.csv"
    master_json_path = RESULTS_DIR / "pareto_master_table_v1_2.json"
    serialized = serialize_master_rows_v1_2(rows)
    write_csv(master_csv_path, MASTER_TABLE_V1_2_COLUMNS, serialized)
    write_json(
        master_json_path,
        {
            "generated_utc": utc_now_iso(),
            "tail_v2_integrated": merge_result.get("tail_v2_integrated", False),
            "num_rows": len(serialized),
            "num_v1_1_points": merge_result.get("num_v1_1_points", 0),
            "num_tail_v2_points_added": merge_result.get("num_tail_v2_points_added", 0),
            "duplicate_skipped": merge_result.get("duplicate_skipped", []),
            "missing_sources": merge_result.get("missing_sources", []),
            "source_paths": merge_result.get("source_paths", {}),
            "rows": serialized,
        },
    )
    return str(master_csv_path), str(master_json_path)


def _write_pareto_tables(pareto_tables: dict[str, list[dict[str, object]]]) -> list[str]:
    paths: list[str] = []
    for table_name in PARETO_TABLE_SPECS_V1_2:
        output_path = RESULTS_DIR / f"pareto_{table_name}.csv"
        write_csv(output_path, SUBTABLE_COLUMNS_V1_2, strip_table_for_output_v1_2(pareto_tables[table_name]))
        paths.append(str(output_path))
    return paths


def _run_py_compile() -> bool:
    command = [
        sys.executable,
        "-m",
        "py_compile",
        "merge_tail_v2_append.py",
        "plot_pareto_v1_2.py",
        "summarize_pareto_v1_2.py",
        "run_pareto_v1_2.py",
    ]
    result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    return result.returncode == 0


def _update_readme_v1_2() -> str:
    readme_path = PROJECT_ROOT / "README_pareto_analysis.md"
    text = readme_path.read_text(encoding="utf-8")
    section = """

## Pareto-Analysis V1.2

V1.2 在 V1.1 基础上并入 `StageB-Refine-Tail-v2` 的 `pareto_append_v1_1.csv`，重新计算 safe feasible / deploy feasible frontier，并形成最终的 RawBinary tail-refine tradeoff 结论。

- 如何运行：

```bash
cd /root/autodl-tmp/cui/bio/Pareto-Analysis
PYTHONDONTWRITEBYTECODE=1 python run_pareto_v1_2.py
```

- 输入：
Pareto V1.1 + StageB-Refine-Tail-v2 pareto_append

- 输出：
`v1_2` 后缀的 csv/png/md/json

- V1.2 的结论：
Tail-v2 未产生 deploy candidate，RawBinary tail refine 线应停止。
""".rstrip()
    if "## Pareto-Analysis V1.2" not in text:
        text = text.rstrip() + "\n" + section + "\n"
        write_text(readme_path, text)
    return str(readme_path)


def _existing_files() -> list[str]:
    return [path for path in GENERATED_FILES if (PROJECT_ROOT / path).exists()]


def main() -> None:
    print(MODE_LINE_V1_2)

    merge_result = load_and_merge_tail_v2()
    rows, refs = annotate_feasibility(merge_result["rows"])

    pareto_tables, frontier_sets = build_pareto_tables_v1_2(rows)
    rows = assign_v1_2_roles_and_statuses(rows, refs, pareto_tables, frontier_sets)
    pareto_tables, frontier_sets = build_pareto_tables_v1_2(rows)

    _write_master_outputs(rows, merge_result)
    _write_pareto_tables(pareto_tables)

    plot_result = plot_all_v1_2(
        rows,
        refs,
        merge_result.get("tail_v2_decision_report", {}),
        PLOTS_DIR,
    )
    summary = summarize_outputs_v1_2(
        rows=rows,
        refs=refs,
        pareto_tables=pareto_tables,
        merge_result=merge_result,
        plot_result=plot_result,
    )
    _update_readme_v1_2()

    py_compile_passed = _run_py_compile()
    clean_local_pycache()

    decision = summary["decision_report"]

    print("new files:")
    for relative_path in _existing_files():
        print(f"- {relative_path}")
    print(f"tail_v2_integrated: {str(bool(decision['tail_v2_integrated'])).lower()}")
    print(f"num_tail_v2_points_added: {decision['num_tail_v2_points_added']}")
    print(f"num_total_points: {decision['num_total_points']}")
    print(f"num_safe_feasible_points: {decision['num_safe_feasible_points']}")
    print(f"num_deploy_feasible_points: {decision['num_deploy_feasible_points']}")
    print(f"new_deploy_candidate_from_tail_v2: {str(bool(decision['new_deploy_candidate_from_tail_v2'])).lower()}")
    print(f"best_tail_v2_method_id: {decision['best_tail_v2_method_id']}")
    print(f"rawbinary_tradeoff_confirmed: {str(bool(decision['rawbinary_tradeoff_confirmed'])).lower()}")
    print(f"recommend_stop_tail_refine: {str(bool(decision['recommend_stop_tail_refine'])).lower()}")
    print(f"report path: {summary['report_path']}")
    print(f"py_compile passed: {str(py_compile_passed).lower()}")
    print(
        "结论: "
        + (
            "Tail-v2 已经补全 RawBinary tradeoff 证据，但没有产出新的 deploy 候选，因此应停止 Tail refine 并进入论文结果收尾。"
            if decision["recommend_stop_tail_refine"]
            else "Tail-v2 仍存在继续 refine 的理由，但应先以 Pareto V1.2 的统一规则复核。"
        )
    )


if __name__ == "__main__":
    main()

