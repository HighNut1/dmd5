from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from collect_results import collect_results
from manual_key_results import write_manual_key_results
from metric_schema import PARETO_PLOTS, PARETO_TABLE_COLUMNS
from pareto_utils import build_pareto_table, frontier_ids
from plot_pareto import plot_all
from safety_utils import (
    CONFIGS_DIR,
    MODE_LINE,
    PLOTS_DIR,
    RESULTS_DIR,
    clean_local_pycache,
    list_project_files,
    write_csv,
)
from summarize_pareto import summarize_outputs


def _load_config() -> dict:
    config_path = CONFIGS_DIR / "pareto_config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_py_compile() -> bool:
    command = [
        sys.executable,
        "-m",
        "py_compile",
        "run_pareto_analysis.py",
        "collect_results.py",
        "manual_key_results.py",
        "pareto_utils.py",
        "plot_pareto.py",
        "summarize_pareto.py",
        "metric_schema.py",
        "safety_utils.py",
    ]
    result = subprocess.run(command, cwd=Path(__file__).resolve().parent, check=False)
    return result.returncode == 0


def main() -> None:
    config = _load_config()
    print(config.get("mode_line", MODE_LINE))

    write_manual_key_results(RESULTS_DIR / "manual_key_results.csv")
    collected = collect_results()
    rows = collected["rows"]

    pareto_tables: dict[str, list[dict]] = {}
    for plot_name, plot_cfg in PARETO_PLOTS.items():
        table = build_pareto_table(rows, plot_name, plot_cfg["metrics"])
        pareto_tables[plot_name] = table
        write_csv(RESULTS_DIR / f"pareto_{plot_name}.csv", PARETO_TABLE_COLUMNS, table)

    plot_result = plot_all(pareto_tables, PLOTS_DIR)
    summary = summarize_outputs(rows, pareto_tables, collected["missing_sources"], plot_result)
    py_compile_passed = _run_py_compile()
    clean_local_pycache()

    decision = summary["decision_report"]
    generated_files = list_project_files()
    print("new files:")
    for file_name in generated_files:
        print(f"- {file_name}")
    print(f"num_total_points: {decision['num_total_points']}")
    print(f"num_safe_points: {decision['num_safe_points']}")
    print(f"auth_vs_unknown frontier: {frontier_ids(pareto_tables['auth_vs_unknown'])}")
    print(f"auth_vs_revocation frontier: {frontier_ids(pareto_tables['auth_vs_revocation'])}")
    print(f"overlap_vs_ctm frontier: {frontier_ids(pareto_tables['overlap_vs_ctm'])}")
    print(f"unsafe_low_eer_point_detected: {decision['unsafe_low_eer_point_detected']}")
    print(f"rawbinary_tradeoff_detected: {decision['rawbinary_tradeoff_detected']}")
    print(f"plots saved paths: {decision['plots_saved']}")
    print(f"report path: {summary['report_path']}")
    print(f"py_compile passed: {str(py_compile_passed).lower()}")
    print("结论: 当前最合理的描述是安全约束下的 Pareto 折中，而不是继续按单一 EER 追低。")


if __name__ == "__main__":
    main()
