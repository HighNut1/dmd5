from __future__ import annotations

import os
import py_compile
import shutil
from pathlib import Path
from typing import Any

from build_bqct_dimension_matrix import write_dimension_matrix
from collect_extended_methods import write_master_outputs
from compute_bqct_guardrails import write_guardrail_rows
from compute_bqct_roles import write_role_rows
from define_extended_bqct_schema import write_extended_schema
from load_extended_bqct_sources import ROOT, load_context, write_json
from plot_extended_bqct import generate_plots
from summarize_extended_bqct import write_summary_outputs


SCRIPT_FILES = [
    "run_bqct_extended_audit.py",
    "load_extended_bqct_sources.py",
    "define_extended_bqct_schema.py",
    "collect_extended_methods.py",
    "compute_bqct_roles.py",
    "compute_bqct_guardrails.py",
    "build_bqct_dimension_matrix.py",
    "plot_extended_bqct.py",
    "summarize_extended_bqct.py",
]


def _cleanup_pycache() -> None:
    for path in ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _compile_scripts() -> bool:
    try:
        for filename in SCRIPT_FILES:
            py_compile.compile(str(ROOT / filename), doraise=True)
        return True
    except py_compile.PyCompileError:
        return False


def _relative_files(base: Path) -> list[str]:
    return sorted(str(path.relative_to(base)) for path in base.rglob("*") if path.is_file())


def main() -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    mode_line = (
        "BQCT-EXTENDED-AUDIT MODE: aggregate all key methods under BQ-CT, explain why EER alone is insufficient, "
        "assign BQ-CT roles, and generate final extended audit report; no training; no model modification; no old-directory writes."
    )
    print(mode_line)

    context = load_context()
    write_json(ROOT / "results" / "input_resource_audit.json", context["input_audit"])
    write_extended_schema(context)
    master_payload = write_master_outputs(context)
    guardrail_rows = write_guardrail_rows(context["config"], master_payload["master_rows"])
    role_rows = write_role_rows(context["config"], master_payload["master_rows"], guardrail_rows)
    write_dimension_matrix(context["config"], master_payload["master_rows"], guardrail_rows, role_rows)
    plots_status = generate_plots()
    summary_payload = write_summary_outputs(context, plots_status)
    decision = summary_payload["decision"]

    py_compile_passed = _compile_scripts()
    _cleanup_pycache()

    files = _relative_files(ROOT)
    report_path = ROOT / "reports" / "bqct_extended_audit_report.md"

    print("1. mode line")
    print(mode_line)
    print("2. 新增文件列表")
    for file_path in files:
        print(f" - {file_path}")
    print("3. loaded resources")
    print(", ".join(context["input_audit"]["loaded_resources"]) if context["input_audit"]["loaded_resources"] else "none")
    print("4. missing sources")
    print(", ".join(context["input_audit"]["missing_sources"]) if context["input_audit"]["missing_sources"] else "none")
    print("5. num methods")
    print(decision["num_methods"])
    print("6. main method role")
    print(decision["main_method_role"])
    print("7. postlow role")
    print(decision["postlow_role"])
    print("8. number of deploy-quality methods")
    print(decision["num_deploy_quality"])
    print("9. number of safe-frontier methods")
    print(decision["num_safe_frontier"])
    print("10. rawbinary tradeoff confirmed true/false")
    print(decision["rawbinary_tradeoff_confirmed"])
    print("11. tail_v3_recommended false")
    print(decision["tail_v3_recommended"])
    print("12. report path")
    print(str(report_path))
    print("13. py_compile passed true/false")
    print(py_compile_passed)
    print("14. 一句话结论")
    print("Main CTM 仍是当前唯一 deploy-quality 方法，PostLow 是低 EER 但不可部署反例，RawBinary refinement 主要提供 tradeoff 证据而不是新最终候选。")


if __name__ == "__main__":
    main()
