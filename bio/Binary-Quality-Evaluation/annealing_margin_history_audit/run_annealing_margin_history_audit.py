from __future__ import annotations

import os
import py_compile
import shutil
from pathlib import Path

from annealing_history_utils import MODE_LINE, RESULTS_DIR, ROOT, audit_input_resources, ensure_dirs, write_json
from collect_annealing_results import write_experiment_outputs
from map_to_bqct import write_mapping_rows
from parse_annealing_losses import write_loss_inventory
from scan_annealing_sources import margin_related_files, write_file_inventory
from summarize_annealing_history import write_summary_outputs


SCRIPT_FILES = [
    "run_annealing_margin_history_audit.py",
    "scan_annealing_sources.py",
    "parse_annealing_losses.py",
    "collect_annealing_results.py",
    "map_to_bqct.py",
    "summarize_annealing_history.py",
]


def _cleanup_pycache() -> None:
    for path in ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)


def _py_compile_all() -> bool:
    try:
        for filename in SCRIPT_FILES:
            py_compile.compile(str(ROOT / filename), doraise=True)
        return True
    except py_compile.PyCompileError:
        return False


def _new_files(base: Path) -> list[str]:
    return sorted(str(path.relative_to(base)) for path in base.rglob("*") if path.is_file())


def main() -> None:
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    ensure_dirs()
    print(MODE_LINE)

    input_audit = audit_input_resources()
    write_json(RESULTS_DIR / "input_resource_audit.json", input_audit)

    file_rows = write_file_inventory()
    write_loss_inventory()
    experiment_payload = write_experiment_outputs()
    write_mapping_rows()
    summary_payload = write_summary_outputs()
    decision = summary_payload["decision"]

    py_compile_passed = _py_compile_all()
    _cleanup_pycache()

    new_files = _new_files(ROOT)
    report_path = ROOT / "reports" / "annealing_margin_history_audit_report.md"

    print("1. mode line")
    print(MODE_LINE)
    print("2. 新增文件列表")
    for item in new_files:
        print(f" - {item}")
    print("3. num annealing files")
    print(len(file_rows))
    print("4. margin-related files")
    print(len(margin_related_files(file_rows)))
    print("5. experiments found")
    print(len(experiment_payload["inventory_rows"]))
    print("6. prebinary_margin_loss found true/false")
    print(decision["prebinary_margin_loss_found"])
    print("7. zero_margin_penalty found true/false")
    print(decision["zero_margin_penalty_found"])
    print("8. inter_margin_search found true/false")
    print(decision["inter_margin_search_found"])
    print("9. stage_margin_decorr found true/false")
    print(decision["stage_margin_decorr_found"])
    print("10. old evaluation BQ-CT complete true/false")
    print(decision["old_evaluation_bqct_complete"])
    print("11. recommended next step")
    print(decision["recommended_next_step"])
    print("12. report path")
    print(str(report_path))
    print("13. py_compile passed true/false")
    print(py_compile_passed)
    print("14. 一句话结论。")
    print("旧 annealing 线已经做过多种 margin-aware 尝试，但过去的评价还不是 BQ-CT 完整口径，因此更合理的下一步是做 BQCT-Guided-Margin-Retrain-v1，而不是直接否定这个方向。")


if __name__ == "__main__":
    main()
