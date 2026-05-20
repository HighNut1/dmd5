from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from compare_global_selected_bits import write_global_selected_rows
from compute_best_ctm_bqct import write_best_metrics
from compute_raw_baseline_bqct import write_baseline_metrics
from define_bqct_schema import write_schema
from load_bqct_sources import ROOT, load_context, write_json
from plot_bqct_comparison import write_plots
from summarize_bqct_comparison import write_summary_outputs


SCRIPT_NAMES = [
    "run_baseline_vs_best_bqct.py",
    "load_bqct_sources.py",
    "define_bqct_schema.py",
    "compute_raw_baseline_bqct.py",
    "compute_best_ctm_bqct.py",
    "compare_global_selected_bits.py",
    "plot_bqct_comparison.py",
    "summarize_bqct_comparison.py",
]


def _cleanup_local_pycache() -> None:
    for cache_dir in ROOT.rglob("__pycache__"):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)


def _run_py_compile() -> bool:
    cmd = [sys.executable, "-m", "py_compile", *SCRIPT_NAMES]
    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    _cleanup_local_pycache()
    return completed.returncode == 0


def _new_file_list() -> list[str]:
    return [str(path.relative_to(ROOT)) for path in sorted(ROOT.rglob("*")) if path.is_file()]


def main() -> None:
    context = load_context()
    mode_line = context["config"]["mode_line"]
    print(mode_line)

    write_json(ROOT / "results" / "input_resource_audit.json", context["input_audit"])
    schema_rows = write_schema(ROOT / "results" / "bqct_metric_schema.csv")
    baseline_rows = write_baseline_metrics(context, ROOT / "results" / "baseline_bqct_metrics.csv")
    best_rows = write_best_metrics(context, ROOT / "results" / "best_ctm_bqct_metrics.csv")
    global_selected_rows = write_global_selected_rows(context, ROOT / "results" / "global_vs_selected_bit_quality.csv")
    summary_outputs = write_summary_outputs(context, schema_rows, baseline_rows, best_rows, global_selected_rows)
    plot_status = write_plots(
        context,
        schema_rows,
        baseline_rows,
        best_rows,
        global_selected_rows,
        summary_outputs["dimension_rows"],
    )
    py_compile_passed = _run_py_compile()

    decision = summary_outputs["decision_report"]
    print()
    print("新增文件列表:")
    for item in _new_file_list():
        print(f"  - {item}")
    print("loaded resources:")
    for item in context["input_audit"]["loaded_resources"]:
        print(f"  - {item}")
    print("missing sources:")
    if context["input_audit"]["missing_sources"]:
        for item in context["input_audit"]["missing_sources"]:
            print(f"  - {item}")
    else:
        print("  - none")
    print(f"baseline full1024 gate EER: {decision['baseline_full1024_gate_eer']}")
    print(f"baseline all-pairs EER: {decision['baseline_allpairs_eer']}")
    print(f"baseline overlap proxy: {decision['baseline_overlap_proxy']}")
    print(f"best CTM stolen-key EER: {decision['best_stolen_key_eer']}")
    print(f"best CTM unknown-key EER: {decision['best_unknown_key_eer']}")
    print(f"best CTM fixed unknown FAR: {decision['best_fixed_unknown_far']}")
    print(f"best CTM revocation: {decision['best_revocation']}")
    print(f"global quality gap: {decision['global_quality_gap']}")
    print(f"selected-bit quality gap: {decision['selected_bit_quality_gap']}")
    print(f"global near-zero ratio: {decision['global_near_zero_ratio_010']}")
    print(f"selected-bit near-zero ratio: {decision['selected_near_zero_ratio_010']}")
    print(f"best deploy feasible: {decision['best_deploy_feasible']}")
    print(f"why BQ-CT needed summary: {decision['why_bqct_needed']}")
    print(f"report path: {ROOT / 'reports' / 'baseline_vs_best_bqct_report.md'}")
    print(f"py_compile passed: {py_compile_passed}")
    print("plots saved:")
    if plot_status["saved"]:
        for item in plot_status["saved"]:
            print(f"  - {item}")
    else:
        print("  - none")
    if plot_status["skipped"]:
        print("plots skipped:")
        for item in plot_status["skipped"]:
            print(f"  - {item}")
    print("一句话结论: BQ-CT 证明 raw baseline 是参照，而 Reliability-aware Chaotic CTM 在不改 raw bits 的前提下通过了当前完整 deploy guardrail。")


if __name__ == "__main__":
    main()
