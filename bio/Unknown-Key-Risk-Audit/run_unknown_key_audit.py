from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from bootstrap_unknown import run_bootstrap_unknown
from collect_unknown_scores import collect_unknown_scores
from collect_unknown_sources import collect_unknown_sources
from plot_unknown_distributions import make_unknown_plots
from summarize_unknown_audit import summarize_unknown_audit
from threshold_audit import run_fixed_threshold_audit
from risky_pair_analysis import run_risky_pair_analysis


def _cleanup_pycache(base_path: Path) -> None:
    for pycache_dir in base_path.rglob("__pycache__"):
        if pycache_dir.is_dir():
            shutil.rmtree(pycache_dir, ignore_errors=True)


def _run_py_compile(base_path: Path) -> bool:
    files = [
        "run_unknown_key_audit.py",
        "collect_unknown_sources.py",
        "collect_unknown_scores.py",
        "threshold_audit.py",
        "bootstrap_unknown.py",
        "risky_pair_analysis.py",
        "plot_unknown_distributions.py",
        "summarize_unknown_audit.py",
        "metric_utils.py",
        "safety_utils.py",
    ]
    result = subprocess.run([sys.executable, "-m", "py_compile", *files], cwd=str(base_path), capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout.strip())
        print(result.stderr.strip())
    return result.returncode == 0


def main() -> int:
    base_path = Path("/root/autodl-tmp/cui/bio/Unknown-Key-Risk-Audit")
    config_path = base_path / "configs" / "unknown_key_audit_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    print(config["mode_line"])

    targets, source_audit = collect_unknown_sources(config, base_path)
    audit_data_map, unknown_summary_rows, quantile_rows, score_records_available = collect_unknown_scores(config, targets, base_path)
    fixed_rows, fixed_threshold_available = run_fixed_threshold_audit(config, targets, audit_data_map, base_path)
    bootstrap_rows, bootstrap_available = run_bootstrap_unknown(config, targets, audit_data_map, fixed_rows, base_path)
    risky_rows = run_risky_pair_analysis(config, targets, audit_data_map, base_path)
    plot_saved_paths, plot_skipped = make_unknown_plots(
        config,
        targets,
        audit_data_map,
        fixed_rows,
        bootstrap_rows,
        unknown_summary_rows,
        base_path,
    )
    audit_summary_rows, family_summary_rows, decision_report, report_path = summarize_unknown_audit(
        config,
        targets,
        audit_data_map,
        source_audit,
        unknown_summary_rows,
        fixed_rows,
        bootstrap_rows,
        risky_rows,
        plot_saved_paths,
        plot_skipped,
        base_path,
    )
    py_compile_passed = _run_py_compile(base_path)
    _cleanup_pycache(base_path)

    postlow_row = next(row for row in audit_summary_rows if row["method_id"] == "postprocess_correction_low_eer_unsafe")
    file_list = sorted(str(path.relative_to(base_path)) for path in base_path.rglob("*") if path.is_file())

    print(f"new_files={file_list}")
    print(f"score_records_available={score_records_available}")
    print(f"fixed_threshold_audit_available={fixed_threshold_available}")
    print(f"bootstrap_available={bootstrap_available}")
    print(f"postlow_unknown_key_eer={postlow_row['unknown_key_eer_observed']}")
    print(f"postlow_fixed_unknown_far={postlow_row['fixed_unknown_far']}")
    print(f"postlow_bootstrap_ci={decision_report['postlow_bootstrap_ci']}")
    print(f"postlow_unknown_risk_status={postlow_row['unknown_risk_status']}")
    print(f"recommend_keep_postlow_as_final_candidate={decision_report['recommend_keep_postlow_as_final_candidate']}")
    print(f"recommend_keep_postlow_as_pareto_informative_point={decision_report['recommend_keep_postlow_as_pareto_informative_point']}")
    print(f"report_path={report_path}")
    print(f"py_compile_passed={py_compile_passed}")
    print("conclusion=PostLow should remain an informative but infeasible diagnostic point rather than a final safe candidate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
