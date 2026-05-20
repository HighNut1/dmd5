from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path("/root/autodl-tmp/cui")
PAPER_RESULTS_ROOT = PROJECT_ROOT / "bio/CTM-chaotic/Paper-Results"
FINAL_D4_ROOT = PROJECT_ROOT / "bio/CTM-chaotic/Final-D4-Freeze"
OUTPUT_ROOT = PROJECT_ROOT / "bio/CTM-chaotic/Paper-Writing"

MODE_LINE = (
    "CTM-CHAOTIC-PAPER-WRITING-PREP MODE: prepare report, figures, "
    "consistency checks, and PPT outline from frozen Paper-Results; no "
    "experiments; no old-directory writes."
)

CORE_INPUT_FILES = {
    "paper_results_summary_json": PAPER_RESULTS_ROOT / "results/paper_results_summary.json",
    "result_source_audit_csv": PAPER_RESULTS_ROOT / "results/result_source_audit.csv",
    "result_source_audit_json": PAPER_RESULTS_ROOT / "results/result_source_audit.json",
    "main_results_csv": PAPER_RESULTS_ROOT / "tables/main_results.csv",
    "method_evolution_csv": PAPER_RESULTS_ROOT / "tables/method_evolution.csv",
    "security_metrics_csv": PAPER_RESULTS_ROOT / "tables/security_metrics.csv",
    "stability_prefix_results_csv": PAPER_RESULTS_ROOT / "tables/stability_prefix_results.csv",
    "kcnct_retest_ablation_csv": PAPER_RESULTS_ROOT / "tables/kcnct_retest_ablation.csv",
    "chaos_selector_ablation_csv": PAPER_RESULTS_ROOT / "tables/chaos_selector_ablation.csv",
    "reliability_ablation_csv": PAPER_RESULTS_ROOT / "tables/reliability_ablation.csv",
    "rankfusion_fix_ablation_csv": PAPER_RESULTS_ROOT / "tables/rankfusion_fix_ablation.csv",
    "binarization_ablation_csv": PAPER_RESULTS_ROOT / "tables/binarization_ablation.csv",
    "final_d4_freeze_summary_csv": PAPER_RESULTS_ROOT / "tables/final_d4_freeze_summary.csv",
    "table_main_results_tex": PAPER_RESULTS_ROOT / "latex/table_main_results.tex",
    "table_method_evolution_tex": PAPER_RESULTS_ROOT / "latex/table_method_evolution.tex",
    "table_security_metrics_tex": PAPER_RESULTS_ROOT / "latex/table_security_metrics.tex",
    "table_binarization_ablation_tex": PAPER_RESULTS_ROOT / "latex/table_binarization_ablation.tex",
    "table_stability_prefix_tex": PAPER_RESULTS_ROOT / "latex/table_stability_prefix.tex",
    "table_ablation_summary_tex": PAPER_RESULTS_ROOT / "latex/table_ablation_summary.tex",
    "plot_main_stolen_eer_bar_csv": PAPER_RESULTS_ROOT / "plots_data/plot_main_stolen_eer_bar.csv",
    "plot_security_metrics_csv": PAPER_RESULTS_ROOT / "plots_data/plot_security_metrics.csv",
    "plot_method_evolution_csv": PAPER_RESULTS_ROOT / "plots_data/plot_method_evolution.csv",
    "plot_prefix_stability_csv": PAPER_RESULTS_ROOT / "plots_data/plot_prefix_stability.csv",
    "plot_large_seed_stability_csv": PAPER_RESULTS_ROOT / "plots_data/plot_large_seed_stability.csv",
    "plot_binarization_ablation_csv": PAPER_RESULTS_ROOT / "plots_data/plot_binarization_ablation.csv",
    "plot_rankfusion_fix_csv": PAPER_RESULTS_ROOT / "plots_data/plot_rankfusion_fix.csv",
    "plot_kcnct_retest_csv": PAPER_RESULTS_ROOT / "plots_data/plot_kcnct_retest.csv",
    "paper_results_report_md": PAPER_RESULTS_ROOT / "paper_results_report.md",
    "readme_paper_results_md": PAPER_RESULTS_ROOT / "README_Paper_Results.md",
    "final_d4_config_json": FINAL_D4_ROOT / "final_d4_config.json",
    "final_d4_results_json": FINAL_D4_ROOT / "final_d4_results.json",
    "frozen_d4_summary_json": FINAL_D4_ROOT / "frozen_d4_summary_for_paper.json",
    "final_d4_reproduction_report_json": FINAL_D4_ROOT / "final_d4_reproduction_report.json",
    "readme_final_d4_md": FINAL_D4_ROOT / "README_Final_D4.md",
}

TABLE_COPY_KEYS = [
    "main_results_csv",
    "method_evolution_csv",
    "security_metrics_csv",
    "stability_prefix_results_csv",
    "kcnct_retest_ablation_csv",
    "chaos_selector_ablation_csv",
    "reliability_ablation_csv",
    "rankfusion_fix_ablation_csv",
    "binarization_ablation_csv",
    "final_d4_freeze_summary_csv",
]

LATEX_COPY_KEYS = [
    "table_main_results_tex",
    "table_method_evolution_tex",
    "table_security_metrics_tex",
    "table_binarization_ablation_tex",
    "table_stability_prefix_tex",
    "table_ablation_summary_tex",
]

PLOT_KEYS = [
    "plot_main_stolen_eer_bar_csv",
    "plot_security_metrics_csv",
    "plot_method_evolution_csv",
    "plot_prefix_stability_csv",
    "plot_large_seed_stability_csv",
    "plot_binarization_ablation_csv",
    "plot_rankfusion_fix_csv",
    "plot_kcnct_retest_csv",
]

FINAL_D4_REFERENCE = {
    "method_name": "Ours / Final D4",
    "candidate_name": "D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100",
    "short_name": "D4_hard_binary_CTM_final",
    "aliases": [
        "Ours / Final D4",
        "Final D4",
        "D4_hard_binary_CTM_final",
    ],
    "parameters": {
        "w_conf": 0.3,
        "w_stab": 0.7,
        "eta": 0.04,
        "G": 768,
        "map_type": "chebyshev",
        "order": 6,
        "burn_in": 100,
        "fix_mode": "stable_fixed_rank",
        "binarization": "hard_sign",
        "distance": "confidence_weighted_hamming",
        "confidence_power": 2.0,
        "normalize_method": "rank_percentile",
    },
    "metrics": {
        "full1024_eer": 0.07816091954022988,
        "large_30_stolen_key_eer": 0.07294471811713191,
        "large_50_stolen_key_eer": 0.07290311986863711,
        "large_100_stolen_key_eer": 0.07289326765188835,
        "unknown_key_eer": 0.0,
        "revocation_unlinkability": 0.4090328508615494,
        "prefix_mean_large100": 0.07300656814449918,
        "prefix_alt1_large100": 0.07314121510673235,
        "prefix_alt2_large100": 0.07299671592775041,
        "prefix_alt3_large100": 0.07299507389162561,
    },
    "percent_views": {
        "full1024_eer_percent": 7.82,
        "large_100_stolen_key_eer_percent": 7.29,
        "unknown_key_eer_percent": 0.00,
    },
    "method_evolution_deltas": {
        "delta_vs_random": -0.006458128078817724,
        "delta_vs_a_best": -0.0051740558292282385,
        "delta_vs_train_confidence_mean": -0.003059113300492605,
        "delta_vs_r7": -0.0010903119868637123,
    },
    "fixed_conclusions": [
        "Final D4 is the current final scheme.",
        "Hard-binary CTM is kept.",
        "KC-NCT is not kept as the main scheme.",
        "Test-global reliability is not used.",
        "Hidden bit-index tie-break is not used.",
        "Continuous and soft-binary templates are not kept as the final protected-template scheme.",
    ],
}


def ensure_output_dirs(output_root: Path = OUTPUT_ROOT) -> None:
    for rel in [
        "",
        "scripts",
        "figures_for_paper",
        "tables_for_paper",
        "latex_snippets",
        "results",
    ]:
        (output_root / rel).mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def copy_files(keys: list[str], destination: Path) -> list[str]:
    copied: list[str] = []
    destination.mkdir(parents=True, exist_ok=True)
    for key in keys:
        source = CORE_INPUT_FILES[key]
        target = destination / source.name
        shutil.copy2(source, target)
        copied.append(str(target))
    return copied


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (float, int)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text or text.upper() == "NA":
        return None
    if text.endswith("%"):
        try:
            return float(text[:-1]) / 100.0
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def percent_from_decimal(value: float, digits: int = 2) -> float:
    return round(value * 100.0, digits)


def percent_string_from_decimal(value: float, digits: int = 2) -> str:
    return f"{value * 100.0:.{digits}f}%"


def decimal_string(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def relative_improvement(old_value: float, new_value: float) -> float:
    if old_value == 0:
        return 0.0
    return (old_value - new_value) / old_value


def list_output_files(output_root: Path = OUTPUT_ROOT) -> list[str]:
    return sorted(
        str(path)
        for path in output_root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
