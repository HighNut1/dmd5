from __future__ import annotations

from pathlib import Path
from typing import Any

from result_validation_utils import percent, write_csv


def build_plot_data(table_payload: dict[str, Any], plots_dir: Path) -> dict[str, str]:
    tables = table_payload["tables"]
    written: dict[str, str] = {}

    def write(name: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
        path = plots_dir / name
        write_csv(path, rows, fieldnames)
        written[name] = str(path)

    main_rows = []
    for row in tables["main_results"]["rows"]:
        if row["stolen_key_EER"] is None:
            continue
        main_rows.append(
            {
                "method_name": row["method_name"],
                "stolen_key_EER_percent": percent(row["stolen_key_EER"]),
                "category": row["category"],
                "deploy_allowed": row["deploy_allowed"],
            }
        )
    write("plot_main_stolen_eer_bar.csv", main_rows, ["method_name", "stolen_key_EER_percent", "category", "deploy_allowed"])

    security_rows = [
        {
            "method_name": row["method_name"],
            "unknown_key_EER_percent": percent(row["unknown_key_EER"]),
            "revocation": row["revocation"],
            "stolen_key_EER_percent": percent(row["stolen_key_EER"]),
        }
        for row in tables["security_metrics"]["rows"]
    ]
    write("plot_security_metrics.csv", security_rows, ["method_name", "unknown_key_EER_percent", "revocation", "stolen_key_EER_percent"])

    evolution_rows = [
        {
            "stage_order": row["stage_order"],
            "method_name": row["method_name"],
            "stolen_key_EER_percent": percent(row["stolen_key_EER"]),
            "delta_vs_random_percent": percent(row["delta_vs_random"]),
        }
        for row in tables["method_evolution"]["rows"]
    ]
    write("plot_method_evolution.csv", evolution_rows, ["stage_order", "method_name", "stolen_key_EER_percent", "delta_vs_random_percent"])

    prefix_rows = [
        {
            "method_name": row["method_name"],
            "seed_prefix": row["seed_prefix"],
            "large_100_percent": percent(row["large_100"]),
        }
        for row in tables["stability_prefix_results"]["rows"]
    ]
    write("plot_prefix_stability.csv", prefix_rows, ["method_name", "seed_prefix", "large_100_percent"])

    stability_rows = []
    for row in tables["stability_prefix_results"]["rows"]:
        if row["seed_prefix"] != "stability":
            continue
        stability_rows.append(
            {
                "method_name": row["method_name"],
                "large_30_percent": percent(row["large_30"]),
                "large_50_percent": percent(row["large_50"]),
                "large_100_percent": percent(row["large_100"]),
            }
        )
    write("plot_large_seed_stability.csv", stability_rows, ["method_name", "large_30_percent", "large_50_percent", "large_100_percent"])

    bin_rows = [
        {
            "method_name": row["method"],
            "template_type": row["template_type"],
            "EER_percent": percent(row["EER_or_stolen_EER"]),
            "unknown_key_EER_percent": percent(row["unknown_key_EER"]),
            "revocation": row["revocation"],
        }
        for row in tables["binarization_ablation"]["rows"]
    ]
    write("plot_binarization_ablation.csv", bin_rows, ["method_name", "template_type", "EER_percent", "unknown_key_EER_percent", "revocation"])

    rank_rows = [
        {
            "method_name": row["method"],
            "uses_bit_index_tie_break": row["uses_bit_index_tie_break"],
            "stolen_key_EER_percent": percent(row["stolen_key_EER"]),
            "selected_low_ratio": row["selected_low_ratio"],
            "selected_high_ratio": row["selected_high_ratio"],
        }
        for row in tables["rankfusion_fix_ablation"]["rows"]
    ]
    write("plot_rankfusion_fix.csv", rank_rows, ["method_name", "uses_bit_index_tie_break", "stolen_key_EER_percent", "selected_low_ratio", "selected_high_ratio"])

    kcnct_rows = [
        {
            "method_name": row["method"],
            "full1024_EER_percent": percent(row["full1024_EER"]),
            "stolen_key_EER_percent": percent(row["stolen_key_EER"]),
            "revocation": row["revocation"],
        }
        for row in tables["kcnct_retest_ablation"]["rows"]
    ]
    write("plot_kcnct_retest.csv", kcnct_rows, ["method_name", "full1024_EER_percent", "stolen_key_EER_percent", "revocation"])

    return written

