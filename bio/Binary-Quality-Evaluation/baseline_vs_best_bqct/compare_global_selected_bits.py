from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_bqct_sources import ROOT, load_context, parse_float, stringify_csv_value, write_csv_rows


def _relative_improvement(direction: str, global_value: float, selected_value: float) -> float:
    if math.isnan(global_value) or math.isnan(selected_value) or abs(global_value) <= 1e-12:
        return math.nan
    if direction == "lower_better":
        return float((global_value - selected_value) / abs(global_value))
    return float((selected_value - global_value) / abs(global_value))


def _interpret(metric_name: str, direction: str, global_value: float, selected_value: float) -> str:
    if math.isnan(global_value) or math.isnan(selected_value):
        return "selected-bit metric unavailable"
    better = selected_value < global_value if direction == "lower_better" else selected_value > global_value
    if metric_name == "genuine_flip_rate":
        return "selected bits are more stable than the global average" if better else "selected bits are not more stable than the global average on this metric"
    if metric_name == "impostor_diff_rate":
        return "selected bits preserve stronger impostor separation than the global average" if better else "selected bits give up some raw impostor separation to favor other CTM objectives"
    if metric_name == "quality_gap":
        return "reliability-aware selection improves the stability-discriminability tradeoff" if better else "quality gap is not strictly improved; the selector may rely more on weighted matching than on a raw gap increase"
    if metric_name == "near_zero_ratio_010":
        return "selected bits stay farther from the sign boundary than the global average" if better else "selected bits are not farther from the sign boundary on this diagnostic"
    if metric_name == "bit_entropy":
        return "selected bits carry more entropy than the global average" if better else "selected bits are not chosen to maximize entropy; the selector prioritizes reliability instead"
    if metric_name == "balance_deviation":
        return "selected bits are better balanced than the global average" if better else "selected bits are not chosen to minimize balance deviation; the selector prioritizes reliability instead"
    return "selected vs global comparison"


def build_global_selected_rows(context: dict[str, Any]) -> list[dict[str, Any]]:
    selected_quality = context["selected_quality"]
    if not selected_quality["available"]:
        rows: list[dict[str, Any]] = []
        for metric_name, direction in [
            ("genuine_flip_rate", "lower_better"),
            ("impostor_diff_rate", "higher_better"),
            ("quality_gap", "higher_better"),
            ("near_zero_ratio_010", "lower_better"),
            ("bit_entropy", "higher_better"),
            ("balance_deviation", "lower_better"),
        ]:
            rows.append(
                {
                    "metric_name": metric_name,
                    "global_all_bits_value": "unavailable",
                    "selected_bits_value": "unavailable",
                    "difference": "unavailable",
                    "relative_improvement": "unavailable",
                    "direction": direction,
                    "interpretation": "selected-bit quality unavailable",
                }
            )
        return rows

    global_metrics = selected_quality["global_train"]
    selected_metrics = selected_quality["selected_train"]
    mapping = [
        ("genuine_flip_rate", "genuine_flip_rate", "lower_better"),
        ("impostor_diff_rate", "impostor_diff_rate", "higher_better"),
        ("quality_gap", "quality_gap", "higher_better"),
        ("near_zero_ratio_010", "near_zero_ratio_010", "lower_better"),
        ("bit_entropy", "bit_entropy", "higher_better"),
        ("balance_deviation", "balance_deviation", "lower_better"),
    ]
    rows = []
    for metric_name, key, direction in mapping:
        global_value = parse_float(global_metrics.get(key))
        selected_value = parse_float(selected_metrics.get(key))
        rows.append(
            {
                "metric_name": metric_name,
                "global_all_bits_value": stringify_csv_value(global_value),
                "selected_bits_value": stringify_csv_value(selected_value),
                "difference": stringify_csv_value(selected_value - global_value if not (math.isnan(global_value) or math.isnan(selected_value)) else math.nan),
                "relative_improvement": stringify_csv_value(_relative_improvement(direction, global_value, selected_value)),
                "direction": direction,
                "interpretation": _interpret(metric_name, direction, global_value, selected_value),
            }
        )
    return rows


def write_global_selected_rows(context: dict[str, Any], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_global_selected_rows(context)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "global_vs_selected_bit_quality.csv"
    fieldnames = [
        "metric_name",
        "global_all_bits_value",
        "selected_bits_value",
        "difference",
        "relative_improvement",
        "direction",
        "interpretation",
    ]
    write_csv_rows(out_path, rows, fieldnames)
    return rows


def main() -> None:
    context = load_context()
    write_global_selected_rows(context)


if __name__ == "__main__":
    main()
