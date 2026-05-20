from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from compare_global_selected_bits import build_global_selected_rows
from compute_best_ctm_bqct import compute_best_metrics
from compute_raw_baseline_bqct import compute_baseline_metrics
from define_bqct_schema import build_bqct_schema
from load_bqct_sources import ROOT, load_context, parse_bool, parse_float
from summarize_bqct_comparison import build_comparison_rows, build_dimension_summary_rows


def _safe_import_matplotlib():
    try:
        import matplotlib.pyplot as plt

        return plt
    except Exception:
        return None


def _metric_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["metric_name"]): row for row in rows}


def _comparison_dimension_scores(comparison_rows: list[dict[str, Any]], dimension_map: dict[str, list[str]]) -> dict[str, tuple[float, float]]:
    index = {str(row["metric_name"]): row for row in comparison_rows}
    output: dict[str, tuple[float, float]] = {}
    for dimension, metrics in dimension_map.items():
        points: list[tuple[float, float]] = []
        for metric_name in metrics:
            row = index.get(metric_name)
            if row is None:
                continue
            direction = str(row["direction"])
            baseline_value = row["baseline_value"]
            best_value = row["best_ctm_value"]
            baseline_bool = parse_bool(baseline_value)
            best_bool = parse_bool(best_value)
            if baseline_bool is not None or best_bool is not None:
                points.append((1.0 if baseline_bool else 0.0, 1.0 if best_bool else 0.0))
                continue
            base_num = parse_float(baseline_value)
            best_num = parse_float(best_value)
            if math.isnan(base_num) and math.isnan(best_num):
                continue
            if math.isnan(base_num):
                points.append((0.0, 1.0))
                continue
            if math.isnan(best_num):
                points.append((1.0, 0.0))
                continue
            if abs(base_num - best_num) <= 1e-12:
                points.append((0.5, 0.5))
                continue
            if direction in {"lower_better", "required_true"}:
                points.append((1.0, 0.0) if base_num < best_num else (0.0, 1.0))
            elif direction == "higher_better":
                points.append((1.0, 0.0) if base_num > best_num else (0.0, 1.0))
        if not points:
            output[dimension] = (math.nan, math.nan)
        else:
            output[dimension] = (
                float(sum(item[0] for item in points) / len(points)),
                float(sum(item[1] for item in points) / len(points)),
            )
    return output


def _annotate_missing(ax, title: str) -> None:
    ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=14)
    ax.set_title(title)
    ax.set_axis_off()


def write_plots(
    context: dict[str, Any],
    schema_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    best_rows: list[dict[str, Any]],
    global_selected_rows: list[dict[str, Any]],
    dimension_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    plt = _safe_import_matplotlib()
    saved: list[str] = []
    skipped: list[str] = []
    if plt is None:
        return {"saved": saved, "skipped": ["matplotlib_unavailable"]}

    plots_dir = ROOT / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows = build_comparison_rows(schema_rows, baseline_rows, best_rows)

    radar_dimensions = {
        "Authentication": ["full1024_gate_eer", "allpairs_eer", "stolen_key_eer", "genuine_p95", "impostor_p5", "overlap_proxy"],
        "Stability": ["bit_flip_vs_baseline", "high_conf_bit_flip_vs_baseline", "genuine_flip_mean", "selected_bit_flip", "selected_bit_drift"],
        "Confidence": ["near_zero_ratio_010", "abs_z_mean", "selected_bit_near_zero_ratio_010"],
        "Security": ["unknown_key_eer", "fixed_unknown_far"],
        "Revocation": ["revocation"],
        "CTM compatibility": ["selected_bit_quality_gap", "selected_bit_genuine_flip", "selected_bit_impostor_diff", "weighted_hamming_gap"],
    }
    radar_scores = _comparison_dimension_scores(comparison_rows, radar_dimensions)
    labels = list(radar_scores.keys())
    baseline_values = [radar_scores[label][0] for label in labels]
    best_values = [radar_scores[label][1] for label in labels]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = range(len(labels))
    width = 0.36
    ax.bar([value - width / 2 for value in x], baseline_values, width=width, label="Baseline", color="#b56576")
    ax.bar([value + width / 2 for value in x], best_values, width=width, label="Best CTM", color="#355070")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Normalized display score")
    ax.set_title("Baseline vs Best CTM by BQ-CT Dimension")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "baseline_vs_best_radar.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    global_index = {str(row["metric_name"]): row for row in global_selected_rows}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    quality_metrics = ["quality_gap", "genuine_flip_rate", "impostor_diff_rate"]
    labels = ["quality_gap", "genuine_flip", "impostor_diff"]
    global_values = [parse_float(global_index.get(metric, {}).get("global_all_bits_value")) for metric in quality_metrics]
    selected_values = [parse_float(global_index.get(metric, {}).get("selected_bits_value")) for metric in quality_metrics]
    if all(math.isnan(value) for value in global_values + selected_values):
        _annotate_missing(ax, "Global vs Selected Bit Quality")
    else:
        x = range(len(labels))
        width = 0.36
        ax.bar([value - width / 2 for value in x], global_values, width=width, label="Global all bits", color="#adb5bd")
        ax.bar([value + width / 2 for value in x], selected_values, width=width, label="Selected bits", color="#2a9d8f")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_title("Global vs Selected Bit Quality")
        ax.legend()
    fig.tight_layout()
    path = plots_dir / "global_vs_selected_quality.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    global_near = parse_float(global_index.get("near_zero_ratio_010", {}).get("global_all_bits_value"))
    selected_near = parse_float(global_index.get("near_zero_ratio_010", {}).get("selected_bits_value"))
    if math.isnan(global_near) and math.isnan(selected_near):
        _annotate_missing(ax, "Near-Zero Ratio")
    else:
        ax.bar(["Global", "Selected"], [global_near, selected_near], color=["#adb5bd", "#2a9d8f"])
        ax.set_title("Near-Zero Ratio: Global vs Selected")
        ax.set_ylabel("Ratio")
    fig.tight_layout()
    path = plots_dir / "near_zero_global_vs_selected.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    global_entropy = parse_float(global_index.get("bit_entropy", {}).get("global_all_bits_value"))
    selected_entropy = parse_float(global_index.get("bit_entropy", {}).get("selected_bits_value"))
    if math.isnan(global_entropy) and math.isnan(selected_entropy):
        _annotate_missing(ax, "Bit Entropy")
    else:
        ax.bar(["Global", "Selected"], [global_entropy, selected_entropy], color=["#adb5bd", "#e76f51"])
        ax.set_title("Bit Entropy: Global vs Selected")
        ax.set_ylabel("Entropy")
    fig.tight_layout()
    path = plots_dir / "bit_entropy_global_vs_selected.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    fig, ax = plt.subplots(figsize=(10, 5.8))
    dim_labels = [str(row["dimension"]) for row in dimension_rows]
    baseline_scores = [parse_float(row["baseline_score"]) for row in dimension_rows]
    best_scores = [parse_float(row["best_ctm_score"]) for row in dimension_rows]
    x = range(len(dim_labels))
    width = 0.36
    ax.bar([value - width / 2 for value in x], baseline_scores, width=width, label="Baseline", color="#b56576")
    ax.bar([value + width / 2 for value in x], best_scores, width=width, label="Best CTM", color="#355070")
    ax.set_xticks(list(x))
    ax.set_xticklabels(dim_labels, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Summary score")
    ax.set_title("BQ-CT Dimension Summary Score")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "bqct_dimension_bar.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    saved.append(str(path))

    return {"saved": saved, "skipped": skipped}


def main() -> None:
    context = load_context()
    schema_rows = build_bqct_schema()
    baseline_rows = compute_baseline_metrics(context)
    best_rows = compute_best_metrics(context)
    global_selected_rows = build_global_selected_rows(context)
    dimension_rows = build_dimension_summary_rows(context, build_comparison_rows(schema_rows, baseline_rows, best_rows))
    write_plots(context, schema_rows, baseline_rows, best_rows, global_selected_rows, dimension_rows)


if __name__ == "__main__":
    main()
