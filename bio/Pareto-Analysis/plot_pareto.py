from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from metric_schema import PARETO_PLOTS


METHOD_MARKERS = {
    "Raw baseline": "o",
    "CTM baseline": "s",
    "Reliability-aware CTM": "^",
    "Reliability-aware chaotic CTM": "D",
    "Trainable protected transform": "P",
    "Embedding post-processing": "X",
    "Threshold optimization": "v",
    "RawBinary refinement": "h",
}

FOCUS_METHOD_IDS = {
    "auth_vs_unknown": {
        "main_reliability_chaotic_ctm",
        "postprocess_correction_low_eer_unsafe",
        "random_ctm",
        "freezebn_shortstep_best",
        "light_rank_imp_tail_point",
    },
    "auth_vs_revocation": {
        "main_reliability_chaotic_ctm",
        "trainable_protected_template_module",
        "postprocess_correction_low_eer_unsafe",
        "postprocess_correction_safe_refine",
    },
    "overlap_vs_ctm": {
        "raw_full1024_baseline",
        "freezebn_shortstep_best",
        "light_rank_imp_tail_point",
    },
    "bitflip_vs_unknown": {
        "postprocess_correction_low_eer_unsafe",
        "postprocess_correction_safe_refine",
        "freezebn_shortstep_best",
        "light_rank_imp_tail_point",
    },
    "bitflip_vs_ctm": {
        "freezebn_shortstep_best",
        "light_rank_tail_point",
        "light_rank_imp_tail_point",
        "selected_bit_preserve_recomputed_point",
    },
}


def _plot_thresholds(ax: Any, plot_cfg: dict[str, Any]) -> None:
    threshold = plot_cfg.get("threshold_line")
    secondary = plot_cfg.get("secondary_line")
    if threshold:
        if threshold["axis"] == "y":
            ax.axhline(threshold["value"], color="gray", linestyle="--", linewidth=1.0)
        else:
            ax.axvline(threshold["value"], color="gray", linestyle="--", linewidth=1.0)
    if secondary:
        if secondary["axis"] == "y":
            ax.axhline(secondary["value"], color="silver", linestyle=":", linewidth=1.0)
        else:
            ax.axvline(secondary["value"], color="silver", linestyle=":", linewidth=1.0)


def _valid_rows(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in table if not row.get("skipped_due_to_missing_metric")]


def _plot_single(ax: Any, plot_name: str, table: list[dict[str, Any]]) -> None:
    plot_cfg = PARETO_PLOTS[plot_name]
    x_metric, y_metric = plot_cfg["metrics"]
    rows = _valid_rows(table)
    frontier = [row for row in rows if row.get("is_pareto_frontier")]

    for row in rows:
        marker = METHOD_MARKERS.get(row["method_family"], "o")
        color = "black" if row.get("safe_region_passed") else "dimgray"
        alpha = 0.9 if row.get("is_pareto_frontier") else 0.35
        size = 70 if row["method_id"] in FOCUS_METHOD_IDS.get(plot_name, set()) else 45
        ax.scatter(row[x_metric], row[y_metric], marker=marker, color=color, alpha=alpha, s=size)
        ax.text(
            row[x_metric],
            row[y_metric],
            row["short_label"],
            fontsize=8,
            alpha=0.95 if row["method_id"] in FOCUS_METHOD_IDS.get(plot_name, set()) else 0.7,
        )

    frontier = sorted(frontier, key=lambda row: row[x_metric])
    if frontier:
        ax.plot(
            [row[x_metric] for row in frontier],
            [row[y_metric] for row in frontier],
            color="black",
            linewidth=1.2,
            alpha=0.85,
        )

    _plot_thresholds(ax, plot_cfg)
    ax.set_title(plot_cfg["title"])
    ax.set_xlabel(plot_cfg["x_label"])
    ax.set_ylabel(plot_cfg["y_label"])
    ax.grid(True, alpha=0.2)


def plot_all(
    pareto_tables: dict[str, list[dict[str, Any]]],
    plots_dir: Path,
) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - fallback path
        return {
            "matplotlib_available": False,
            "plots_saved": [],
            "skipped_reason": str(exc),
        }

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    for plot_name in [
        "auth_vs_unknown",
        "auth_vs_revocation",
        "overlap_vs_ctm",
        "bitflip_vs_unknown",
        "bitflip_vs_ctm",
    ]:
        fig, ax = plt.subplots(figsize=(8, 6))
        _plot_single(ax, plot_name, pareto_tables[plot_name])
        fig.tight_layout()
        output_path = plots_dir / f"{plot_name}.png"
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        saved_paths.append(str(output_path))

    overview_path = plots_dir / "combined_pareto_overview.png"
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    overview_names = [
        "auth_vs_unknown",
        "auth_vs_revocation",
        "overlap_vs_ctm",
        "bitflip_vs_ctm",
    ]
    for ax, plot_name in zip(axes.flat, overview_names):
        _plot_single(ax, plot_name, pareto_tables[plot_name])
    fig.tight_layout()
    fig.savefig(overview_path, dpi=180)
    plt.close(fig)
    saved_paths.append(str(overview_path))

    return {
        "matplotlib_available": True,
        "plots_saved": saved_paths,
        "skipped_reason": "",
    }
