from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import MethodAuditData, MethodTarget, is_finite


def _method_color(index: int) -> str:
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd"]
    return palette[index % len(palette)]


def _method_label(method_id: str) -> str:
    mapping = {
        "main_reliability_chaotic_ctm": "main",
        "postprocess_correction_low_eer_unsafe": "postlow",
        "postprocess_correction_safe_refine": "postsafe",
        "freezebn_shortstep_best": "freezebn",
        "light_rank_imp_tail_point": "rank+imp",
    }
    return mapping.get(method_id, method_id)


def make_unknown_plots(
    config: dict[str, Any],
    targets: list[MethodTarget],
    audit_data_map: dict[str, MethodAuditData],
    fixed_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    base_dir: str | Path,
) -> tuple[list[str], list[str]]:
    plot_dir = Path(base_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    skipped: list[str] = []
    saved: list[str] = []
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return saved, ["matplotlib_unavailable"]

    fixed_map = {row["method_id"]: row for row in fixed_rows}
    summary_map = {row["method_id"]: row for row in summary_rows}
    bootstrap_map: dict[tuple[str, str], dict[str, Any]] = {}
    for row in bootstrap_rows:
        bootstrap_map[(row["method_id"], row["metric"])] = row

    available_methods = [
        method for method in targets
        if audit_data_map[method.method_id].source_mode != "summary_only"
        and audit_data_map[method.method_id].unknown_impostor_scores is not None
    ]
    if not available_methods:
        return saved, ["score_records_unavailable"]

    bins = np.linspace(0.0, 0.45, 60)

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(available_methods):
        data = audit_data_map[method.method_id].unknown_impostor_scores
        ax.hist(
            data,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=_method_color(index),
            label=_method_label(method.method_id),
        )
    ax.set_title("Unknown-key impostor score distribution")
    ax.set_xlabel("confidence-weighted Hamming distance")
    ax.set_ylabel("density")
    ax.legend(frameon=False)
    out_path = plot_dir / "unknown_score_distribution.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    saved.append(str(out_path))

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(available_methods):
        data = np.sort(np.asarray(audit_data_map[method.method_id].unknown_impostor_scores, dtype=np.float64))
        if data.size == 0:
            continue
        y = np.arange(1, data.size + 1, dtype=np.float64) / float(data.size)
        ax.plot(data, y, color=_method_color(index), linewidth=1.6, label=_method_label(method.method_id))
    ax.set_title("Unknown-key impostor score ECDF")
    ax.set_xlabel("confidence-weighted Hamming distance")
    ax.set_ylabel("ECDF")
    ax.set_xlim(0.0, 0.25)
    ax.legend(frameon=False)
    out_path = plot_dir / "unknown_score_ecdf.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    saved.append(str(out_path))

    fig, ax = plt.subplots(figsize=(10, 6))
    labels: list[str] = []
    data_series: list[np.ndarray] = []
    for method in available_methods:
        tau = float(fixed_map.get(method.method_id, {}).get("tau_deploy", math.nan))
        scores = audit_data_map[method.method_id].unknown_impostor_scores
        if not (is_finite(tau) and scores is not None and len(scores)):
            continue
        labels.append(_method_label(method.method_id))
        data_series.append(np.asarray(scores, dtype=np.float64) - tau)
    if data_series:
        ax.boxplot(data_series, labels=labels, showfliers=False)
        ax.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.2)
        ax.set_ylabel("score - tau_deploy")
        ax.set_title("Unknown threshold margin")
        out_path = plot_dir / "unknown_threshold_margin.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        saved.append(str(out_path))
    else:
        skipped.append("unknown_threshold_margin.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    method_positions = np.arange(len(targets), dtype=np.float64)
    for metric_name, marker, dx in [("unknown_key_eer", "o", -0.1), ("fixed_unknown_far", "s", 0.1)]:
        xs = []
        ys = []
        yerr_low = []
        yerr_high = []
        for pos, method in zip(method_positions, targets):
            row = bootstrap_map.get((method.method_id, metric_name))
            if not row or not is_finite(row.get("median")):
                continue
            xs.append(pos + dx)
            median = float(row["median"])
            ys.append(median)
            yerr_low.append(median - float(row["ci_low_025"]))
            yerr_high.append(float(row["ci_high_975"]) - median)
        if xs:
            ax.errorbar(xs, ys, yerr=[yerr_low, yerr_high], fmt=marker, capsize=3, linewidth=1.2, label=metric_name)
    ax.axhline(float(config.get("unknown_guardrail", 0.001)), color="#d62728", linestyle="--", linewidth=1.1)
    ax.set_xticks(method_positions)
    ax.set_xticklabels([_method_label(method.method_id) for method in targets], rotation=20)
    ax.set_ylabel("rate")
    ax.set_title("Bootstrap 95% CI")
    ax.legend(frameon=False)
    out_path = plot_dir / "unknown_bootstrap_ci.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    saved.append(str(out_path))

    fig, ax = plt.subplots(figsize=(10, 6))
    for index, method in enumerate(targets):
        summary = summary_map.get(method.method_id, {})
        fixed = fixed_map.get(method.method_id, {})
        x = float(method.metrics.get("stolen_key_eer", math.nan))
        y = float(fixed.get("fixed_unknown_far", math.nan))
        ylabel = "fixed unknown FAR"
        if not is_finite(y):
            y = float(summary.get("unknown_key_eer_observed", math.nan))
            ylabel = "unknown-key EER"
        if not (is_finite(x) and is_finite(y)):
            continue
        ax.scatter(x, y, color=_method_color(index), s=42)
        ax.text(x + 0.00008, y, _method_label(method.method_id), fontsize=8)
    ax.axhline(float(config.get("unknown_guardrail", 0.001)), color="#d62728", linestyle="--", linewidth=1.1)
    ax.set_xlabel("stolen-key EER")
    ax.set_ylabel(ylabel)
    ax.set_title("Method comparison")
    out_path = plot_dir / "unknown_method_comparison.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    saved.append(str(out_path))

    return saved, skipped
