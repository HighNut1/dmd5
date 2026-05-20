from __future__ import annotations

from pathlib import Path
from typing import Any


KEY_LABELS = {
    "main_reliability_chaotic_ctm": "MainCTM",
    "postprocess_correction_low_eer_unsafe": "PostLow",
    "postprocess_correction_safe_refine": "PostSafe",
    "freezebn_shortstep_best": "FreezeBN",
    "light_rank_imp_tail_point": "Rank+Imp",
    "trainable_protected_template_module": "Trainable",
    "random_ctm": "RandCTM",
    "raw_full1024_baseline": "Raw1024",
}

LABEL_OFFSETS = {
    "auth_vs_unknown_v1_1": {
        "main_reliability_chaotic_ctm": (8, 10),
        "postprocess_correction_low_eer_unsafe": (-6, -18),
        "postprocess_correction_safe_refine": (8, -14),
        "freezebn_shortstep_best": (8, 10),
        "light_rank_imp_tail_point": (8, -12),
        "trainable_protected_template_module": (-22, 8),
        "random_ctm": (8, -10),
        "raw_full1024_baseline": (8, 8),
    },
    "auth_vs_unknown_feasible_v1_1": {
        "main_reliability_chaotic_ctm": (8, 10),
        "postprocess_correction_safe_refine": (8, -14),
        "freezebn_shortstep_best": (8, 10),
        "light_rank_imp_tail_point": (8, -12),
        "raw_full1024_baseline": (8, 8),
    },
    "auth_vs_revocation_feasible_v1_1": {
        "main_reliability_chaotic_ctm": (8, -12),
        "postprocess_correction_safe_refine": (8, 8),
        "freezebn_shortstep_best": (8, -10),
        "light_rank_imp_tail_point": (8, 10),
        "trainable_protected_template_module": (8, 8),
    },
    "overlap_vs_ctm_feasible_v1_1": {
        "main_reliability_chaotic_ctm": (8, -12),
        "freezebn_shortstep_best": (8, 10),
        "light_rank_imp_tail_point": (8, -10),
        "raw_full1024_baseline": (8, 8),
    },
    "bitflip_vs_ctm_v1_1": {
        "main_reliability_chaotic_ctm": (8, -14),
        "postprocess_correction_low_eer_unsafe": (-36, -12),
        "freezebn_shortstep_best": (8, 8),
        "light_rank_imp_tail_point": (8, -12),
    },
}


def _style_for_row(row: dict[str, Any]) -> dict[str, Any]:
    if row["method_id"] == "raw_full1024_baseline":
        return {"marker": "s", "color": "#404040", "facecolors": "none", "linewidths": 1.1, "size": 72}
    if row["method_family"] == "Trainable protected transform":
        return {"marker": "^", "color": "#336699", "facecolors": "#336699", "linewidths": 0.8, "size": 76}
    if row["method_family"] == "RawBinary refinement":
        return {"marker": "D", "color": "#2f6f5e", "facecolors": "#2f6f5e", "linewidths": 0.8, "size": 72}
    if row["pareto_role"] == "informative_but_infeasible":
        return {"marker": "X", "color": "#b24a3a", "facecolors": "#b24a3a", "linewidths": 0.8, "size": 84}
    if row.get("safe_feasible", False):
        return {"marker": "o", "color": "#1f1f1f", "facecolors": "#1f1f1f", "linewidths": 0.8, "size": 62}
    return {"marker": "o", "color": "#9a9a9a", "facecolors": "#9a9a9a", "linewidths": 0.6, "size": 48}


def _valid_rows(rows: list[dict[str, Any]], x_metric: str, y_metric: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row.get(x_metric) == row.get(x_metric) and row.get(y_metric) == row.get(y_metric)
    ]


def _annotate_keys(ax: Any, rows: list[dict[str, Any]], plot_name: str, x_metric: str, y_metric: str) -> None:
    offset_map = LABEL_OFFSETS.get(plot_name, {})
    for row in rows:
        if row["method_id"] not in KEY_LABELS:
            continue
        dx, dy = offset_map.get(row["method_id"], (8, 8))
        ax.annotate(
            KEY_LABELS[row["method_id"]],
            xy=(row[x_metric], row[y_metric]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color="#1f1f1f",
        )


def _scatter_rows(ax: Any, rows: list[dict[str, Any]], x_metric: str, y_metric: str) -> None:
    for row in rows:
        style = _style_for_row(row)
        ax.scatter(
            row[x_metric],
            row[y_metric],
            marker=style["marker"],
            s=style["size"],
            c=style["facecolors"],
            edgecolors=style["color"],
            linewidths=style["linewidths"],
            alpha=0.92,
            zorder=3,
        )


def _frontier_rows(table: list[dict[str, Any]], x_metric: str, y_metric: str) -> list[dict[str, Any]]:
    return sorted(
        [
            row
            for row in table
            if row.get("is_pareto_frontier")
            and row.get(x_metric) == row.get(x_metric)
            and row.get(y_metric) == row.get(y_metric)
        ],
        key=lambda item: item[x_metric],
    )


def _base_axes(ax: Any, title: str, x_label: str, y_label: str) -> None:
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.margins(0.08)


def _plot_auth_vs_unknown(ax: Any, rows: list[dict[str, Any]]) -> None:
    x_metric = "stolen_key_eer"
    y_metric = "unknown_key_eer"
    valid_rows = _valid_rows(rows, x_metric, y_metric)
    _scatter_rows(ax, valid_rows, x_metric, y_metric)
    _annotate_keys(ax, valid_rows, "auth_vs_unknown_v1_1", x_metric, y_metric)
    ax.axhline(0.001, color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    postlow = next((row for row in valid_rows if row["method_id"] == "postprocess_correction_low_eer_unsafe"), None)
    if postlow:
        ax.annotate(
            "low EER, unknown CI > guardrail, fixed FAR=0",
            xy=(postlow[x_metric], postlow[y_metric]),
            xytext=(16, 18),
            textcoords="offset points",
            fontsize=8.5,
            color="#7a2f25",
            arrowprops={"arrowstyle": "-", "color": "#7a2f25", "linewidth": 0.8},
        )
    _base_axes(ax, "Authentication vs Unknown-key", "Stolen-key EER", "Unknown-key EER")


def _plot_auth_vs_unknown_feasible(ax: Any, rows: list[dict[str, Any]], table: list[dict[str, Any]]) -> None:
    x_metric = "stolen_key_eer"
    y_metric = "unknown_key_eer"
    valid_rows = _valid_rows(rows, x_metric, y_metric)
    _scatter_rows(ax, valid_rows, x_metric, y_metric)
    _annotate_keys(ax, valid_rows, "auth_vs_unknown_feasible_v1_1", x_metric, y_metric)
    frontier = _frontier_rows(table, x_metric, y_metric)
    if frontier:
        ax.plot(
            [row[x_metric] for row in frontier],
            [row[y_metric] for row in frontier],
            color="#1f1f1f",
            linewidth=1.2,
            zorder=2,
        )
    ax.axhline(0.001, color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    _base_axes(
        ax,
        "Authentication vs Unknown-key (Feasible frontier only)",
        "Stolen-key EER",
        "Unknown-key EER",
    )


def _plot_auth_vs_revocation(ax: Any, rows: list[dict[str, Any]]) -> None:
    x_metric = "stolen_key_eer"
    y_metric = "revocation"
    valid_rows = _valid_rows(rows, x_metric, y_metric)
    _scatter_rows(ax, valid_rows, x_metric, y_metric)
    _annotate_keys(ax, valid_rows, "auth_vs_revocation_feasible_v1_1", x_metric, y_metric)
    ax.axhline(0.396, color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    _base_axes(ax, "Authentication vs Revocation", "Stolen-key EER", "Revocation")


def _plot_overlap_vs_ctm(ax: Any, rows: list[dict[str, Any]]) -> None:
    x_metric = "overlap_proxy"
    y_metric = "stolen_key_eer"
    valid_rows = _valid_rows(rows, x_metric, y_metric)
    _scatter_rows(ax, valid_rows, x_metric, y_metric)
    _annotate_keys(ax, valid_rows, "overlap_vs_ctm_feasible_v1_1", x_metric, y_metric)
    _base_axes(ax, "Overlap vs CTM Stolen-key EER", "Overlap proxy", "Stolen-key EER")


def _plot_bitflip_vs_ctm(ax: Any, rows: list[dict[str, Any]]) -> None:
    x_metric = "bit_flip_vs_R0"
    y_metric = "stolen_key_eer"
    valid_rows = _valid_rows(rows, x_metric, y_metric)
    _scatter_rows(ax, valid_rows, x_metric, y_metric)
    _annotate_keys(ax, valid_rows, "bitflip_vs_ctm_v1_1", x_metric, y_metric)
    ax.axvline(0.015, color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    _base_axes(ax, "Bit Stability vs CTM Stolen-key EER", "Bit flip vs R0", "Stolen-key EER")


def _save_figure(fig: Any, output_path: Path) -> str:
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    return str(output_path)


def plot_all_v1_1(
    rows: list[dict[str, Any]],
    pareto_tables: dict[str, list[dict[str, Any]]],
    plots_dir: Path,
) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        return {
            "matplotlib_available": False,
            "plots_saved": [],
            "plots_skipped": [
                "auth_vs_unknown_v1_1.png",
                "auth_vs_unknown_feasible_v1_1.png",
                "auth_vs_revocation_feasible_v1_1.png",
                "overlap_vs_ctm_feasible_v1_1.png",
                "bitflip_vs_ctm_v1_1.png",
                "pareto_clean_overview_v1_1.png",
            ],
            "skipped_reason": str(exc),
        }

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    skipped: list[str] = []

    plot_builders = [
        ("auth_vs_unknown_v1_1.png", lambda ax: _plot_auth_vs_unknown(ax, rows)),
        (
            "auth_vs_unknown_feasible_v1_1.png",
            lambda ax: _plot_auth_vs_unknown_feasible(
                ax,
                [row for row in rows if row.get("safe_feasible", False)],
                pareto_tables.get("auth_vs_unknown_feasible_v1_1", []),
            ),
        ),
        (
            "auth_vs_revocation_feasible_v1_1.png",
            lambda ax: _plot_auth_vs_revocation(ax, [row for row in rows if row.get("safe_feasible", False)]),
        ),
        (
            "overlap_vs_ctm_feasible_v1_1.png",
            lambda ax: _plot_overlap_vs_ctm(ax, [row for row in rows if row.get("safe_feasible", False)]),
        ),
        ("bitflip_vs_ctm_v1_1.png", lambda ax: _plot_bitflip_vs_ctm(ax, rows)),
    ]

    for file_name, builder in plot_builders:
        try:
            fig, ax = plt.subplots(figsize=(8.2, 6.0))
            builder(ax)
            saved_paths.append(_save_figure(fig, plots_dir / file_name))
            plt.close(fig)
        except Exception:  # pragma: no cover
            skipped.append(file_name)
            try:
                plt.close(fig)
            except Exception:
                pass

    try:
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 10.0))
        _plot_auth_vs_unknown(axes[0, 0], rows)
        _plot_auth_vs_unknown_feasible(
            axes[0, 1],
            [row for row in rows if row.get("safe_feasible", False)],
            pareto_tables.get("auth_vs_unknown_feasible_v1_1", []),
        )
        _plot_overlap_vs_ctm(axes[1, 0], [row for row in rows if row.get("safe_feasible", False)])
        _plot_bitflip_vs_ctm(axes[1, 1], rows)
        saved_paths.append(_save_figure(fig, plots_dir / "pareto_clean_overview_v1_1.png"))
        plt.close(fig)
    except Exception:  # pragma: no cover
        skipped.append("pareto_clean_overview_v1_1.png")
        try:
            plt.close(fig)
        except Exception:
            pass

    return {
        "matplotlib_available": True,
        "plots_saved": saved_paths,
        "plots_skipped": skipped,
        "skipped_reason": "",
    }
