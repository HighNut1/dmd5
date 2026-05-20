from __future__ import annotations

from pathlib import Path
from typing import Any

from merge_tail_v2_append import choose_best_microtrain_row, choose_best_tail_v2_row
from safety_utils import is_nan, parse_float


LABELS = {
    "main_reliability_chaotic_ctm": "MainCTM",
    "postprocess_correction_low_eer_unsafe": "PostLow",
    "freezebn_shortstep_best": "FreezeBN/A",
    "light_rank_imp_tail_point": "Rank+Imp/B",
    "raw_full1024_baseline": "Raw1024",
}

RAW_BINARY_COLOR = "#2f6f5e"
TAIL_INTERP_COLOR = "#7b7f89"
TAIL_MICRO_COLOR = "#3f8f6a"
REFERENCE_COLOR = "#1f1f1f"
POSTLOW_COLOR = "#b24a3a"


def _valid_rows(rows: list[dict[str, Any]], x_metric: str, y_metric: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if not is_nan(parse_float(row.get(x_metric))) and not is_nan(parse_float(row.get(y_metric)))
    ]


def _style_for_row(row: dict[str, Any]) -> dict[str, Any]:
    method_id = row.get("method_id")
    stage = str(row.get("stage", ""))
    source_kind = str(row.get("tail_v2_source_kind", ""))
    if method_id == "raw_full1024_baseline":
        return {"marker": "s", "edge": "#404040", "face": "none", "size": 72, "lw": 1.1}
    if method_id == "main_reliability_chaotic_ctm":
        return {"marker": "o", "edge": REFERENCE_COLOR, "face": REFERENCE_COLOR, "size": 80, "lw": 0.9}
    if method_id == "postprocess_correction_low_eer_unsafe":
        return {"marker": "X", "edge": POSTLOW_COLOR, "face": POSTLOW_COLOR, "size": 96, "lw": 0.9}
    if source_kind == "interpolation":
        return {"marker": "D", "edge": TAIL_INTERP_COLOR, "face": TAIL_INTERP_COLOR, "size": 58, "lw": 0.7}
    if source_kind == "microtrain":
        return {"marker": "^", "edge": TAIL_MICRO_COLOR, "face": TAIL_MICRO_COLOR, "size": 62, "lw": 0.8}
    if row.get("method_family") == "RawBinary refinement" or "StageB-Refine-Tail" in stage:
        return {"marker": "o", "edge": RAW_BINARY_COLOR, "face": RAW_BINARY_COLOR, "size": 62, "lw": 0.8}
    if row.get("method_family") == "Trainable protected transform":
        return {"marker": "P", "edge": "#4a6b8c", "face": "#4a6b8c", "size": 84, "lw": 0.8}
    return {"marker": "o", "edge": "#9a9a9a", "face": "#9a9a9a", "size": 46, "lw": 0.6}


def _scatter_rows(ax: Any, rows: list[dict[str, Any]], x_metric: str, y_metric: str) -> None:
    for row in rows:
        style = _style_for_row(row)
        ax.scatter(
            parse_float(row.get(x_metric)),
            parse_float(row.get(y_metric)),
            marker=style["marker"],
            s=style["size"],
            c=style["face"],
            edgecolors=style["edge"],
            linewidths=style["lw"],
            alpha=0.92,
            zorder=3,
        )


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row.get("method_id") == method_id:
            return row
    return None


def _annotate(ax: Any, row: dict[str, Any] | None, label: str, x_metric: str, y_metric: str, dx: int, dy: int) -> None:
    if row is None:
        return
    x = parse_float(row.get(x_metric))
    y = parse_float(row.get(y_metric))
    if is_nan(x) or is_nan(y):
        return
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=9,
        color="#1f1f1f",
    )


def _base_axes(ax: Any, title: str, x_label: str, y_label: str) -> None:
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.22, linewidth=0.7)
    ax.margins(0.08)


def _plot_auth_vs_unknown(ax: Any, rows: list[dict[str, Any]], best_tail_row: dict[str, Any] | None) -> None:
    valid_rows = _valid_rows(rows, "stolen_key_eer", "unknown_key_eer")
    _scatter_rows(ax, valid_rows, "stolen_key_eer", "unknown_key_eer")
    ax.axhline(0.001, color="#707070", linestyle="--", linewidth=1.0, zorder=1)

    _annotate(ax, _row_by_id(rows, "main_reliability_chaotic_ctm"), "MainCTM", "stolen_key_eer", "unknown_key_eer", 8, 10)
    _annotate(ax, _row_by_id(rows, "postprocess_correction_low_eer_unsafe"), "PostLow", "stolen_key_eer", "unknown_key_eer", -8, -16)
    _annotate(ax, _row_by_id(rows, "freezebn_shortstep_best"), "FreezeBN/A", "stolen_key_eer", "unknown_key_eer", 8, 12)
    _annotate(ax, _row_by_id(rows, "light_rank_imp_tail_point"), "Rank+Imp/B", "stolen_key_eer", "unknown_key_eer", 8, -12)
    _annotate(ax, best_tail_row, "V2 best", "stolen_key_eer", "unknown_key_eer", 8, 24)

    postlow = _row_by_id(rows, "postprocess_correction_low_eer_unsafe")
    if postlow is not None:
        ax.annotate(
            "low EER, unknown CI > guardrail, fixed FAR=0",
            xy=(parse_float(postlow["stolen_key_eer"]), parse_float(postlow["unknown_key_eer"])),
            xytext=(18, 18),
            textcoords="offset points",
            fontsize=8.2,
            color=POSTLOW_COLOR,
            arrowprops={"arrowstyle": "-", "color": POSTLOW_COLOR, "linewidth": 0.8},
        )
    _base_axes(ax, "Authentication vs Unknown-key", "Stolen-key EER", "Unknown-key EER")


def _plot_overlap_vs_ctm(
    ax: Any,
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    best_micro_row: dict[str, Any] | None,
) -> None:
    valid_rows = _valid_rows(rows, "overlap_proxy", "stolen_key_eer")
    _scatter_rows(ax, valid_rows, "overlap_proxy", "stolen_key_eer")
    ax.axvline(refs["raw_full1024_overlap_proxy"], color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(refs["main_ctm_stolen_key_eer"], color="#707070", linestyle="--", linewidth=1.0, zorder=1)

    _annotate(ax, _row_by_id(rows, "main_reliability_chaotic_ctm"), "MainCTM", "overlap_proxy", "stolen_key_eer", 8, -12)
    _annotate(ax, _row_by_id(rows, "freezebn_shortstep_best"), "A/FreezeBN", "overlap_proxy", "stolen_key_eer", 8, 10)
    _annotate(ax, _row_by_id(rows, "light_rank_imp_tail_point"), "B/Rank+Imp", "overlap_proxy", "stolen_key_eer", 8, -12)
    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a400"), "Mix40", "overlap_proxy", "stolen_key_eer", 8, 10)
    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a500"), "Mix50", "overlap_proxy", "stolen_key_eer", 8, -14)
    _annotate(ax, best_micro_row, "V2_T3 batch10", "overlap_proxy", "stolen_key_eer", 8, 16)
    _base_axes(ax, "Overlap vs CTM Stolen-key EER", "Overlap proxy", "Stolen-key EER")


def _plot_rawbinary_tail_tradeoff(ax: Any, rows: list[dict[str, Any]], refs: dict[str, float]) -> None:
    rawbinary_rows = [
        row
        for row in rows
        if row.get("method_family") == "RawBinary refinement" or "StageB-Refine-Tail" in str(row.get("stage", ""))
    ]
    valid_rows = _valid_rows(rawbinary_rows, "overlap_proxy", "stolen_key_eer")
    _scatter_rows(ax, valid_rows, "overlap_proxy", "stolen_key_eer")
    ax.axvline(refs["raw_full1024_overlap_proxy"], color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    ax.axhline(refs["main_ctm_stolen_key_eer"], color="#707070", linestyle="--", linewidth=1.0, zorder=1)

    interp_rows = sorted(
        [
            row
            for row in valid_rows
            if row.get("tail_v2_source_kind") == "interpolation"
            and not is_nan(parse_float(row.get("tail_v2_alpha")))
        ],
        key=lambda item: parse_float(item.get("tail_v2_alpha")),
    )
    if interp_rows:
        xs = [parse_float(row.get("overlap_proxy")) for row in interp_rows]
        ys = [parse_float(row.get("stolen_key_eer")) for row in interp_rows]
        ax.plot(xs, ys, color=TAIL_INTERP_COLOR, linewidth=1.2, alpha=0.9, zorder=2)

    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a000"), "Mix0", "overlap_proxy", "stolen_key_eer", 8, 10)
    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a400"), "Mix40", "overlap_proxy", "stolen_key_eer", 8, -12)
    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a500"), "Mix50", "overlap_proxy", "stolen_key_eer", 8, 10)
    _annotate(ax, _row_by_id(rows, "tailv2_interp_interp_ab_coarse_a1000"), "Mix100", "overlap_proxy", "stolen_key_eer", 8, -12)

    x_min = min(parse_float(row.get("overlap_proxy")) for row in valid_rows) if valid_rows else refs["raw_full1024_overlap_proxy"] - 0.001
    y_min = min(parse_float(row.get("stolen_key_eer")) for row in valid_rows) if valid_rows else refs["main_ctm_stolen_key_eer"] - 0.001
    ax.fill_between(
        [x_min, refs["raw_full1024_overlap_proxy"]],
        y_min,
        refs["main_ctm_stolen_key_eer"],
        color="#d9e8e1",
        alpha=0.2,
        zorder=0,
    )
    _base_axes(
        ax,
        "RawBinary Tail Tradeoff Trajectory",
        "Overlap proxy",
        "Stolen-key EER",
    )


def _plot_bitflip_vs_ctm(
    ax: Any,
    rows: list[dict[str, Any]],
    best_micro_row: dict[str, Any] | None,
) -> None:
    valid_rows = _valid_rows(rows, "bit_flip_vs_R0", "stolen_key_eer")
    _scatter_rows(ax, valid_rows, "bit_flip_vs_R0", "stolen_key_eer")
    ax.axvline(0.015, color="#707070", linestyle="--", linewidth=1.0, zorder=1)
    _annotate(ax, _row_by_id(rows, "postprocess_correction_low_eer_unsafe"), "PostLow", "bit_flip_vs_R0", "stolen_key_eer", -28, -10)
    _annotate(ax, _row_by_id(rows, "freezebn_shortstep_best"), "A", "bit_flip_vs_R0", "stolen_key_eer", 8, 8)
    _annotate(ax, _row_by_id(rows, "light_rank_imp_tail_point"), "B", "bit_flip_vs_R0", "stolen_key_eer", 8, -12)
    _annotate(ax, best_micro_row, "best V2 micro", "bit_flip_vs_R0", "stolen_key_eer", 8, 16)
    _base_axes(ax, "Bit Stability vs CTM Stolen-key EER", "Bit flip vs R0", "Stolen-key EER")


def _save(fig: Any, output_path: Path) -> str:
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    return str(output_path)


def plot_all_v1_2(
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    tail_decision: dict[str, Any],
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
                "auth_vs_unknown_v1_2.png",
                "overlap_vs_ctm_v1_2.png",
                "bitflip_vs_ctm_v1_2.png",
                "rawbinary_tail_tradeoff_v1_2.png",
                "pareto_clean_overview_v1_2.png",
            ],
            "skipped_reason": str(exc),
        }

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    skipped: list[str] = []

    best_tail_row = choose_best_tail_v2_row(rows, tail_decision)
    best_micro_row = choose_best_microtrain_row(rows)

    builders = [
        ("auth_vs_unknown_v1_2.png", lambda ax: _plot_auth_vs_unknown(ax, rows, best_tail_row)),
        ("overlap_vs_ctm_v1_2.png", lambda ax: _plot_overlap_vs_ctm(ax, rows, refs, best_micro_row)),
        ("rawbinary_tail_tradeoff_v1_2.png", lambda ax: _plot_rawbinary_tail_tradeoff(ax, rows, refs)),
        ("bitflip_vs_ctm_v1_2.png", lambda ax: _plot_bitflip_vs_ctm(ax, rows, best_micro_row)),
    ]

    for file_name, builder in builders:
        fig = None
        try:
            fig, ax = plt.subplots(figsize=(8.4, 6.1))
            builder(ax)
            saved.append(_save(fig, plots_dir / file_name))
        except Exception:
            skipped.append(file_name)
        finally:
            if fig is not None:
                plt.close(fig)

    fig = None
    try:
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.0))
        _plot_auth_vs_unknown(axes[0, 0], rows, best_tail_row)
        _plot_overlap_vs_ctm(axes[0, 1], rows, refs, best_micro_row)
        _plot_rawbinary_tail_tradeoff(axes[1, 0], rows, refs)
        _plot_bitflip_vs_ctm(axes[1, 1], rows, best_micro_row)
        saved.append(_save(fig, plots_dir / "pareto_clean_overview_v1_2.png"))
    except Exception:
        skipped.append("pareto_clean_overview_v1_2.png")
    finally:
        if fig is not None:
            plt.close(fig)

    return {
        "matplotlib_available": True,
        "plots_saved": saved,
        "plots_skipped": skipped,
        "skipped_reason": "",
    }

