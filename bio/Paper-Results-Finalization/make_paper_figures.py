from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from collect_final_results import FIGURES_DIR, RESULTS_DIR, display_number, parse_float, write_csv


FIGURE_MANIFEST_COLUMNS = [
    "figure_id",
    "figure_file",
    "source",
    "caption",
    "paper_usage",
]


def _copy_if_exists(source: Path, target: Path, copied_dir: Path) -> tuple[bool, str]:
    if not source.exists():
        return False, ""
    copied_dir.mkdir(parents=True, exist_ok=True)
    copied_source = copied_dir / source.name
    shutil.copy2(source, copied_source)
    shutil.copy2(source, target)
    return True, str(source)


def _safe_rows(final_master_df: pd.DataFrame) -> pd.DataFrame:
    if final_master_df.empty:
        return final_master_df
    mask = final_master_df["stolen_key_eer_percent"].notna()
    return final_master_df[mask].copy()


def _draw_framework_figure(output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(14, 2.8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 2.6)
    ax.axis("off")

    steps = [
        "Fingerprint\nimage",
        "Binary hash\nnetwork",
        "1024-bit hard-binary\ntemplate",
        "Train-only bit\nreliability estimation",
        "Chaotic key-driven\nbit selection",
        "Confidence-weighted\nHamming matching",
        "Authentication\ndecision",
    ]
    xs = [0.2, 2.1, 4.0, 6.2, 8.6, 10.9, 13.0]
    widths = [1.4, 1.4, 1.8, 2.0, 1.8, 1.9, 1.2]
    for x, w, label in zip(xs, widths, steps):
        box = FancyBboxPatch(
            (x, 0.7),
            w,
            1.1,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.1,
            edgecolor="#2d2d2d",
            facecolor="#f5f6f7",
        )
        ax.add_patch(box)
        ax.text(x + w / 2.0, 1.25, label, ha="center", va="center", fontsize=10)
    for idx in range(len(xs) - 1):
        x0 = xs[idx] + widths[idx]
        x1 = xs[idx + 1]
        arrow = FancyArrowPatch((x0 + 0.05, 1.25), (x1 - 0.05, 1.25), arrowstyle="->", mutation_scale=12, linewidth=1.0, color="#4c4c4c")
        ax.add_patch(arrow)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _draw_main_ctm_bar(table_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = table_df.copy()
    df["plot_value"] = pd.to_numeric(df["Stolen-key EER (%)"], errors="coerce")
    labels = df["Method"].tolist()
    values = df["plot_value"].tolist()
    colors = ["#7892a7" for _ in labels]
    for idx, label in enumerate(labels):
        if "(Ours)" in label:
            colors[idx] = "#1f1f1f"

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    bars = ax.bar(range(len(labels)), values, color=colors, edgecolor="#3b3b3b", linewidth=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_title("Main CTM Comparison")
    ax.grid(True, axis="y", alpha=0.22)
    for bar, label in zip(bars, labels):
        if "(Ours)" in label:
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.08, "Ours", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _redraw_auth_vs_unknown(final_master_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = final_master_df.copy()
    x = pd.to_numeric(df["stolen_key_eer_percent"], errors="coerce")
    y = pd.to_numeric(df["unknown_key_eer_percent"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.scatter(x, y, c="#808080", s=36)
    ax.axhline(0.1, color="#707070", linestyle="--", linewidth=1.0)
    key_ids = {
        "Reliability-aware Chaotic CTM": (8, 8),
        "Low-EER Post-processing Variant": (8, -14),
        "Stable Freeze-BN Refinement": (8, 8),
        "Light Tail-ranking Refinement": (8, -12),
        "Interpolated Refinement Point α=0.4": (8, 10),
        "Interpolated Refinement Point α=0.5": (8, 8),
        "Ultra-light Tail Refinement": (8, 14),
    }
    for _, row in df.iterrows():
        label = str(row["paper_method_name"])
        if label in key_ids:
            xv = parse_float(row["stolen_key_eer_percent"])
            yv = parse_float(row["unknown_key_eer_percent"])
            if xv == xv and yv == yv:
                dx, dy = key_ids[label]
                ax.annotate(label, (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=8.5)
    ax.set_xlabel("Stolen-key EER (%)")
    ax.set_ylabel("Unknown-key EER (%)")
    ax.set_title("Authentication vs Unknown-key Pareto")
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _redraw_overlap_tradeoff(final_master_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = final_master_df.copy()
    for col in ["overlap_proxy", "stolen_key_eer_percent"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    rawbinary = df[df["paper_role"].astype(str).str.contains("RawBinary", na=False)].copy()
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.scatter(rawbinary["overlap_proxy"], rawbinary["stolen_key_eer_percent"], c="#2f6f5e", s=44)
    ax.axvline(0.056689453124999956, color="#707070", linestyle="--", linewidth=1.0)
    ax.axhline(7.289326765188835, color="#707070", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Overlap proxy")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_title("RawBinary Overlap vs CTM Tradeoff")
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _redraw_bitflip(final_master_df: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = final_master_df.copy()
    df["bit_flip_percent_plot"] = pd.to_numeric(df["bit_flip_percent"], errors="coerce")
    df["stolen_key_eer_percent_plot"] = pd.to_numeric(df["stolen_key_eer_percent"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.scatter(df["bit_flip_percent_plot"], df["stolen_key_eer_percent_plot"], c="#7a7a7a", s=36)
    ax.axvline(1.5, color="#707070", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Bit flip (%)")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_title("Bit Stability vs CTM")
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def make_all_paper_figures(
    source_bundle: dict[str, Any],
    final_master_df: pd.DataFrame,
    table_outputs: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    copied_dir = FIGURES_DIR / "source_copied"
    copied_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    missing_sources: list[dict[str, Any]] = []

    fig1 = FIGURES_DIR / "fig1_method_framework.png"
    _draw_framework_figure(fig1)
    manifest_rows.append(
        {
            "figure_id": "fig1",
            "figure_file": str(fig1),
            "source": "generated_local",
            "caption": "Framework of the proposed reliability-aware chaotic cancelable template pipeline.",
            "paper_usage": "method overview",
        }
    )

    fig2 = FIGURES_DIR / "fig2_main_ctm_comparison.png"
    _draw_main_ctm_bar(table_outputs["main_ctm_comparison"], fig2)
    manifest_rows.append(
        {
            "figure_id": "fig2",
            "figure_file": str(fig2),
            "source": "generated_local",
            "caption": "Main CTM comparison in terms of stolen-key EER (%).",
            "paper_usage": "main comparison",
        }
    )

    figure_specs = [
        (
            "fig3",
            Path(source_bundle["paths"]["pareto_plot_auth_vs_unknown"]),
            FIGURES_DIR / "fig3_auth_vs_unknown_pareto.png",
            "Authentication vs unknown-key Pareto view highlighting the final deploy-feasible solution and informative counterexamples.",
            "Pareto analysis",
            _redraw_auth_vs_unknown,
        ),
        (
            "fig4",
            Path(source_bundle["paths"]["pareto_plot_rawbinary_tradeoff"]) if Path(source_bundle["paths"]["pareto_plot_rawbinary_tradeoff"]).exists() else Path(source_bundle["paths"]["pareto_plot_overlap_vs_ctm"]),
            FIGURES_DIR / "fig4_overlap_vs_ctm_tradeoff.png",
            "RawBinary tradeoff between overlap reduction and protected-template discriminability.",
            "RawBinary tradeoff",
            _redraw_overlap_tradeoff,
        ),
        (
            "fig5",
            Path(source_bundle["paths"]["pareto_plot_bitflip_vs_ctm"]),
            FIGURES_DIR / "fig5_bitflip_vs_ctm.png",
            "Bit stability vs CTM stolen-key EER; Tail-refine points remain stable but do not become deploy-feasible.",
            "stability analysis",
            _redraw_bitflip,
        ),
    ]

    for figure_id, source_path, output_path, caption, paper_usage, redraw_fn in figure_specs:
        copied, source_text = _copy_if_exists(source_path, output_path, copied_dir)
        if not copied:
            try:
                redraw_fn(final_master_df, output_path)
                source_text = "redrawn_local"
            except Exception as exc:  # pragma: no cover
                missing_sources.append({"figure_id": figure_id, "source": str(source_path), "reason": str(exc)})
                source_text = f"skipped:{exc}"
        manifest_rows.append(
            {
                "figure_id": figure_id,
                "figure_file": str(output_path),
                "source": source_text,
                "caption": caption,
                "paper_usage": paper_usage,
            }
        )

    manifest_df = pd.DataFrame(manifest_rows, columns=FIGURE_MANIFEST_COLUMNS)
    write_csv(RESULTS_DIR / "figure_manifest.csv", manifest_df.to_dict("records"), FIGURE_MANIFEST_COLUMNS)
    return {
        "manifest": manifest_df,
        "missing_sources": missing_sources,
        "num_figures_generated": int(sum(1 for row in manifest_rows if Path(row["figure_file"]).exists())),
    }

