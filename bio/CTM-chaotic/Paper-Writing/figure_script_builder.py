from __future__ import annotations

from pathlib import Path
from typing import Any

from paper_writing_common import OUTPUT_ROOT


PLOT_SCRIPT_TEMPLATE = r'''from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR.parent
DEFAULT_PAPER_RESULTS_ROOT = DEFAULT_OUTPUT_ROOT.parent / "Paper-Results"


def load_csv(path: Path, report: dict) -> pd.DataFrame | None:
    if not path.exists():
        report["warnings"].append(f"Missing input CSV: {path}")
        return None
    return pd.read_csv(path)


def save_figure(fig: plt.Figure, stem: str, output_dir: Path, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    pdf_path = output_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    report["generated_figures"][stem] = {
        "png": str(png_path),
        "pdf": str(pdf_path),
    }


def build_fig1(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_main_stolen_eer_bar.csv", report)
    if df is None:
        report["skipped_figures"].append("fig1_main_stolen_eer_bar")
        return
    method_order = [
        "Random CTM baseline",
        "PRNG CTM control",
        "A-best pure chaos CTM",
        "Train confidence_mean CTM",
        "R7 confidence+stability",
        "Ours / Final D4",
        "KC-NCT + CTM",
    ]
    label_map = {
        "Random CTM baseline": "Random CTM",
        "PRNG CTM control": "PRNG CTM",
        "A-best pure chaos CTM": "A-best pure chaos",
        "Train confidence_mean CTM": "Train confidence_mean",
        "R7 confidence+stability": "R7",
        "Ours / Final D4": "Final D4",
        "KC-NCT + CTM": "KC-NCT + CTM",
    }
    filtered = df[df["method_name"].isin(method_order)].copy()
    filtered["method_name"] = pd.Categorical(filtered["method_name"], categories=method_order, ordered=True)
    filtered = filtered.sort_values("method_name")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = ax.bar(filtered["method_name"].map(label_map), filtered["stolen_key_EER_percent"])
    ax.set_title("Main Stolen-Key EER Comparison")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_xlabel("Method")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, filtered["stolen_key_EER_percent"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.05, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    save_figure(fig, "fig1_main_stolen_eer_bar", output_dir, report)


def build_fig2(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_method_evolution.csv", report)
    if df is None:
        report["skipped_figures"].append("fig2_method_evolution")
        return
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(df["stage_order"], df["stolen_key_EER_percent"], width=0.65)
    ax.plot(df["stage_order"], df["stolen_key_EER_percent"], marker="o", linewidth=1.5)
    ax.set_title("Method Evolution")
    ax.set_xlabel("Stage")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_xticks(df["stage_order"])
    ax.set_xticklabels(df["method_name"], rotation=25, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_figure(fig, "fig2_method_evolution", output_dir, report)


def build_fig3(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_security_metrics.csv", report)
    if df is None:
        report["skipped_figures"].append("fig3_security_metrics")
        return
    labels = df["method_name"].tolist()
    x = range(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.bar([i - 0.18 for i in x], df["stolen_key_EER_percent"], width=0.36, label="Stolen-key EER")
    ax1.bar([i + 0.18 for i in x], df["unknown_key_EER_percent"], width=0.36, label="Unknown-key EER")
    ax1.set_title("Authentication Security Metrics")
    ax1.set_ylabel("EER (%)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.bar(labels, df["revocation"])
    ax2.set_title("Revocation Unlinkability")
    ax2.set_ylabel("Revocation")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_figure(fig, "fig3_security_metrics", output_dir, report)


def build_fig4(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_prefix_stability.csv", report)
    if df is None:
        report["skipped_figures"].append("fig4_prefix_stability")
        return
    prefix_order = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
    prefix_labels = {
        "stability": "base",
        "stability_alt1": "alt1",
        "stability_alt2": "alt2",
        "stability_alt3": "alt3",
    }
    method_order = ["Final D4", "R7 original", "Train confidence_mean", "A-best", "Random baseline"]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for method_name in method_order:
        subset = df[df["method_name"] == method_name].copy()
        subset["seed_prefix"] = pd.Categorical(subset["seed_prefix"], categories=prefix_order, ordered=True)
        subset = subset.sort_values("seed_prefix")
        ax.plot(
            [prefix_labels[item] for item in subset["seed_prefix"].tolist()],
            subset["large_100_percent"],
            marker="o",
            linewidth=1.5,
            label=method_name,
        )
    ax.set_title("Prefix Stability Comparison")
    ax.set_xlabel("Seed Prefix")
    ax.set_ylabel("Large-100 stolen-key EER (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "fig4_prefix_stability", output_dir, report)


def build_fig5(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_binarization_ablation.csv", report)
    if df is None:
        report["skipped_figures"].append("fig5_binarization_ablation")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.bar(df["method_name"], df["EER_percent"])
    ax1.set_title("Binarization Ablation: Main EER")
    ax1.set_ylabel("EER (%)")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    selected = df[pd.to_numeric(df["revocation"], errors="coerce").notna()].copy()
    selected["revocation"] = pd.to_numeric(selected["revocation"], errors="coerce")
    selected["unknown_key_EER_percent"] = pd.to_numeric(selected["unknown_key_EER_percent"], errors="coerce")
    ax2.bar(selected["method_name"], selected["revocation"], label="Revocation")
    ax2.set_title("Protected-template Security")
    ax2.set_ylabel("Revocation")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2b = ax2.twinx()
    ax2b.plot(selected["method_name"], selected["unknown_key_EER_percent"], color="black", marker="o", label="Unknown-key EER")
    ax2b.set_ylabel("Unknown-key EER (%)")
    fig.tight_layout()
    save_figure(fig, "fig5_binarization_ablation", output_dir, report)


def build_fig6(paper_results_root: Path, output_dir: Path, report: dict) -> None:
    df = load_csv(paper_results_root / "plots_data/plot_rankfusion_fix.csv", report)
    if df is None:
        report["skipped_figures"].append("fig6_rankfusion_fix")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.bar(df["method_name"], df["stolen_key_EER_percent"])
    ax1.set_title("RankFusion-Fix: Main EER")
    ax1.set_ylabel("Stolen-key EER (%)")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    x = range(len(df))
    ax2.bar([i - 0.18 for i in x], df["selected_low_ratio"], width=0.36, label="Selected low ratio")
    ax2.bar([i + 0.18 for i in x], df["selected_high_ratio"], width=0.36, label="Selected high ratio")
    ax2.set_title("Selected-bit Distribution Diagnostic")
    ax2.set_ylabel("Ratio")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(df["method_name"], rotation=30, ha="right")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_figure(fig, "fig6_rankfusion_fix", output_dir, report)


def generate_figures(paper_results_root: Path, output_root: Path) -> dict:
    figures_dir = output_root / "figures_for_paper"
    results_dir = output_root / "results"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "paper_results_root": str(paper_results_root),
        "output_root": str(output_root),
        "generated_figures": {},
        "skipped_figures": [],
        "warnings": [],
    }

    builders = [
        build_fig1,
        build_fig2,
        build_fig3,
        build_fig4,
        build_fig5,
        build_fig6,
    ]
    for builder in builders:
        try:
            builder(paper_results_root, figures_dir, report)
        except Exception as exc:
            report["warnings"].append(f"{builder.__name__} failed: {exc}")
            stem = builder.__name__.replace("build_", "")
            report["skipped_figures"].append(stem)

    report["figures_generated"] = len(report["generated_figures"])
    report_path = results_dir / "figure_generation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures from frozen plots_data CSV files.")
    parser.add_argument("--paper-results-root", type=Path, default=DEFAULT_PAPER_RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    report = generate_figures(args.paper_results_root, args.output_root)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
'''


def build_plot_script(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    scripts_dir = output_root / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    script_path = scripts_dir / "plot_paper_figures.py"
    script_path.write_text(PLOT_SCRIPT_TEMPLATE, encoding="utf-8")
    return {"plot_script_path": str(script_path)}


if __name__ == "__main__":
    print(build_plot_script()["plot_script_path"])
