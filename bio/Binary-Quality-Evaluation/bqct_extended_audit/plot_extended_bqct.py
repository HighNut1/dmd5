from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_extended_bqct_sources import ROOT, load_config, parse_bool, parse_float, read_csv_rows


PLOT_FILES = [
    "bqct_role_scatter.png",
    "bqct_guardrail_heatmap.png",
    "bqct_dimension_scores.png",
    "extended_auth_vs_security.png",
    "extended_overlap_vs_ctm.png",
    "extended_bitflip_vs_ctm.png",
]


def _method_order(config: dict[str, Any]) -> list[str]:
    return list(config["methods"].keys())


def _labels(config: dict[str, Any]) -> dict[str, str]:
    return {method_id: spec["display_label"] for method_id, spec in config["methods"].items()}


def _color_map() -> dict[str, str]:
    return {
        "deploy_quality": "#1f7a1f",
        "ctm_favorable_safe_frontier": "#2f7ed8",
        "overlap_favorable_safe_frontier": "#17a2b8",
        "interpolation_tradeoff": "#f0ad4e",
        "ctm_favorable_tradeoff": "#ff8c42",
        "low_eer_but_unstable": "#d9534f",
        "high_revocation_low_auth": "#9467bd",
        "raw_reference_baseline": "#666666",
    }


def _ensure_output_dir() -> Path:
    out_dir = ROOT / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _load_tables() -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    config = load_config()
    master_rows = read_csv_rows(ROOT / "results" / "bqct_extended_master_table.csv")
    guardrail_rows = read_csv_rows(ROOT / "results" / "bqct_guardrail_table.csv")
    dimension_rows = read_csv_rows(ROOT / "results" / "bqct_dimension_matrix.csv")
    return config, master_rows, guardrail_rows, dimension_rows


def generate_plots() -> dict[str, Any]:
    saved: list[str] = []
    skipped: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        import numpy as np
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"saved": saved, "skipped": [f"matplotlib_unavailable:{exc}"]}

    config, master_rows, guardrail_rows, dimension_rows = _load_tables()
    master_by_id = {str(row["method_id"]): row for row in master_rows}
    guard_by_id = {str(row["method_id"]): row for row in guardrail_rows}
    labels = _labels(config)
    colors = _color_map()
    out_dir = _ensure_output_dir()
    order = [method_id for method_id in _method_order(config) if method_id in master_by_id]

    def save(fig, filename: str) -> None:
        path = out_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(path))

    # Plot 1: role scatter
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for method_id in order:
        row = master_by_id[method_id]
        x = parse_float(row.get("stolen_key_eer")) * 100.0
        y = parse_float(row.get("unknown_key_eer")) * 100.0
        if math.isnan(x) or math.isnan(y):
            continue
        color = colors.get(str(row.get("bqct_role")), "#333333")
        ax.scatter(x, y, s=90, color=color, edgecolor="black", linewidth=0.5)
        ax.annotate(labels.get(method_id, method_id), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.axhline(float(config["guardrails"]["unknown_guardrail"]) * 100.0, color="#b30000", linestyle="--", linewidth=1.1)
    ax.set_xlabel("Stolen-key EER (%)")
    ax.set_ylabel("Unknown-key EER (%)")
    ax.set_title("BQ-CT Role Scatter")
    ax.grid(alpha=0.25)
    save(fig, "bqct_role_scatter.png")

    # Plot 2: guardrail heatmap
    guardrails = ["unknown_pass", "revocation_pass", "bit_flip_pass", "stolen_key_pass", "gate_pass", "allpairs_pass", "overlap_pass", "deploy_feasible"]
    matrix = []
    annotations = []
    for method_id in order:
        row = guard_by_id.get(method_id, {})
        matrix_row = []
        ann_row = []
        for key in guardrails:
            raw = row.get(key, "missing")
            if key == "deploy_feasible":
                raw = "pass" if parse_bool(raw) else "fail"
            value = {"fail": 0, "missing": 1, "pass": 2}.get(str(raw), 1)
            matrix_row.append(value)
            ann_row.append("P" if value == 2 else ("F" if value == 0 else "M"))
        matrix.append(matrix_row)
        annotations.append(ann_row)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    cmap = ListedColormap(["#d9534f", "#d0d0d0", "#5cb85c"])
    image = ax.imshow(np.array(matrix), cmap=cmap, aspect="auto", vmin=0, vmax=2)
    ax.set_xticks(range(len(guardrails)))
    ax.set_xticklabels(["unknown", "revocation", "bitflip", "stolen", "gate", "allpairs", "overlap", "deploy"], rotation=30, ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels.get(method_id, method_id) for method_id in order])
    ax.set_title("BQ-CT Guardrail Heatmap")
    for i in range(len(order)):
        for j in range(len(guardrails)):
            ax.text(j, i, annotations[i][j], ha="center", va="center", fontsize=8, color="black")
    save(fig, "bqct_guardrail_heatmap.png")

    # Plot 3: dimension score heatmap
    dim_order = [
        "Authentication discriminability",
        "Binary stability",
        "Binarization confidence",
        "Bit information quality",
        "Protected-template security",
        "CTM compatibility",
        "Final decision",
    ]
    dim_by_method = {(str(row["method_id"]), str(row["dimension"])): row for row in dimension_rows}
    dim_matrix = []
    for method_id in order:
        values = []
        for dim in dim_order:
            value = parse_float(dim_by_method.get((method_id, dim), {}).get("dimension_score"))
            values.append(np.nan if math.isnan(value) else value)
        dim_matrix.append(values)
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    image = ax.imshow(np.array(dim_matrix, dtype=float), cmap="viridis", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(dim_order)))
    ax.set_xticklabels(
        ["Auth", "Stability", "Confidence", "Info", "Security", "CTM", "Decision"],
        rotation=30,
        ha="right",
    )
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels.get(method_id, method_id) for method_id in order])
    ax.set_title("BQ-CT Dimension Scores")
    for i in range(len(order)):
        for j in range(len(dim_order)):
            value = dim_matrix[i][j]
            text = "N/A" if np.isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white" if not np.isnan(value) and value < 0.45 else "black")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    save(fig, "bqct_dimension_scores.png")

    # Plot 4: auth vs security emphasis
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for method_id in order:
        row = master_by_id[method_id]
        x = parse_float(row.get("stolen_key_eer")) * 100.0
        y = parse_float(row.get("unknown_key_eer")) * 100.0
        if math.isnan(x) or math.isnan(y):
            continue
        color = colors.get(str(row.get("bqct_role")), "#333333")
        size = 130 if method_id in {"reliability_aware_chaotic_ctm", "postprocess_correction_low_eer_unsafe"} else 80
        ax.scatter(x, y, s=size, color=color, edgecolor="black", linewidth=0.6, alpha=0.95)
        ax.annotate(labels.get(method_id, method_id), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.axhline(float(config["guardrails"]["unknown_guardrail"]) * 100.0, color="#b30000", linestyle="--", linewidth=1.1, label="unknown guardrail")
    ax.set_xlabel("Stolen-key EER (%)")
    ax.set_ylabel("Unknown-key EER (%)")
    ax.set_title("Authentication vs Security")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    save(fig, "extended_auth_vs_security.png")

    # Plot 5: overlap vs CTM tradeoff
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    highlight = {
        "freezebn_shortstep_best",
        "light_rank_imp_tail_point",
        "tailv2_interp_interp_ab_coarse_a400",
        "tailv2_interp_interp_ab_coarse_a500",
        "tailv2_micro_v2_t3_batch10",
        "reliability_aware_chaotic_ctm",
    }
    for method_id in order:
        if method_id not in highlight:
            continue
        row = master_by_id[method_id]
        x = parse_float(row.get("overlap_proxy")) * 100.0
        y = parse_float(row.get("stolen_key_eer")) * 100.0
        if math.isnan(x) or math.isnan(y):
            continue
        color = colors.get(str(row.get("bqct_role")), "#333333")
        ax.scatter(x, y, s=95, color=color, edgecolor="black", linewidth=0.5)
        ax.annotate(labels.get(method_id, method_id), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.axvline(float(config["guardrails"]["raw_overlap_proxy"]) * 100.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]) * 100.0, color="#1f7a1f", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Overlap proxy (%)")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_title("Overlap vs Protected CTM Tradeoff")
    ax.grid(alpha=0.25)
    save(fig, "extended_overlap_vs_ctm.png")

    # Plot 6: bit flip vs CTM tradeoff
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    for method_id in order:
        row = master_by_id[method_id]
        x = parse_float(row.get("bit_flip_vs_baseline")) * 100.0
        y = parse_float(row.get("stolen_key_eer")) * 100.0
        if math.isnan(x) or math.isnan(y):
            continue
        color = colors.get(str(row.get("bqct_role")), "#333333")
        ax.scatter(x, y, s=90, color=color, edgecolor="black", linewidth=0.5)
        ax.annotate(labels.get(method_id, method_id), (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.axvline(float(config["guardrails"]["bit_flip_guardrail"]) * 100.0, color="#b30000", linestyle="--", linewidth=1.0)
    ax.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]) * 100.0, color="#1f7a1f", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Bit flip vs baseline (%)")
    ax.set_ylabel("Stolen-key EER (%)")
    ax.set_title("Bit Drift vs Protected CTM")
    ax.grid(alpha=0.25)
    save(fig, "extended_bitflip_vs_ctm.png")

    return {"saved": saved, "skipped": skipped}


def main() -> None:
    generate_plots()


if __name__ == "__main__":
    main()
