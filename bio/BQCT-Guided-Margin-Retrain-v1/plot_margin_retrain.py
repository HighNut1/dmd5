from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from load_margin_retrain_resources import PLOTS_DIR, RESULTS_DIR, parse_float, write_json


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _labels(rows: list[dict[str, str]]) -> list[str]:
    return [f"{row.get('group_name')}:{row.get('checkpoint_tag')}" for row in rows]


def _finite_xy(rows: list[dict[str, str]], x_key: str, y_key: str):
    xs, ys, labels = [], [], []
    for row in rows:
        x = parse_float(row.get(x_key))
        y = parse_float(row.get(y_key))
        if not math.isnan(x) and not math.isnan(y):
            xs.append(x)
            ys.append(y)
            labels.append(f"{row.get('group_name')}:{row.get('checkpoint_tag')}")
    return xs, ys, labels


def generate_plots(*, results_dir: str | Path = RESULTS_DIR, plots_dir: str | Path = PLOTS_DIR, config: dict[str, Any] | None = None) -> dict[str, Any]:
    root = Path(results_dir)
    out = Path(plots_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(root / "bqct_margin_retrain_summary.csv")
    guard_rows = _read_rows(root / "guardrail_eval.csv")
    payload: dict[str, Any] = {"plots_skipped": False, "generated": [], "failure_reason": ""}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        payload.update({"plots_skipped": True, "failure_reason": f"{type(exc).__name__}: {exc}"})
        write_json(root / "plot_status.json", payload)
        return payload

    if not rows:
        payload.update({"plots_skipped": True, "failure_reason": "summary rows missing"})
        write_json(root / "plot_status.json", payload)
        return payload

    labels = _labels(rows)
    x = list(range(len(rows)))
    guard = (config or {}).get("guardrails", {})

    def save_current(name: str) -> None:
        path = out / name
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()
        payload["generated"].append(str(path))

    plt.figure(figsize=(max(9, len(rows) * 0.42), 4.6))
    y = [parse_float(row.get("near_zero_ratio_010")) for row in rows]
    plt.plot(x, y, marker="o", linewidth=1.4)
    r0 = next((parse_float(row.get("near_zero_ratio_010")) for row in rows if row.get("group_name") == "R0_eval"), math.nan)
    if not math.isnan(r0):
        plt.axhline(r0, linestyle="--", linewidth=1, color="gray", label="R0 baseline")
        plt.legend()
    plt.xticks(x, labels, rotation=75, ha="right", fontsize=7)
    plt.ylabel("near_zero_ratio_010")
    plt.title("Near-Zero vs Checkpoint")
    save_current("near_zero_vs_checkpoint.png")

    plt.figure(figsize=(max(9, len(rows) * 0.42), 4.6))
    y = [parse_float(row.get("selected_bit_quality_gap")) for row in rows]
    plt.plot(x, y, marker="o", linewidth=1.4, color="tab:green")
    r0_gap = next((parse_float(row.get("selected_bit_quality_gap")) for row in rows if row.get("group_name") == "R0_eval"), math.nan)
    if not math.isnan(r0_gap):
        plt.axhline(r0_gap, linestyle="--", linewidth=1, color="gray", label="R0 / best CTM")
        plt.legend()
    plt.xticks(x, labels, rotation=75, ha="right", fontsize=7)
    plt.ylabel("selected_bit_quality_gap")
    plt.title("Selected Quality vs Checkpoint")
    save_current("selected_quality_vs_checkpoint.png")

    xs, ys, ann = _finite_xy(rows, "near_zero_ratio_010", "frozen_ctm_stolen_key_eer")
    plt.figure(figsize=(6.5, 5.0))
    plt.scatter(xs, ys, s=28, color="tab:blue")
    for xi, yi, label in zip(xs, ys, ann):
        plt.annotate(label, (xi, yi), fontsize=6, alpha=0.8)
    if guard.get("main_ctm_stolen_key_eer") is not None:
        plt.axhline(float(guard["main_ctm_stolen_key_eer"]), linestyle="--", color="red", linewidth=1)
    plt.xlabel("near_zero_ratio_010")
    plt.ylabel("frozen_ctm_stolen_key_eer")
    plt.title("Stolen EER vs Near-Zero")
    save_current("stolen_eer_vs_near_zero.png")

    xs, ys, ann = _finite_xy(rows, "selected_bit_quality_gap", "overlap_proxy")
    plt.figure(figsize=(6.5, 5.0))
    plt.scatter(xs, ys, s=28, color="tab:purple")
    for xi, yi, label in zip(xs, ys, ann):
        plt.annotate(label, (xi, yi), fontsize=6, alpha=0.8)
    if guard.get("raw_overlap_proxy") is not None:
        plt.axhline(float(guard["raw_overlap_proxy"]), linestyle="--", color="red", linewidth=1)
    plt.xlabel("selected_bit_quality_gap")
    plt.ylabel("overlap_proxy")
    plt.title("Overlap vs Selected Quality")
    save_current("overlap_vs_selected_quality.png")

    guard_cols = [
        "unknown_key_pass",
        "revocation_pass",
        "bit_flip_pass",
        "full1024_gate_pass",
        "allpairs_pass",
        "overlap_pass",
        "frozen_ctm_pass",
    ]
    heat_labels = _labels(guard_rows)
    matrix = []
    for row in guard_rows:
        matrix.append([1.0 if str(row.get(col)).lower() == "true" else 0.0 if str(row.get(col)).lower() == "false" else 0.5 for col in guard_cols])
    plt.figure(figsize=(8.5, max(4.5, len(matrix) * 0.28)))
    plt.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap="RdYlGn")
    plt.yticks(range(len(heat_labels)), heat_labels, fontsize=7)
    plt.xticks(range(len(guard_cols)), guard_cols, rotation=35, ha="right", fontsize=8)
    plt.colorbar(label="fail / missing to pass")
    plt.title("BQ-CT Guardrail Heatmap")
    save_current("bqct_guardrail_heatmap.png")

    write_json(root / "plot_status.json", payload)
    return payload


def main() -> None:
    generate_plots()


if __name__ == "__main__":
    main()
