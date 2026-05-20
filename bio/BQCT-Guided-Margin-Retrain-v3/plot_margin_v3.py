from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from load_margin_v3_resources import PLOTS_DIR, RESULTS_DIR, parse_float, write_json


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
    rows = _read_rows(root / "v3_margin_retrain_summary.csv")
    guard_rows = _read_rows(root / "v3_guardrail_eval.csv")
    replication_rows = _read_rows(root / "v3_replication_summary.csv")
    bootstrap_rows = _read_rows(root / "v3_bootstrap_ci.csv")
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

    guard = (config or {}).get("guardrails", {})

    def save_current(name: str) -> None:
        path = out / name
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()
        payload["generated"].append(str(path))

    plt.figure(figsize=(7.0, 5.0))
    for group in sorted({row.get("group_name") for row in rows if row.get("group_name", "").startswith(("V3_R", "V3_S"))}):
        group_rows = sorted([row for row in rows if row.get("group_name") == group], key=lambda r: parse_float(r.get("batch_idx")))
        xs = [parse_float(row.get("batch_idx")) for row in group_rows]
        ys = [parse_float(row.get("frozen_ctm_stolen_key_eer")) for row in group_rows]
        pairs = [(x, y) for x, y in zip(xs, ys) if not math.isnan(x) and not math.isnan(y)]
        if pairs:
            plt.plot([p[0] for p in pairs], [p[1] for p in pairs], marker="o", linewidth=1.0, markersize=3, label=group)
    if guard.get("main_ctm_stolen_key_eer") is not None:
        plt.axhline(float(guard["main_ctm_stolen_key_eer"]), linestyle="--", color="red", linewidth=1)
    plt.xlabel("batch index")
    plt.ylabel("frozen_ctm_stolen_key_eer")
    plt.title("V3 Batch Window CTM")
    plt.legend(fontsize=6, ncol=2)
    save_current("v3_batch_window_ctm.png")

    plt.figure(figsize=(6.5, 4.8))
    seeds = [row.get("seed") for row in replication_rows]
    values = [parse_float(row.get("best_frozen_ctm_eer")) for row in replication_rows]
    plt.bar([str(seed) for seed in seeds], values, color="tab:blue")
    if guard.get("main_ctm_stolen_key_eer") is not None:
        plt.axhline(float(guard["main_ctm_stolen_key_eer"]), linestyle="--", color="red", linewidth=1)
    plt.xlabel("seed")
    plt.ylabel("best frozen_ctm_stolen_key_eer")
    plt.title("V3 Seed Stability")
    save_current("v3_seed_stability.png")

    xs, ys, ann = _finite_xy(rows, "full1024_gate_eer", "frozen_ctm_stolen_key_eer")
    plt.figure(figsize=(6.5, 5.0))
    plt.scatter(xs, ys, s=28, color="tab:green")
    for xi, yi, label in zip(xs, ys, ann):
        plt.annotate(label, (xi, yi), fontsize=6, alpha=0.75)
    if guard.get("main_ctm_stolen_key_eer") is not None:
        plt.axhline(float(guard["main_ctm_stolen_key_eer"]), linestyle="--", color="red", linewidth=1)
    if guard.get("raw_full1024_gate_eer") is not None:
        plt.axvline(float(guard["raw_full1024_gate_eer"]), linestyle="--", color="red", linewidth=1)
    plt.xlabel("full1024_gate_eer")
    plt.ylabel("frozen_ctm_stolen_key_eer")
    plt.title("V3 CTM vs Gate")
    save_current("v3_ctm_vs_gate.png")

    plt.figure(figsize=(6.5, 4.8))
    row = bootstrap_rows[0] if bootstrap_rows else {}
    if str(row.get("bootstrap_available", "")).lower() == "true":
        mean = parse_float(row.get("mean"))
        low = parse_float(row.get("ci_low_025"))
        high = parse_float(row.get("ci_high_975"))
        plt.errorbar(["V3 best - R0"], [mean], yerr=[[mean - low], [high - mean]], fmt="o", color="tab:purple", capsize=6)
        plt.axhline(0.0, linestyle="--", color="red", linewidth=1)
        plt.ylabel("bootstrap delta CTM EER")
    else:
        plt.text(0.5, 0.5, "bootstrap skipped or unavailable", ha="center", va="center")
        plt.axis("off")
    plt.title("V3 Bootstrap CI")
    save_current("v3_bootstrap_ci.png")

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
    plt.figure(figsize=(8.5, max(4.5, len(matrix) * 0.22)))
    plt.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap="RdYlGn")
    plt.yticks(range(len(heat_labels)), heat_labels, fontsize=6)
    plt.xticks(range(len(guard_cols)), guard_cols, rotation=35, ha="right", fontsize=8)
    plt.colorbar(label="fail / missing to pass")
    plt.title("V3 BQ-CT Guardrail Heatmap")
    save_current("v3_guardrail_heatmap.png")

    write_json(root / "plot_status.json", payload)
    return payload


def main() -> None:
    generate_plots()


if __name__ == "__main__":
    main()
