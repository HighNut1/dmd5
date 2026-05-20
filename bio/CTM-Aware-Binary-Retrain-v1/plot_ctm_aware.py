from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from load_ctm_aware_resources import PLOTS_DIR, RESULTS_DIR, parse_float, read_csv_rows, write_json


def _checkpoint_labels(rows: list[dict[str, Any]]) -> list[str]:
    return [f"{row.get('group_name')}\n{row.get('checkpoint_tag')}" for row in rows]


def _save_status(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def generate_plots(results_dir: str | Path = RESULTS_DIR, plots_dir: str | Path = PLOTS_DIR) -> dict[str, Any]:
    root = Path(results_dir)
    out = Path(plots_dir)
    status: dict[str, Any] = {"plots_skipped": False, "generated": [], "errors": []}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        status["plots_skipped"] = True
        status["errors"].append(f"matplotlib unavailable: {type(exc).__name__}: {exc}")
        _save_status(root / "plot_status.json", status)
        return status

    summary_path = root / "ctm_aware_summary.csv"
    trace_path = root / "ctm_proxy_loss_trace.csv"
    guard_path = root / "guardrail_eval.csv"
    summary_rows = read_csv_rows(summary_path) if summary_path.exists() else []
    ckpt_rows = [row for row in summary_rows if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}]
    trace_rows = read_csv_rows(trace_path) if trace_path.exists() else []

    def save(fig, name: str) -> None:
        target = out / name
        fig.tight_layout()
        fig.savefig(target, dpi=180)
        plt.close(fig)
        status["generated"].append(str(target))

    try:
        if trace_rows:
            fig, ax = plt.subplots(figsize=(12, 4.8))
            x = np.arange(len(trace_rows))
            ax.plot(x, [parse_float(r.get("ctm_genuine_soft_mean")) for r in trace_rows], label="ctm_genuine_soft_mean")
            ax.plot(x, [parse_float(r.get("ctm_impostor_soft_mean")) for r in trace_rows], label="ctm_impostor_soft_mean")
            ax.plot(x, [parse_float(r.get("ctm_soft_gap")) for r in trace_rows], label="ctm_soft_gap")
            ax.set_xlabel("training batch record")
            ax.set_ylabel("soft selected-bit distance")
            ax.legend(fontsize=8)
            save(fig, "ctm_proxy_loss_vs_checkpoint.png")
        if ckpt_rows:
            labels = _checkpoint_labels(ckpt_rows)
            x = np.arange(len(ckpt_rows))
            fig, ax = plt.subplots(figsize=(max(10, len(ckpt_rows) * 0.38), 4.8))
            ax.plot(x, [parse_float(r.get("weighted_hamming_gap")) for r in ckpt_rows], marker="o", linewidth=1)
            ax.axhline(parse_float(summary_rows[0].get("weighted_hamming_gap")) if summary_rows else np.nan, color="black", linestyle="--", linewidth=1, label="R0")
            ax.axhline(0.28913826622068883, color="tab:green", linestyle=":", linewidth=1, label="Final D4/V3 reference")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=90, fontsize=6)
            ax.set_ylabel("weighted_hamming_gap")
            ax.legend(fontsize=8)
            save(fig, "weighted_gap_vs_checkpoint.png")

            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            ax.scatter([parse_float(r.get("weighted_hamming_gap")) for r in ckpt_rows], [parse_float(r.get("frozen_ctm_stolen_key_eer")) for r in ckpt_rows], s=28)
            ax.axhline(0.07289326765188835, color="black", linestyle="--", linewidth=1, label="main CTM")
            ax.axhline(0.07283251231527092, color="tab:green", linestyle=":", linewidth=1, label="V3 best")
            ax.set_xlabel("weighted_hamming_gap")
            ax.set_ylabel("frozen_ctm_stolen_key_eer")
            ax.legend(fontsize=8)
            save(fig, "ctm_eer_vs_weighted_gap.png")

            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            ax.scatter([parse_float(r.get("full1024_gate_eer")) for r in ckpt_rows], [parse_float(r.get("frozen_ctm_stolen_key_eer")) for r in ckpt_rows], s=28)
            ax.axvline(0.07816091954022988, color="black", linestyle="--", linewidth=1, label="gate guardrail")
            ax.axhline(0.07289326765188835, color="tab:green", linestyle=":", linewidth=1, label="CTM guardrail")
            ax.set_xlabel("full1024_gate_eer")
            ax.set_ylabel("frozen_ctm_stolen_key_eer")
            ax.legend(fontsize=8)
            save(fig, "gate_vs_ctm_eer.png")

        guard_rows = read_csv_rows(guard_path) if guard_path.exists() else []
        if guard_rows:
            checks = ["unknown_key_pass", "revocation_pass", "bit_flip_pass", "full1024_gate_pass", "allpairs_pass", "overlap_pass", "frozen_ctm_pass"]
            matrix = []
            labels = []
            for row in guard_rows:
                if str(row.get("group_name")) in {"R0_eval", "Z0_no_train_export"}:
                    continue
                labels.append(f"{row.get('group_name')}\n{row.get('checkpoint_tag')}")
                matrix.append([1.0 if str(row.get(key)).lower() == "true" else 0.0 for key in checks])
            if matrix:
                fig, ax = plt.subplots(figsize=(8.5, max(4, len(matrix) * 0.28)))
                ax.imshow(np.asarray(matrix), cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
                ax.set_xticks(np.arange(len(checks)))
                ax.set_xticklabels(checks, rotation=45, ha="right", fontsize=7)
                ax.set_yticks(np.arange(len(labels)))
                ax.set_yticklabels(labels, fontsize=5)
                save(fig, "guardrail_heatmap.png")
    except Exception as exc:
        status["errors"].append(f"plot generation failed: {type(exc).__name__}: {exc}")
    _save_status(root / "plot_status.json", status)
    return status


if __name__ == "__main__":
    print(generate_plots())
