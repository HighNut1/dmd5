from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from load_binary_head_resources import PLOTS_DIR, RESULTS_DIR, parse_float, safe_corr, write_json


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _best_embedding_paths(best: dict[str, Any]) -> tuple[Path | None, Path | None]:
    group = best.get("group_name")
    tag = best.get("checkpoint_tag")
    if not group or not tag:
        return None, None
    root = Path(__file__).resolve().parent / "embeddings" / f"{group}_{tag}"
    train = root / "train_embeddings.npz"
    test = root / "test_embeddings.npz"
    return train if train.exists() else None, test if test.exists() else None


def plot_binary_head_v1(config: dict[str, Any]) -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        status = {"plots_skipped": True, "reason": f"{type(exc).__name__}: {exc}"}
        write_json(RESULTS_DIR / "plot_status.json", status)
        return status

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    try:
        best = json.loads((RESULTS_DIR / "best_binary_head_candidate.json").read_text(encoding="utf-8"))
    except Exception:
        best = {}
    train_npz, _ = _best_embedding_paths(best)

    quality_rows = _read_csv(RESULTS_DIR / "per_bit_quality_target.csv") if (RESULTS_DIR / "per_bit_quality_target.csv").exists() else []
    q = np.asarray([parse_float(row.get("q_target")) for row in quality_rows], dtype=np.float64)

    rel = None
    tau = None
    if train_npz is not None:
        with np.load(train_npz, allow_pickle=False) as data:
            if "reliability" in data.files:
                rel = np.mean(np.asarray(data["reliability"], dtype=np.float64), axis=0)
            if "tau" in data.files:
                tau = np.asarray(data["tau"], dtype=np.float64)
    if rel is not None and q.size == rel.size:
        corr = safe_corr(q, rel)
        plt.figure(figsize=(6, 4))
        plt.scatter(q, rel, s=8, alpha=0.6)
        plt.xlabel("per-bit quality target")
        plt.ylabel("learned reliability mean")
        plt.title(f"Reliability vs quality corr={corr:.4f}" if not math.isnan(corr) else "Reliability vs quality")
        plt.tight_layout()
        path = PLOTS_DIR / "reliability_vs_quality.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    if tau is not None:
        plt.figure(figsize=(6, 4))
        plt.hist(tau, bins=40, color="#4C78A8", alpha=0.85)
        tau_max = float(config.get("model", {}).get("tau_max", 0.05))
        plt.axvline(tau_max, color="#D62728", linestyle="--", linewidth=1)
        plt.axvline(-tau_max, color="#D62728", linestyle="--", linewidth=1)
        plt.xlabel("tau")
        plt.ylabel("count")
        plt.title("Tau distribution")
        plt.tight_layout()
        path = PLOTS_DIR / "tau_distribution.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    summary_path = RESULTS_DIR / "ctm_aware_binary_head_v1_summary.csv"
    rows = _read_csv(summary_path) if summary_path.exists() else []
    non_r0 = [row for row in rows if row.get("group_name") != "B0_R0_Z0"]
    if rows:
        labels = [f"{row.get('group_name')}:{row.get('checkpoint_tag')}" for row in rows]
        x = np.arange(len(rows))
        y = np.asarray([parse_float(row.get("weighted_hamming_gap")) for row in rows], dtype=np.float64)
        plt.figure(figsize=(max(8, len(rows) * 0.18), 4))
        plt.plot(x, y, marker=".", linewidth=1)
        plt.axhline(float(config["guardrails"]["r0_weighted_hamming_gap"]), color="#2CA02C", linestyle="--", linewidth=1, label="R0")
        plt.axhline(float(config["guardrails"]["ctm_aware_v3_deploy_repair_ctm_eer"]), color="#9467BD", linestyle=":", linewidth=1, label="v3 deploy EER ref")
        plt.xticks(x[:: max(1, len(x) // 12)], [labels[i] for i in x[:: max(1, len(x) // 12)]], rotation=45, ha="right", fontsize=7)
        plt.ylabel("weighted_hamming_gap")
        plt.title("Weighted gap vs checkpoint")
        plt.legend(fontsize=7)
        plt.tight_layout()
        path = PLOTS_DIR / "weighted_gap_vs_checkpoint.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

        gate = np.asarray([parse_float(row.get("full1024_gate_eer")) for row in rows], dtype=np.float64)
        ctm = np.asarray([parse_float(row.get("frozen_ctm_stolen_key_eer")) for row in rows], dtype=np.float64)
        plt.figure(figsize=(6, 4))
        plt.scatter(gate, ctm, s=18, alpha=0.75)
        plt.axvline(float(config["guardrails"]["raw_full1024_gate_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.xlabel("full1024_gate_eer")
        plt.ylabel("frozen_ctm_stolen_key_eer")
        plt.title("Gate vs CTM EER")
        plt.tight_layout()
        path = PLOTS_DIR / "gate_vs_ctm_eer.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    if best:
        names = ["R0", "margin V3", "CTM-aware v3", "BinaryHead best"]
        ctm_values = [
            float(config["guardrails"]["main_ctm_stolen_key_eer"]),
            float(config["guardrails"]["margin_v3_best_ctm_eer"]),
            float(config["guardrails"]["ctm_aware_v3_deploy_repair_ctm_eer"]),
            parse_float(best.get("frozen_ctm_stolen_key_eer")),
        ]
        gap_values = [
            float(config["guardrails"]["r0_weighted_hamming_gap"]),
            parse_float(best.get("weighted_hamming_gap")),
            parse_float(best.get("weighted_hamming_gap")),
            parse_float(best.get("weighted_hamming_gap")),
        ]
        x = np.arange(len(names))
        width = 0.38
        plt.figure(figsize=(7, 4))
        plt.bar(x - width / 2, ctm_values, width=width, label="CTM EER")
        plt.bar(x + width / 2, gap_values, width=width, label="weighted gap")
        plt.xticks(x, names, rotation=20, ha="right")
        plt.title("Binary Head comparison")
        plt.legend(fontsize=8)
        plt.tight_layout()
        path = PLOTS_DIR / "binary_head_comparison.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    guardrail_path = RESULTS_DIR / "guardrail_eval.csv"
    guard_rows = _read_csv(guardrail_path) if guardrail_path.exists() else []
    if guard_rows:
        checks = ["unknown_key_pass", "revocation_pass", "bit_flip_pass", "full1024_gate_pass", "allpairs_pass", "overlap_pass", "frozen_ctm_pass"]
        mat = np.asarray([[1.0 if str(row.get(check)).lower() == "true" else 0.0 for check in checks] for row in guard_rows], dtype=np.float32)
        plt.figure(figsize=(8, max(4, len(guard_rows) * 0.18)))
        plt.imshow(mat, aspect="auto", interpolation="nearest", cmap="RdYlGn", vmin=0, vmax=1)
        plt.yticks(np.arange(len(guard_rows)), [f"{row.get('group_name')}:{row.get('checkpoint_tag')}" for row in guard_rows], fontsize=6)
        plt.xticks(np.arange(len(checks)), checks, rotation=35, ha="right", fontsize=7)
        plt.title("Guardrail heatmap")
        plt.tight_layout()
        path = PLOTS_DIR / "guardrail_heatmap.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    status = {"plots_skipped": False, "generated": generated}
    write_json(RESULTS_DIR / "plot_status.json", status)
    return status
