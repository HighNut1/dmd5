from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from load_binary_head_v3_resources import PLOTS_DIR, RESULTS_DIR, parse_float, write_json


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_binary_head_v3(config: dict[str, Any]) -> dict[str, Any]:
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
    rows = _read_csv(RESULTS_DIR / "binary_head_v3_summary.csv")
    non_r0 = [row for row in rows if row.get("group_name") != "G0_R0_Z0"]
    if non_r0:
        delta = np.asarray([parse_float(row.get("delta_z_abs_mean")) for row in non_r0], dtype=np.float64)
        tau = np.asarray([parse_float(row.get("tau_abs_mean")) for row in non_r0], dtype=np.float64)
        ctm = np.asarray([parse_float(row.get("frozen_ctm_stolen_key_eer")) for row in non_r0], dtype=np.float64)
        gate = np.asarray([parse_float(row.get("full1024_gate_eer")) for row in non_r0], dtype=np.float64)
        gap = np.asarray([parse_float(row.get("weighted_hamming_gap")) for row in non_r0], dtype=np.float64)
        near_zero = np.asarray([parse_float(row.get("near_zero_ratio_010")) for row in non_r0], dtype=np.float64)
        rel_corr = np.asarray([parse_float(row.get("reliability_quality_corr")) for row in non_r0], dtype=np.float64)

        plt.figure(figsize=(6, 4))
        plt.scatter(delta, ctm, s=18, alpha=0.75)
        plt.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.xlabel("delta_z_abs_mean")
        plt.ylabel("frozen_ctm_eer")
        plt.title("Delta z vs CTM EER")
        plt.tight_layout()
        path = PLOTS_DIR / "delta_z_vs_ctm_eer.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

        plt.figure(figsize=(6, 4))
        plt.scatter(tau, near_zero, s=18, alpha=0.75)
        plt.xlabel("tau_abs_mean")
        plt.ylabel("near_zero_ratio_010")
        plt.title("Tau vs near-zero")
        plt.tight_layout()
        path = PLOTS_DIR / "tau_vs_nearzero.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

        plt.figure(figsize=(6, 4))
        plt.scatter(gate, ctm, s=18, alpha=0.75)
        plt.axvline(float(config["guardrails"]["raw_full1024_gate_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.xlabel("full1024_gate_eer")
        plt.ylabel("frozen_ctm_eer")
        plt.title("Gate vs CTM EER")
        plt.tight_layout()
        path = PLOTS_DIR / "gate_vs_ctm_eer.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

        plt.figure(figsize=(6, 4))
        plt.scatter(gap, ctm, s=18, alpha=0.75)
        plt.axvline(float(config["guardrails"]["r0_weighted_hamming_gap"]), color="#2CA02C", linestyle="--", linewidth=1)
        plt.axhline(float(config["guardrails"]["main_ctm_stolen_key_eer"]), color="#D62728", linestyle="--", linewidth=1)
        plt.xlabel("weighted_hamming_gap")
        plt.ylabel("frozen_ctm_eer")
        plt.title("Weighted gap vs CTM EER")
        plt.tight_layout()
        path = PLOTS_DIR / "weighted_gap_vs_ctm_eer.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

        plt.figure(figsize=(6, 4))
        plt.hist(rel_corr[np.isfinite(rel_corr)], bins=30, color="#4C78A8", alpha=0.85)
        plt.xlabel("reliability_quality_corr")
        plt.ylabel("count")
        plt.title("Reliability shift")
        plt.tight_layout()
        path = PLOTS_DIR / "reliability_shift.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    probe_rows = _read_csv(RESULTS_DIR / "recomputed_ctm_probe.csv")
    if probe_rows:
        frozen = np.asarray([parse_float(row.get("frozen_ctm_eer")) for row in probe_rows], dtype=np.float64)
        recomputed = np.asarray([parse_float(row.get("recomputed_ctm_eer")) for row in probe_rows], dtype=np.float64)
        plt.figure(figsize=(6, 4))
        plt.scatter(frozen, recomputed, s=22, alpha=0.75)
        finite = np.concatenate([frozen, recomputed])
        finite = finite[np.isfinite(finite)]
        if finite.size:
            lo, hi = float(np.min(finite)), float(np.max(finite))
            plt.plot([lo, hi], [lo, hi], color="#666666", linestyle="--", linewidth=1)
        plt.xlabel("frozen_ctm_eer")
        plt.ylabel("recomputed_ctm_eer")
        plt.title("Recomputed vs frozen CTM")
        plt.tight_layout()
        path = PLOTS_DIR / "recomputed_vs_frozen_ctm.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    try:
        best = json.loads((RESULTS_DIR / "best_binary_head_v3_candidate.json").read_text(encoding="utf-8"))
    except Exception:
        best = {}
    if best:
        names = ["R0", "BinaryHead-v1", "BinaryHead-v2", "CTM-aware v3", "BinaryHead-v3"]
        values = [
            float(config["guardrails"]["main_ctm_stolen_key_eer"]),
            float(config["guardrails"]["binary_head_v1_best_ctm_eer"]),
            float(config["guardrails"]["binary_head_v2_best_ctm_eer"]),
            float(config["guardrails"]["ctm_aware_v3_deploy_repair_ctm_eer"]),
            parse_float(best.get("frozen_ctm_stolen_key_eer")),
        ]
        plt.figure(figsize=(7, 4))
        plt.bar(np.arange(len(names)), values, color="#4C78A8")
        plt.xticks(np.arange(len(names)), names, rotation=20, ha="right")
        plt.ylabel("frozen_ctm_eer")
        plt.title("V1/V2/V3 comparison")
        plt.tight_layout()
        path = PLOTS_DIR / "v1_v2_v3_comparison.png"
        plt.savefig(path, dpi=160)
        plt.close()
        generated.append(str(path))

    guard_rows = _read_csv(RESULTS_DIR / "guardrail_eval.csv")
    if guard_rows:
        checks = ["unknown_key_pass", "revocation_pass", "bit_flip_pass", "full1024_gate_pass", "allpairs_pass", "overlap_pass", "frozen_ctm_pass"]
        mat = np.asarray([[1.0 if str(row.get(check)).lower() == "true" else 0.0 for check in checks] for row in guard_rows], dtype=np.float32)
        plt.figure(figsize=(8, max(4, len(guard_rows) * 0.16)))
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
