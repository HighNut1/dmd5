from __future__ import annotations

from typing import Any

import numpy as np

from build_multimask_templates import ROOT


def _savefig(path):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_multimask_results(
    quality_rows: list[dict[str, Any]],
    merged_rows: list[dict[str, Any]],
    complementarity_rows: list[dict[str, Any]],
    distance_cache: dict[str, Any],
) -> list[str]:
    skipped: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        return [f"matplotlib_unavailable:{exc!r}"]

    try:
        rows = sorted(merged_rows, key=lambda r: float(r["stolen_key_eer"]))[:30]
        plt.figure(figsize=(12, 5))
        plt.bar(range(len(rows)), [float(r["stolen_key_eer"]) for r in rows])
        plt.xticks(range(len(rows)), [r["config_name"].replace("_", "\n")[:30] for r in rows], rotation=90, fontsize=6)
        plt.ylabel("EER")
        plt.title("Stolen-key EER by mask config")
        _savefig(ROOT / "plots" / "eer_by_mask_config.png")
    except Exception as exc:
        skipped.append(f"eer_by_mask_config:{exc!r}")

    try:
        plt.figure(figsize=(6, 4))
        plt.scatter([float(r["union_coverage_ratio"]) for r in merged_rows], [float(r["stolen_key_eer"]) for r in merged_rows], s=18)
        plt.xlabel("Union coverage")
        plt.ylabel("EER")
        plt.title("EER vs union coverage")
        _savefig(ROOT / "plots" / "eer_vs_union_coverage.png")
    except Exception as exc:
        skipped.append(f"eer_vs_union_coverage:{exc!r}")

    try:
        plt.figure(figsize=(6, 4))
        plt.scatter([float(r["average_pairwise_mask_overlap"]) for r in merged_rows], [float(r["stolen_key_eer"]) for r in merged_rows], s=18)
        plt.xlabel("Average mask overlap")
        plt.ylabel("EER")
        plt.title("EER vs mask overlap")
        _savefig(ROOT / "plots" / "eer_vs_mask_overlap.png")
    except Exception as exc:
        skipped.append(f"eer_vs_mask_overlap:{exc!r}")

    try:
        key = min(distance_cache, key=lambda k: float(np.mean(distance_cache[k]["test_genuine"])))
        data = distance_cache[key]
        plt.figure(figsize=(7, 4))
        plt.hist(data["test_genuine"], bins=40, alpha=0.6, label="genuine")
        plt.hist(data["test_impostor"], bins=40, alpha=0.6, label="impostor")
        plt.legend()
        plt.title("Genuine/impostor distance distribution")
        _savefig(ROOT / "plots" / "genuine_impostor_distance_distribution.png")
    except Exception as exc:
        skipped.append(f"genuine_impostor_distance_distribution:{exc!r}")

    try:
        rows = sorted(complementarity_rows, key=lambda r: int(r["net_error_change"]))[:20]
        plt.figure(figsize=(10, 4))
        plt.bar(range(len(rows)), [int(r["false_accepts_resolved"]) + int(r["false_rejects_resolved"]) for r in rows])
        plt.xticks(range(len(rows)), [r["config_name"].replace("_", "\n")[:28] for r in rows], rotation=90, fontsize=6)
        plt.ylabel("Resolved EER-threshold errors")
        plt.title("Error pairs resolved")
        _savefig(ROOT / "plots" / "error_pair_resolved.png")
    except Exception as exc:
        skipped.append(f"error_pair_resolved:{exc!r}")

    try:
        plt.figure(figsize=(6, 4))
        plt.hist([float(r["quality_score"]) for r in quality_rows], bins=40)
        plt.xlabel("Quality score")
        plt.ylabel("Bits")
        plt.title("Bit quality score histogram")
        _savefig(ROOT / "plots" / "quality_score_hist.png")
    except Exception as exc:
        skipped.append(f"quality_score_hist:{exc!r}")

    try:
        colors = {"low": "green", "medium": "orange", "high": "red"}
        plt.figure(figsize=(6, 4))
        for level in ["low", "medium", "high"]:
            xs = [float(r["revocation"]) for r in merged_rows if r["security_cost_level"] == level]
            ys = [float(r["stolen_key_eer"]) for r in merged_rows if r["security_cost_level"] == level]
            if xs:
                plt.scatter(xs, ys, label=level, s=18, c=colors[level])
        plt.xlabel("Revocation")
        plt.ylabel("Stolen-key EER")
        plt.title("Pareto multimask security")
        plt.legend()
        _savefig(ROOT / "plots" / "pareto_multimask_security.png")
    except Exception as exc:
        skipped.append(f"pareto_multimask_security:{exc!r}")
    return skipped
