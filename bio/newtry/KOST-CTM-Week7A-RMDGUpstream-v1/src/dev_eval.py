"""Development evaluation for Week7A inner splits."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv


def _metrics(score_path: Path, threshold: float) -> dict[str, Any]:
    rows = read_csv_dicts(score_path)
    scores, labels = labels_scores(rows)
    eer, eer_threshold = eer_from_scores(scores, labels)
    far, frr, balanced = far_frr_balanced(scores, labels, threshold)
    return {
        "num_pairs": int(len(scores)),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "far": far,
        "frr": frr,
        "balanced": balanced,
        "scores": scores,
        "labels": labels,
    }


def _threshold_stability(current: dict[str, Any], db1: dict[str, Any]) -> float:
    cur_t = finite_float(current.get("eer_threshold"))
    db1_t = finite_float(db1.get("eer_threshold"))
    scores = np.concatenate([current["scores"], db1["scores"]]) if len(current["scores"]) or len(db1["scores"]) else np.asarray([])
    if not math.isfinite(cur_t) or not math.isfinite(db1_t) or len(scores) == 0:
        return math.nan
    spread = float(np.percentile(scores, 75) - np.percentile(scores, 25))
    return abs(cur_t - db1_t) / max(spread, 1e-6)


def run(config: dict[str, Any], registry: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stable_limit = float(config.get("decision", {}).get("max_threshold_stability", 1.5))
    for group in registry.get("groups", []):
        name = group["group"]
        if group.get("status") == "skipped_unavailable":
            rows.append(
                {
                    "group": name,
                    "current_inner_eer": "",
                    "current_inner_far": "",
                    "current_inner_frr": "",
                    "current_inner_balanced": "",
                    "db1_inner_eer": "",
                    "db1_inner_far": "",
                    "db1_inner_frr": "",
                    "db1_inner_balanced": "",
                    "composite_inner_dev_balanced": "",
                    "threshold_stability": "",
                    "stable": False,
                    "num_valid_pairs": 0,
                    "status": "skipped_unavailable",
                    "notes": group.get("skip_reason", ""),
                }
            )
            continue
        threshold_path = ROOT / "results" / name / "threshold.json"
        current_path = ROOT / "results" / name / "scores_current_inner.csv"
        db1_path = ROOT / "results" / name / "scores_db1_inner.csv"
        if not threshold_path.exists() or not current_path.exists() or not db1_path.exists():
            rows.append(
                {
                    "group": name,
                    "current_inner_eer": "",
                    "current_inner_far": "",
                    "current_inner_frr": "",
                    "current_inner_balanced": "",
                    "db1_inner_eer": "",
                    "db1_inner_far": "",
                    "db1_inner_frr": "",
                    "db1_inner_balanced": "",
                    "composite_inner_dev_balanced": "",
                    "threshold_stability": "",
                    "stable": False,
                    "num_valid_pairs": 0,
                    "status": "missing_scores",
                    "notes": "KOST score files unavailable",
                }
            )
            continue
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        current = _metrics(current_path, threshold)
        db1 = _metrics(db1_path, threshold)
        composite = float(np.nanmean([current["balanced"], db1["balanced"]]))
        stability = _threshold_stability(current, db1)
        stable = bool(math.isfinite(stability) and stability <= stable_limit)
        rows.append(
            {
                "group": name,
                "current_inner_eer": current["eer"],
                "current_inner_far": current["far"],
                "current_inner_frr": current["frr"],
                "current_inner_balanced": current["balanced"],
                "db1_inner_eer": db1["eer"],
                "db1_inner_far": db1["far"],
                "db1_inner_frr": db1["frr"],
                "db1_inner_balanced": db1["balanced"],
                "composite_inner_dev_balanced": composite,
                "threshold_stability": stability,
                "stable": stable,
                "num_valid_pairs": int(current["num_pairs"] + db1["num_pairs"]),
                "status": "evaluated",
                "notes": "threshold fit used current_inner_val + db1_inner_val only",
            }
        )
    write_csv(
        ROOT / "results/week7a_dev_eval_summary.csv",
        rows,
        [
            "group",
            "current_inner_eer",
            "current_inner_far",
            "current_inner_frr",
            "current_inner_balanced",
            "db1_inner_eer",
            "db1_inner_far",
            "db1_inner_frr",
            "db1_inner_balanced",
            "composite_inner_dev_balanced",
            "threshold_stability",
            "stable",
            "num_valid_pairs",
            "status",
            "notes",
        ],
    )
    return rows
