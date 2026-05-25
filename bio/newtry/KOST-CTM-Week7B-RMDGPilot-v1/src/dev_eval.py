"""Week7B development evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, eer_from_scores, far_frr_balanced, finite_float, labels_scores, read_csv_dicts, read_json, write_csv


def _metrics(score_path: Path, threshold: float) -> dict[str, Any]:
    scores, labels = labels_scores(read_csv_dicts(score_path))
    eer, eer_threshold = eer_from_scores(scores, labels)
    far, frr, balanced = far_frr_balanced(scores, labels, threshold)
    return {"num_pairs": len(scores), "eer": eer, "eer_threshold": eer_threshold, "far": far, "frr": frr, "balanced": balanced, "scores": scores}


def _stability(a: dict[str, Any], b: dict[str, Any]) -> float:
    t1 = finite_float(a.get("eer_threshold"))
    t2 = finite_float(b.get("eer_threshold"))
    scores = np.concatenate([a["scores"], b["scores"]]) if len(a["scores"]) or len(b["scores"]) else np.asarray([])
    if not math.isfinite(t1) or not math.isfinite(t2) or len(scores) == 0:
        return math.nan
    return abs(t1 - t2) / max(float(np.percentile(scores, 75) - np.percentile(scores, 25)), 1e-6)


def run(config: dict[str, Any], registry: dict[str, Any], anchor: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p0_current = math.nan
    for group in registry.get("groups", []):
        name = group["group"]
        if name == "P1_legacy_absolute_anchor_replay":
            if anchor.get("replay_success"):
                rows.append(
                    {
                        "group": name,
                        "current_inner_eer": "",
                        "current_inner_far": "",
                        "current_inner_frr": "",
                        "current_inner_balanced": "",
                        "db1_inner_eer": anchor.get("official_db1_cal_val_eer_recomputed"),
                        "db1_inner_far": "",
                        "db1_inner_frr": "",
                        "db1_inner_balanced": anchor.get("anchor_dev_metric"),
                        "official_db1_dev_balanced": anchor.get("anchor_dev_metric"),
                        "composite_inner_dev_balanced": anchor.get("anchor_dev_metric"),
                        "threshold_stability": "",
                        "current_degradation_vs_P0": "",
                        "stable": True,
                        "status": "anchor_official_db1_only",
                        "notes": anchor.get("notes", ""),
                    }
                )
            else:
                rows.append({"group": name, "status": "skipped_missing", "notes": anchor.get("reason", ""), "stable": False})
            continue
        if group.get("status") in {"skipped_unavailable", "skipped_missing"}:
            rows.append({"group": name, "status": group["status"], "notes": group.get("skip_reason", ""), "stable": False})
            continue
        threshold_path = ROOT / "results" / name / "threshold.json"
        current_path = ROOT / "results" / name / "scores_current_inner.csv"
        db1_path = ROOT / "results" / name / "scores_db1_inner.csv"
        if not threshold_path.exists():
            rows.append({"group": name, "status": "missing_scores", "notes": "threshold/score files missing", "stable": False})
            continue
        threshold = finite_float(read_json(threshold_path).get("threshold"))
        cur = _metrics(current_path, threshold)
        db1 = _metrics(db1_path, threshold)
        composite = float(np.nanmean([cur["balanced"], db1["balanced"]]))
        if name == "P0_week7a_g1_replay":
            p0_current = cur["balanced"]
        degradation = cur["balanced"] - p0_current if math.isfinite(p0_current) else math.nan
        stability = _stability(cur, db1)
        rows.append(
            {
                "group": name,
                "current_inner_eer": cur["eer"],
                "current_inner_far": cur["far"],
                "current_inner_frr": cur["frr"],
                "current_inner_balanced": cur["balanced"],
                "db1_inner_eer": db1["eer"],
                "db1_inner_far": db1["far"],
                "db1_inner_frr": db1["frr"],
                "db1_inner_balanced": db1["balanced"],
                "official_db1_dev_balanced": "",
                "composite_inner_dev_balanced": composite,
                "threshold_stability": stability,
                "current_degradation_vs_P0": degradation,
                "stable": bool(math.isfinite(stability) and stability <= float(config["selection"].get("max_threshold_stability", 1.5))),
                "status": "evaluated",
                "notes": "selection metric uses current_inner + db1_inner; DB1 final excluded",
            }
        )
    write_csv(
        ROOT / "results/week7b_dev_eval_summary.csv",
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
            "official_db1_dev_balanced",
            "composite_inner_dev_balanced",
            "threshold_stability",
            "current_degradation_vs_P0",
            "stable",
            "status",
            "notes",
        ],
    )
    return rows
