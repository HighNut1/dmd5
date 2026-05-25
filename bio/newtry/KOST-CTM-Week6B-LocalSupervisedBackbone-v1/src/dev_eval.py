"""Development-only evaluation for Week6B candidates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, eer_from_scores, far_frr_balanced, labels_scores, read_csv_dicts, write_csv
from .candidate_registry import CANDIDATES


def _eval_candidate(name: str, max_stability: float) -> dict[str, Any]:
    cal = read_csv_dicts(ROOT / "results" / name / "kost_scores_calibration.csv")
    val = read_csv_dicts(ROOT / "results" / name / "kost_scores_validation.csv")
    cs, cl = labels_scores(cal)
    vs, vl = labels_scores(val)
    ds = np.concatenate([cs, vs])
    dl = np.concatenate([cl, vl])
    dev_eer, dev_t = eer_from_scores(ds, dl)
    _, tc = eer_from_scores(cs, cl)
    _, tv = eer_from_scores(vs, vl)
    far_v, frr_v, bal_v = far_frr_balanced(vs, vl, tc)
    far_c, frr_c, bal_c = far_frr_balanced(cs, cl, tv)
    scale = float(np.percentile(ds, 75) - np.percentile(ds, 25)) if len(ds) else math.nan
    if not math.isfinite(scale) or scale < 1e-9:
        scale = float(np.std(ds)) if len(ds) else 1.0
    stability = abs(tc - tv) / max(scale, 1e-9) if math.isfinite(tc) and math.isfinite(tv) else math.nan
    stable = bool(math.isfinite(stability) and stability <= max_stability)
    return {
        "candidate": name,
        "dev_eer": dev_eer,
        "dev_far": float(np.nanmean([far_v, far_c])),
        "dev_frr": float(np.nanmean([frr_v, frr_c])),
        "dev_balanced": float(np.nanmean([bal_v, bal_c])),
        "dev_threshold": dev_t,
        "threshold_stability": stability,
        "stable": stable,
        "active_overlap": "dev_pairs_only",
        "current_validation": "not_available",
        "num_valid_pairs": int(len(ds)),
    }


def run(config: dict[str, Any]) -> list[dict[str, Any]]:
    max_stability = float(config.get("selection", {}).get("max_threshold_stability", 1.5))
    rows = [_eval_candidate(c["name"], max_stability) for c in CANDIDATES]
    write_csv(
        ROOT / "results/week6b_dev_eval_summary.csv",
        rows,
        ["candidate", "dev_eer", "dev_balanced", "dev_far", "dev_frr", "dev_threshold", "threshold_stability", "stable", "active_overlap", "current_validation", "num_valid_pairs"],
    )
    return rows

