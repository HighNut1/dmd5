from __future__ import annotations

from typing import Any

import numpy as np

from .fa_fr_analysis import movement
from .load_pair_scores import rows_to_arrays
from .reporting import ROOT, write_csv, write_json
from .robust_fusion_search import fused_score


def categorize(label: int, score: float, threshold: float, ambiguous_width: float, safe_width: float) -> str:
    dist = float(score) - float(threshold)
    if label == 1:
        if dist <= -safe_width:
            return "very_safe_genuine"
        if abs(dist) <= ambiguous_width:
            return "ambiguous_genuine"
        if dist > ambiguous_width:
            return "hard_genuine"
        return "mid_genuine"
    if dist >= safe_width:
        return "very_safe_impostor"
    if abs(dist) <= ambiguous_width:
        return "ambiguous_impostor"
    if dist < -ambiguous_width:
        return "hard_impostor"
    return "mid_impostor"


def run_region_generalization(rows: list[dict[str, Any]], consensus_cfg: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    threshold = float(consensus_cfg["threshold"])
    cand = fused_score(arr, consensus_cfg, threshold)
    global_scores = arr["global"]
    labels = arr["labels"]
    ambiguous_width = float(config.get("ambiguous_width", 0.04))
    safe_width = float(config.get("safe_width", 0.10))
    categories = [categorize(int(label), float(score), threshold, ambiguous_width, safe_width) for label, score in zip(labels, global_scores)]
    out_rows: list[dict[str, Any]] = []
    safe_new = 0
    safe_corrected = 0
    safe_net = 0
    for category in sorted(set(categories)):
        idx = np.asarray([i for i, cat in enumerate(categories) if cat == category], dtype=np.int64)
        if idx.size == 0:
            continue
        move = movement(labels[idx], arr["base_pred"][idx], cand[idx], threshold)
        movement_mean = float(np.mean(cand[idx] - global_scores[idx]))
        row = {
            "category": category,
            "num_pairs": int(idx.size),
            "corrected_FA": move["corrected_FA_count"],
            "new_FA": move["new_FA_count"],
            "corrected_FR": move["corrected_FR_count"],
            "new_FR": move["new_FR_count"],
            "net_error_change": move["net_error_change"],
            "average_score_movement": movement_mean,
        }
        out_rows.append(row)
        if category.startswith("very_safe"):
            safe_new += int(row["new_FA"]) + int(row["new_FR"])
            safe_corrected += int(row["corrected_FA"]) + int(row["corrected_FR"])
            safe_net += int(row["net_error_change"])
    amb_rows = [r for r in out_rows if str(r["category"]).startswith("ambiguous")]
    amb_net = sum(int(r["net_error_change"]) for r in amb_rows)
    safe_harm = bool(safe_net > 0 or safe_new > safe_corrected)
    ambiguous_help = bool(amb_net < 0)
    recommend_margin_gate = bool(ambiguous_help)
    if ambiguous_help and safe_harm:
        reason = "region correction helps near the Final-D4 threshold and perturbs safe pairs; use margin-gated correction"
    elif ambiguous_help:
        reason = "region correction helps near the Final-D4 threshold; margin gating is the safest operating form"
    elif safe_harm:
        reason = "safe-pair perturbation is harmful, but ambiguous pairs did not improve; prefer stronger calibration before deployment"
    else:
        reason = "no strong evidence that margin-gated region correction improves ambiguous pairs"
    report = {
        "recommend_margin_gate_region": bool(recommend_margin_gate),
        "ambiguous_net_error_change": int(amb_net),
        "ambiguous_region_help": ambiguous_help,
        "safe_pair_harm": safe_harm,
        "safe_net_error_change": int(safe_net),
        "safe_new_error_count": int(safe_new),
        "safe_corrected_error_count": int(safe_corrected),
        "reason": reason,
        "consensus_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in consensus_cfg.items()},
    }
    write_csv(ROOT / "results" / "ambiguous_pair_region_effect.csv", out_rows)
    write_json(ROOT / "results" / "margin_gate_recommendation.json", report)
    return report
