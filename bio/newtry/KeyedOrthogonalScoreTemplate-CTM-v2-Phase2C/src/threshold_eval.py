from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import (
    CANDIDATES,
    PASS_BALANCED_ERROR,
    PASS_FAR_FRR_GAP,
    PASS_FINAL_FAR,
    PASS_FINAL_FRR,
    PRIMARY_PROTOCOL,
    RESULTS_DIR,
    write_csv,
)
from .impostor_tail_thresholds import compute_raw_thresholds
from .metrics import auc_lower_scores, eer_threshold, far_frr_at
from .score_io import load_variant_scores
from .threshold_protocol_registry import threshold_protocols


def _quantile_threshold(scores: np.ndarray, target_far: float) -> float:
    return float(np.quantile(scores, target_far, method="linear"))


def _threshold_for_protocol(candidate: str, proto: dict[str, Any], data: dict[str, pd.DataFrame], raw_thresholds: dict[tuple[str, str], dict[str, Any]]) -> tuple[float, str, Any]:
    name = proto["protocol"]
    if proto["score_variant"] == "raw" and (candidate, name) in raw_thresholds:
        row = raw_thresholds[(candidate, name)]
        return float(row["threshold"]), str(row["source"]), row["target_far"]
    target = float(proto.get("target_far", 0.010))
    dev = pd.concat([data["calibration"], data["validation"]], ignore_index=True)
    threshold = _quantile_threshold(dev.loc[dev["label"] == 0, "score"].to_numpy(float), target)
    return threshold, f"{proto['score_variant']}_dev_union_impostor_quantile", target


def run_threshold_eval() -> dict[str, Any]:
    raw_thresholds = compute_raw_thresholds()
    protocols = threshold_protocols()
    all_rows: list[dict[str, Any]] = []
    for cand in CANDIDATES:
        cand_rows: list[dict[str, Any]] = []
        for proto in protocols:
            variant = proto["score_variant"]
            data = {split: load_variant_scores(cand, split, variant) for split in ("calibration", "validation", "final_test", "final_allpairs")}
            threshold, source, target_far = _threshold_for_protocol(cand, proto, data, raw_thresholds)
            dev = pd.concat([data["calibration"], data["validation"]], ignore_index=True)
            dev_far, dev_frr = far_frr_at(dev["score"].to_numpy(float), dev["label"].to_numpy(int), threshold)
            final = data["final_test"]
            final_far, final_frr = far_frr_at(final["score"].to_numpy(float), final["label"].to_numpy(int), threshold)
            final_eer, final_thr, _, _ = eer_threshold(final["score"].to_numpy(float), final["label"].to_numpy(int))
            allpairs_eer, _, _, _ = eer_threshold(data["final_allpairs"]["score"].to_numpy(float), data["final_allpairs"]["label"].to_numpy(int))
            balanced = (final_far + final_frr) * 0.5
            gap = abs(final_far - final_frr)
            row = {
                "candidate": cand,
                "score_variant": variant,
                "threshold_protocol": proto["protocol"],
                "threshold": threshold,
                "threshold_source": source,
                "target_far": target_far,
                "dev_far": dev_far,
                "dev_frr": dev_frr,
                "final_far": final_far,
                "final_frr": final_frr,
                "final_balanced_error": balanced,
                "final_far_frr_gap": gap,
                "final_optimal_eer_reference": final_eer,
                "final_optimal_threshold_reference": final_thr,
                "final_auc_reference": auc_lower_scores(final["score"].to_numpy(float), final["label"].to_numpy(int)),
                "allpairs_eer_reference": allpairs_eer,
                "threshold_transfer_pass": bool(balanced <= PASS_BALANCED_ERROR and gap <= PASS_FAR_FRR_GAP and final_frr <= PASS_FINAL_FRR and final_far <= PASS_FINAL_FAR),
                "primary_protocol": bool(proto["protocol"] == PRIMARY_PROTOCOL),
                "final_test_used_for_threshold": False,
            }
            cand_rows.append(row)
            all_rows.append(row)
        write_csv(RESULTS_DIR / cand / "threshold_protocol_eval.csv", cand_rows)
    write_csv(RESULTS_DIR / "threshold_protocol_eval_summary.csv", all_rows)
    return {"rows": all_rows, "any_threshold_transfer_pass": bool(any(row["threshold_transfer_pass"] for row in all_rows)), "final_test_used_for_threshold": False}
