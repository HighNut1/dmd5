from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, PHASE2B_RESULTS, RESULTS_DIR, write_csv
from .metrics import far_frr_at
from .score_io import load_phase2b_scores
from .threshold_protocol_registry import threshold_protocols


def _quantile_threshold(scores: np.ndarray, target_far: float) -> float:
    return float(np.quantile(scores, target_far, method="linear"))


def compute_raw_thresholds() -> dict[tuple[str, str], dict[str, Any]]:
    phase2b_th = pd.read_csv(PHASE2B_RESULTS / "threshold_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    out: dict[tuple[str, str], dict[str, Any]] = {}
    protocols = [p for p in threshold_protocols() if p["score_variant"] == "raw"]
    for cand in CANDIDATES:
        cal = load_phase2b_scores(cand, "calibration")
        val = load_phase2b_scores(cand, "validation")
        dev = pd.concat([cal, val], ignore_index=True)
        cal_i = cal.loc[cal["label"] == 0, "score"].to_numpy(float)
        val_i = val.loc[val["label"] == 0, "score"].to_numpy(float)
        dev_i = dev.loc[dev["label"] == 0, "score"].to_numpy(float)
        for proto in protocols:
            name = proto["protocol"]
            if name == "T0_dev_eer_threshold":
                threshold = float(phase2b_th.loc[cand, "dev_threshold"])
                target_far = ""
                source = "phase2b_dev_eer_hard_tail"
                cal_far, _ = far_frr_at(cal["score"].to_numpy(float), cal["label"].to_numpy(int), threshold)
                val_far, _ = far_frr_at(val["score"].to_numpy(float), val["label"].to_numpy(int), threshold)
            elif proto["family"] == "cal_val_stable":
                target = float(proto["target_far"])
                cal_thr = _quantile_threshold(cal_i, target)
                val_thr = _quantile_threshold(val_i, target)
                combine = proto["combine"]
                threshold = {"min": min(cal_thr, val_thr), "mean": (cal_thr + val_thr) * 0.5, "max": max(cal_thr, val_thr)}[combine]
                target_far = target
                source = f"cal_val_{combine}_impostor_quantile"
                cal_far, _ = far_frr_at(cal["score"].to_numpy(float), cal["label"].to_numpy(int), threshold)
                val_far, _ = far_frr_at(val["score"].to_numpy(float), val["label"].to_numpy(int), threshold)
            else:
                target = float(proto.get("target_far", 0.010))
                threshold = _quantile_threshold(dev_i, target)
                target_far = target
                source = "dev_union_impostor_quantile"
                cal_far, _ = far_frr_at(cal["score"].to_numpy(float), cal["label"].to_numpy(int), threshold)
                val_far, _ = far_frr_at(val["score"].to_numpy(float), val["label"].to_numpy(int), threshold)
            dev_far, dev_frr = far_frr_at(dev["score"].to_numpy(float), dev["label"].to_numpy(int), threshold)
            row = {
                "candidate": cand,
                "protocol": name,
                "threshold": threshold,
                "source": source,
                "target_far": target_far,
                "dev_far": dev_far,
                "dev_frr": dev_frr,
                "cal_far": cal_far,
                "val_far": val_far,
                "cal_val_gap": abs(cal_far - val_far),
                "threshold_variance": 0.0 if name == "T0_dev_eer_threshold" else float(np.var([cal_far, val_far])),
                "final_test_used_for_threshold": False,
            }
            rows.append(row)
            out[(cand, name)] = row
    write_csv(RESULTS_DIR / "impostor_tail_thresholds.csv", rows)
    return out


def run_impostor_tail_thresholds() -> dict[str, Any]:
    out = compute_raw_thresholds()
    return {"num_thresholds": len(out), "final_test_used_for_threshold": False}
