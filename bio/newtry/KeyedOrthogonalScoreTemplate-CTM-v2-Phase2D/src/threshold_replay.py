from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATE, PHASE2C_RESULTS, RESULTS_DIR, TARGET_FAR, THRESHOLD_PROTOCOL, write_csv
from .io import load_znorm
from .metrics import far_frr_at


def run_threshold_replay() -> dict[str, Any]:
    expected = pd.read_csv(PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv")
    exp = expected[(expected["candidate"] == CANDIDATE) & (expected["score_variant"] == "z_norm") & (expected["threshold_protocol"] == THRESHOLD_PROTOCOL)].iloc[0]
    cal = load_znorm("calibration")
    val = load_znorm("validation")
    dev = pd.concat([cal, val], ignore_index=True)
    imp = dev.loc[dev["label"] == 0, "score"].to_numpy(float)
    threshold = float(np.quantile(imp, TARGET_FAR, method="linear"))
    dev_far, dev_frr = far_frr_at(dev["score"].to_numpy(float), dev["label"].to_numpy(int), threshold)
    row = {
        "expected_threshold_from_phase2c": float(exp["threshold"]),
        "actual_threshold_phase2d": threshold,
        "threshold_diff": abs(threshold - float(exp["threshold"])),
        "dev_far": dev_far,
        "dev_frr": dev_frr,
        "target_far": TARGET_FAR,
        "final_test_used_for_threshold": False,
        "threshold_replay_pass": bool(abs(threshold - float(exp["threshold"])) <= 1e-8 and abs(dev_far - TARGET_FAR) <= 1e-5),
    }
    write_csv(RESULTS_DIR / "threshold_replay_summary.csv", [row])
    return row
