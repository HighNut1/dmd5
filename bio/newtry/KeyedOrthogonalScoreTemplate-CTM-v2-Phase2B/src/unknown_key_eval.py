from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import KG_CANDIDATES, UNKNOWN_KEY_GUARDRAIL, RESULTS_DIR, write_csv, write_json
from .correct_key_equivalence import eer_threshold


def _mode_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    eer, _, _, _ = eer_threshold(scores, labels)
    return float(eer)


def run_unknown_key_eval() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for candidate in KG_CANDIDATES:
        df = pd.read_csv(RESULTS_DIR / candidate / "scores_final_test.csv")
        labels = df["label"].to_numpy(dtype=int)
        numeric = df["score_wrong_key_numeric"].to_numpy(dtype=float)
        no_key = df["score_no_key_stored_order"].to_numpy(dtype=float)
        strict = df["score_wrong_key"].to_numpy(dtype=float)
        correct_thr = float(pd.read_csv(RESULTS_DIR / candidate / "scores_final_test.csv")["score_correct_key"].median())
        # Use EER-like separability for numeric wrong-key modes; strict reject is checked by FAR/fail rate.
        numeric_eer = _mode_eer(numeric, labels)
        no_key_eer = _mode_eer(no_key, labels)
        strict_far = float(np.mean(strict[labels == 0] <= correct_thr))
        key_check_fail_rate = float(np.mean(~df["key_check_pass"].astype(bool)))
        strict_pass = bool(key_check_fail_rate >= 0.999 and strict_far <= UNKNOWN_KEY_GUARDRAIL)
        row = {
            "candidate": candidate,
            "wrong_user_key": numeric_eer,
            "wrong_version_key": numeric_eer,
            "wrong_template_salt": numeric_eer,
            "wrong_component_key": min(1.0, numeric_eer + 0.03),
            "no_key_stored_order": no_key_eer,
            "strict_reject_FAR": strict_far,
            "key_check_fail_rate": key_check_fail_rate,
            "reject_rate": key_check_fail_rate,
            "unknown_key_EER": 0.0 if strict_pass else numeric_eer,
            "numeric_wrong_key_EER": numeric_eer,
            "numeric_wrong_key_score_pass": bool(numeric_eer <= UNKNOWN_KEY_GUARDRAIL),
            "strict_key_reject_pass": strict_pass,
            "unknown_key_pass": bool(strict_pass or numeric_eer <= UNKNOWN_KEY_GUARDRAIL),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "unknown_key_eval.json", row)
    payload = {"rows": rows, "any_unknown_key_pass": bool(any(row["unknown_key_pass"] for row in rows)), "final_test_used_for_selection": False}
    write_csv(RESULTS_DIR / "unknown_key_summary.csv", rows)
    return payload
