from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .kost_matcher import score_candidate_split


def run_unknown_key_eval(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        if name.startswith(("O0_", "I0_", "I1_")):
            payload = {
                "candidate": name,
                "unknown_key_EER": 1.0,
                "FAR_at_genuine_threshold": 1.0,
                "unknown_key_pass": False,
                "reason": "oracle/identity diagnostic has no protected key transform",
                "final_test_used_for_selection": False,
            }
        else:
            scores, labels = score_candidate_split(name, "final_test", wrong_key_probe=True, write_table=False)
            metrics = json.loads((RESULTS_DIR / name / "threshold_metrics.json").read_text(encoding="utf-8"))
            threshold = float(metrics["dev_union"]["threshold"])
            accept = scores <= threshold
            genuine = labels == 1
            impostor = labels == 0
            payload = {
                "candidate": name,
                "unknown_key_EER": float(np.mean(accept[genuine])) if np.any(genuine) else 1.0,
                "FAR_at_genuine_threshold": float(np.mean(accept[impostor])) if np.any(impostor) else 1.0,
                "wrong_key_genuine_score_mean": float(np.mean(scores[genuine])) if np.any(genuine) else None,
                "wrong_key_impostor_score_mean": float(np.mean(scores[impostor])) if np.any(impostor) else None,
                "unknown_key_pass": bool((float(np.mean(accept[genuine])) if np.any(genuine) else 1.0) <= 0.001),
                "final_test_used_for_selection": False,
            }
        write_json(RESULTS_DIR / name / "unknown_key_eval.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_unknown_key_summary.csv", rows)
    return {"rows": rows}

