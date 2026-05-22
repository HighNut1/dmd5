from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .ksp_matcher import score_candidate_split
from .sketch_spec import candidate_by_name


def run_unknown_key_eval(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name in candidate_names:
        if name == "O0_G2_oracle_reference" or not name.startswith("Q"):
            payload = {
                "candidate": name,
                "unknown_key_EER": 1.0,
                "FAR_at_genuine_threshold": 1.0,
                "unknown_key_pass": False,
                "reason": "not a protected quantized KSP template",
                "final_test_used_for_selection": False,
            }
            write_json(RESULTS_DIR / name / "unknown_key_eval.json", payload)
            rows.append(payload)
            continue
        scores, labels = score_candidate_split(name, "final_test", wrong_key=True, write_table=False)
        import json

        metrics = json.loads((RESULTS_DIR / name / "threshold_metrics.json").read_text(encoding="utf-8"))
        threshold = float(metrics["dev_union"]["threshold"])
        accept = scores <= threshold
        genuine = labels == 1
        impostor = labels == 0
        wrong_genuine_accept = float(np.mean(accept[genuine])) if np.any(genuine) else 1.0
        wrong_impostor_accept = float(np.mean(accept[impostor])) if np.any(impostor) else 1.0
        payload = {
            "candidate": name,
            "unknown_key_EER": wrong_genuine_accept,
            "FAR_at_genuine_threshold": wrong_impostor_accept,
            "wrong_key_genuine_score_mean": float(np.mean(scores[genuine])),
            "wrong_key_impostor_score_mean": float(np.mean(scores[impostor])),
            "unknown_key_pass": bool(wrong_genuine_accept <= 0.001),
            "final_test_used_for_selection": False,
        }
        write_json(RESULTS_DIR / name / "unknown_key_eval.json", payload)
        rows.append(payload)
    write_csv(RESULTS_DIR / "security_unknown_key_summary.csv", rows)
    return {"rows": rows}

