"""zNorm/T11 old-protocol replay gate for the final method lane."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, write_json


PHASE2D_FINAL = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/final_confirm_eval.json"
PHASE2D_ZNORM = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/znorm_replay_summary.csv"
PHASE2D_THRESHOLD = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/threshold_replay_summary.csv"


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def run() -> dict[str, Any]:
    final = json.loads(PHASE2D_FINAL.read_text(encoding="utf-8")) if PHASE2D_FINAL.exists() else {}
    threshold_match = abs(float(final.get("threshold", 999.0)) - (-2.097459635896624)) <= 1e-12
    metrics_match = bool(
        abs(float(final.get("final_far", 1.0)) - 0.07257799671592775) <= 1e-12
        and abs(float(final.get("final_frr", 1.0)) - 0.07142857142857142) <= 1e-12
        and abs(float(final.get("final_balanced_error", 1.0)) - 0.0720032840722496) <= 1e-12
    )
    payload = {
        "score_variant": final.get("score_variant"),
        "threshold_protocol": final.get("threshold_protocol"),
        "threshold": final.get("threshold"),
        "target_far": 0.010,
        "threshold_expected": -2.097459635896624,
        "threshold_match": threshold_match,
        "threshold_transfer_pass": final.get("threshold_transfer_pass") is True,
        "final_far": final.get("final_far"),
        "final_frr": final.get("final_frr"),
        "final_balanced_error": final.get("final_balanced_error"),
        "metrics_match": metrics_match,
        "final_test_used_for_threshold": final.get("final_test_used_for_threshold"),
        "znorm_replay_rows": _csv_rows(PHASE2D_ZNORM),
        "threshold_replay_rows": _csv_rows(PHASE2D_THRESHOLD),
        "fresh_dataset_used_for_tolerance": False,
        "final_or_fresh_data_used_for_tolerance": False,
    }
    payload["znorm_t11_replay_pass"] = bool(
        payload["score_variant"] == "z_norm"
        and payload["threshold_protocol"] == "T11_znorm_imp_far_0p010"
        and threshold_match
        and metrics_match
        and payload["threshold_transfer_pass"]
        and payload["final_test_used_for_threshold"] is False
    )
    if not payload["znorm_t11_replay_pass"]:
        payload["reason"] = "zNorm/T11 old protocol confirm did not match frozen Phase2D metrics"
    write_json(ROOT / "results/znorm_t11_old_protocol_replay_gate.json", payload)
    return payload
