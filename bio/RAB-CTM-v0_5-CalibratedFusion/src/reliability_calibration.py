from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from .calibrated_fusion import arrays, block_reliability, operating_metrics, split_rows
from .eval_metrics import roc_eer_auc
from .reporting import ROOT, write_csv, write_json


def _score_weights(stats: dict[str, np.ndarray], coeffs: tuple[float, float, float, float, float, float], w_max: float) -> np.ndarray:
    a, b, c, d, e, f = coeffs
    raw = (
        a * stats["stability"]
        + b * stats["separation"]
        + c * stats["corrected_fa_rate"]
        - d * stats["new_fa_rate"]
        - e * (1.0 - stats["stability"])
        - f * stats["error_overlap"]
    )
    raw = raw - float(np.min(raw))
    raw = raw + 1e-6
    weights = raw / float(np.sum(raw))
    weights = np.minimum(weights, float(w_max))
    weights = weights / float(np.sum(weights) + 1e-6)
    return weights.astype(np.float32)


def _fused(arr: dict[str, np.ndarray], weights: np.ndarray, selected: np.ndarray, alpha: float) -> np.ndarray:
    region = arr["blocks"][:, selected] @ weights[selected]
    return (float(alpha) * arr["global"] + (1.0 - float(alpha)) * region).astype(np.float32)


def run_reliability_calibration(protocol_a_rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    cal = split_rows(protocol_a_rows, "calibration")
    val = split_rows(protocol_a_rows, "validation")
    test = split_rows(protocol_a_rows, "test")
    cal_arr = arrays(cal)
    val_arr = arrays(val)
    test_arr = arrays(test)
    stats = block_reliability(cal)
    coeff_values = config.get("reliability_coeff_values", [0.0, 0.5, 1.0])
    alpha_values = config.get("reliability_alpha", [0.3, 0.5, 0.7])
    K_values = config.get("reliability_K", [6, 8, 10])
    w_max_values = config.get("reliability_w_max", [0.10, 0.15, 0.20])
    grid_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for coeffs in itertools.product(coeff_values, repeat=6):
        if sum(coeffs[:3]) <= 0:
            continue
        for alpha, K, w_max in itertools.product(alpha_values, K_values, w_max_values):
            weights = _score_weights(stats, tuple(float(x) for x in coeffs), float(w_max))
            selected = np.argsort(-weights, kind="stable")[: int(K)]
            if selected.size < int(K):
                continue
            cal_score = _fused(cal_arr, weights, selected, float(alpha))
            genuine = cal_arr["labels"] == 1
            impostor = cal_arr["labels"] == 0
            threshold = float(roc_eer_auc(cal_score[genuine], cal_score[impostor])["threshold"])
            val_score = _fused(val_arr, weights, selected, float(alpha))
            val_metrics = operating_metrics(val_score, val_arr["labels"], threshold, val_arr["base_pred"])
            collapse = float(np.max(weights))
            row = {
                "a": coeffs[0],
                "b": coeffs[1],
                "c": coeffs[2],
                "d": coeffs[3],
                "e": coeffs[4],
                "f": coeffs[5],
                "alpha": alpha,
                "K": K,
                "w_max": w_max,
                "selected_blocks": "|".join(map(str, selected.tolist())),
                "max_block_weight": collapse,
                "reliability_collapse": bool(collapse > float(w_max) + 1e-4),
                "threshold": threshold,
                "validation_operating_error": val_metrics["operating_error"],
                "validation_oracle_eer": val_metrics["oracle_eer"],
                "validation_new_FA_count": val_metrics.get("new_FA_count", 0),
                "validation_corrected_FA_count": val_metrics.get("corrected_FA_count", 0),
            }
            grid_rows.append(row)
            key = (float(row["validation_operating_error"]), int(row["validation_new_FA_count"]) - int(row["validation_corrected_FA_count"]), collapse)
            if best is None or key < best["_key"]:
                best = {**row, "_key": key, "weights": weights.tolist(), "selected": selected.tolist()}
    assert best is not None
    weights = np.asarray(best["weights"], dtype=np.float32)
    selected = np.asarray(best["selected"], dtype=np.int64)
    test_score = _fused(test_arr, weights, selected, float(best["alpha"]))
    test_metrics = operating_metrics(test_score, test_arr["labels"], float(best["threshold"]), test_arr["base_pred"])
    test_row = {k: v for k, v in best.items() if k not in {"_key", "weights", "selected"}}
    test_row.update({"test_operating_error": test_metrics["operating_error"], "test_oracle_eer": test_metrics["oracle_eer"], "test_FA_count": test_metrics["FA_count"], "test_FR_count": test_metrics["FR_count"]})
    write_csv(ROOT / "results" / "reliability_calibration_grid.csv", grid_rows)
    write_csv(ROOT / "results" / "reliability_test_eval.csv", [test_row])
    write_json(ROOT / "results" / "reliability_weights.json", {k: v for k, v in best.items() if k != "_key"})
    return {"best": best, "test": test_row}

