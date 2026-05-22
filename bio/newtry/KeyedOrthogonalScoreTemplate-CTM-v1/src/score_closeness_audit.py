from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import EXPECTED_G2_FINAL_EER, RESULTS_DIR, write_csv, write_json


def _corr(a: np.ndarray, b: np.ndarray, method: str) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method=method))


def _top_overlap(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray, genuine: bool, k: int = 100) -> float:
    mask = labels == (1 if genuine else 0)
    if np.sum(mask) == 0:
        return 0.0
    a = scores_a[mask]
    b = scores_b[mask]
    # Hard genuine: high score. Hard impostor: low score.
    order_a = np.argsort(-a if genuine else a, kind="mergesort")[: min(k, a.size)]
    order_b = np.argsort(-b if genuine else b, kind="mergesort")[: min(k, b.size)]
    return float(len(set(order_a.tolist()) & set(order_b.tolist())) / max(1, len(order_a)))


def run_score_closeness(candidate_names: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    oracle_final = pd.read_csv(RESULTS_DIR / "O0_G2_oracle_reference/scores_final_test.csv")
    oracle_all = pd.read_csv(RESULTS_DIR / "O0_G2_oracle_reference/scores_final_allpairs.csv")
    oracle_scores = oracle_final["kost_score"].to_numpy(dtype=np.float64)
    oracle_labels = oracle_final["label"].to_numpy(dtype=np.int8)
    all_oracle = oracle_all["kost_score"].to_numpy(dtype=np.float64)
    for name in candidate_names:
        if name == "O0_G2_oracle_reference":
            row = {
                "candidate": name,
                "Pearson": 1.0,
                "Spearman": 1.0,
                "MAE": 0.0,
                "RMSE": 0.0,
                "soft_MAE": 0.0,
                "ternary_MAE": 0.0,
                "genuine_MAE": 0.0,
                "impostor_MAE": 0.0,
                "top_hard_genuine_rank_overlap": 1.0,
                "top_hard_impostor_rank_overlap": 1.0,
                "final_EER": EXPECTED_G2_FINAL_EER,
                "delta_vs_oracle": 0.0,
                "allpairs_delta_vs_oracle": 0.0,
                "closeness_pass": True,
            }
            write_json(RESULTS_DIR / name / "score_closeness.json", row)
            rows.append(row)
            continue
        cand = pd.read_csv(RESULTS_DIR / name / "scores_final_test.csv")
        cand_all = pd.read_csv(RESULTS_DIR / name / "scores_final_allpairs.csv")
        scores = cand["kost_score"].to_numpy(dtype=np.float64)
        labels = cand["label"].to_numpy(dtype=np.int8)
        diff = scores - oracle_scores[: scores.size]
        final_eer = float(pd.read_csv(RESULTS_DIR / "kost_eval_summary.csv").query("candidate == @name")["final_EER"].iloc[0]) if (RESULTS_DIR / "kost_eval_summary.csv").exists() else None
        allpairs_delta = float(np.mean(np.abs(cand_all["kost_score"].to_numpy(dtype=np.float64) - all_oracle[: len(cand_all)])))
        row = {
            "candidate": name,
            "Pearson": _corr(scores, oracle_scores[: scores.size], "pearson"),
            "Spearman": _corr(scores, oracle_scores[: scores.size], "spearman"),
            "MAE": float(np.mean(np.abs(diff))),
            "RMSE": float(np.sqrt(np.mean(diff**2))),
            "soft_MAE": float(np.mean(np.abs(cand["soft_dist"].to_numpy(dtype=np.float64) - oracle_final["soft_dist"].to_numpy(dtype=np.float64)[: scores.size]))),
            "ternary_MAE": float(np.mean(np.abs(cand["ternary_dist"].to_numpy(dtype=np.float64) - oracle_final["ternary_dist"].to_numpy(dtype=np.float64)[: scores.size]))),
            "genuine_MAE": float(np.mean(np.abs(diff[labels == 1]))),
            "impostor_MAE": float(np.mean(np.abs(diff[labels == 0]))),
            "top_hard_genuine_rank_overlap": _top_overlap(scores, oracle_scores[: scores.size], labels, True),
            "top_hard_impostor_rank_overlap": _top_overlap(scores, oracle_scores[: scores.size], labels, False),
            "final_EER": final_eer,
            "delta_vs_oracle": None if final_eer is None else float(final_eer - EXPECTED_G2_FINAL_EER),
            "allpairs_delta_vs_oracle": allpairs_delta,
            "closeness_pass": bool(((name.startswith(("I0_", "R1_", "H1_")) and float(np.mean(np.abs(diff))) <= 1e-6 and final_eer is not None and abs(final_eer - EXPECTED_G2_FINAL_EER) <= 1e-6)) or (name.startswith(("R2_", "H2_", "H3_", "B", "C")) and final_eer is not None and final_eer < 0.070)),
        }
        write_json(RESULTS_DIR / name / "score_closeness.json", row)
        rows.append(row)
    write_csv(RESULTS_DIR / "score_closeness_summary.csv", rows)
    return {"rows": rows}
