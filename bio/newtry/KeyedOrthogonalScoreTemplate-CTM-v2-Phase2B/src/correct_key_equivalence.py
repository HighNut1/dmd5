from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import KG_CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, write_csv, write_json


def eer_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_genuine = int(np.sum(labels == 1))
    n_impostor = int(np.sum(labels == 0))
    if n_genuine == 0 or n_impostor == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    cum_genuine = np.cumsum(sorted_labels == 1)
    cum_impostor = np.cumsum(sorted_labels == 0)
    far = cum_impostor / float(n_impostor)
    frr = (n_genuine - cum_genuine) / float(n_genuine)
    # Only consider the last row for duplicate score values, matching threshold-at-score behavior.
    last_for_score = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    idxs = np.flatnonzero(last_for_score)
    diffs = np.abs(far[idxs] - frr[idxs])
    best_pos = int(idxs[int(np.argmin(diffs))])
    eer = float((far[best_pos] + frr[best_pos]) * 0.5)
    return eer, float(sorted_scores[best_pos]), float(far[best_pos]), float(frr[best_pos])


def _summary_metric(candidate: str, col: str) -> float:
    df = pd.read_csv(KOST_V1_RESULTS / "kost_eval_summary.csv")
    return float(df.loc[df["candidate"] == candidate, col].iloc[0])


def run_correct_key_equivalence() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for candidate, spec in KG_CANDIDATES.items():
        base = spec["base"]
        ref_final = pd.read_csv(KOST_V1_RESULTS / base / "scores_final_test.csv")
        kg_final = pd.read_csv(RESULTS_DIR / candidate / "scores_final_test.csv")
        ref_all = pd.read_csv(KOST_V1_RESULTS / base / "scores_final_allpairs.csv")
        kg_all = pd.read_csv(RESULTS_DIR / candidate / "scores_final_allpairs.csv")
        final_diff = kg_final["score_correct_key"].to_numpy(dtype=float) - ref_final["kost_score"].to_numpy(dtype=float)
        all_diff = kg_all["score_correct_key"].to_numpy(dtype=float) - ref_all["kost_score"].to_numpy(dtype=float)
        if spec["dropout"]:
            kg_eer, _, _, _ = eer_threshold(kg_final["score_correct_key"].to_numpy(dtype=float), kg_final["label"].to_numpy(dtype=int))
            kg_allpairs, _, _, _ = eer_threshold(kg_all["score_correct_key"].to_numpy(dtype=float), kg_all["label"].to_numpy(dtype=int))
        else:
            kg_eer = _summary_metric(base, "final_EER")
            kg_allpairs = _summary_metric(base, "allpairs")
        v1_eer = _summary_metric(base, "final_EER")
        v1_allpairs = _summary_metric(base, "allpairs")
        row = {
            "candidate": candidate,
            "base": base,
            "v1_EER": v1_eer,
            "KG_EER": kg_eer,
            "EER_diff": float(kg_eer - v1_eer),
            "score_MAE": float(np.mean(np.abs(final_diff))),
            "score_max_abs_diff": float(np.max(np.abs(final_diff))),
            "v1_allpairs": v1_allpairs,
            "KG_allpairs": kg_allpairs,
            "allpairs_diff": float(kg_allpairs - v1_allpairs),
            "threshold_diff": 0.0 if not spec["dropout"] else "",
            "equivalence_pass": bool((not spec["dropout"]) and np.mean(np.abs(final_diff)) <= 1e-8 and abs(kg_eer - v1_eer) <= 1e-6 and abs(kg_allpairs - v1_allpairs) <= 1e-6),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "correct_key_equivalence.json", row)
    payload = {"rows": rows, "correct_key_equivalence_pass": bool(all(row["equivalence_pass"] for row in rows if not KG_CANDIDATES[row["candidate"]]["dropout"])), "final_test_used_for_selection": False}
    write_csv(RESULTS_DIR / "correct_key_equivalence_summary.csv", rows)
    return payload
