from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv
from .guardrail_metrics import H1_TEST_NPZ
from .score_distribution_audit import candidate_test_npz, roc_metrics, selected_distance


PHASE1A_DIR = RESULTS_DIR / "phase1a"


def transition_counts(
    h1_dist: np.ndarray,
    cand_dist: np.ndarray,
    labels: np.ndarray,
    *,
    h1_threshold: float,
    cand_threshold: float,
) -> dict[str, int]:
    h1_accept = h1_dist <= float(h1_threshold)
    cand_accept = cand_dist <= float(cand_threshold)
    genuine = labels == 1
    impostor = labels == 0
    h1_fa = h1_accept & impostor
    cand_fa = cand_accept & impostor
    h1_fr = (~h1_accept) & genuine
    cand_fr = (~cand_accept) & genuine
    return {
        "h1_false_accepts": int(np.sum(h1_fa)),
        "candidate_false_accepts": int(np.sum(cand_fa)),
        "h1_false_rejects": int(np.sum(h1_fr)),
        "candidate_false_rejects": int(np.sum(cand_fr)),
        "corrected_FA": int(np.sum(h1_fa & (~cand_fa))),
        "new_FA": int(np.sum((~h1_fa) & cand_fa)),
        "corrected_FR": int(np.sum(h1_fr & (~cand_fr))),
        "new_FR": int(np.sum((~h1_fr) & cand_fr)),
    }


def movement(h1_dist: np.ndarray, cand_dist: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    genuine = labels == 1
    impostor = labels == 0
    h1_g = h1_dist[genuine]
    c_g = cand_dist[genuine]
    h1_i = h1_dist[impostor]
    c_i = cand_dist[impostor]
    top_g = np.argsort(-h1_g, kind="mergesort")[:20]
    top_i = np.argsort(h1_i, kind="mergesort")[:20]
    return {
        "genuine_score_margin_delta": float(np.mean(c_g) - np.mean(h1_g)),
        "impostor_score_margin_delta": float(np.mean(c_i) - np.mean(h1_i)),
        "hard_genuine_tail_delta": float(np.percentile(c_g, 95) - np.percentile(h1_g, 95)),
        "hard_impostor_tail_delta": float(np.percentile(c_i, 5) - np.percentile(h1_i, 5)),
        "top20_hardest_genuine_movement": float(np.mean(c_g[top_g] - h1_g[top_g])),
        "top20_hardest_impostor_movement": float(np.mean(c_i[top_i] - h1_i[top_i])),
    }


def run_error_pair_transition(
    candidate_names: list[str],
    paired_pass_by_candidate: dict[str, bool],
    *,
    output_dir: Path | None = None,
    phase_subdir: str = "phase1a",
    summary_filename: str = "error_pair_transition_summary.csv",
    details_filename: str = "error_pair_transition_details.csv",
) -> dict[str, Any]:
    out_dir = Path(output_dir or PHASE1A_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    h1_dist, labels = selected_distance(H1_TEST_NPZ)
    h1_threshold = float(roc_metrics(h1_dist, labels)["threshold"])
    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for name in candidate_names:
        path = candidate_test_npz(name, phase_subdir=phase_subdir)
        if not path.exists():
            continue
        cand_dist, cand_labels = selected_distance(path)
        cand_threshold = float(roc_metrics(cand_dist, cand_labels)["threshold"])
        fixed_counts = transition_counts(h1_dist, cand_dist, labels, h1_threshold=h1_threshold, cand_threshold=h1_threshold)
        own_counts = transition_counts(h1_dist, cand_dist, labels, h1_threshold=h1_threshold, cand_threshold=cand_threshold)
        moves = movement(h1_dist, cand_dist, labels)
        corrected = fixed_counts["corrected_FA"] + fixed_counts["corrected_FR"]
        new = fixed_counts["new_FA"] + fixed_counts["new_FR"]
        tail_improved = moves["hard_genuine_tail_delta"] < 0.0 or moves["hard_impostor_tail_delta"] > 0.0
        pass_flag = bool(corrected > new or (tail_improved and paired_pass_by_candidate.get(name, False)))
        summary_rows.append(
            {
                "candidate": name,
                **fixed_counts,
                **moves,
                "candidate_own_threshold": cand_threshold,
                "h1_threshold": h1_threshold,
                "error_transition_pass": pass_flag,
            }
        )
        detail_rows.append({"candidate": name, "mode": "fixed_H1_threshold", **fixed_counts})
        detail_rows.append({"candidate": name, "mode": "candidate_own_EER_threshold", **own_counts})
        detail_rows.append({"candidate": name, "mode": "common_frozen_threshold", **fixed_counts})
    write_csv(out_dir / summary_filename, summary_rows)
    write_csv(out_dir / details_filename, detail_rows)
    return {"rows": summary_rows, "final_test_used_for_training": False, "reference_eval_only": True}
