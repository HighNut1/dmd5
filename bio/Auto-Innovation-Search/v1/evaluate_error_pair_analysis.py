from __future__ import annotations

import csv

import numpy as np

from auto_search_common import ROOT, TEST_EMBEDDINGS, build_protocol_by_user, compute_roc_eer_auc, load_embedding_source, write_csv


def _counts(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> tuple[set[int], set[int]]:
    fr = set(np.where(np.asarray(genuine) > float(threshold))[0].tolist())
    fa = set(np.where(np.asarray(impostor) <= float(threshold))[0].tolist())
    return fr, fa


def evaluate_error_pair_analysis() -> list[dict[str, object]]:
    scores = np.load(ROOT / "cache" / "best_pair_scores.npz")
    b_g = scores["baseline_genuine"]
    b_i = scores["baseline_impostor"]
    c_g = scores["candidate_genuine"]
    c_i = scores["candidate_impostor"]
    b_thr = float(compute_roc_eer_auc(b_g, b_i)["eer_threshold"])
    c_thr = float(compute_roc_eer_auc(c_g, c_i)["eer_threshold"])
    b_fr, b_fa = _counts(b_g, b_i, b_thr)
    c_fr, c_fa = _counts(c_g, c_i, c_thr)
    test = load_embedding_source("test", TEST_EMBEDDINGS)
    protocol = build_protocol_by_user(test, impostor_sample_per_user=None)
    row = {
        "config_name": "best_auto_candidate",
        "false_accepts_baseline": int(len(b_fa)),
        "false_rejects_baseline": int(len(b_fr)),
        "false_accepts_candidate": int(len(c_fa)),
        "false_rejects_candidate": int(len(c_fr)),
        "false_accepts_resolved": int(len(b_fa - c_fa)),
        "false_rejects_resolved": int(len(b_fr - c_fr)),
        "new_false_accepts": int(len(c_fa - b_fa)),
        "new_false_rejects": int(len(c_fr - b_fr)),
        "net_error_change": int((len(c_fa) + len(c_fr)) - (len(b_fa) + len(b_fr))),
        "baseline_pair_mean_threshold": b_thr,
        "candidate_pair_mean_threshold": c_thr,
        "resolved_false_accept_examples": "|".join(protocol["impostor_pair_ids"][idx] for idx in sorted(b_fa - c_fa)[:5]),
        "resolved_false_reject_examples": "|".join(protocol["genuine_pair_ids"][idx] for idx in sorted(b_fr - c_fr)[:5]),
    }
    rows = [row]
    write_csv(ROOT / "results" / "candidate_error_pair_analysis.csv", rows)
    return rows


def main() -> None:
    evaluate_error_pair_analysis()


if __name__ == "__main__":
    main()
