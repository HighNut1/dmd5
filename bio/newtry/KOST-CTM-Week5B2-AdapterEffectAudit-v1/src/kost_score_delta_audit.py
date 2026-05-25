"""Audit KOST score changes between trained groups and G0."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, WEEK5B, eer_from_distances, read_csv_dicts, read_json, spearman, write_csv, write_json


def _load_scores(group: str, split: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = read_csv_dicts(WEEK5B / "results" / group / f"kost_scores_{split}.csv")
    pair_ids = [r["pair_id"] for r in rows]
    score = np.asarray([float(r["distance"]) for r in rows], dtype=np.float64)
    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int8)
    return pair_ids, score, labels


def run(config: dict[str, Any]) -> dict[str, Any]:
    tol = float(config.get("score_effect_tol", 1e-7))
    g0_threshold = read_json(WEEK5B / "results/G0_no_train_replay/kost_threshold.json")["threshold"]
    rows = []
    for group in config["trained_groups"]:
        threshold = read_json(WEEK5B / "results" / group / "kost_threshold.json")["threshold"]
        split_stats = {}
        score_maes = []
        max_diffs = []
        spears = []
        pair_alignment = True
        eer_diffs = []
        for split in ["calibration", "validation", "final_test"]:
            ids0, s0, y0 = _load_scores("G0_no_train_replay", split)
            ids, s, y = _load_scores(group, split)
            align = ids0 == ids and np.array_equal(y0, y)
            pair_alignment = pair_alignment and align
            diff = s - s0
            mae = float(np.mean(np.abs(diff)))
            mx = float(np.max(np.abs(diff)))
            sp = spearman(s0, s)
            e0, _ = eer_from_distances(s0, y0)
            e, _ = eer_from_distances(s, y)
            score_maes.append(mae)
            max_diffs.append(mx)
            spears.append(sp)
            eer_diffs.append(float(e - e0))
            split_stats[split] = {"score_MAE": mae, "score_max_abs_diff": mx, "score_Spearman": sp, "EER_diff": float(e - e0), "pair_alignment": align}
        final_ids0, final_s0, final_y0 = _load_scores("G0_no_train_replay", "final_test")
        final_ids, final_s, final_y = _load_scores(group, "final_test")
        genuine = final_y == 1
        impostor = final_y == 0
        hard_genuine_move = float(np.max(np.abs((final_s - final_s0)[genuine]))) if genuine.any() else 0.0
        hard_impostor_move = float(np.max(np.abs((final_s - final_s0)[impostor]))) if impostor.any() else 0.0
        effect = bool(pair_alignment and (max(score_maes) > tol or abs(threshold - g0_threshold) > tol or any(abs(x) > 0 for x in eer_diffs)))
        rows.append(
            {
                "group": group,
                "pair_alignment": pair_alignment,
                "score_MAE_vs_G0": max(score_maes),
                "score_max_abs_diff": max(max_diffs),
                "score_Spearman_min": min(spears),
                "threshold_diff": float(threshold - g0_threshold),
                "EER_diff": max(eer_diffs, key=abs),
                "hardest_genuine_score_movement": hard_genuine_move,
                "hardest_impostor_score_movement": hard_impostor_move,
                "score_effect_pass": effect,
                "split_stats": split_stats,
            }
        )
    write_csv(ROOT / "results/kost_score_delta_audit.csv", rows, ["group", "pair_alignment", "score_MAE_vs_G0", "score_max_abs_diff", "score_Spearman_min", "threshold_diff", "EER_diff", "hardest_genuine_score_movement", "hardest_impostor_score_movement", "score_effect_pass"])
    payload = {"rows": rows, "score_effect_pass_any": any(r["score_effect_pass"] for r in rows), "DB2_accessed": False}
    write_json(ROOT / "results/kost_score_delta_audit.json", payload)
    return payload
