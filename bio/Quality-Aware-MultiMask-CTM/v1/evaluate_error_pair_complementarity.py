from __future__ import annotations

import json
from typing import Any

import numpy as np

from build_multimask_templates import ROOT, write_csv


def _counts(g: np.ndarray, i: np.ndarray, threshold: float) -> tuple[set[int], set[int]]:
    false_rejects = set(np.where(np.asarray(g) > float(threshold))[0].tolist())
    false_accepts = set(np.where(np.asarray(i) <= float(threshold))[0].tolist())
    return false_rejects, false_accepts


def evaluate_error_pair_complementarity(
    eval_rows: list[dict[str, Any]],
    security_rows: list[dict[str, Any]],
    distance_cache: dict[str, Any],
    test_pairs: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_key = None
    for key in distance_cache:
        if key.startswith("B0_FinalD4_single::quality_weighted::single"):
            baseline_key = key
            break
    if baseline_key is None:
        for key in distance_cache:
            if key.startswith("B0_FinalD4_single::"):
                baseline_key = key
                break
    rows: list[dict[str, Any]] = []
    if baseline_key is None:
        write_csv(ROOT / "results" / "error_pair_complementarity.csv", rows)
        return rows
    base = distance_cache[baseline_key]
    b_fr, b_fa = _counts(base["test_genuine"], base["test_impostor"], float(base["threshold_at_eer"]))
    security_names = {row["config_name"] for row in security_rows}
    for row in eval_rows:
        if int(row["K"]) <= 1 or row["config_name"] not in security_names:
            continue
        key = f"{row['config_name']}::{row['distance_weighting']}::{row['fusion_method']}"
        if key not in distance_cache:
            continue
        cand = distance_cache[key]
        c_fr, c_fa = _counts(cand["test_genuine"], cand["test_impostor"], float(cand["threshold_at_eer"]))
        fa_resolved = b_fa - c_fa
        fr_resolved = b_fr - c_fr
        new_fa = c_fa - b_fa
        new_fr = c_fr - b_fr
        examples = {
            "resolved_false_accept_pair_ids": [test_pairs["impostor_pair_ids"][idx] for idx in sorted(fa_resolved)[:5]],
            "resolved_false_reject_pair_ids": [test_pairs["genuine_pair_ids"][idx] for idx in sorted(fr_resolved)[:5]],
        }
        rows.append(
            {
                "config_name": row["config_name"],
                "fusion_method": row["fusion_method"],
                "distance_weighting": row["distance_weighting"],
                "false_accepts_baseline": int(len(b_fa)),
                "false_rejects_baseline": int(len(b_fr)),
                "false_accepts_candidate": int(len(c_fa)),
                "false_rejects_candidate": int(len(c_fr)),
                "false_accepts_resolved": int(len(fa_resolved)),
                "false_rejects_resolved": int(len(fr_resolved)),
                "new_false_accepts": int(len(new_fa)),
                "new_false_rejects": int(len(new_fr)),
                "net_error_change": int((len(c_fa) + len(c_fr)) - (len(b_fa) + len(b_fr))),
                "resolved_pair_examples": json.dumps(examples, ensure_ascii=False),
            }
        )
    write_csv(ROOT / "results" / "error_pair_complementarity.csv", rows)
    return rows
