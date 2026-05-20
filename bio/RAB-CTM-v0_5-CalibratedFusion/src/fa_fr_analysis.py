from __future__ import annotations

from typing import Any

from .reporting import ROOT, write_csv, write_json


def error_sets(rows: list[dict[str, Any]], score_key: str, threshold: float, baseline: bool = False) -> tuple[set[str], set[str]]:
    fa: set[str] = set()
    fr: set[str] = set()
    for row in rows:
        is_genuine = int(row["is_genuine"]) == 1
        if baseline:
            pred_match = int(row["final_d4_pred_at_baseline_threshold"]) == 1
        else:
            pred_match = float(row[score_key]) <= float(threshold)
        if not is_genuine and pred_match:
            fa.add(str(row["pair_id"]))
        if is_genuine and not pred_match:
            fr.add(str(row["pair_id"]))
    return fa, fr


def analyze_error_movement(
    rows: list[dict[str, Any]],
    candidate_score_key: str,
    threshold: float,
    candidate_name: str,
    write_outputs: bool = False,
) -> dict[str, Any]:
    base_fa, base_fr = error_sets(rows, "final_d4_score", threshold, baseline=True)
    cand_fa, cand_fr = error_sets(rows, candidate_score_key, threshold, baseline=False)
    corrected_fa = sorted(base_fa - cand_fa)
    corrected_fr = sorted(base_fr - cand_fr)
    new_fa = sorted(cand_fa - base_fa)
    new_fr = sorted(cand_fr - base_fr)
    row = {
        "candidate_name": candidate_name,
        "baseline_FA_count": len(base_fa),
        "baseline_FR_count": len(base_fr),
        "candidate_FA_count": len(cand_fa),
        "candidate_FR_count": len(cand_fr),
        "corrected_FA_count": len(corrected_fa),
        "corrected_FR_count": len(corrected_fr),
        "new_FA_count": len(new_fa),
        "new_FR_count": len(new_fr),
        "net_error_change": (len(cand_fa) + len(cand_fr)) - (len(base_fa) + len(base_fr)),
        "new_FA_minus_corrected_FA": len(new_fa) - len(corrected_fa),
        "corrected_FA_pair_ids": "|".join(corrected_fa[:200]),
        "new_FA_pair_ids": "|".join(new_fa[:200]),
        "corrected_FR_pair_ids": "|".join(corrected_fr[:200]),
        "new_FR_pair_ids": "|".join(new_fr[:200]),
    }
    if write_outputs:
        write_csv(ROOT / "results" / "fa_fr_error_movement.csv", [row])
        write_json(
            ROOT / "results" / "best_candidate_error_pairs.json",
            {
                "candidate_name": candidate_name,
                "corrected_FA_pair_ids": corrected_fa,
                "new_FA_pair_ids": new_fa,
                "corrected_FR_pair_ids": corrected_fr,
                "new_FR_pair_ids": new_fr,
            },
        )
    return row

