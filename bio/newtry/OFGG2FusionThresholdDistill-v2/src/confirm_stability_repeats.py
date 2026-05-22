from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv, write_json
from .paired_delta_analysis import H1_BASELINE_EER


CONFIRM_DIR = RESULTS_DIR / "phase1a_confirm_a1"


def _float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _bool(row: dict[str, Any], key: str) -> bool:
    value = row.get(key)
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    return bool(value)


def run_stability_repeats(eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for row in eval_rows if str(row.get("candidate", "")).startswith("A1_confirm_seed") and row.get("Final-D4 EER") not in ("", None)]
    final = np.asarray([_float(row, "Final-D4 EER", 1.0) for row in rows], dtype=np.float64)
    full = np.asarray([_float(row, "full1024", 1.0) for row in rows], dtype=np.float64)
    allpairs = np.asarray([_float(row, "allpairs", 1.0) for row in rows], dtype=np.float64)
    unknown = np.asarray([_float(row, "unknown", 1.0) for row in rows], dtype=np.float64)
    revocation = np.asarray([_float(row, "revocation", 0.0) for row in rows], dtype=np.float64)
    selected_flip = np.asarray([_float(row, "selected_bit_flip_vs_H1", 1.0) for row in rows], dtype=np.float64)
    new_fa = np.asarray([_float(row, "new_FA", 0.0) for row in rows], dtype=np.float64)
    corrected_fa = np.asarray([_float(row, "corrected_FA", 0.0) for row in rows], dtype=np.float64)
    new_fr = np.asarray([_float(row, "new_FR", 0.0) for row in rows], dtype=np.float64)
    corrected_fr = np.asarray([_float(row, "corrected_FR", 0.0) for row in rows], dtype=np.float64)
    guardrail_new_fa = np.asarray([_float(row, "new_FA_count", 0.0) for row in rows], dtype=np.float64)
    guardrail_corrected_fa = np.asarray([_float(row, "corrected_FA_count", 0.0) for row in rows], dtype=np.float64)
    summary = {
        "num_repeats": int(len(rows)),
        "mean_Final-D4_EER": float(np.mean(final)) if final.size else None,
        "std_Final-D4_EER": float(np.std(final, ddof=0)) if final.size else None,
        "min_Final-D4_EER": float(np.min(final)) if final.size else None,
        "max_Final-D4_EER": float(np.max(final)) if final.size else None,
        "num_repeats_beating_H1": int(np.sum(final < H1_BASELINE_EER)) if final.size else 0,
        "num_repeats_deploy_true": int(sum(_bool(row, "deploy") for row in rows)),
        "num_repeats_paired_delta_pass": int(sum(_bool(row, "paired_delta_pass") for row in rows)),
        "num_repeats_error_transition_pass": int(sum(_bool(row, "error_transition_pass") for row in rows)),
        "mean_full1024": float(np.mean(full)) if full.size else None,
        "mean_allpairs": float(np.mean(allpairs)) if allpairs.size else None,
        "mean_unknown": float(np.mean(unknown)) if unknown.size else None,
        "mean_revocation": float(np.mean(revocation)) if revocation.size else None,
        "mean_selected_bit_flip_vs_H1": float(np.mean(selected_flip)) if selected_flip.size else None,
        "mean_new_FA": float(np.mean(new_fa)) if new_fa.size else None,
        "mean_corrected_FA": float(np.mean(corrected_fa)) if corrected_fa.size else None,
        "mean_new_FR": float(np.mean(new_fr)) if new_fr.size else None,
        "mean_corrected_FR": float(np.mean(corrected_fr)) if corrected_fr.size else None,
        "mean_guardrail_new_FA_count": float(np.mean(guardrail_new_fa)) if guardrail_new_fa.size else None,
        "mean_guardrail_corrected_FA_count": float(np.mean(guardrail_corrected_fa)) if guardrail_corrected_fa.size else None,
        "final_test_used_for_training": False,
    }
    stability_pass = bool(
        summary["num_repeats_beating_H1"] >= 2
        and summary["num_repeats_deploy_true"] >= 2
        and summary["mean_Final-D4_EER"] is not None
        and summary["mean_Final-D4_EER"] < H1_BASELINE_EER
        and summary["mean_allpairs"] <= 0.09278
        and summary["mean_full1024"] <= 0.07816
        and summary["mean_unknown"] <= 0.001
        and summary["mean_revocation"] >= 0.396
        and summary["mean_selected_bit_flip_vs_H1"] <= 0.00025
    )
    summary["stability_pass"] = stability_pass
    write_json(CONFIRM_DIR / "stability_repeat_summary.json", summary)
    write_csv(CONFIRM_DIR / "stability_repeat_summary.csv", [summary])
    return summary
