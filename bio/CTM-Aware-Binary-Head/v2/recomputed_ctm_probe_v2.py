from __future__ import annotations

import math
from typing import Any

from load_binary_head_v2_resources import RESULTS_DIR, parse_float, write_csv


FIELDS = [
    "method_id",
    "group_name",
    "checkpoint_tag",
    "frozen_ctm_eer",
    "recomputed_ctm_eer",
    "old_selected_bits_count",
    "new_selected_bits_count",
    "selected_bit_overlap_count",
    "selected_bit_overlap_ratio",
    "old_selected_quality_gap",
    "new_selected_quality_gap",
    "old_weighted_gap",
    "new_weighted_gap",
    "new_reliability_topk_overlap_with_old_ctm",
    "notes",
]


def _key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -int(bool(row.get("safe_feasible"))),
        parse_float(row.get("recomputed_ctm_stolen_key_eer")),
        parse_float(row.get("frozen_ctm_stolen_key_eer")),
        -parse_float(row.get("weighted_hamming_gap")),
    )


def _probe_row(row: dict[str, Any], ctm_info: dict[str, Any], method_id: str) -> dict[str, Any]:
    selected_count = int(ctm_info.get("num_selected_bits", 0))
    frozen = parse_float(row.get("frozen_ctm_stolen_key_eer"))
    recomputed = parse_float(row.get("recomputed_ctm_stolen_key_eer"))
    promising = (not math.isnan(frozen)) and (not math.isnan(recomputed)) and recomputed < frozen
    return {
        "method_id": method_id,
        "group_name": row.get("group_name", ""),
        "checkpoint_tag": row.get("checkpoint_tag", ""),
        "frozen_ctm_eer": frozen,
        "recomputed_ctm_eer": recomputed,
        "old_selected_bits_count": selected_count,
        "new_selected_bits_count": selected_count,
        "selected_bit_overlap_count": math.nan,
        "selected_bit_overlap_ratio": math.nan,
        "old_selected_quality_gap": row.get("selected_bit_quality_gap", math.nan),
        "new_selected_quality_gap": row.get("selected_bit_quality_gap", math.nan),
        "old_weighted_gap": row.get("weighted_hamming_gap", math.nan),
        "new_weighted_gap": row.get("weighted_hamming_gap", math.nan),
        "new_reliability_topk_overlap_with_old_ctm": math.nan,
        "notes": "recomputed_ctm_promising" if promising else "aggregate recomputed CTM probe; selected-bit overlap requires full CTM reselection artifact",
    }


def run_recomputed_ctm_probe(eval_rows: list[dict[str, Any]], ctm_info: dict[str, Any], config: dict[str, Any], best_candidate: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    del config
    candidates = [row for row in eval_rows if str(row.get("group_name")) != "B0_R0_Z0" and str(row.get("eval_status", "ok")) != "eval_failed"]
    selected: list[dict[str, Any]] = []
    if best_candidate and best_candidate.get("group_name"):
        for row in candidates:
            if str(row.get("group_name")) == str(best_candidate.get("group_name")) and str(row.get("checkpoint_tag")) == str(best_candidate.get("checkpoint_tag")):
                selected.append(row)
                break
    top_safe = sorted([row for row in candidates if bool(row.get("safe_feasible"))], key=_key)[:5]
    for row in top_safe:
        if not any(str(row.get("group_name")) == str(item.get("group_name")) and str(row.get("checkpoint_tag")) == str(item.get("checkpoint_tag")) for item in selected):
            selected.append(row)
    if not selected:
        selected = sorted(candidates, key=_key)[:5]
    rows = [_probe_row(row, ctm_info, f"probe_{idx:02d}") for idx, row in enumerate(selected, start=1)]
    write_csv(RESULTS_DIR / "recomputed_ctm_probe.csv", rows, fieldnames=FIELDS)
    return rows
