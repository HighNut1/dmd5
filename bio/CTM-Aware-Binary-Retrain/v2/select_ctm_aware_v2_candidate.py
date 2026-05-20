from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_ctm_aware_v2_resources import RESULTS_DIR, parse_float, write_csv, write_json


SUMMARY_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "lr",
    "lambda_g",
    "lambda_i",
    "lambda_tail",
    "lambda_margin",
    "lambda_preserve",
    "m_imp",
    "m_gap",
    "margin",
    "topK_genuine",
    "topK_impostor",
    "num_genuine_pairs_mean",
    "num_impostor_pairs_mean",
    "num_hard_genuine_mean",
    "num_hard_impostor_mean",
    "pair_loss_active_ratio",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "selected_bit_genuine_distance",
    "selected_bit_impostor_distance",
    "selected_bit_quality_gap",
    "weighted_hamming_genuine_mean",
    "weighted_hamming_impostor_mean",
    "weighted_hamming_gap",
    "hard_genuine_mean",
    "hard_impostor_mean",
    "genuine_p90",
    "impostor_p10",
    "tail_gap",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]

ROLE_PRIORITY = {
    "ctm_aware_v2_strong_candidate": 0,
    "deploy_hardpair_candidate": 1,
    "safe_tail_gap_improvement": 2,
    "hard_pair_working_but_guardrail_failed": 3,
    "preservation_needed_evidence": 5,
    "hard_pair_no_effect": 6,
    "not_candidate": 7,
    "hard_pair_unstable": 8,
    "security_failed": 8,
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
        and str(row.get("eval_status", "ok")) == "ok"
    ]


def _candidate_status(role: str, group_name: str, eval_status: str = "ok") -> str:
    if group_name in {"R0_eval", "Z0_no_train_export"}:
        return "reference"
    if eval_status != "ok":
        return "eval_failed"
    if role in {"ctm_aware_v2_strong_candidate", "deploy_hardpair_candidate", "safe_tail_gap_improvement"}:
        return "candidate"
    if role in {"hard_pair_unstable", "security_failed"}:
        return "rejected"
    return "diagnostic_only"


def _pair_aggregate(pair_rows: list[dict[str, Any]], group_name: str, batch_idx: int) -> dict[str, Any]:
    selected = [
        row
        for row in pair_rows
        if str(row.get("group_name")) == str(group_name)
        and parse_float(row.get("batch_idx")) <= float(batch_idx)
    ]
    if not selected:
        return {
            "num_genuine_pairs_mean": math.nan,
            "num_impostor_pairs_mean": math.nan,
            "num_hard_genuine_mean": math.nan,
            "num_hard_impostor_mean": math.nan,
            "pair_loss_active_ratio": math.nan,
        }
    return {
        "num_genuine_pairs_mean": float(sum(parse_float(row.get("num_genuine_pairs")) for row in selected) / len(selected)),
        "num_impostor_pairs_mean": float(sum(parse_float(row.get("num_impostor_pairs")) for row in selected) / len(selected)),
        "num_hard_genuine_mean": float(sum(parse_float(row.get("num_hard_genuine")) for row in selected) / len(selected)),
        "num_hard_impostor_mean": float(sum(parse_float(row.get("num_hard_impostor")) for row in selected) / len(selected)),
        "pair_loss_active_ratio": float(sum(1.0 if _as_bool(row.get("pair_loss_active")) else 0.0 for row in selected) / len(selected)),
    }


def _mark_preservation_evidence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    preserve = [row for row in rows if str(row.get("group_name")) in {"H1_hard_impostor_gap", "H2_hard_genuine_impostor", "H3_tail_gap", "H4_tail_gap_margin", "H6_topK_sensitivity"}]
    no_preserve = [row for row in rows if str(row.get("group_name")) == "H5_tail_gap_no_preserve_diagnostic"]
    if not preserve or not no_preserve:
        return rows
    best_preserve_flip = min(parse_float(row.get("bit_flip_vs_R0")) for row in preserve)
    best_preserve_gate = min(parse_float(row.get("full1024_gate_eer")) for row in preserve)
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        if str(item.get("group_name")) == "H5_tail_gap_no_preserve_diagnostic":
            c5_flip = parse_float(item.get("bit_flip_vs_R0"))
            c5_gate = parse_float(item.get("full1024_gate_eer"))
            if (c5_flip > best_preserve_flip + 1e-12 or c5_gate > best_preserve_gate + 1e-12) and str(item.get("bqct_role")) not in {
                "ctm_aware_v2_strong_candidate",
                "deploy_hardpair_candidate",
                "safe_tail_gap_improvement",
                "security_failed",
                "hard_pair_unstable",
            }:
                item["bqct_role"] = "preservation_needed_evidence"
                item["notes"] = (str(item.get("notes", "")) + "; no-preserve diagnostic degraded relative to preserve groups").strip("; ")
        out.append(item)
    return out


def build_ctm_aware_summary(rows: list[dict[str, Any]], pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    marked = _mark_preservation_evidence(rows)
    summary: list[dict[str, Any]] = []
    for row in marked:
        batch_idx_float = parse_float(row.get("batch_idx"))
        batch_idx = int(batch_idx_float) if not math.isnan(batch_idx_float) else 0
        item = {field: row.get(field, "") for field in SUMMARY_FIELDS}
        item.update(_pair_aggregate(pair_rows, str(row.get("group_name")), batch_idx))
        item["candidate_status"] = _candidate_status(str(item.get("bqct_role", "not_candidate")), str(item.get("group_name")), str(row.get("eval_status", "ok")))
        summary.append(item)
    return summary


def _best_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    return (
        ROLE_PRIORITY.get(role, 99),
        -int(_as_bool(row.get("deploy_feasible"))),
        -int(_as_bool(row.get("safe_feasible"))),
        -parse_float(row.get("weighted_hamming_gap", -math.inf)),
        -parse_float(row.get("selected_bit_quality_gap", -math.inf)),
        -parse_float(row.get("tail_gap", -math.inf)),
        parse_float(row.get("hard_genuine_mean", math.inf)),
        -parse_float(row.get("hard_impostor_mean", -math.inf)),
        parse_float(row.get("selected_bit_genuine_distance", math.inf)),
        -parse_float(row.get("selected_bit_impostor_distance", -math.inf)),
        parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
        parse_float(row.get("full1024_gate_eer", math.inf)),
        parse_float(row.get("allpairs_eer", math.inf)),
        parse_float(row.get("overlap_proxy", math.inf)),
        parse_float(row.get("bit_flip_vs_R0", math.inf)),
        parse_float(row.get("high_conf_bit_flip_020", math.inf)),
        -parse_float(row.get("pair_loss_active_ratio", -math.inf)),
    )


def select_best_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = _candidate_rows(summary_rows)
    if not candidates:
        return {
            "available": False,
            "group_name": None,
            "checkpoint_tag": None,
            "bqct_role": None,
            "reason": "no evaluated CTM-aware checkpoint",
        }
    best = sorted(candidates, key=_best_sort_key)[0]
    payload = {key: best.get(key) for key in SUMMARY_FIELDS}
    payload.update(
        {
            "available": True,
            "selection_rule": "role priority, deploy/safe feasibility, weighted gap, selected-bit quality, CTM EER, raw gate/allpairs/overlap, security, stability and pair-loss activity",
        }
    )
    return payload


def write_candidate_outputs(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    pair_rows: list[dict[str, Any]] | None = None,
    results_dir: str | Path = RESULTS_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(results_dir)
    pair_rows = pair_rows or []
    summary = build_ctm_aware_summary(rows, pair_rows)
    best = select_best_candidate(summary)
    write_csv(root / "ctm_aware_v2_summary.csv", summary, fieldnames=SUMMARY_FIELDS)
    write_json(root / "best_ctm_aware_v2_candidate.json", best)
    pareto_rows = [
        {
            "method_id": f"ctm_aware_v2::{row.get('group_name')}::{row.get('checkpoint_tag')}",
            "group_name": row.get("group_name"),
            "checkpoint_tag": row.get("checkpoint_tag"),
            "full1024_gate_eer": row.get("full1024_gate_eer"),
            "allpairs_eer": row.get("allpairs_eer"),
            "overlap_proxy": row.get("overlap_proxy"),
            "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer"),
            "unknown_key_eer": row.get("unknown_key_eer"),
            "revocation": row.get("revocation"),
            "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
            "weighted_hamming_gap": row.get("weighted_hamming_gap"),
            "selected_bit_quality_gap": row.get("selected_bit_quality_gap"),
            "tail_gap": row.get("tail_gap"),
            "safe_feasible": row.get("safe_feasible"),
            "deploy_feasible": row.get("deploy_feasible"),
            "bqct_role": row.get("bqct_role"),
        }
        for row in summary
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
    ]
    write_csv(root / "pareto_append_ctm_aware_v2.csv", pareto_rows)
    return summary, best
