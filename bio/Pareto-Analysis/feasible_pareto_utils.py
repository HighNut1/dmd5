from __future__ import annotations

import math
from typing import Any, Callable

from integrate_unknown_audit import MASTER_TABLE_V1_1_COLUMNS
from metric_schema import BIT_STABILITY_THRESHOLD, REVOCATION_THRESHOLD, UNKNOWN_KEY_THRESHOLD
from pareto_utils import build_pareto_table, frontier_ids
from safety_utils import is_nan, parse_float


EPS = 1e-15
DEFAULT_MAIN_CTM_STOLEN_KEY_EER = 0.07289326765188835
DEFAULT_RAW_FULL1024_GATE = 0.07816091954022988
DEFAULT_RAW_ALLPAIRS = 0.0927801724137931
DEFAULT_RAW_OVERLAP = 0.056689453124999956

SUBTABLE_COLUMNS_V1_1 = [
    "method_id",
    "method_name",
    "method_family",
    "stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "overlap_proxy",
    "bit_flip_vs_R0",
    "safe_feasible",
    "deploy_feasible",
    "unknown_risk_status",
    "structural_drift_status",
    "pareto_role",
    "is_pareto_frontier",
    "dominated_by",
    "dominance_reason",
]

INTERPRETATION_TABLE_COLUMNS_V1_1 = [
    "method_id",
    "method_name",
    "pareto_role",
    "main_strength",
    "main_weakness",
    "safe_feasible",
    "deploy_feasible",
    "why_keep_or_reject",
    "paper_usage",
]

INFEASIBLE_REPORT_COLUMNS_V1_1 = [
    "method_id",
    "method_name",
    "reason_unknown",
    "reason_revocation",
    "reason_auth",
    "reason_structural_drift",
    "final_infeasible_reason",
]

PARETO_TABLE_SPECS_V1_1 = {
    "auth_vs_unknown_v1_1": {
        "metrics": ["stolen_key_eer", "unknown_key_eer"],
        "subset": "all",
    },
    "auth_vs_unknown_feasible_v1_1": {
        "metrics": ["stolen_key_eer", "unknown_key_eer"],
        "subset": "safe_feasible",
    },
    "auth_vs_revocation_feasible_v1_1": {
        "metrics": ["stolen_key_eer", "revocation"],
        "subset": "safe_feasible",
    },
    "overlap_vs_ctm_feasible_v1_1": {
        "metrics": ["overlap_proxy", "stolen_key_eer"],
        "subset": "safe_feasible",
    },
    "bitflip_vs_ctm_v1_1": {
        "metrics": ["bit_flip_vs_R0", "stolen_key_eer"],
        "subset": "all",
    },
}


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row["method_id"] == method_id:
            return row
    return None


def build_reference_values(rows: list[dict[str, Any]]) -> dict[str, float]:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    raw_baseline = _row_by_id(rows, "raw_full1024_baseline")
    main_ctm_stolen = parse_float((main_ctm or {}).get("stolen_key_eer"))
    raw_gate = parse_float((raw_baseline or {}).get("full1024_gate_eer"))
    raw_allpairs = parse_float((raw_baseline or {}).get("allpairs_eer"))
    raw_overlap = parse_float((raw_baseline or {}).get("overlap_proxy"))
    return {
        "main_ctm_stolen_key_eer": (
            DEFAULT_MAIN_CTM_STOLEN_KEY_EER if is_nan(main_ctm_stolen) else main_ctm_stolen
        ),
        "raw_full1024_gate_eer": DEFAULT_RAW_FULL1024_GATE if is_nan(raw_gate) else raw_gate,
        "raw_full1024_allpairs_eer": DEFAULT_RAW_ALLPAIRS if is_nan(raw_allpairs) else raw_allpairs,
        "raw_full1024_overlap_proxy": DEFAULT_RAW_OVERLAP if is_nan(raw_overlap) else raw_overlap,
    }


def evaluate_structural_drift(
    row: dict[str, Any],
    refs: dict[str, float],
) -> tuple[str, str]:
    bit_flip = parse_float(row.get("bit_flip_vs_R0"))
    gate = parse_float(row.get("full1024_gate_eer"))
    allpairs = parse_float(row.get("allpairs_eer"))
    overlap = parse_float(row.get("overlap_proxy"))

    fail_reasons: list[str] = []
    if not is_nan(bit_flip) and bit_flip > 0.05 + EPS:
        fail_reasons.append(f"bit_flip_vs_R0={bit_flip:.12f}>0.05")
    if not is_nan(gate) and gate > refs["raw_full1024_gate_eer"] + 0.002 + EPS:
        fail_reasons.append(
            f"full1024_gate_eer={gate:.12f}>{refs['raw_full1024_gate_eer'] + 0.002:.12f}"
        )
    if not is_nan(allpairs) and allpairs > refs["raw_full1024_allpairs_eer"] + 0.002 + EPS:
        fail_reasons.append(
            f"allpairs_eer={allpairs:.12f}>{refs['raw_full1024_allpairs_eer'] + 0.002:.12f}"
        )
    if not is_nan(overlap) and overlap > refs["raw_full1024_overlap_proxy"] + 0.003 + EPS:
        fail_reasons.append(
            f"overlap_proxy={overlap:.12f}>{refs['raw_full1024_overlap_proxy'] + 0.003:.12f}"
        )
    if fail_reasons:
        return "fail", "|".join(fail_reasons)

    missing_metrics = [
        metric
        for metric, value in {
            "bit_flip_vs_R0": bit_flip,
            "full1024_gate_eer": gate,
            "allpairs_eer": allpairs,
            "overlap_proxy": overlap,
        }.items()
        if is_nan(value)
    ]
    if missing_metrics:
        return "unknown", f"missing_metrics={'|'.join(missing_metrics)}"

    return "pass", "no_obvious_structural_drift"


def evaluate_safe_feasible(row: dict[str, Any]) -> tuple[bool, str]:
    reasons: list[str] = []
    unknown_key_eer = parse_float(row.get("unknown_key_eer"))
    revocation = parse_float(row.get("revocation"))
    fixed_unknown_far = parse_float(row.get("fixed_unknown_far"))
    unknown_risk_status = str(row.get("unknown_risk_status", "")).strip().lower()

    if is_nan(unknown_key_eer):
        return False, "missing_unknown"
    if unknown_key_eer > UNKNOWN_KEY_THRESHOLD + EPS:
        reasons.append(f"unknown_key_eer={unknown_key_eer:.12f}>0.001")

    if is_nan(revocation):
        reasons.append("missing_revocation")
    elif revocation < REVOCATION_THRESHOLD - EPS:
        reasons.append(f"revocation={revocation:.12f}<0.396")

    fixed_far_ok = False
    if not is_nan(fixed_unknown_far):
        fixed_far_ok = fixed_unknown_far <= UNKNOWN_KEY_THRESHOLD + EPS
        if not fixed_far_ok:
            reasons.append(f"fixed_unknown_far={fixed_unknown_far:.12f}>0.001")
    else:
        if abs(unknown_key_eer) <= EPS and unknown_risk_status == "safe":
            fixed_far_ok = True
        else:
            reasons.append("missing_fixed_unknown_far")

    return (not reasons) and fixed_far_ok, "|".join(reasons)


def _is_rawbinary_refinement(row: dict[str, Any]) -> bool:
    return row.get("method_family") == "RawBinary refinement"


def evaluate_deploy_feasible(
    row: dict[str, Any],
    refs: dict[str, float],
) -> tuple[bool, str]:
    reasons: list[str] = []
    if not row.get("safe_feasible", False):
        reasons.append(str(row.get("_safe_feasible_reason", "safe_feasible=false")) or "safe_feasible=false")

    stolen_key_eer = parse_float(row.get("stolen_key_eer"))
    unknown_key_eer = parse_float(row.get("unknown_key_eer"))
    revocation = parse_float(row.get("revocation"))

    if is_nan(stolen_key_eer):
        reasons.append("missing_stolen_key_eer")
    elif stolen_key_eer > refs["main_ctm_stolen_key_eer"] + EPS:
        reasons.append(
            f"stolen_key_eer={stolen_key_eer:.12f}>{refs['main_ctm_stolen_key_eer']:.12f}"
        )

    if is_nan(unknown_key_eer):
        reasons.append("missing_unknown")
    elif unknown_key_eer > UNKNOWN_KEY_THRESHOLD + EPS:
        reasons.append(f"unknown_key_eer={unknown_key_eer:.12f}>0.001")

    if is_nan(revocation):
        reasons.append("missing_revocation")
    elif revocation < REVOCATION_THRESHOLD - EPS:
        reasons.append(f"revocation={revocation:.12f}<0.396")

    if _is_rawbinary_refinement(row):
        bit_flip = parse_float(row.get("bit_flip_vs_R0"))
        gate = parse_float(row.get("full1024_gate_eer"))
        allpairs = parse_float(row.get("allpairs_eer"))
        overlap = parse_float(row.get("overlap_proxy"))
        missing_rawbinary = [
            metric
            for metric, value in {
                "bit_flip_vs_R0": bit_flip,
                "full1024_gate_eer": gate,
                "allpairs_eer": allpairs,
                "overlap_proxy": overlap,
            }.items()
            if is_nan(value)
        ]
        if missing_rawbinary:
            reasons.append("missing_rawbinary_guardrail")
        else:
            if bit_flip > BIT_STABILITY_THRESHOLD + EPS:
                reasons.append(f"bit_flip_vs_R0={bit_flip:.12f}>0.015")
            if gate > refs["raw_full1024_gate_eer"] + EPS:
                reasons.append(
                    f"full1024_gate_eer={gate:.12f}>{refs['raw_full1024_gate_eer']:.12f}"
                )
            if allpairs > refs["raw_full1024_allpairs_eer"] + EPS:
                reasons.append(
                    f"allpairs_eer={allpairs:.12f}>{refs['raw_full1024_allpairs_eer']:.12f}"
                )
            if overlap > refs["raw_full1024_overlap_proxy"] + EPS:
                reasons.append(
                    f"overlap_proxy={overlap:.12f}>{refs['raw_full1024_overlap_proxy']:.12f}"
                )

    return not reasons, "|".join(reasons)


def annotate_feasibility(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    refs = build_reference_values(rows)
    annotated_rows: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        drift_status, drift_reason = evaluate_structural_drift(row, refs)
        row["structural_drift_status"] = drift_status
        row["_structural_drift_reason"] = drift_reason

        safe_feasible, safe_reason = evaluate_safe_feasible(row)
        row["safe_feasible"] = safe_feasible
        row["_safe_feasible_reason"] = safe_reason

        deploy_feasible, deploy_reason = evaluate_deploy_feasible(row, refs)
        row["deploy_feasible"] = deploy_feasible
        row["_deploy_feasible_reason"] = deploy_reason
        annotated_rows.append(row)
    return annotated_rows, refs


def _subset_rows(
    rows: list[dict[str, Any]],
    subset_name: str,
) -> list[dict[str, Any]]:
    if subset_name == "all":
        return rows
    if subset_name == "safe_feasible":
        return [row for row in rows if row.get("safe_feasible", False)]
    if subset_name == "deploy_feasible":
        return [row for row in rows if row.get("deploy_feasible", False)]
    raise ValueError(f"Unsupported subset: {subset_name}")


def build_pareto_tables_v1_1(rows: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]]]:
    tables: dict[str, list[dict[str, Any]]] = {}
    for table_name, spec in PARETO_TABLE_SPECS_V1_1.items():
        subset_rows = _subset_rows(rows, spec["subset"])
        tables[table_name] = build_pareto_table(subset_rows, table_name, spec["metrics"])

    deploy_frontier_table = build_pareto_table(
        _subset_rows(rows, "deploy_feasible"),
        "auth_vs_unknown_deploy_v1_1",
        ["stolen_key_eer", "unknown_key_eer"],
    )
    tables["auth_vs_unknown_deploy_v1_1"] = deploy_frontier_table

    frontier_sets = {
        table_name: set(frontier_ids(table))
        for table_name, table in tables.items()
    }
    frontier_sets["safe_any"] = (
        frontier_sets.get("auth_vs_unknown_feasible_v1_1", set())
        | frontier_sets.get("auth_vs_revocation_feasible_v1_1", set())
        | frontier_sets.get("overlap_vs_ctm_feasible_v1_1", set())
    )
    frontier_sets["all_any"] = set().union(*frontier_sets.values()) if frontier_sets else set()
    return tables, frontier_sets


def _rawbinary_tradeoff_condition(row: dict[str, Any], main_ctm: dict[str, Any] | None) -> bool:
    if not _is_rawbinary_refinement(row) or main_ctm is None:
        return False
    stolen_key_eer = parse_float(row.get("stolen_key_eer"))
    overlap = parse_float(row.get("overlap_proxy"))
    main_stolen = parse_float(main_ctm.get("stolen_key_eer"))
    main_overlap = parse_float(main_ctm.get("overlap_proxy"))
    if any(is_nan(value) for value in [stolen_key_eer, overlap, main_stolen, main_overlap]):
        return False
    better_ctm_worse_overlap = stolen_key_eer < main_stolen - EPS and overlap > main_overlap + EPS
    better_overlap_worse_ctm = overlap < main_overlap - EPS and stolen_key_eer > main_stolen + EPS
    return better_ctm_worse_overlap or better_overlap_worse_ctm


def assign_pareto_roles(
    rows: list[dict[str, Any]],
    frontier_sets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    assigned_rows: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        method_id = row["method_id"]
        unknown_key_eer = parse_float(row.get("unknown_key_eer"))
        fixed_unknown_far = parse_float(row.get("fixed_unknown_far"))
        revocation = parse_float(row.get("revocation"))
        stolen_key_eer = parse_float(row.get("stolen_key_eer"))
        main_stolen = parse_float((main_ctm or {}).get("stolen_key_eer"))

        role = "other"
        if method_id == "main_reliability_chaotic_ctm":
            role = "main_safe_solution"
        elif method_id == "raw_full1024_baseline":
            role = "reference_point"
        elif method_id == "postprocess_correction_low_eer_unsafe":
            role = "informative_but_infeasible"
        elif (
            not is_nan(unknown_key_eer)
            and unknown_key_eer > UNKNOWN_KEY_THRESHOLD + EPS
            and not is_nan(fixed_unknown_far)
            and fixed_unknown_far > UNKNOWN_KEY_THRESHOLD + EPS
        ):
            role = "unsafe_low_eer_point"
        elif method_id == "trainable_protected_template_module" or (
            not is_nan(revocation)
            and revocation >= REVOCATION_THRESHOLD - EPS
            and not is_nan(stolen_key_eer)
            and not is_nan(main_stolen)
            and stolen_key_eer > main_stolen + 0.02
        ):
            role = "high_revocation_but_low_auth"
        elif _rawbinary_tradeoff_condition(row, main_ctm):
            role = "rawbinary_tradeoff_point"
        elif row.get("safe_feasible", False) and method_id in frontier_sets.get("safe_any", set()):
            role = "safe_frontier_point"
        elif method_id not in frontier_sets.get("all_any", set()):
            role = "dominated_point"
        row["pareto_role"] = role
        assigned_rows.append(row)
    return assigned_rows


def _special_interpretation(method_id: str) -> str | None:
    special = {
        "postprocess_correction_low_eer_unsafe": (
            "EER 最低，但 unknown-key EER bootstrap 稳定高于 guardrail，fixed FAR 为 0，且结构漂移明显；保留为诊断点，不作为最终候选。"
        ),
        "main_reliability_chaotic_ctm": (
            "当前主 CTM，unknown=0 且 revocation 达线，是安全可行区域内的平衡主方案。"
        ),
        "postprocess_correction_safe_refine": (
            "unknown-key 已回到安全范围，但认证收益回吐且结构仍不够稳，只能算保守修正点。"
        ),
        "freezebn_shortstep_best": (
            "CTM EER 更低且 bit flip 很小，但 overlap 高于主 CTM，体现 RawBinary 微调中的 tradeoff。"
        ),
        "light_rank_imp_tail_point": (
            "overlap 优于主 CTM 且 gate 追平 baseline，但 stolen-key EER 略高于主 CTM，体现另一侧 tradeoff。"
        ),
        "trainable_protected_template_module": (
            "revocation 很高，但认证误差明显偏大，说明高 revocation 不能替代主认证能力。"
        ),
        "raw_full1024_baseline": "原始 1024 位 hard-binary baseline，用作 gate、all-pairs 与 overlap 参考。",
    }
    return special.get(method_id)


def assign_interpretations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    interpreted_rows: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        special = _special_interpretation(row["method_id"])
        if special:
            row["v1_1_interpretation"] = special
        elif row["pareto_role"] == "safe_frontier_point":
            row["v1_1_interpretation"] = "位于 safe feasible frontier 上，说明它在安全约束内仍保留可比较的折中价值。"
        elif row["pareto_role"] == "dominated_point":
            row["v1_1_interpretation"] = "在当前多目标视角下已被其他点支配，主要保留为参照。"
        elif row["pareto_role"] == "other":
            row["v1_1_interpretation"] = "提供补充对照信息，但不是当前 V1.1 结论中的核心点。"
        else:
            row["v1_1_interpretation"] = "该点对多目标 tradeoff 有参考价值，但不应脱离约束单独解读。"
        interpreted_rows.append(row)
    return interpreted_rows


def finalize_master_rows_v1_1(
    rows: list[dict[str, Any]],
    frontier_sets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    rows = assign_pareto_roles(rows, frontier_sets)
    rows = assign_interpretations(rows)
    rows.sort(key=lambda item: item["method_id"])
    return rows


def serialize_master_rows_v1_1(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized_rows: list[dict[str, Any]] = []
    for row in rows:
        serialized_rows.append({column: row.get(column, "") for column in MASTER_TABLE_V1_1_COLUMNS})
    return serialized_rows


def strip_table_for_output(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in table:
        output_rows.append({column: row.get(column, "") for column in SUBTABLE_COLUMNS_V1_1})
    return output_rows


def build_frontier_interpretation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table_rows: list[dict[str, Any]] = []
    for row in rows:
        method_id = row["method_id"]
        role = row["pareto_role"]
        if method_id == "postprocess_correction_low_eer_unsafe":
            main_strength = "lowest stolen-key EER"
            main_weakness = "unknown-key EER CI above guardrail; structural drift"
            why_keep_or_reject = "keep as informative but infeasible Pareto point, reject as final candidate"
            paper_usage = "security-performance tradeoff evidence"
        elif method_id == "main_reliability_chaotic_ctm":
            main_strength = "balanced safe solution with unknown=0"
            main_weakness = "not lowest possible EER"
            why_keep_or_reject = "keep as the current balanced safe main solution"
            paper_usage = "main method"
        elif method_id == "freezebn_shortstep_best":
            main_strength = "better CTM EER and all-pairs, low bit flip"
            main_weakness = "overlap not improved; recomputed CTM worse"
            why_keep_or_reject = "keep as RawBinary tradeoff evidence, but not yet the final replacement"
            paper_usage = "RawBinary tradeoff evidence"
        elif method_id == "light_rank_imp_tail_point":
            main_strength = "gate matched baseline and overlap improved"
            main_weakness = "CTM EER slightly worse than main CTM"
            why_keep_or_reject = "keep as overlap-side tradeoff evidence, not as the main candidate"
            paper_usage = "overlap-vs-CTM mismatch evidence"
        elif method_id == "trainable_protected_template_module":
            main_strength = "high revocation"
            main_weakness = "poor authentication"
            why_keep_or_reject = "reject as final candidate because revocation alone is insufficient"
            paper_usage = "revocation alone is insufficient evidence"
        elif role == "reference_point":
            main_strength = "baseline reference for raw binary metrics"
            main_weakness = "not the best protected authentication point"
            why_keep_or_reject = "keep as the raw baseline anchor"
            paper_usage = "reference baseline"
        elif role == "safe_frontier_point":
            main_strength = "safe-feasible point on a frontier"
            main_weakness = "not uniformly best across all objectives"
            why_keep_or_reject = "keep as a feasible frontier comparison point"
            paper_usage = "safe-feasible frontier evidence"
        elif role == "dominated_point":
            main_strength = "useful local reference"
            main_weakness = "dominated in current multi-objective view"
            why_keep_or_reject = "reject from main claim set, keep for context"
            paper_usage = "context only"
        else:
            main_strength = "provides supplementary comparison information"
            main_weakness = "not central to the current frontier story"
            why_keep_or_reject = "keep only as supporting context"
            paper_usage = "supporting evidence"

        table_rows.append(
            {
                "method_id": method_id,
                "method_name": row["method_name"],
                "pareto_role": role,
                "main_strength": main_strength,
                "main_weakness": main_weakness,
                "safe_feasible": row["safe_feasible"],
                "deploy_feasible": row["deploy_feasible"],
                "why_keep_or_reject": why_keep_or_reject,
                "paper_usage": paper_usage,
            }
        )
    return table_rows


def _reason_or_blank(reason: str, predicate: Callable[[], bool]) -> str:
    return reason if predicate() else ""


def build_infeasible_points_report(
    rows: list[dict[str, Any]],
    refs: dict[str, float],
) -> list[dict[str, Any]]:
    report_rows: list[dict[str, Any]] = []
    for row in rows:
        if row.get("safe_feasible", False) and row.get("deploy_feasible", False):
            continue
        unknown_key_eer = parse_float(row.get("unknown_key_eer"))
        fixed_unknown_far = parse_float(row.get("fixed_unknown_far"))
        revocation = parse_float(row.get("revocation"))
        stolen_key_eer = parse_float(row.get("stolen_key_eer"))

        reason_unknown = ""
        if is_nan(unknown_key_eer):
            reason_unknown = "missing_unknown"
        elif unknown_key_eer > UNKNOWN_KEY_THRESHOLD + EPS:
            reason_unknown = f"unknown_key_eer={unknown_key_eer:.12f}>0.001"
        elif is_nan(fixed_unknown_far):
            reason_unknown = "missing_fixed_unknown_far"
        elif not is_nan(fixed_unknown_far) and fixed_unknown_far > UNKNOWN_KEY_THRESHOLD + EPS:
            reason_unknown = f"fixed_unknown_far={fixed_unknown_far:.12f}>0.001"

        reason_revocation = ""
        if is_nan(revocation):
            reason_revocation = "missing_revocation"
        elif revocation < REVOCATION_THRESHOLD - EPS:
            reason_revocation = f"revocation={revocation:.12f}<0.396"

        reason_auth = ""
        if is_nan(stolen_key_eer):
            reason_auth = "missing_stolen_key_eer"
        elif stolen_key_eer > refs["main_ctm_stolen_key_eer"] + EPS:
            reason_auth = (
                f"stolen_key_eer={stolen_key_eer:.12f}>{refs['main_ctm_stolen_key_eer']:.12f}"
            )

        reason_structural_drift = ""
        if row.get("structural_drift_status") == "fail":
            reason_structural_drift = str(row.get("_structural_drift_reason", "structural_drift_fail"))
        elif row.get("structural_drift_status") == "unknown":
            reason_structural_drift = str(row.get("_structural_drift_reason", "structural_drift_unknown"))

        reason_tokens: set[str] = set()
        for reason in [row.get("_safe_feasible_reason", ""), row.get("_deploy_feasible_reason", "")]:
            for token in str(reason).split("|"):
                token = token.strip()
                if token:
                    reason_tokens.add(token)
        if reason_structural_drift:
            reason_tokens.add(reason_structural_drift)
        final_infeasible_reason = "|".join(sorted(reason_tokens))
        report_rows.append(
            {
                "method_id": row["method_id"],
                "method_name": row["method_name"],
                "reason_unknown": reason_unknown,
                "reason_revocation": reason_revocation,
                "reason_auth": reason_auth,
                "reason_structural_drift": reason_structural_drift,
                "final_infeasible_reason": final_infeasible_reason,
            }
        )
    return report_rows
