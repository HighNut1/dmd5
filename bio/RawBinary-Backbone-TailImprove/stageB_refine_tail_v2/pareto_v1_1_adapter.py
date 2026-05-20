from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from safety_utils import RESULTS_DIR, parse_float, read_csv_rows, write_csv


PARETO_APPEND_COLUMNS = [
    "method_id",
    "method_name",
    "short_label",
    "method_family",
    "stage",
    "candidate_status",
    "source_name",
    "source_file",
    "notes",
    "stolen_key_eer",
    "unknown_key_eer",
    "revocation",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020",
    "recomputed_stolen_key_eer",
    "d4_selected_bit_flip_vs_R0",
    "fixed_unknown_far",
    "unknown_risk_status",
    "fixed_unknown_far_status",
    "structural_drift_status",
    "safe_feasible",
    "deploy_feasible",
    "pareto_role",
    "v1_1_interpretation",
]


def _safe_float(value: Any) -> float:
    numeric = parse_float(value)
    return numeric if numeric == numeric else math.nan


def _method_id(row: dict[str, Any]) -> str:
    if row.get("source_kind") == "interpolation":
        return f"tailv2_interp_{row['group_name'].lower()}_{str(row['checkpoint_tag']).lower()}"
    return f"tailv2_micro_{row['group_name'].lower()}_{str(row['checkpoint_tag']).lower()}"


def _short_label(row: dict[str, Any]) -> str:
    if row.get("source_kind") == "interpolation":
        alpha = row.get("alpha")
        return f"Mix{int(round(float(alpha) * 100))}" if alpha is not None else "Mix"
    return f"{row['group_name']}-{row['checkpoint_tag']}"


def _pareto_role(row: dict[str, Any]) -> str:
    if row.get("deploy_feasible"):
        return "deploy_candidate"
    if row.get("near_deploy_candidate"):
        return "near_deploy_candidate"
    if row.get("safe_frontier_candidate"):
        return "safe_frontier_candidate"
    if row.get("tradeoff_candidate"):
        return "tradeoff_candidate"
    return "other"


def _interpretation(row: dict[str, Any]) -> str:
    if row.get("deploy_feasible"):
        return "该点同时满足 CTM、overlap、all-pairs、bit flip 与 unknown/revocation guardrail，可作为 deploy 候选。"
    if row.get("near_deploy_candidate"):
        return "该点已满足 unknown、revocation 与 bit flip，只差一个主要指标极小，可视为 near-deploy 候选。"
    if row.get("safe_frontier_candidate"):
        return "该点位于安全可行区域内，并在至少一个关键指标上优于现有参考点。"
    if row.get("tradeoff_candidate"):
        return "该点展示了 CTM、overlap 或 all-pairs 之间的 tradeoff，但未达到最终部署要求。"
    return "该点未形成新的安全可行优势，主要保留为补充对照。"


def build_pareto_append_rows(summary_rows: list[dict[str, Any]], summary_csv_path: str | Path) -> list[dict[str, Any]]:
    append_rows: list[dict[str, Any]] = []
    for row in summary_rows:
        if row.get("source_kind") not in {"interpolation", "microtrain"}:
            continue
        if row.get("candidate_status") == "eval_failed":
            continue
        append_rows.append(
            {
                "method_id": _method_id(row),
                "method_name": f"StageB-Refine-Tail-v2 {row['group_name']} {row['checkpoint_tag']}",
                "short_label": _short_label(row),
                "method_family": "RawBinary refinement",
                "stage": "StageB-Refine-Tail-v2",
                "candidate_status": row.get("candidate_status"),
                "source_name": "stageB_refine_tail_v2_summary",
                "source_file": str(summary_csv_path),
                "notes": str(row.get("notes", "")),
                "stolen_key_eer": _safe_float(row.get("frozen_ctm_stolen_key_eer")),
                "unknown_key_eer": _safe_float(row.get("unknown_key_eer")),
                "revocation": _safe_float(row.get("revocation")),
                "full1024_gate_eer": _safe_float(row.get("full1024_gate_eer")),
                "allpairs_eer": _safe_float(row.get("allpairs_eer")),
                "overlap_proxy": _safe_float(row.get("overlap_proxy")),
                "bit_flip_vs_R0": _safe_float(row.get("bit_flip_vs_R0")),
                "high_conf_bit_flip_020": _safe_float(row.get("high_conf_bit_flip_020_vs_R0")),
                "recomputed_stolen_key_eer": _safe_float(row.get("recomputed_ctm_stolen_key_eer")),
                "d4_selected_bit_flip_vs_R0": _safe_float(row.get("d4_selected_bit_flip_vs_R0")),
                "fixed_unknown_far": math.nan,
                "unknown_risk_status": "safe" if _safe_float(row.get("unknown_key_eer")) <= 0.001 else "risk_or_missing",
                "fixed_unknown_far_status": "missing_no_audit",
                "structural_drift_status": row.get("structural_drift_status", "unknown"),
                "safe_feasible": bool(row.get("safe_feasible", False)),
                "deploy_feasible": bool(row.get("deploy_feasible", False)),
                "pareto_role": _pareto_role(row),
                "v1_1_interpretation": _interpretation(row),
            }
        )
    return append_rows


def write_pareto_append(summary_rows: list[dict[str, Any]], summary_csv_path: str | Path) -> str:
    output_path = RESULTS_DIR / "pareto_append_v1_1.csv"
    rows = build_pareto_append_rows(summary_rows, summary_csv_path)
    write_csv(output_path, rows, PARETO_APPEND_COLUMNS)
    return str(output_path)


def load_pareto_master_v1_1(path: str | Path) -> list[dict[str, str]]:
    return read_csv_rows(path)
