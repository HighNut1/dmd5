from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from feasible_pareto_utils import (
    DEFAULT_MAIN_CTM_STOLEN_KEY_EER,
    DEFAULT_RAW_ALLPAIRS,
    DEFAULT_RAW_FULL1024_GATE,
    DEFAULT_RAW_OVERLAP,
    EPS,
    annotate_feasibility,
)
from integrate_unknown_audit import (
    MASTER_TABLE_V1_1_COLUMNS,
    V1_1_BOOLEAN_FIELDS,
    V1_1_NUMERIC_FIELDS,
    V1_1_TEXT_FIELDS,
)
from metric_schema import (
    BIT_STABILITY_THRESHOLD,
    REVOCATION_THRESHOLD,
    UNKNOWN_KEY_THRESHOLD,
    attach_guardrail_flags,
    canonicalize_row,
)
from pareto_utils import build_pareto_table, frontier_ids
from safety_utils import (
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    append_note,
    is_nan,
    parse_bool,
    parse_float,
    read_csv,
    read_json,
    register_missing_source,
)


MODE_LINE_V1_2 = (
    "PARETO-ANALYSIS-V1.2 MODE: merge StageB-Refine-Tail-v2 append points into "
    "Pareto V1.1; recompute feasible frontier; finalize RawBinary tail-refine "
    "tradeoff conclusion; no training; no old-directory writes."
)

TAIL_V2_ROOT = PROJECT_ROOT.parent / "RawBinary-Backbone-TailImprove" / "stageB_refine_tail_v2"

V1_1_MASTER_TABLE_CSV = RESULTS_DIR / "pareto_master_table_v1_1.csv"
V1_1_DECISION_REPORT_JSON = RESULTS_DIR / "pareto_v1_1_decision_report.json"
V1_1_REPORT_MD = REPORTS_DIR / "pareto_report_v1_1.md"

TAIL_V2_APPEND_CSV = TAIL_V2_ROOT / "results" / "pareto_append_v1_1.csv"
TAIL_V2_SUMMARY_CSV = TAIL_V2_ROOT / "results" / "stageB_refine_tail_v2_summary.csv"
TAIL_V2_DECISION_JSON = TAIL_V2_ROOT / "results" / "stageB_refine_tail_v2_decision_report.json"
TAIL_V2_REPORT_MD = TAIL_V2_ROOT / "reports" / "stageB_refine_tail_v2_report.md"

MASTER_TABLE_V1_2_EXTRA_TEXT_FIELDS = [
    "tail_v2_source_kind",
    "v1_2_interpretation",
    "tail_v2_main_tradeoff_type",
    "merge_origin",
]
MASTER_TABLE_V1_2_EXTRA_NUMERIC_FIELDS = [
    "tail_v2_alpha",
]

MASTER_TABLE_V1_2_COLUMNS = (
    MASTER_TABLE_V1_1_COLUMNS
    + MASTER_TABLE_V1_2_EXTRA_NUMERIC_FIELDS
    + MASTER_TABLE_V1_2_EXTRA_TEXT_FIELDS
)

SUBTABLE_COLUMNS_V1_2 = [
    "method_id",
    "method_name",
    "short_label",
    "method_family",
    "stage",
    "stolen_key_eer",
    "unknown_key_eer",
    "revocation",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "bit_flip_vs_R0",
    "safe_feasible",
    "deploy_feasible",
    "candidate_status",
    "pareto_role",
    "is_pareto_frontier",
    "dominated_by",
    "dominance_reason",
]

PARETO_TABLE_SPECS_V1_2 = {
    "auth_vs_unknown_v1_2": {
        "metrics": ["stolen_key_eer", "unknown_key_eer"],
        "subset": "all",
    },
    "auth_vs_unknown_feasible_v1_2": {
        "metrics": ["stolen_key_eer", "unknown_key_eer"],
        "subset": "safe_feasible",
    },
    "overlap_vs_ctm_v1_2": {
        "metrics": ["overlap_proxy", "stolen_key_eer"],
        "subset": "all",
    },
    "overlap_vs_ctm_feasible_v1_2": {
        "metrics": ["overlap_proxy", "stolen_key_eer"],
        "subset": "safe_feasible",
    },
    "rawbinary_tail_frontier_v1_2": {
        "metrics": ["overlap_proxy", "stolen_key_eer"],
        "subset": "rawbinary_tail",
    },
    "bitflip_vs_ctm_v1_2": {
        "metrics": ["bit_flip_vs_R0", "stolen_key_eer"],
        "subset": "all",
    },
}


def _read_optional_text(path: Path, missing_sources: list[dict[str, str]]) -> str:
    if not path.exists():
        register_missing_source(missing_sources, path, "missing_text")
        return ""
    return path.read_text(encoding="utf-8")


def _extended_defaults() -> dict[str, Any]:
    defaults: dict[str, Any] = {field: math.nan for field in MASTER_TABLE_V1_2_EXTRA_NUMERIC_FIELDS}
    defaults.update(
        {
            "tail_v2_source_kind": "",
            "v1_2_interpretation": "",
            "tail_v2_main_tradeoff_type": "",
            "merge_origin": "",
        }
    )
    return defaults


def _normalize_v1_2_row(raw: dict[str, Any], *, merge_origin: str) -> dict[str, Any]:
    row = canonicalize_row(raw)

    for field in V1_1_NUMERIC_FIELDS:
        row[field] = parse_float(raw.get(field))
    for field in V1_1_TEXT_FIELDS:
        value = raw.get(field)
        row[field] = "" if value is None else str(value)
    for field in V1_1_BOOLEAN_FIELDS:
        row[field] = parse_bool(raw.get(field), default=False)

    row.update(_extended_defaults())
    row["merge_origin"] = merge_origin
    row["tail_v2_alpha"] = parse_float(raw.get("tail_v2_alpha"))
    row["tail_v2_source_kind"] = str(raw.get("tail_v2_source_kind", "") or "")
    row["v1_2_interpretation"] = str(raw.get("v1_2_interpretation", "") or "")
    row["tail_v2_main_tradeoff_type"] = str(raw.get("tail_v2_main_tradeoff_type", "") or "")

    if not row["unknown_risk_status"]:
        row["unknown_risk_status"] = "missing"
    if not row["fixed_unknown_far_status"]:
        row["fixed_unknown_far_status"] = "missing"
    if not row["structural_drift_status"]:
        row["structural_drift_status"] = "unknown"
    if not row["pareto_role"]:
        row["pareto_role"] = "other"
    if not row["source_name"]:
        row["source_name"] = merge_origin
    row = _attach_tail_v2_metadata(row)
    return attach_guardrail_flags(row)


def _attach_tail_v2_metadata(row: dict[str, Any]) -> dict[str, Any]:
    method_id = str(row.get("method_id", ""))
    notes = str(row.get("notes", ""))
    stage = str(row.get("stage", ""))
    source_kind = str(row.get("tail_v2_source_kind", "")).strip()
    alpha = parse_float(row.get("tail_v2_alpha"))

    if method_id.startswith("tailv2_interp_") or "alpha=" in notes:
        source_kind = source_kind or "interpolation"
    elif method_id.startswith("tailv2_micro_"):
        source_kind = source_kind or "microtrain"

    if source_kind in {"interpolation", "microtrain"} or stage == "StageB-Refine-Tail-v2":
        row["tail_v2_source_kind"] = source_kind
    else:
        row["tail_v2_source_kind"] = ""

    if is_nan(alpha):
        match = re.search(r"alpha=([0-9.]+)", notes)
        if match:
            alpha = parse_float(match.group(1))
    row["tail_v2_alpha"] = alpha
    return row


def _is_tail_v2_row(row: dict[str, Any]) -> bool:
    return str(row.get("stage", "")) == "StageB-Refine-Tail-v2" or str(row.get("method_id", "")).startswith("tailv2_")


def _subset_rows(rows: list[dict[str, Any]], subset_name: str) -> list[dict[str, Any]]:
    if subset_name == "all":
        return rows
    if subset_name == "safe_feasible":
        return [row for row in rows if row.get("safe_feasible", False)]
    if subset_name == "rawbinary_tail":
        return [
            row
            for row in rows
            if row.get("method_family") == "RawBinary refinement"
            or "StageB-Refine-Tail" in str(row.get("stage", ""))
        ]
    raise ValueError(f"Unsupported subset {subset_name}")


def build_pareto_tables_v1_2(rows: list[dict[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]]]:
    tables: dict[str, list[dict[str, Any]]] = {}
    for table_name, spec in PARETO_TABLE_SPECS_V1_2.items():
        tables[table_name] = build_pareto_table(
            _subset_rows(rows, spec["subset"]),
            table_name,
            spec["metrics"],
        )

    frontier_sets = {name: set(frontier_ids(table)) for name, table in tables.items()}
    frontier_sets["safe_any"] = (
        frontier_sets.get("auth_vs_unknown_feasible_v1_2", set())
        | frontier_sets.get("overlap_vs_ctm_feasible_v1_2", set())
        | frontier_sets.get("rawbinary_tail_frontier_v1_2", set())
    )
    frontier_sets["all_any"] = set().union(*frontier_sets.values()) if frontier_sets else set()
    return tables, frontier_sets


def _row_by_id(rows: list[dict[str, Any]], method_id: str) -> dict[str, Any] | None:
    for row in rows:
        if row.get("method_id") == method_id:
            return row
    return None


def _missing_metrics(row: dict[str, Any], keys: list[str]) -> list[str]:
    return [key for key in keys if is_nan(parse_float(row.get(key)))]


def _tail_improvement_flags(row: dict[str, Any], refs: dict[str, float], anchors: dict[str, dict[str, Any] | None]) -> tuple[list[str], list[str]]:
    stolen = parse_float(row.get("stolen_key_eer"))
    gate = parse_float(row.get("full1024_gate_eer"))
    allpairs = parse_float(row.get("allpairs_eer"))
    overlap = parse_float(row.get("overlap_proxy"))

    improve: list[str] = []
    regress: list[str] = []

    if not is_nan(stolen):
        if stolen < refs["main_ctm_stolen_key_eer"] - EPS:
            improve.append("ctm_better_than_main")
        elif stolen > refs["main_ctm_stolen_key_eer"] + EPS:
            regress.append("ctm_worse_than_main")
    if not is_nan(gate):
        if gate < refs["raw_full1024_gate_eer"] - EPS:
            improve.append("gate_better_than_raw")
        elif gate > refs["raw_full1024_gate_eer"] + EPS:
            regress.append("gate_worse_than_raw")
    if not is_nan(allpairs):
        if allpairs < refs["raw_full1024_allpairs_eer"] - EPS:
            improve.append("allpairs_better_than_raw")
        elif allpairs > refs["raw_full1024_allpairs_eer"] + EPS:
            regress.append("allpairs_worse_than_raw")
    if not is_nan(overlap):
        if overlap < refs["raw_full1024_overlap_proxy"] - EPS:
            improve.append("overlap_better_than_raw")
        elif overlap > refs["raw_full1024_overlap_proxy"] + EPS:
            regress.append("overlap_worse_than_raw")

    freeze = anchors.get("freezebn_shortstep_best")
    rank_imp = anchors.get("light_rank_imp_tail_point")
    if freeze is not None:
        freeze_stolen = parse_float(freeze.get("stolen_key_eer"))
        freeze_overlap = parse_float(freeze.get("overlap_proxy"))
        if not is_nan(stolen) and not is_nan(freeze_stolen) and stolen < freeze_stolen - EPS:
            improve.append("ctm_better_than_A")
        if not is_nan(overlap) and not is_nan(freeze_overlap) and overlap < freeze_overlap - EPS:
            improve.append("overlap_better_than_A")
    if rank_imp is not None:
        rank_stolen = parse_float(rank_imp.get("stolen_key_eer"))
        rank_overlap = parse_float(rank_imp.get("overlap_proxy"))
        if not is_nan(stolen) and not is_nan(rank_stolen) and stolen < rank_stolen - EPS:
            improve.append("ctm_better_than_B")
        if not is_nan(overlap) and not is_nan(rank_overlap) and overlap < rank_overlap - EPS:
            improve.append("overlap_better_than_B")

    return improve, regress


def evaluate_near_deploy(row: dict[str, Any], refs: dict[str, float]) -> bool:
    unknown = parse_float(row.get("unknown_key_eer"))
    revocation = parse_float(row.get("revocation"))
    bit_flip = parse_float(row.get("bit_flip_vs_R0"))
    gate = parse_float(row.get("full1024_gate_eer"))
    stolen = parse_float(row.get("stolen_key_eer"))
    allpairs = parse_float(row.get("allpairs_eer"))
    overlap = parse_float(row.get("overlap_proxy"))

    required = [unknown, revocation, bit_flip, gate, stolen, allpairs, overlap]
    if any(is_nan(value) for value in required):
        return False
    if unknown > UNKNOWN_KEY_THRESHOLD + EPS:
        return False
    if revocation < REVOCATION_THRESHOLD - EPS:
        return False
    if bit_flip > BIT_STABILITY_THRESHOLD + EPS:
        return False
    if gate > refs["raw_full1024_gate_eer"] + EPS:
        return False

    gap_ctm = max(0.0, stolen - refs["main_ctm_stolen_key_eer"])
    gap_overlap = max(0.0, overlap - refs["raw_full1024_overlap_proxy"])
    gap_allpairs = max(0.0, allpairs - refs["raw_full1024_allpairs_eer"])
    return any(
        [
            gap_ctm > 0.0 and gap_ctm <= 0.00005 and gap_overlap <= EPS and gap_allpairs <= EPS,
            gap_overlap > 0.0 and gap_overlap <= 0.0002 and gap_ctm <= EPS and gap_allpairs <= EPS,
            gap_allpairs > 0.0 and gap_allpairs <= 0.0002 and gap_ctm <= EPS and gap_overlap <= EPS,
        ]
    )


def _tail_tradeoff_type(row: dict[str, Any], refs: dict[str, float], candidate_status: str) -> str:
    alpha = parse_float(row.get("tail_v2_alpha"))
    if candidate_status == "dominated_candidate":
        return "dominated"

    stolen = parse_float(row.get("stolen_key_eer"))
    gate = parse_float(row.get("full1024_gate_eer"))
    overlap = parse_float(row.get("overlap_proxy"))

    if not is_nan(alpha) and abs(alpha) <= EPS:
        return "ctm_good_overlap_bad"
    if not is_nan(alpha) and abs(alpha - 1.0) <= EPS:
        return "overlap_good_ctm_or_gate_bad"
    if (
        not is_nan(stolen)
        and not is_nan(overlap)
        and stolen <= refs["main_ctm_stolen_key_eer"] + EPS
        and overlap <= refs["raw_full1024_overlap_proxy"] + EPS
    ):
        return "balanced_but_not_deploy"
    if not is_nan(overlap) and overlap < refs["raw_full1024_overlap_proxy"] - EPS:
        return "overlap_good_ctm_or_gate_bad"
    if not is_nan(stolen) and stolen < refs["main_ctm_stolen_key_eer"] - EPS:
        return "ctm_good_overlap_bad"
    if not is_nan(gate) and gate <= refs["raw_full1024_gate_eer"] + EPS:
        return "balanced_but_not_deploy"
    return "balanced_but_not_deploy"


def _tail_tradeoff_interpretation(row: dict[str, Any], refs: dict[str, float], candidate_status: str) -> str:
    alpha = parse_float(row.get("tail_v2_alpha"))
    short_label = str(row.get("short_label", ""))

    if not is_nan(alpha) and abs(alpha) <= EPS:
        return "alpha=0.0: CTM EER 最好，但 overlap 未过 baseline，因此仍不是 deploy。"
    if not is_nan(alpha) and abs(alpha - 0.4) <= 1e-9:
        return "alpha=0.4: overlap 达到 baseline 左右，但 gate 仍未过线，因此仍不是 deploy。"
    if not is_nan(alpha) and abs(alpha - 0.5) <= 1e-9:
        return "alpha=0.5: overlap 优于 baseline，all-pairs 基本持平，但 gate 仍未过线。"
    if not is_nan(alpha) and abs(alpha - 1.0) <= 1e-9:
        return "alpha=1.0: gate 与 overlap 更接近 Rank+Imp 侧，但 CTM EER 略差于主 CTM，因此不是 deploy。"
    if short_label == "V2_T3-batch10":
        return "极弱微调把 CTM EER 压得更低且 gate/all-pairs 改善，但 overlap 仍未回到 deploy 区域。"
    if candidate_status == "dominated_candidate":
        return "该点已被其他 Tail-v2 或主参考点支配，保留为补充对照。"
    if candidate_status == "tradeoff_candidate":
        return "该点改善了部分指标，但另一侧关键 guardrail 或 frontier 指标回退，因此只保留为 tradeoff 证据。"
    return "该点位于安全可行区域内，但仍未满足完整 deploy guardrail。"


def _v1_2_interpretation(row: dict[str, Any], refs: dict[str, float]) -> str:
    method_id = row["method_id"]
    if method_id == "main_reliability_chaotic_ctm":
        return "主 CTM 仍是当前唯一 deploy-feasible 的平衡主方案。"
    if method_id == "postprocess_correction_low_eer_unsafe":
        return "PostLow 仍然是低 EER 但 unknown 与结构漂移不合格的反例，只保留为诊断点。"
    if method_id == "freezebn_shortstep_best":
        return "FreezeBN/A 仍是 RawBinary 线上最强的安全前沿点之一：CTM 更低，但 overlap 仍高于 baseline。"
    if method_id == "light_rank_imp_tail_point":
        return "Rank+Imp/B 改善了 overlap，但 CTM EER 略差于主 CTM，说明 overlap 与 protected 判别性存在权衡。"
    if method_id == "raw_full1024_baseline":
        return "Raw1024 继续作为 gate、all-pairs、overlap 与 bit stability 的参考锚点。"
    if method_id == "trainable_protected_template_module":
        return "高 revocation 不能替代认证性能，因此 Trainable 模块继续保留为反例。"
    if _is_tail_v2_row(row):
        return _tail_tradeoff_interpretation(row, refs, str(row.get("candidate_status", "")))
    if row.get("pareto_role") == "safe_frontier_point":
        return "该点位于更新后的安全前沿上，但并没有改变最终主方案。"
    if row.get("pareto_role") == "dominated_point":
        return "该点已被更新后的多目标前沿支配，仅保留为对照。"
    return "该点提供补充比较信息，但不是 V1.2 结论中的最终候选。"


def _non_tail_candidate_status(row: dict[str, Any], frontier_sets: dict[str, set[str]]) -> str:
    method_id = row["method_id"]
    if method_id == "postprocess_correction_low_eer_unsafe":
        return "informative_but_infeasible"
    if method_id == "raw_full1024_baseline":
        return "baseline"
    if row.get("deploy_feasible", False):
        return "deploy_candidate"
    if row.get("safe_feasible", False) and method_id in frontier_sets.get("safe_any", set()):
        return "safe_frontier_candidate"
    if method_id == "trainable_protected_template_module":
        return "not_selected"
    if method_id not in frontier_sets.get("all_any", set()):
        return "dominated_candidate"
    return "not_selected"


def assign_v1_2_roles_and_statuses(
    rows: list[dict[str, Any]],
    refs: dict[str, float],
    tables: dict[str, list[dict[str, Any]]],
    frontier_sets: dict[str, set[str]],
) -> list[dict[str, Any]]:
    anchors = {
        "freezebn_shortstep_best": _row_by_id(rows, "freezebn_shortstep_best"),
        "light_rank_imp_tail_point": _row_by_id(rows, "light_rank_imp_tail_point"),
    }
    rawbinary_table = {
        row["method_id"]: row
        for row in tables.get("rawbinary_tail_frontier_v1_2", [])
    }

    assigned: list[dict[str, Any]] = []
    for raw_row in rows:
        row = dict(raw_row)
        method_id = row["method_id"]

        if _is_tail_v2_row(row):
            near_deploy = evaluate_near_deploy(row, refs)
            raw_tail_entry = rawbinary_table.get(method_id, {})
            tradeoff_improve, tradeoff_regress = _tail_improvement_flags(row, refs, anchors)
            if row.get("deploy_feasible", False):
                candidate_status = "deploy_candidate"
            elif near_deploy:
                candidate_status = "near_deploy_candidate"
            elif row.get("safe_feasible", False) and method_id in frontier_sets.get("rawbinary_tail_frontier_v1_2", set()):
                candidate_status = "safe_frontier_candidate"
            elif tradeoff_improve:
                candidate_status = "tradeoff_candidate"
            else:
                candidate_status = "dominated_candidate"

            row["candidate_status"] = candidate_status
            row["tail_v2_main_tradeoff_type"] = _tail_tradeoff_type(row, refs, candidate_status)
            if candidate_status == "dominated_candidate" and raw_tail_entry:
                row["notes"] = append_note(
                    row.get("notes", ""),
                    f"dominated_by={raw_tail_entry.get('dominated_by', '') or 'frontier'}",
                )
            elif candidate_status == "tradeoff_candidate":
                row["notes"] = append_note(
                    row.get("notes", ""),
                    (
                        "tradeoff_improve="
                        + "|".join(tradeoff_improve)
                        + ("; tradeoff_regress=" + "|".join(tradeoff_regress) if tradeoff_regress else "")
                    ),
                )
            row["pareto_role"] = candidate_status
        else:
            row["candidate_status"] = _non_tail_candidate_status(row, frontier_sets)
            if method_id == "main_reliability_chaotic_ctm":
                row["pareto_role"] = "main_safe_solution"
            elif method_id == "raw_full1024_baseline":
                row["pareto_role"] = "reference_point"
            elif method_id == "postprocess_correction_low_eer_unsafe":
                row["pareto_role"] = "informative_but_infeasible"
            elif method_id == "trainable_protected_template_module":
                row["pareto_role"] = "high_revocation_but_low_auth"
            elif method_id in {"freezebn_shortstep_best", "light_rank_imp_tail_point"}:
                row["pareto_role"] = "rawbinary_tradeoff_point"
            elif row["candidate_status"] == "safe_frontier_candidate":
                row["pareto_role"] = "safe_frontier_point"
            elif row["candidate_status"] == "dominated_candidate":
                row["pareto_role"] = "dominated_point"
            else:
                row["pareto_role"] = "other"

        row["v1_2_interpretation"] = _v1_2_interpretation(row, refs)
        assigned.append(row)

    assigned.sort(key=lambda item: item["method_id"])
    return assigned


def serialize_master_rows_v1_2(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{column: row.get(column, "") for column in MASTER_TABLE_V1_2_COLUMNS} for row in rows]


def strip_table_for_output_v1_2(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{column: row.get(column, "") for column in SUBTABLE_COLUMNS_V1_2} for row in table]


def load_and_merge_tail_v2() -> dict[str, Any]:
    missing_sources: list[dict[str, str]] = []
    v1_1_rows_raw = read_csv(V1_1_MASTER_TABLE_CSV, missing_sources)
    v1_1_decision = read_json(V1_1_DECISION_REPORT_JSON, missing_sources) or {}
    v1_1_report_text = _read_optional_text(V1_1_REPORT_MD, missing_sources)

    v1_1_rows = [_normalize_v1_2_row(row, merge_origin="v1_1") for row in v1_1_rows_raw]

    tail_append_rows_raw = read_csv(TAIL_V2_APPEND_CSV, missing_sources)
    tail_summary_rows = read_csv(TAIL_V2_SUMMARY_CSV, missing_sources)
    tail_decision = read_json(TAIL_V2_DECISION_JSON, missing_sources) or {}
    tail_report_text = _read_optional_text(TAIL_V2_REPORT_MD, missing_sources)

    tail_rows = [_normalize_v1_2_row(row, merge_origin="tail_v2_append") for row in tail_append_rows_raw]
    merged_rows = list(v1_1_rows)
    seen_ids = {row["method_id"] for row in v1_1_rows}
    duplicate_skipped: list[dict[str, str]] = []
    num_added = 0
    for row in tail_rows:
        method_id = row["method_id"]
        if method_id in seen_ids:
            duplicate_skipped.append(
                {
                    "method_id": method_id,
                    "source": str(TAIL_V2_APPEND_CSV),
                    "reason": "duplicate_method_id_preserve_v1_1",
                }
            )
            continue
        seen_ids.add(method_id)
        merged_rows.append(row)
        num_added += 1

    source_paths = {
        "v1_1_master_table_csv": str(V1_1_MASTER_TABLE_CSV),
        "v1_1_decision_report_json": str(V1_1_DECISION_REPORT_JSON),
        "v1_1_report_md": str(V1_1_REPORT_MD),
        "tail_v2_append_csv": str(TAIL_V2_APPEND_CSV),
        "tail_v2_summary_csv": str(TAIL_V2_SUMMARY_CSV),
        "tail_v2_decision_report_json": str(TAIL_V2_DECISION_JSON),
        "tail_v2_report_md": str(TAIL_V2_REPORT_MD),
    }

    return {
        "rows": merged_rows,
        "missing_sources": missing_sources,
        "tail_v2_integrated": bool(tail_append_rows_raw),
        "duplicate_skipped": duplicate_skipped,
        "num_v1_1_points": len(v1_1_rows),
        "num_tail_v2_points_added": num_added,
        "source_paths": source_paths,
        "v1_1_decision_report": v1_1_decision,
        "v1_1_report_text": v1_1_report_text,
        "tail_v2_decision_report": tail_decision,
        "tail_v2_report_text": tail_report_text,
        "tail_v2_summary_rows": tail_summary_rows,
    }


def build_tail_v2_tradeoff_summary(rows: list[dict[str, Any]], refs: dict[str, float]) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for row in rows:
        if not _is_tail_v2_row(row):
            continue
        candidate_status = str(row.get("candidate_status", ""))
        tradeoff_type = str(row.get("tail_v2_main_tradeoff_type", "")) or _tail_tradeoff_type(row, refs, candidate_status)
        summary_rows.append(
            {
                "method_id": row["method_id"],
                "short_label": row.get("short_label", ""),
                "alpha": row.get("tail_v2_alpha"),
                "source_kind": row.get("tail_v2_source_kind", ""),
                "stolen_key_eer": row.get("stolen_key_eer"),
                "full1024_gate_eer": row.get("full1024_gate_eer"),
                "allpairs_eer": row.get("allpairs_eer"),
                "overlap_proxy": row.get("overlap_proxy"),
                "unknown_key_eer": row.get("unknown_key_eer"),
                "revocation": row.get("revocation"),
                "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
                "deploy_feasible": row.get("deploy_feasible", False),
                "safe_feasible": row.get("safe_feasible", False),
                "main_tradeoff_type": tradeoff_type,
                "interpretation": _tail_tradeoff_interpretation(row, refs, candidate_status),
            }
        )
    summary_rows.sort(
        key=lambda item: (
            item.get("source_kind", ""),
            math.inf if is_nan(parse_float(item.get("alpha"))) else parse_float(item.get("alpha")),
            item.get("method_id", ""),
        )
    )
    return summary_rows


def build_tail_v2_dominated_report(
    rows: list[dict[str, Any]],
    rawbinary_tail_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dominance_map = {
        row["method_id"]: row
        for row in rawbinary_tail_table
    }
    report_rows: list[dict[str, Any]] = []
    for row in rows:
        if not _is_tail_v2_row(row):
            continue
        if row.get("candidate_status") not in {"dominated_candidate", "tradeoff_candidate"}:
            continue
        table_row = dominance_map.get(row["method_id"], {})
        report_rows.append(
            {
                "method_id": row["method_id"],
                "short_label": row.get("short_label", ""),
                "source_kind": row.get("tail_v2_source_kind", ""),
                "alpha": row.get("tail_v2_alpha"),
                "candidate_status": row.get("candidate_status", ""),
                "dominated_by": table_row.get("dominated_by", ""),
                "dominance_reason": table_row.get("dominance_reason", ""),
                "notes": row.get("notes", ""),
            }
        )
    report_rows.sort(key=lambda item: item["method_id"])
    return report_rows


def _tail_status_rank(status: str) -> int:
    order = {
        "deploy_candidate": 0,
        "near_deploy_candidate": 1,
        "safe_frontier_candidate": 2,
        "tradeoff_candidate": 3,
        "dominated_candidate": 4,
    }
    return order.get(status, 9)


def _best_tail_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    alpha = parse_float(row.get("tail_v2_alpha"))
    return (
        _tail_status_rank(str(row.get("candidate_status", ""))),
        0 if not is_nan(alpha) and abs(alpha) <= EPS else 1,
        parse_float(row.get("stolen_key_eer")) if not is_nan(parse_float(row.get("stolen_key_eer"))) else math.inf,
        parse_float(row.get("overlap_proxy")) if not is_nan(parse_float(row.get("overlap_proxy"))) else math.inf,
        parse_float(row.get("full1024_gate_eer")) if not is_nan(parse_float(row.get("full1024_gate_eer"))) else math.inf,
        row.get("method_id", ""),
    )


def choose_best_tail_v2_row(
    rows: list[dict[str, Any]],
    tail_decision: dict[str, Any],
) -> dict[str, Any] | None:
    tail_rows = [row for row in rows if _is_tail_v2_row(row)]
    if not tail_rows:
        return None

    best_alpha = parse_float(tail_decision.get("best_alpha"))
    if not is_nan(best_alpha):
        alpha_matches = [
            row
            for row in tail_rows
            if row.get("tail_v2_source_kind") == "interpolation"
            and not is_nan(parse_float(row.get("tail_v2_alpha")))
            and abs(parse_float(row.get("tail_v2_alpha")) - best_alpha) <= 1e-12
        ]
        if alpha_matches:
            return min(alpha_matches, key=_best_tail_sort_key)

    return min(tail_rows, key=_best_tail_sort_key)


def choose_best_microtrain_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    micro_rows = [
        row
        for row in rows
        if row.get("tail_v2_source_kind") == "microtrain"
    ]
    if not micro_rows:
        return None

    preferred = [row for row in micro_rows if row.get("short_label") == "V2_T3-batch10"]
    if preferred:
        return preferred[0]

    def _key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            _tail_status_rank(str(row.get("candidate_status", ""))),
            parse_float(row.get("stolen_key_eer")) if not is_nan(parse_float(row.get("stolen_key_eer"))) else math.inf,
            parse_float(row.get("full1024_gate_eer")) if not is_nan(parse_float(row.get("full1024_gate_eer"))) else math.inf,
            parse_float(row.get("overlap_proxy")) if not is_nan(parse_float(row.get("overlap_proxy"))) else math.inf,
            row.get("method_id", ""),
        )

    return min(micro_rows, key=_key)


def build_final_candidate_table(
    rows: list[dict[str, Any]],
    best_tail_row: dict[str, Any] | None,
    best_micro_row: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    selected_ids = [
        ("main_reliability_chaotic_ctm", "MainCTM"),
        ("postprocess_correction_low_eer_unsafe", "PostLow"),
        ("freezebn_shortstep_best", "FreezeBN/A"),
        ("light_rank_imp_tail_point", "Rank+Imp/B"),
        ((best_tail_row or {}).get("method_id"), "Best interpolation"),
        ((best_micro_row or {}).get("method_id"), "Best microtrain"),
        ("raw_full1024_baseline", "Raw1024 baseline"),
        ("trainable_protected_template_module", "Trainable module"),
    ]

    output_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for method_id, role in selected_ids:
        if not method_id or method_id in seen:
            continue
        seen.add(method_id)
        row = _row_by_id(rows, method_id)
        if row is None:
            continue

        if method_id == "main_reliability_chaotic_ctm":
            final_decision = "main_method"
            paper_usage = "main result"
        elif method_id == "postprocess_correction_low_eer_unsafe":
            final_decision = "informative_but_infeasible"
            paper_usage = "Pareto counterexample"
        elif method_id == "raw_full1024_baseline":
            final_decision = "baseline"
            paper_usage = "baseline comparison"
        elif method_id == "trainable_protected_template_module":
            final_decision = "not_selected"
            paper_usage = "Pareto counterexample"
        else:
            final_decision = "rawbinary_safe_tradeoff"
            paper_usage = "RawBinary tradeoff evidence"

        output_rows.append(
            {
                "method_id": row["method_id"],
                "method_name": row.get("method_name", ""),
                "role": role,
                "stolen_key_eer": row.get("stolen_key_eer"),
                "unknown_key_eer": row.get("unknown_key_eer"),
                "fixed_unknown_far": row.get("fixed_unknown_far"),
                "revocation": row.get("revocation"),
                "full1024_gate_eer": row.get("full1024_gate_eer"),
                "allpairs_eer": row.get("allpairs_eer"),
                "overlap_proxy": row.get("overlap_proxy"),
                "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
                "safe_feasible": row.get("safe_feasible", False),
                "deploy_feasible": row.get("deploy_feasible", False),
                "final_decision": final_decision,
                "paper_usage": paper_usage,
            }
        )
    return output_rows


def frontier_summary_rows(
    pareto_tables: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for table_name, table in pareto_tables.items():
        frontier = [row for row in table if row.get("is_pareto_frontier")]
        rows.append(
            {
                "frontier_name": table_name,
                "num_rows": len(table),
                "num_frontier_points": len(frontier),
                "frontier_points": "|".join(sorted(row["method_id"] for row in frontier)),
                "notes": "",
            }
        )
    return rows


def build_reference_values_v1_2(rows: list[dict[str, Any]]) -> dict[str, float]:
    main_ctm = _row_by_id(rows, "main_reliability_chaotic_ctm")
    raw_baseline = _row_by_id(rows, "raw_full1024_baseline")
    main_ctm_stolen = parse_float((main_ctm or {}).get("stolen_key_eer"))
    raw_gate = parse_float((raw_baseline or {}).get("full1024_gate_eer"))
    raw_allpairs = parse_float((raw_baseline or {}).get("allpairs_eer"))
    raw_overlap = parse_float((raw_baseline or {}).get("overlap_proxy"))
    return {
        "main_ctm_stolen_key_eer": DEFAULT_MAIN_CTM_STOLEN_KEY_EER if is_nan(main_ctm_stolen) else main_ctm_stolen,
        "raw_full1024_gate_eer": DEFAULT_RAW_FULL1024_GATE if is_nan(raw_gate) else raw_gate,
        "raw_full1024_allpairs_eer": DEFAULT_RAW_ALLPAIRS if is_nan(raw_allpairs) else raw_allpairs,
        "raw_full1024_overlap_proxy": DEFAULT_RAW_OVERLAP if is_nan(raw_overlap) else raw_overlap,
    }

