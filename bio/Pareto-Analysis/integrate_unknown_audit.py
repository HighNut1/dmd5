from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from metric_schema import MASTER_TABLE_COLUMNS, attach_guardrail_flags, canonicalize_row
from safety_utils import (
    PROJECT_ROOT,
    REPORTS_DIR,
    RESULTS_DIR,
    append_note,
    is_nan,
    parse_float,
    read_csv,
    read_json,
    register_missing_source,
)


MODE_LINE_V1_1 = (
    "PARETO-ANALYSIS-V1.1 MODE: integrate unknown-key audit, compute feasible Pareto "
    "frontier, generate clean multi-objective tradeoff report; no training; no "
    "old-directory writes."
)

UNKNOWN_AUDIT_ROOT = PROJECT_ROOT.parent / "Unknown-Key-Risk-Audit"
V1_MASTER_TABLE_CSV = RESULTS_DIR / "pareto_master_table.csv"
V1_DECISION_REPORT_JSON = RESULTS_DIR / "pareto_decision_report.json"
V1_REPORT_MD = REPORTS_DIR / "pareto_report.md"
UNKNOWN_AUDIT_SUMMARY_CSV = UNKNOWN_AUDIT_ROOT / "results" / "unknown_audit_summary.csv"
FIXED_THRESHOLD_AUDIT_CSV = UNKNOWN_AUDIT_ROOT / "results" / "fixed_threshold_audit.csv"
BOOTSTRAP_UNKNOWN_CI_CSV = UNKNOWN_AUDIT_ROOT / "results" / "bootstrap_unknown_ci.csv"
UNKNOWN_AUDIT_DECISION_JSON = UNKNOWN_AUDIT_ROOT / "results" / "unknown_audit_decision_report.json"
UNKNOWN_AUDIT_REPORT_MD = UNKNOWN_AUDIT_ROOT / "reports" / "unknown_key_audit_report.md"

V1_1_NUMERIC_FIELDS = [
    "fixed_unknown_far",
    "fixed_unknown_far_ci_low",
    "fixed_unknown_far_ci_high",
    "unknown_eer_ci_low",
    "unknown_eer_ci_high",
    "unknown_eer_bootstrap_mean",
]
V1_1_TEXT_FIELDS = [
    "unknown_risk_status",
    "fixed_unknown_far_status",
    "structural_drift_status",
    "pareto_role",
    "v1_1_interpretation",
    "unknown_audit_source",
]
V1_1_BOOLEAN_FIELDS = [
    "safe_feasible",
    "deploy_feasible",
    "unknown_audit_integrated",
]

MASTER_TABLE_V1_1_COLUMNS = MASTER_TABLE_COLUMNS + V1_1_NUMERIC_FIELDS + V1_1_TEXT_FIELDS + V1_1_BOOLEAN_FIELDS


def _read_optional_text(path: Path, missing_sources: list[dict[str, str]]) -> str:
    if not path.exists():
        register_missing_source(missing_sources, path, "missing_text")
        return ""
    return path.read_text(encoding="utf-8")


def _row_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for row in rows:
        method_id = str(row.get("method_id", "")).strip()
        if method_id:
            index[method_id] = row
    return index


def _bootstrap_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        method_id = str(row.get("method_id", "")).strip()
        metric = str(row.get("metric", "")).strip()
        if method_id and metric:
            index[(method_id, metric)] = row
    return index


def _default_v1_1_fields() -> dict[str, Any]:
    defaults: dict[str, Any] = {field: math.nan for field in V1_1_NUMERIC_FIELDS}
    defaults.update(
        {
            "unknown_risk_status": "missing",
            "fixed_unknown_far_status": "missing",
            "structural_drift_status": "unknown",
            "pareto_role": "other",
            "v1_1_interpretation": "",
            "unknown_audit_source": "missing",
            "safe_feasible": False,
            "deploy_feasible": False,
            "unknown_audit_integrated": False,
        }
    )
    return defaults


def _maybe_update_unknown_from_summary(row: dict[str, Any], summary_row: dict[str, str]) -> None:
    observed = parse_float(summary_row.get("unknown_key_eer_observed"))
    if is_nan(observed):
        return
    reference = parse_float(summary_row.get("unknown_key_eer_reference"))
    row["unknown_key_eer"] = observed
    if is_nan(reference):
        row["notes"] = append_note(row["notes"], f"unknown audit observed unknown_key_eer={observed:.12f}")
    else:
        row["notes"] = append_note(
            row["notes"],
            (
                "unknown audit observed unknown_key_eer="
                f"{observed:.12f} (reference={reference:.12f})"
            ),
        )


def _integrate_single_row(
    base_row: dict[str, Any],
    summary_index: dict[str, dict[str, str]],
    fixed_index: dict[str, dict[str, str]],
    bootstrap_index: dict[tuple[str, str], dict[str, str]],
) -> dict[str, Any]:
    row = dict(base_row)
    row.update(_default_v1_1_fields())
    used_sources: list[str] = []
    method_id = row["method_id"]

    summary_row = summary_index.get(method_id)
    if summary_row:
        used_sources.append(UNKNOWN_AUDIT_SUMMARY_CSV.name)
        _maybe_update_unknown_from_summary(row, summary_row)
        fixed_unknown_far = parse_float(summary_row.get("fixed_unknown_far"))
        if not is_nan(fixed_unknown_far):
            row["fixed_unknown_far"] = fixed_unknown_far
        unknown_risk_status = str(summary_row.get("unknown_risk_status", "")).strip()
        if unknown_risk_status:
            row["unknown_risk_status"] = unknown_risk_status

    fixed_row = fixed_index.get(method_id)
    if fixed_row:
        used_sources.append(FIXED_THRESHOLD_AUDIT_CSV.name)
        if is_nan(row["fixed_unknown_far"]):
            fixed_unknown_far = parse_float(fixed_row.get("fixed_unknown_far"))
            if not is_nan(fixed_unknown_far):
                row["fixed_unknown_far"] = fixed_unknown_far
        fixed_status = str(fixed_row.get("fixed_unknown_far_status", "")).strip()
        if fixed_status:
            row["fixed_unknown_far_status"] = fixed_status

    unknown_ci_row = bootstrap_index.get((method_id, "unknown_key_eer"))
    if unknown_ci_row:
        used_sources.append(BOOTSTRAP_UNKNOWN_CI_CSV.name)
        row["unknown_eer_bootstrap_mean"] = parse_float(unknown_ci_row.get("mean"))
        row["unknown_eer_ci_low"] = parse_float(unknown_ci_row.get("ci_low_025"))
        row["unknown_eer_ci_high"] = parse_float(unknown_ci_row.get("ci_high_975"))

    fixed_ci_row = bootstrap_index.get((method_id, "fixed_unknown_far"))
    if fixed_ci_row:
        if BOOTSTRAP_UNKNOWN_CI_CSV.name not in used_sources:
            used_sources.append(BOOTSTRAP_UNKNOWN_CI_CSV.name)
        row["fixed_unknown_far_ci_low"] = parse_float(fixed_ci_row.get("ci_low_025"))
        row["fixed_unknown_far_ci_high"] = parse_float(fixed_ci_row.get("ci_high_975"))

    if used_sources:
        row["unknown_audit_source"] = "|".join(sorted(set(used_sources)))
        row["unknown_audit_integrated"] = True
        row["notes"] = append_note(row["notes"], f"unknown_audit_source={row['unknown_audit_source']}")

    return attach_guardrail_flags(row)


def load_and_integrate_unknown_audit() -> dict[str, Any]:
    missing_sources: list[dict[str, str]] = []
    v1_rows_raw = read_csv(V1_MASTER_TABLE_CSV, missing_sources)
    v1_rows = [canonicalize_row(row) for row in v1_rows_raw]

    v1_decision_report = read_json(V1_DECISION_REPORT_JSON, missing_sources) or {}
    unknown_audit_summary_rows = read_csv(UNKNOWN_AUDIT_SUMMARY_CSV, missing_sources)
    fixed_threshold_rows = read_csv(FIXED_THRESHOLD_AUDIT_CSV, missing_sources)
    bootstrap_rows = read_csv(BOOTSTRAP_UNKNOWN_CI_CSV, missing_sources)
    unknown_audit_decision_report = read_json(UNKNOWN_AUDIT_DECISION_JSON, missing_sources) or {}
    v1_report_text = _read_optional_text(V1_REPORT_MD, missing_sources)
    unknown_audit_report_text = _read_optional_text(UNKNOWN_AUDIT_REPORT_MD, missing_sources)

    summary_index = _row_index(unknown_audit_summary_rows)
    fixed_index = _row_index(fixed_threshold_rows)
    bootstrap_metric_index = _bootstrap_index(bootstrap_rows)

    integrated_rows = [
        _integrate_single_row(row, summary_index, fixed_index, bootstrap_metric_index)
        for row in v1_rows
    ]

    source_paths = {
        "v1_master_table_csv": str(V1_MASTER_TABLE_CSV),
        "v1_decision_report_json": str(V1_DECISION_REPORT_JSON),
        "v1_report_md": str(V1_REPORT_MD),
        "unknown_audit_summary_csv": str(UNKNOWN_AUDIT_SUMMARY_CSV),
        "fixed_threshold_audit_csv": str(FIXED_THRESHOLD_AUDIT_CSV),
        "bootstrap_unknown_ci_csv": str(BOOTSTRAP_UNKNOWN_CI_CSV),
        "unknown_audit_decision_report_json": str(UNKNOWN_AUDIT_DECISION_JSON),
        "unknown_audit_report_md": str(UNKNOWN_AUDIT_REPORT_MD),
    }

    return {
        "rows": integrated_rows,
        "missing_sources": missing_sources,
        "source_paths": source_paths,
        "unknown_audit_integrated": any(row["unknown_audit_integrated"] for row in integrated_rows),
        "bootstrap_available": bool(bootstrap_rows),
        "unknown_audit_summary_available": bool(unknown_audit_summary_rows),
        "fixed_threshold_available": bool(fixed_threshold_rows),
        "v1_decision_report": v1_decision_report,
        "unknown_audit_decision_report": unknown_audit_decision_report,
        "v1_report_text": v1_report_text,
        "unknown_audit_report_text": unknown_audit_report_text,
    }
