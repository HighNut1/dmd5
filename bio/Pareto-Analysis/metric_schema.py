from __future__ import annotations

import math
from typing import Any

from safety_utils import is_nan, parse_bool, parse_float


UNKNOWN_KEY_THRESHOLD = 0.001
REVOCATION_THRESHOLD = 0.396
BIT_STABILITY_THRESHOLD = 0.015

METRIC_DIRECTIONS = {
    "stolen_key_eer": "min",
    "unknown_key_eer": "min",
    "revocation": "max",
    "full1024_gate_eer": "min",
    "allpairs_eer": "min",
    "overlap_proxy": "min",
    "bit_flip_vs_R0": "min",
    "high_conf_bit_flip_020": "min",
    "recomputed_stolen_key_eer": "min",
}

PARETO_PLOTS = {
    "auth_vs_unknown": {
        "metrics": ["stolen_key_eer", "unknown_key_eer"],
        "title": "Authentication vs Unknown-key Security",
        "x_label": "Stolen-key EER",
        "y_label": "Unknown-key EER",
        "threshold_line": {"axis": "y", "value": UNKNOWN_KEY_THRESHOLD, "label": "unknown <= 0.001"},
    },
    "auth_vs_revocation": {
        "metrics": ["stolen_key_eer", "revocation"],
        "title": "Authentication vs Revocation",
        "x_label": "Stolen-key EER",
        "y_label": "Revocation",
        "threshold_line": {"axis": "y", "value": REVOCATION_THRESHOLD, "label": "revocation >= 0.396"},
    },
    "overlap_vs_ctm": {
        "metrics": ["overlap_proxy", "stolen_key_eer"],
        "title": "Overlap vs CTM Stolen-key EER",
        "x_label": "Overlap proxy",
        "y_label": "Stolen-key EER",
        "threshold_line": None,
    },
    "bitflip_vs_unknown": {
        "metrics": ["bit_flip_vs_R0", "unknown_key_eer"],
        "title": "Bit Stability vs Unknown-key Security",
        "x_label": "Bit flip vs R0",
        "y_label": "Unknown-key EER",
        "threshold_line": {"axis": "y", "value": UNKNOWN_KEY_THRESHOLD, "label": "unknown <= 0.001"},
        "secondary_line": {"axis": "x", "value": BIT_STABILITY_THRESHOLD, "label": "bit flip <= 0.015"},
    },
    "bitflip_vs_ctm": {
        "metrics": ["bit_flip_vs_R0", "stolen_key_eer"],
        "title": "Bit Stability vs CTM Stolen-key EER",
        "x_label": "Bit flip vs R0",
        "y_label": "Stolen-key EER",
        "threshold_line": {"axis": "x", "value": BIT_STABILITY_THRESHOLD, "label": "bit flip <= 0.015"},
    },
}

TEXT_FIELDS = [
    "method_id",
    "method_name",
    "short_label",
    "method_family",
    "stage",
    "candidate_status",
    "source_name",
    "source_file",
    "notes",
]

NUMERIC_FIELDS = [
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
    "d4_selected_high_conf_flip_vs_R0",
    "max_unknown_key_eer",
]

BOOLEAN_FIELDS = [
    "manual_value",
    "replaced_from_source",
    "security_passed",
    "revocation_passed",
    "bit_stability_passed",
    "safe_region_passed",
]

MASTER_TABLE_COLUMNS = (
    TEXT_FIELDS
    + NUMERIC_FIELDS
    + BOOLEAN_FIELDS
)

PARETO_TABLE_COLUMNS = MASTER_TABLE_COLUMNS + [
    "plot_name",
    "x_metric",
    "y_metric",
    "is_pareto_frontier",
    "dominated_by",
    "dominance_reason",
    "skipped_due_to_missing_metric",
]

MANUAL_TABLE_COLUMNS = MASTER_TABLE_COLUMNS


def empty_row() -> dict[str, Any]:
    row = {key: "" for key in TEXT_FIELDS}
    row.update({key: math.nan for key in NUMERIC_FIELDS})
    row.update({key: False for key in BOOLEAN_FIELDS})
    return row


def attach_guardrail_flags(row: dict[str, Any]) -> dict[str, Any]:
    unknown_key_eer = parse_float(row.get("unknown_key_eer"))
    revocation = parse_float(row.get("revocation"))
    bit_flip = parse_float(row.get("bit_flip_vs_R0"))

    security_passed = (not is_nan(unknown_key_eer)) and unknown_key_eer <= UNKNOWN_KEY_THRESHOLD
    revocation_passed = (not is_nan(revocation)) and revocation >= REVOCATION_THRESHOLD
    bit_stability_passed = True if is_nan(bit_flip) else bit_flip <= BIT_STABILITY_THRESHOLD

    row["security_passed"] = security_passed
    row["revocation_passed"] = revocation_passed
    row["bit_stability_passed"] = bit_stability_passed
    row["safe_region_passed"] = security_passed and revocation_passed
    return row


def canonicalize_row(raw: dict[str, Any]) -> dict[str, Any]:
    row = empty_row()
    for key in TEXT_FIELDS:
        value = raw.get(key, "")
        row[key] = "" if value is None else str(value)
    for key in NUMERIC_FIELDS:
        try:
            row[key] = parse_float(raw.get(key))
        except ValueError:
            row[key] = math.nan
    for key in ("manual_value", "replaced_from_source"):
        row[key] = parse_bool(raw.get(key), default=False)
    if not row["short_label"]:
        row["short_label"] = row["method_id"]
    return attach_guardrail_flags(row)

