from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from metric_utils import (
    MethodTarget,
    load_json,
    read_csv_rows,
    read_text,
    to_float,
    utc_now_iso,
    write_csv_rows,
    write_json,
)


def _find_keyword_hits(roots: list[str], keywords: list[str], limit: int = 200) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    lowered = [item.lower() for item in keywords]
    for root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for current_root, _, files in os.walk(root_path):
            for filename in files:
                name_lower = filename.lower()
                if not any(keyword in name_lower for keyword in lowered):
                    continue
                full_path = str(Path(current_root) / filename)
                hits.append({"path": full_path, "filename": filename})
                if len(hits) >= limit:
                    return hits
    return hits


def _merge_row(reference_row: dict[str, Any], source_row: dict[str, str] | None, source_file: str) -> dict[str, Any]:
    merged = dict(reference_row)
    merged["manual_value"] = source_row is None
    merged["source_file"] = source_file if source_row is not None else ""
    if source_row is None:
        return merged
    for key, value in source_row.items():
        if value is None or str(value).strip() == "":
            continue
        if key in {"method_id", "method_name", "method_family", "stage", "candidate_status", "notes"}:
            merged[key] = value
            continue
        numeric = to_float(value)
        merged[key] = numeric if numeric == numeric else value
    return merged


def collect_unknown_sources(config: dict[str, Any], base_dir: str | Path) -> tuple[list[MethodTarget], dict[str, Any]]:
    base_path = Path(base_dir)
    results_dir = base_path / "results"
    paths = config["paths"]
    pareto_rows = read_csv_rows(paths["pareto_master_table_csv"])
    pareto_map = {row.get("method_id", ""): row for row in pareto_rows}
    references = {row["method_id"]: row for row in config["reference_targets"]}

    targets: list[MethodTarget] = []
    target_rows_for_csv: list[dict[str, Any]] = []
    all_keys: set[str] = set()
    for method_id in config["target_method_ids"]:
        reference = dict(references[method_id])
        source_row = pareto_map.get(method_id)
        merged = _merge_row(reference, source_row, paths["pareto_master_table_csv"])
        metrics = {key: value for key, value in merged.items() if key not in {"method_id", "method_name", "method_family", "stage", "manual_value", "source_file"}}
        target = MethodTarget(
            method_id=merged["method_id"],
            method_name=merged["method_name"],
            method_family=merged["method_family"],
            stage=merged.get("stage", ""),
            metrics=metrics,
            manual_value=bool(merged.get("manual_value", False)),
            source_file=str(merged.get("source_file", "")),
        )
        targets.append(target)
        row = {
            "method_id": target.method_id,
            "method_name": target.method_name,
            "method_family": target.method_family,
            "stage": target.stage,
            "manual_value": target.manual_value,
            "source_file": target.source_file,
        }
        row.update(metrics)
        target_rows_for_csv.append(row)
        all_keys.update(row.keys())

    fieldnames = ["method_id", "method_name", "method_family", "stage", "manual_value", "source_file"] + sorted(
        key for key in all_keys if key not in {"method_id", "method_name", "method_family", "stage", "manual_value", "source_file"}
    )
    write_csv_rows(results_dir / "method_audit_targets.csv", fieldnames, target_rows_for_csv)

    explicit_sources = {}
    missing_sources: list[str] = []
    for path_value in paths.values():
        exists = Path(path_value).exists()
        explicit_sources[path_value] = exists
        if not exists:
            missing_sources.append(path_value)

    keyword_hits = _find_keyword_hits(config["source_search_roots"], config["source_search_keywords"])
    audit_payload = {
        "generated_utc": utc_now_iso(),
        "mode_line": config["mode_line"],
        "pareto_master_table_csv": paths["pareto_master_table_csv"],
        "pareto_report_available": Path(paths["pareto_report_md"]).exists(),
        "pareto_decision_report_available": Path(paths["pareto_decision_report_json"]).exists(),
        "pareto_report_excerpt": read_text(paths["pareto_report_md"])[:800],
        "explicit_sources": explicit_sources,
        "missing_sources": missing_sources,
        "keyword_hits": keyword_hits,
        "score_direction_uncertain": False,
        "notes": [
            "Target methods are loaded from pareto_master_table.csv when available.",
            "Missing old files do not stop the audit; manual reference values remain active.",
            "This stage only reads old directories and writes outputs under Unknown-Key-Risk-Audit.",
        ],
    }
    write_json(results_dir / "unknown_source_audit.json", audit_payload)
    return targets, audit_payload
