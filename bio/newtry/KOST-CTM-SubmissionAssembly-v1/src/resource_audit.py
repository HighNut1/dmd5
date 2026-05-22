from __future__ import annotations

from pathlib import Path
from typing import Any

from . import (
    FIGPREP_CHECKLIST,
    FIGPREP_CITATION_MAP,
    FIGPREP_FIGURE_PLAN,
    FIGPREP_REPORTS,
    FIGPREP_SPECS,
    FINAL_PAPER,
    FINAL_RESULTS,
    POLISH_MANUSCRIPT,
    POLISH_REPORTS,
    POLISH_TABLES,
    REPORTS_DIR,
    TABLES,
    file_record,
    write_json,
)


def _records(paths: dict[str, tuple[Path, bool]]) -> dict[str, dict[str, Any]]:
    return {name: file_record(path, required=required) for name, (path, required) in paths.items()}


def _glob_records(root: Path, pattern: str, required: bool = True) -> dict[str, dict[str, Any]]:
    return {path.name: file_record(path, required=required) for path in sorted(root.glob(pattern))}


def run(allow_missing_optional: bool = False) -> dict[str, Any]:
    polish_paths = {
        "manuscript": (POLISH_MANUSCRIPT, True),
        "final_consistency_check": (POLISH_REPORTS / "final_consistency_check.json", True),
    }
    table_records = {filename: file_record(POLISH_TABLES / filename, required=True) for _, _, filename in TABLES}
    figure_paths = {
        "figure_plan": (FIGPREP_FIGURE_PLAN / "figure_plan.md", False),
        "figure_captions": (FIGPREP_FIGURE_PLAN / "figure_captions.md", False),
        "citation_mapping": (FIGPREP_CITATION_MAP / "citation_mapping.md", True),
        "citation_queries_for_human": (FIGPREP_CITATION_MAP / "citation_queries_for_human.md", True),
        "final_submission_todo": (FIGPREP_CHECKLIST / "final_submission_todo.md", True),
        "manuscript_final_check": (FIGPREP_REPORTS / "manuscript_final_check.json", True),
    }
    final_paths = {
        "final_candidate_metrics": (FINAL_RESULTS / "final_candidate_metrics.json", True),
        "limitations": (FINAL_PAPER / "limitations.md", True),
    }
    resources: dict[str, Any] = {
        "manuscript_polish": {**_records(polish_paths), "tables": table_records},
        "figure_citation_prep": {**_records(figure_paths), "figure_specs": _glob_records(FIGPREP_SPECS, "*.md", True)},
        "final_candidate": _records(final_paths),
    }
    missing_required: list[str] = []
    missing_optional: list[str] = []
    for group_name, group in resources.items():
        for name, record in group.items():
            if isinstance(record, dict) and "found" in record:
                if record["missing"] and record["required"]:
                    missing_required.append(f"{group_name}.{name}")
                elif record["missing"]:
                    missing_optional.append(f"{group_name}.{name}")
            elif isinstance(record, dict):
                for child_name, child in record.items():
                    if child["missing"] and child["required"]:
                        missing_required.append(f"{group_name}.{name}.{child_name}")
                    elif child["missing"]:
                        missing_optional.append(f"{group_name}.{name}.{child_name}")
    payload = {
        "resources": resources,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "allow_missing_optional": allow_missing_optional,
        "read_only": True,
        "pass": not missing_required and (allow_missing_optional or not missing_optional),
    }
    write_json(REPORTS_DIR / "input_resource_audit.json", payload)
    if missing_required or (missing_optional and not allow_missing_optional):
        raise FileNotFoundError(f"Missing resources: required={missing_required}, optional={missing_optional}")
    return payload
