from __future__ import annotations

import csv
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


MODE_LINE = (
    "PARETO-ANALYSIS-V1 MODE: multi-objective frontier analysis for fingerprint "
    "cancelable binary template protection; no training; no old-directory writes."
)
PROJECT_ROOT = Path(__file__).resolve().parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "plots"
REPORTS_DIR = PROJECT_ROOT / "reports"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def parse_float(value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none", "null"}:
        return math.nan
    if text.endswith("%"):
        text = text[:-1].strip()
        return float(text) / 100.0
    return float(text)


def parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return default


def ensure_within_project(path: Path | str) -> Path:
    resolved = Path(path).resolve()
    project = PROJECT_ROOT.resolve()
    if not str(resolved).startswith(str(project)):
        raise ValueError(f"Refusing to write outside project root: {resolved}")
    return resolved


def ensure_parent(path: Path | str) -> Path:
    resolved = ensure_within_project(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def append_note(existing: str, extra: str) -> str:
    if not extra:
        return existing
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing}; {extra}"


def _csv_value(value: Any) -> Any:
    if value is None or is_nan(value):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_json_ready(inner) for inner in value]
    if isinstance(value, Path):
        return str(value)
    if is_nan(value):
        return None
    return value


def write_csv(path: Path | str, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> Path:
    target = ensure_parent(path)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
    return target


def write_json(path: Path | str, payload: Any) -> Path:
    target = ensure_parent(path)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(_json_ready(payload), handle, ensure_ascii=False, indent=2)
    return target


def write_text(path: Path | str, text: str) -> Path:
    target = ensure_parent(path)
    target.write_text(text, encoding="utf-8")
    return target


def read_json(path: Path, missing_sources: list[dict[str, str]] | None = None) -> Any | None:
    if not path.exists():
        register_missing_source(missing_sources, path, "missing_json")
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path, missing_sources: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    if not path.exists():
        register_missing_source(missing_sources, path, "missing_csv")
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def register_missing_source(
    missing_sources: list[dict[str, str]] | None,
    path: Path | str,
    reason: str,
) -> None:
    if missing_sources is None:
        return
    path_text = str(Path(path))
    item = {"path": path_text, "reason": reason}
    if item not in missing_sources:
        missing_sources.append(item)


def resolve_candidate(
    candidates: list[str],
    missing_sources: list[dict[str, str]],
    label: str,
) -> Path | None:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
        register_missing_source(missing_sources, path, f"{label}_missing")
    return None


def clean_local_pycache() -> list[str]:
    removed: list[str] = []
    for path in sorted(PROJECT_ROOT.rglob("__pycache__")):
        shutil.rmtree(path)
        removed.append(relative_to_project(path))
    return removed


def relative_to_project(path: Path | str) -> str:
    resolved = Path(path).resolve()
    return str(resolved.relative_to(PROJECT_ROOT.resolve()))


def list_project_files() -> list[str]:
    return [
        relative_to_project(path)
        for path in sorted(PROJECT_ROOT.rglob("*"))
        if path.is_file()
    ]

