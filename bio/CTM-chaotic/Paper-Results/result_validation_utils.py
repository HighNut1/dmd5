from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


NA_STRING = "NA"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _stringify_csv_value(value: Any) -> str:
    if value is None:
        return NA_STRING
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        if math.isnan(value):
            return NA_STRING
        return repr(value)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _stringify_csv_value(row.get(name)) for name in fieldnames})


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def to_int(value: Any) -> int | None:
    number = to_float(value)
    if number is None:
        return None
    return int(number)


def to_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def approx_equal(actual: Any, expected: float, tol: float = 1e-12) -> bool:
    number = to_float(actual)
    if number is None:
        return False
    return abs(number - expected) <= tol


def mean_or_none(values: Iterable[Any]) -> float | None:
    cleaned = [to_float(value) for value in values]
    cleaned = [value for value in cleaned if value is not None]
    if not cleaned:
        return None
    return mean(cleaned)


def first(items: Iterable[Any], default: Any = None) -> Any:
    for item in items:
        return item
    return default


def safe_divide(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return numerator / denominator


def percent(value: Any) -> float | None:
    number = to_float(value)
    if number is None:
        return None
    return number * 100.0


def latex_escape(text: Any) -> str:
    raw = "" if text is None else str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = raw
    for old, new in replacements.items():
        escaped = escaped.replace(old, new)
    return escaped


def fmt_eer_percent(value: Any) -> str:
    number = percent(value)
    return NA_STRING if number is None else f"{number:.2f}\\%"


def fmt_auc(value: Any) -> str:
    number = to_float(value)
    return NA_STRING if number is None else f"{number:.4f}"


def fmt_revocation(value: Any) -> str:
    number = to_float(value)
    return NA_STRING if number is None else f"{number:.3f}"


def fmt_bool(value: Any) -> str:
    parsed = to_bool(value)
    if parsed is None:
        return NA_STRING
    return "Yes" if parsed else "No"


def fmt_plain(value: Any) -> str:
    if value is None:
        return NA_STRING
    return str(value)


def choose_existing_path(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def maybe_number(value: Any) -> Any:
    number = to_float(value)
    if number is not None:
        return number
    parsed_bool = to_bool(value)
    if parsed_bool is not None:
        return parsed_bool
    return value


def count_status(rows: list[dict[str, Any]], status: str) -> int:
    return sum(1 for row in rows if row.get("status") == status)

