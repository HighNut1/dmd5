from __future__ import annotations

import csv
import io
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np


def assert_inside_root(root: Path, path: Path) -> None:
    root_resolved = Path(root).resolve()
    path_resolved = Path(path).resolve()
    if path_resolved != root_resolved and root_resolved not in path_resolved.parents:
        raise RuntimeError(f"refusing to write outside {root_resolved}: {path_resolved}")


def ensure_dirs(root: Path, *paths: Path) -> None:
    for path in paths:
        assert_inside_root(root, path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def write_json(root: Path, path: Path, payload: Any) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(root: Path, path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(root: Path, path: Path, text: str) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_pickle(root: Path, path: Path) -> Any:
    assert_inside_root(root, path)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(root: Path, path: Path, payload: Any) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def safe_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.mean(arr))


def safe_std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr))


def safe_quantile(values: list[float], q: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.quantile(arr, float(q)))


def summarize_distribution(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "median": math.nan,
            "p10": math.nan,
            "p25": math.nan,
            "p75": math.nan,
            "p90": math.nan,
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def percentile_against_controls(reference_score: float, control_scores: list[float]) -> float:
    arr = np.asarray(control_scores, dtype=np.float64)
    if arr.size == 0:
        return math.nan
    # Lower stolen EER is better. A value of 1.0 means the reference beat every control.
    return float(np.mean(arr >= float(reference_score)))


def list_files(root: Path) -> list[str]:
    output: list[str] = []
    for item in sorted(Path(root).rglob("*")):
        if item.is_dir() or "__pycache__" in item.parts:
            continue
        output.append(str(item))
    return output


def csv_text(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
