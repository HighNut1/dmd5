from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEME = "KSP-CTM-v1"
SCHEME_ROOT = Path(__file__).resolve().parents[1]
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent

CACHE_DIR = SCHEME_ROOT / "cache"
TEMPLATES_DIR = SCHEME_ROOT / "templates"
RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"
CONFIGS_DIR = SCHEME_ROOT / "configs"

EXPECTED_G2_FINAL_EER = 0.06683087027914614
EXPECTED_G2_ALLPAIRS_EER = 0.09102011494252873
H1_FINAL_D4_EER = 0.07242364532019703
H1_ALLPAIRS_EER = 0.09170258620689656
H1_FULL1024_EER = 0.07799671592775041
H1_REVOCATION = 0.409233455657959

ALPHA_SOFT = 0.05
ALPHA_TERNARY = 0.95
BETA_SOFT = 10.0
TAU_TERNARY = 0.02
SELECTED_G = 768


def ensure_dirs() -> None:
    for path in (CACHE_DIR, TEMPLATES_DIR, RESULTS_DIR, REPORTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(str(key))
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

