from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEME = "KOST-CTM-v2-Phase2A"
SCHEME_ROOT = Path(__file__).resolve().parents[1]
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent
RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"
CONFIGS_DIR = SCHEME_ROOT / "configs"

KOST_V1_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"
KOST_V1_RESULTS = KOST_V1_ROOT / "results"
KOST_V1_TEMPLATES = KOST_V1_ROOT / "templates"

EXPECTED = {
    "H2_hadamard_q8_m768": {"final_EER": 0.06420361247947455, "allpairs": 0.09015778251599147, "unknown": 0.438095, "stolen": 0.06420361247947455, "revocation": 0.584914},
    "H3_hadamard_q6_m768": {"final_EER": 0.06551724137931035, "allpairs": 0.09087579957356076, "unknown": 0.433333, "stolen": 0.06551724137931035, "revocation": 0.589970},
    "B2_block32_orthogonal_q6_m768": {"final_EER": 0.0651888341543514, "allpairs": 0.09155863539445629, "unknown": 0.347619, "stolen": 0.0651888341543514, "revocation": 0.569153},
}
CANDIDATES = list(EXPECTED)
H1_FINAL_D4_EER = 0.07242364532019703


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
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

