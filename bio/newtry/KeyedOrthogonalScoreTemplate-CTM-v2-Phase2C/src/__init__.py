from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEME = "KOST-CTM-v2-Phase2C"
SCHEME_ROOT = Path(__file__).resolve().parents[1]
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent

RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"
CONFIGS_DIR = SCHEME_ROOT / "configs"

PHASE2B_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B"
PHASE2B_RESULTS = PHASE2B_ROOT / "results"
KOST_V1_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"
KOST_V1_RESULTS = KOST_V1_ROOT / "results"
PHASE2A_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2A"
PHASE2A_RESULTS = PHASE2A_ROOT / "results"
PAIR_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"

CANDIDATES = ["H2_KG_shuffle_q8", "H3_KG_shuffle_q6", "B2_KG_shuffle_q6"]
BASE_REFERENCES = {
    "H2_KG_shuffle_q8": "H2_hadamard_q8_m768",
    "H3_KG_shuffle_q6": "H3_hadamard_q6_m768",
    "B2_KG_shuffle_q6": "B2_block32_orthogonal_q6_m768",
}
SPLITS = ["calibration", "validation", "final_test", "final_allpairs"]
SCORE_VARIANTS = ["raw", "z_norm", "t_norm", "zt_norm", "quality_norm"]

H1_FINAL_D4_EER = 0.07242364532019703
ALLPAIRS_GUARDRAIL = 0.09278
PRIMARY_PROTOCOL = "T4_dev_imp_far_0p010"

PASS_BALANCED_ERROR = 0.08
PASS_FAR_FRR_GAP = 0.12
PASS_FINAL_FRR = 0.20
PASS_FINAL_FAR = 0.08


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, CONFIGS_DIR):
        path.mkdir(parents=True, exist_ok=True)
    for candidate in CANDIDATES:
        (RESULTS_DIR / candidate).mkdir(parents=True, exist_ok=True)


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
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            key = str(key)
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def sha256_file(path: Path, max_bytes: int | None = None) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    remaining = max_bytes
    with path.open("rb") as handle:
        while True:
            size = 1024 * 1024
            if remaining is not None:
                if remaining <= 0:
                    break
                size = min(size, remaining)
            chunk = handle.read(size)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def file_record(path: Path, *, critical: bool = True, sha_limit: int | None = None) -> dict[str, Any]:
    found = path.exists()
    rec: dict[str, Any] = {
        "found": found,
        "path": str(path),
        "critical": critical,
        "read_only": True,
        "final_test_used_for_selection": False,
    }
    if found:
        stat = path.stat()
        rec.update({"size": int(stat.st_size), "mtime": stat.st_mtime, "sha256": sha256_file(path, sha_limit) if path.is_file() else "directory"})
    return rec
