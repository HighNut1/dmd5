from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


SCHEME = "KOST-CTM-v2-Phase2B"
SCHEME_ROOT = Path(__file__).resolve().parents[1]
NEWTRY_ROOT = SCHEME_ROOT.parent
BIO_ROOT = NEWTRY_ROOT.parent

RESULTS_DIR = SCHEME_ROOT / "results"
REPORTS_DIR = SCHEME_ROOT / "reports"
CONFIGS_DIR = SCHEME_ROOT / "configs"
TEMPLATES_DIR = SCHEME_ROOT / "templates"

KOST_V1_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"
KOST_V1_RESULTS = KOST_V1_ROOT / "results"
KOST_V1_TEMPLATES = KOST_V1_ROOT / "templates"

PHASE2A_ROOT = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2A"
PHASE2A_RESULTS = PHASE2A_ROOT / "results"

PAIR_ROOT = BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache"

H1_FINAL_D4_EER = 0.07242364532019703
ALLPAIRS_GUARDRAIL = 0.09278
UNKNOWN_KEY_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396

BASE_CANDIDATES = {
    "H2": "H2_hadamard_q8_m768",
    "H3": "H3_hadamard_q6_m768",
    "B2": "B2_block32_orthogonal_q6_m768",
}

EXPECTED_V1 = {
    "H2_hadamard_q8_m768": {
        "final_EER": 0.06420361247947455,
        "allpairs": 0.09015778251599147,
        "unknown": 0.438095,
        "stolen": 0.06420361247947455,
        "revocation": 0.584914,
        "q_bits": 8,
        "transform": "hadamard_orthogonal",
        "block_size": None,
    },
    "H3_hadamard_q6_m768": {
        "final_EER": 0.06551724137931035,
        "allpairs": 0.09087579957356076,
        "unknown": 0.433333,
        "stolen": 0.06551724137931035,
        "revocation": 0.589970,
        "q_bits": 6,
        "transform": "hadamard_orthogonal",
        "block_size": None,
    },
    "B2_block32_orthogonal_q6_m768": {
        "final_EER": 0.0651888341543514,
        "allpairs": 0.09155863539445629,
        "unknown": 0.347619,
        "stolen": 0.0651888341543514,
        "revocation": 0.569153,
        "q_bits": 6,
        "transform": "block_orthogonal",
        "block_size": 32,
    },
}

KG_CANDIDATES = {
    "H2_KG_shuffle_q8": {
        "base": "H2_hadamard_q8_m768",
        "q_bits": 8,
        "dropout_rate": 0.0,
        "dropout": False,
    },
    "H3_KG_shuffle_q6": {
        "base": "H3_hadamard_q6_m768",
        "q_bits": 6,
        "dropout_rate": 0.0,
        "dropout": False,
    },
    "B2_KG_shuffle_q6": {
        "base": "B2_block32_orthogonal_q6_m768",
        "q_bits": 6,
        "dropout_rate": 0.0,
        "dropout": False,
    },
    "H2_KG_drop10_q8": {
        "base": "H2_hadamard_q8_m768",
        "q_bits": 8,
        "dropout_rate": 0.10,
        "dropout": True,
    },
    "H3_KG_drop10_q6": {
        "base": "H3_hadamard_q6_m768",
        "q_bits": 6,
        "dropout_rate": 0.10,
        "dropout": True,
    },
    "B2_KG_drop10_q6": {
        "base": "B2_block32_orthogonal_q6_m768",
        "q_bits": 6,
        "dropout_rate": 0.10,
        "dropout": True,
    },
}

NO_DROP_KG = [name for name, spec in KG_CANDIDATES.items() if not spec["dropout"]]
DROP_KG = [name for name, spec in KG_CANDIDATES.items() if spec["dropout"]]


def ensure_dirs() -> None:
    for path in (RESULTS_DIR, REPORTS_DIR, CONFIGS_DIR, TEMPLATES_DIR):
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


def stable_hash_int(text: str, modulo: int | None = None) -> int:
    value = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little", signed=False)
    return int(value % modulo) if modulo else int(value)
