from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


MODE_LINE = (
    "RAWBINARY-BACKBONE-TAILIMPROVE-STAGEB-LOADER-ALIGN MODE: "
    "checkpoint/model-loader/extractor alignment only; no training; no tail loss; "
    "no Final-D4 changes; no old-directory writes."
)

STAGE_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = STAGE_ROOT / "configs" / "loader_align_config.json"
CACHE_DIR = STAGE_ROOT / "cache"
EMBEDDINGS_DIR = STAGE_ROOT / "embeddings"
RESULTS_DIR = STAGE_ROOT / "results"
REPORTS_DIR = STAGE_ROOT / "reports"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
REPO_ROOT = BIO_ROOT.parent

READ_ONLY_ROOTS = (
    BIO_ROOT / "models",
    BIO_ROOT / "new",
    BIO_ROOT / "checkpoints",
    BIO_ROOT / "data",
    BIO_ROOT / "chaotic_system_cui_3_v1",
    BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining",
    BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve",
    BIO_ROOT / "chaotic_system_cui_3_v4_from_original",
    BIO_ROOT / "KC-NCT_effect_retest",
    BIO_ROOT / "CTM-chaotic",
    BIO_ROOT / "Chaos-Binarization-Improve",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB_refine",
)


def set_no_bytecode() -> None:
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    sys.dont_write_bytecode = True


def assert_inside_stage(path: str | Path) -> None:
    stage_root = STAGE_ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != stage_root and stage_root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside stageB_loader_align root: {resolved}")


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    assert_inside_stage(target)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_stage_dirs() -> None:
    for path in (CACHE_DIR, EMBEDDINGS_DIR, RESULTS_DIR, REPORTS_DIR):
        ensure_dir(path)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    return value


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(text), encoding="utf-8")


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    target = Path(path)
    assert_inside_stage(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    ordered.append(str(key))
        fieldnames = ordered
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_safe(value) for key, value in row.items()})


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_stage_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    return read_json(path)


def list_stage_files() -> list[str]:
    files: list[str] = []
    for item in sorted(STAGE_ROOT.rglob("*")):
        if item.is_file():
            files.append(str(item.relative_to(STAGE_ROOT)))
    return files


def remove_local_pycache(root: str | Path = STAGE_ROOT) -> list[str]:
    removed: list[str] = []
    for cache_dir in sorted(Path(root).rglob("__pycache__")):
        assert_inside_stage(cache_dir)
        shutil.rmtree(cache_dir, ignore_errors=True)
        removed.append(str(cache_dir.relative_to(STAGE_ROOT)))
    return removed


def canonical_path_text(path: str | Path) -> str:
    return str(Path(path).resolve())


def resolve_repo_relative_hint(value: str) -> Path:
    text = str(value).strip()
    if not text:
        return Path(text)
    if text.startswith("/"):
        return Path(text)
    if text.startswith("bio/"):
        return REPO_ROOT / text
    return Path(text)

