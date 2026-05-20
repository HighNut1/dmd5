from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path("/root/autodl-tmp/cui/bio")
DATAHUB_ROOT = PROJECT_ROOT / "DataHub" / "v1"
READINESS_ROOT = PROJECT_ROOT / "DataHub" / "v1_experiment_readiness"
RESULTS_DIR = READINESS_ROOT / "results"
REPORTS_DIR = READINESS_ROOT / "reports"
CACHE_DIR = READINESS_ROOT / "cache"


REQUIRED_MANIFESTS = {
    "master": DATAHUB_ROOT / "manifests" / "datahub_master_manifest.csv",
    "fvc2004_current_finetune_train": DATAHUB_ROOT / "manifests" / "splits" / "fvc2004_current_finetune_train.csv",
    "fvc2004_current_final_test": DATAHUB_ROOT / "manifests" / "splits" / "fvc2004_current_final_test.csv",
    "external_supervised_train_split": DATAHUB_ROOT / "manifests" / "splits" / "external_supervised_train_split.csv",
    "external_supervised_val_split": DATAHUB_ROOT / "manifests" / "splits" / "external_supervised_val_split.csv",
    "external_ssl_train_split": DATAHUB_ROOT / "manifests" / "splits" / "external_ssl_train_split.csv",
    "external_supervised_pretrain_manifest": DATAHUB_ROOT / "manifests" / "external_supervised_pretrain_manifest.csv",
    "external_ssl_pretrain_manifest": DATAHUB_ROOT / "manifests" / "external_ssl_pretrain_manifest.csv",
    "excluded_or_unsafe_manifest": DATAHUB_ROOT / "manifests" / "excluded_or_unsafe_manifest.csv",
}

ADAPTERS = {
    "standard_rgb_dataset": DATAHUB_ROOT / "adapters" / "standard_rgb_dataset.py",
    "ofg_prior_dataset": DATAHUB_ROOT / "adapters" / "ofg_prior_dataset.py",
    "ssl_pair_dataset": DATAHUB_ROOT / "adapters" / "ssl_pair_dataset.py",
}

DECISION_JSON = DATAHUB_ROOT / "results" / "datahub_v1_decision.json"


def ensure_output_dirs() -> None:
    for path in [RESULTS_DIR, REPORTS_DIR, CACHE_DIR, CACHE_DIR / "r0_datahub_replay"]:
        path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fieldnames})


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if value is None:
        return ""
    return value


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def to_int(value: Any, default: int = -1) -> int:
    try:
        text = str(value).strip()
        if text == "" or text.lower() == "nan":
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default


def to_float(value: Any, default: float = float("nan")) -> float:
    try:
        text = str(value).strip()
        if text == "" or text.lower() == "nan":
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def load_datahub_context() -> dict[str, Any]:
    ensure_output_dirs()
    decision = read_json(DECISION_JSON, default={}) or {}
    missing_manifests = [str(path) for path in REQUIRED_MANIFESTS.values() if not path.exists()]
    missing_adapters = [str(path) for path in ADAPTERS.values() if not path.exists()]
    discovered_names: list[str] = []
    if REQUIRED_MANIFESTS["master"].exists():
        try:
            rows = read_csv_rows(REQUIRED_MANIFESTS["master"])
            discovered_names = sorted({row.get("dataset_name", "") for row in rows if row.get("dataset_name")})
        except OSError:
            discovered_names = []

    audit = {
        "datahub_found": DATAHUB_ROOT.exists(),
        "decision_json_found": DECISION_JSON.exists(),
        "required_manifests_found": len(missing_manifests) == 0,
        "adapters_found": len(missing_adapters) == 0,
        "validation_passed": bool(decision.get("validation_passed")),
        "split_leakage_free": bool(decision.get("split_leakage_free")),
        "final_eval_isolated": bool(decision.get("final_eval_isolated")),
        "adapters_ready": bool(decision.get("adapters_ready")),
        "missing_files": missing_manifests + missing_adapters + ([] if DECISION_JSON.exists() else [str(DECISION_JSON)]),
        "discovered_dataset_names": discovered_names,
        "datahub_root": str(DATAHUB_ROOT),
        "source_decision_json": str(DECISION_JSON),
        "required_manifest_paths": {key: str(path) for key, path in REQUIRED_MANIFESTS.items()},
        "adapter_paths": {key: str(path) for key, path in ADAPTERS.items()},
    }
    write_json(RESULTS_DIR / "datahub_readiness_input_audit.json", audit)
    return {
        "project_root": PROJECT_ROOT,
        "datahub_root": DATAHUB_ROOT,
        "readiness_root": READINESS_ROOT,
        "results_dir": RESULTS_DIR,
        "reports_dir": REPORTS_DIR,
        "cache_dir": CACHE_DIR,
        "decision": decision,
        "input_audit": audit,
        "manifests": REQUIRED_MANIFESTS,
        "adapters": ADAPTERS,
    }

