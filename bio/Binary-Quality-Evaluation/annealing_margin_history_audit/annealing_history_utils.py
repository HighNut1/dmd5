from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
BIO_ROOT = ROOT.parent.parent

ANNEALING_DIR = BIO_ROOT / "annealing"
RESULTS_SCAN_DIR = BIO_ROOT / "results"
CHECKPOINTS_SCAN_DIR = BIO_ROOT / "checkpoints"
BASELINE_BQCT_RESULTS_DIR = BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results"
EXTENDED_BQCT_RESULTS_DIR = BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results"

RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

MODE_LINE = (
    "ANNEALING-MARGIN-HISTORY-AUDIT MODE: audit previous annealing and margin-aware "
    "binarization experiments; no training; no model modification; no old-directory writes."
)

RESOURCE_PATHS = {
    "annealing_dir": ANNEALING_DIR,
    "results_dir": RESULTS_SCAN_DIR,
    "checkpoints_dir": CHECKPOINTS_SCAN_DIR,
    "baseline_bqct_results_dir": BASELINE_BQCT_RESULTS_DIR,
    "extended_bqct_results_dir": EXTENDED_BQCT_RESULTS_DIR,
}

KEYWORD_PATTERN = re.compile(r"(anneal|margin|decorr|inter|outer|zero|consisten|ctm)", re.IGNORECASE)
MARGIN_FILE_PATTERN = re.compile(r"(margin|anneal|decorr|zero|inter|outer)", re.IGNORECASE)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def stringify_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "NaN"
        return repr(float(value))
    return value


def write_csv_rows(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: stringify_csv_value(row.get(key)) for key in fieldnames})


def parse_float(value: Any) -> float:
    if value in (None, "", "NaN", "nan", "N/A", "n/a", "missing", "unavailable"):
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except Exception:
        return math.nan


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in (None, ""):
        return None
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "pass"}:
        return True
    if lowered in {"false", "0", "no", "fail"}:
        return False
    return None


def safe_relpath(path: Path, start: Path) -> str:
    return str(path.resolve().relative_to(start.resolve()))


def is_text_file(path: Path) -> bool:
    return path.suffix.lower() in {".py", ".json", ".csv", ".md", ".txt"}


def iter_annealing_files() -> list[Path]:
    files: list[Path] = []
    if not ANNEALING_DIR.exists():
        return files
    for path in sorted(ANNEALING_DIR.rglob("*")):
        if "__pycache__" in path.parts:
            continue
        if path.is_file():
            files.append(path)
    return files


def iter_relevant_artifacts() -> list[Path]:
    artifacts: list[Path] = []
    for root in [RESULTS_SCAN_DIR, CHECKPOINTS_SCAN_DIR, ANNEALING_DIR]:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            if not is_text_file(path):
                continue
            if KEYWORD_PATTERN.search(path.name) or KEYWORD_PATTERN.search(str(path.parent)):
                artifacts.append(path)
    return artifacts


def audit_input_resources() -> dict[str, Any]:
    status_rows: list[dict[str, Any]] = []
    loaded: list[str] = []
    missing: list[str] = []
    for resource_id, path in RESOURCE_PATHS.items():
        exists = path.exists()
        status_rows.append(
            {
                "resource_id": resource_id,
                "path": str(path),
                "exists": exists,
                "kind": "dir" if path.is_dir() else "file",
                "status": "loaded" if exists else "missing",
            }
        )
        if exists:
            loaded.append(resource_id)
        else:
            missing.append(resource_id)
    return {
        "generated_utc": utc_now_iso(),
        "mode_line": MODE_LINE,
        "base_dir": str(ROOT),
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resource_status": status_rows,
        "notes": "annealing source inventory ignores old __pycache__ bytecode artifacts and focuses on readable source/results metadata.",
    }


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    rule_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join([header_line, rule_line, body])


def extract_experiment_name_from_text(text: str) -> str | None:
    match = re.search(r'EXPERIMENT_NAME\s*=\s*"([^"]+)"', text)
    if match:
        return match.group(1)
    match = re.search(r"'experiment_name'\s*:\s*'([^']+)'", text)
    if match:
        return match.group(1)
    return None


def short_file_description(path: Path, text: str) -> str:
    name = path.name
    lower_name = name.lower()
    if name == "zero.py":
        return "Linear-beta annealing that adds a zero-margin penalty on hash_code=tanh(beta z)."
    if name == "stage.py":
        return "Piecewise beta annealing baseline without explicit margin-aware prebinary regularization."
    if name == "inter_margin.py":
        return "Short search over inter-class margin on class centers plus intra-class consistency in hash space."
    if name == "intra_outer.py":
        return "Hash-space intra-class consistency plus inter-class center separation with linear beta."
    if name == "intra_outer_sweep.py":
        return "Hyperparameter sweep over inter-class margin and alpha_5 for the intra+outer loss family."
    if name == "class_Consistency_Constraint.py":
        return "Hash-space intra-class consistency regularization without explicit prebinary margin."
    if name == "stage_margin_decorr.py":
        return "Piecewise beta training with explicit prebinary margin on z_prebinary and decorrelation on hash_code."
    if name == "stage_margin_decorr_v2.py":
        return "Second stage+margin+decorrelation variant that preserves z_prebinary for direct margin penalties."
    if name == "stage_margin_decorr_search.py":
        return "Short search over prebinary_margin, alpha_4 and alpha_5 using selection_score and near_zero_ratio."
    if name.endswith("_test.py") or "test" in lower_name:
        return "Evaluation script that exports raw 1024-bit and CTM metrics from a saved checkpoint."
    if name in {"compare_ctm_results.py", "export_ctm_report.py"}:
        return "Post-hoc result aggregation/reporting helper for older annealing experiments."
    if "baseline" in lower_name:
        return "Continuous-feature baseline or baseline evaluation script used as a non-binarized reference."
    if "zero" in lower_name:
        return "Zero-margin related training or evaluation script."
    if "margin" in lower_name or "decorr" in lower_name:
        return "Margin-aware or decorrelation-related annealing source file."
    if "outer" in lower_name or "inter" in lower_name:
        return "Inter-class / outer-margin related annealing source file."
    if "consisten" in lower_name:
        return "Consistency-regularized annealing source file."
    return "Annealing history source file."


def experiment_stub(experiment_name: str) -> dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "artifact_files": [],
        "result_dirs": set(),
        "checkpoint_paths": set(),
        "script_names": set(),
        "epochs": math.nan,
        "batch_size": math.nan,
        "lr": math.nan,
        "beta_start": math.nan,
        "beta_end": math.nan,
        "margin_params": {},
        "alpha_params": {},
        "lambda_params": {},
        "selection_criterion": "",
        "available_metrics": set(),
        "notes": [],
    }


def serialise_mapping(mapping: dict[str, Any]) -> str:
    if not mapping:
        return ""
    return json.dumps(mapping, ensure_ascii=False, sort_keys=True)


def serialise_set(values: set[str]) -> str:
    if not values:
        return ""
    return "|".join(sorted(values))
