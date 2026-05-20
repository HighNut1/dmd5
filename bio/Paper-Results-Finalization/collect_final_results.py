from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "paper_results_config.json"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
LATEX_DIR = PROJECT_ROOT / "latex"
REPORTS_DIR = PROJECT_ROOT / "reports"
PAPER_DRAFT_DIR = PROJECT_ROOT / "paper_draft"


FINAL_MASTER_COLUMNS = [
    "internal_method_id",
    "paper_method_name",
    "paper_method_name_zh",
    "paper_role",
    "method_family",
    "stage_internal",
    "stolen_key_eer",
    "unknown_key_eer",
    "unknown_eer_ci_low",
    "unknown_eer_ci_high",
    "fixed_unknown_far",
    "revocation",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "bit_flip_vs_R0",
    "safe_feasible",
    "deploy_feasible",
    "final_decision",
    "paper_usage",
    "source_file",
    "notes",
    "stolen_key_eer_percent",
    "unknown_key_eer_percent",
    "full1024_gate_eer_percent",
    "allpairs_eer_percent",
    "bit_flip_percent",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dirs() -> None:
    for path in [RESULTS_DIR, FIGURES_DIR, FIGURES_DIR / "source_copied", LATEX_DIR, REPORTS_DIR, PAPER_DRAFT_DIR]:
        path.mkdir(parents=True, exist_ok=True)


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
    if not text or text.lower() in {"na", "nan", "none", "null", "n/a"}:
        return math.nan
    if text.endswith("%"):
        return float(text[:-1]) / 100.0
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


def display_raw(value: Any, digits: int = 12) -> str:
    value = parse_float(value)
    if is_nan(value):
        return "N/A"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".")


def display_percent(value: Any) -> str:
    value = parse_float(value)
    if is_nan(value):
        return "N/A"
    return f"{value * 100.0:.3f}"


def display_number(value: Any, digits: int = 3) -> str:
    value = parse_float(value)
    if is_nan(value):
        return "N/A"
    return f"{value:.{digits}f}"


def yes_no(value: Any) -> str:
    return "Yes" if parse_bool(value, default=False) else "No"


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def append_note(existing: str, extra: str) -> str:
    if not extra:
        return existing
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing}; {extra}"


def load_source_bundle(config: dict[str, Any]) -> dict[str, Any]:
    ensure_dirs()
    loaded_sources: list[dict[str, Any]] = []
    missing_sources: list[dict[str, Any]] = []
    dataframes: dict[str, pd.DataFrame] = {}
    json_objects: dict[str, Any] = {}
    texts: dict[str, str] = {}
    paths: dict[str, str] = {}

    for key, raw_path in config["source_paths"].items():
        path = Path(raw_path)
        paths[key] = str(path)
        if path.suffix.lower() == ".csv":
            if path.exists():
                df = pd.read_csv(path)
                dataframes[key] = df
                loaded_sources.append(
                    {
                        "key": key,
                        "path": str(path),
                        "type": "csv",
                        "status": "loaded",
                        "num_rows": int(len(df)),
                        "columns": list(df.columns),
                    }
                )
            else:
                dataframes[key] = pd.DataFrame()
                missing_sources.append({"key": key, "path": str(path), "reason": "missing_csv"})
        elif path.suffix.lower() == ".json":
            if path.exists():
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                json_objects[key] = payload
                loaded_sources.append(
                    {
                        "key": key,
                        "path": str(path),
                        "type": "json",
                        "status": "loaded",
                        "top_level_type": type(payload).__name__,
                    }
                )
            else:
                json_objects[key] = {}
                missing_sources.append({"key": key, "path": str(path), "reason": "missing_json"})
        elif path.suffix.lower() in {".md", ".txt"}:
            if path.exists():
                text = path.read_text(encoding="utf-8")
                texts[key] = text
                loaded_sources.append(
                    {
                        "key": key,
                        "path": str(path),
                        "type": "text",
                        "status": "loaded",
                        "num_chars": len(text),
                    }
                )
            else:
                texts[key] = ""
                missing_sources.append({"key": key, "path": str(path), "reason": "missing_text"})
        else:
            if path.exists():
                loaded_sources.append(
                    {
                        "key": key,
                        "path": str(path),
                        "type": "binary_or_image",
                        "status": "loaded",
                    }
                )
            else:
                missing_sources.append({"key": key, "path": str(path), "reason": "missing_file"})

    audit = {
        "generated_utc": utc_now_iso(),
        "sources_loaded": {
            "loaded_count": len(loaded_sources),
            "missing_count": len(missing_sources),
            "total_configured": len(config["source_paths"]),
        },
        "loaded_sources": loaded_sources,
        "missing_sources": missing_sources,
    }
    write_json(RESULTS_DIR / "final_result_sources_audit.json", audit)
    return {
        "config": config,
        "audit": audit,
        "dataframes": dataframes,
        "json_objects": json_objects,
        "texts": texts,
        "paths": paths,
    }


def row_by_internal_id(df: pd.DataFrame, method_id: str) -> pd.Series | None:
    if df.empty or "method_id" not in df.columns:
        return None
    subset = df[df["method_id"] == method_id]
    return subset.iloc[0] if not subset.empty else None


def mapping_dict(mapping_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if mapping_df.empty:
        return {}
    return {
        str(row["internal_method_id"]): row.to_dict()
        for _, row in mapping_df.iterrows()
    }


def _default_final_decision(method_id: str, row: pd.Series) -> str:
    if method_id == "main_reliability_chaotic_ctm":
        return "main_method"
    if method_id == "postprocess_correction_low_eer_unsafe":
        return "informative_but_infeasible"
    if method_id == "raw_full1024_baseline":
        return "baseline"
    if parse_bool(row.get("deploy_feasible"), False):
        return "main_method"
    if str(row.get("method_family", "")) == "RawBinary refinement":
        return "rawbinary_safe_tradeoff"
    return "not_selected"


def _default_paper_usage(method_id: str, paper_role: str, final_decision: str) -> str:
    if final_decision == "main_method":
        return "main result"
    if final_decision == "baseline":
        return "baseline comparison"
    if method_id == "postprocess_correction_low_eer_unsafe" or paper_role == "Pareto counterexample":
        return "Pareto counterexample"
    if "RawBinary" in paper_role or final_decision == "rawbinary_safe_tradeoff":
        return "RawBinary tradeoff evidence"
    if paper_role == "ablation":
        return "ablation context"
    return "supporting evidence"


def build_final_master_results(source_bundle: dict[str, Any], mapping_df: pd.DataFrame) -> pd.DataFrame:
    dataframes = source_bundle["dataframes"]
    pareto_df = dataframes.get("pareto_master_v1_2_csv", pd.DataFrame()).copy()
    final_candidate_df = dataframes.get("pareto_final_candidate_v1_2_csv", pd.DataFrame()).copy()
    if pareto_df.empty:
        result = pd.DataFrame(columns=FINAL_MASTER_COLUMNS)
        result.to_csv(RESULTS_DIR / "final_master_results.csv", index=False)
        return result

    name_map = mapping_dict(mapping_df)
    final_candidate_lookup = {}
    if not final_candidate_df.empty and "method_id" in final_candidate_df.columns:
        final_candidate_lookup = {
            str(row["method_id"]): row.to_dict()
            for _, row in final_candidate_df.iterrows()
        }

    rows: list[dict[str, Any]] = []
    for _, row in pareto_df.iterrows():
        method_id = str(row.get("method_id", ""))
        mapping = name_map.get(method_id, {})
        candidate_info = final_candidate_lookup.get(method_id, {})

        paper_name = str(mapping.get("paper_method_name", row.get("method_name", method_id)))
        paper_name_zh = str(mapping.get("paper_method_name_zh", row.get("method_name", method_id)))
        paper_role = str(mapping.get("paper_role", "supporting"))
        final_decision = str(candidate_info.get("final_decision", "")) or _default_final_decision(method_id, row)
        paper_usage = str(candidate_info.get("paper_usage", "")) or _default_paper_usage(method_id, paper_role, final_decision)

        notes = str(row.get("notes", "") or "")
        notes = append_note(notes, str(row.get("v1_2_interpretation", "") or ""))

        missing_metric_notes: list[str] = []
        for metric in ["stolen_key_eer", "unknown_key_eer", "revocation", "full1024_gate_eer", "allpairs_eer", "overlap_proxy", "bit_flip_vs_R0"]:
            if is_nan(parse_float(row.get(metric))):
                missing_metric_notes.append(metric)
        if missing_metric_notes:
            notes = append_note(notes, "missing_metrics=" + "|".join(missing_metric_notes))

        rows.append(
            {
                "internal_method_id": method_id,
                "paper_method_name": paper_name,
                "paper_method_name_zh": paper_name_zh,
                "paper_role": paper_role,
                "method_family": str(row.get("method_family", "")),
                "stage_internal": str(row.get("stage", "")),
                "stolen_key_eer": display_raw(row.get("stolen_key_eer")),
                "unknown_key_eer": display_raw(row.get("unknown_key_eer")),
                "unknown_eer_ci_low": display_raw(row.get("unknown_eer_ci_low")),
                "unknown_eer_ci_high": display_raw(row.get("unknown_eer_ci_high")),
                "fixed_unknown_far": display_raw(row.get("fixed_unknown_far")),
                "revocation": display_raw(row.get("revocation")),
                "full1024_gate_eer": display_raw(row.get("full1024_gate_eer")),
                "allpairs_eer": display_raw(row.get("allpairs_eer")),
                "overlap_proxy": display_raw(row.get("overlap_proxy")),
                "bit_flip_vs_R0": display_raw(row.get("bit_flip_vs_R0")),
                "safe_feasible": str(parse_bool(row.get("safe_feasible"), False)),
                "deploy_feasible": str(parse_bool(row.get("deploy_feasible"), False)),
                "final_decision": final_decision,
                "paper_usage": paper_usage,
                "source_file": str(row.get("source_file", source_bundle["paths"].get("pareto_master_v1_2_csv", ""))),
                "notes": notes,
                "stolen_key_eer_percent": display_percent(row.get("stolen_key_eer")),
                "unknown_key_eer_percent": display_percent(row.get("unknown_key_eer")),
                "full1024_gate_eer_percent": display_percent(row.get("full1024_gate_eer")),
                "allpairs_eer_percent": display_percent(row.get("allpairs_eer")),
                "bit_flip_percent": display_percent(row.get("bit_flip_vs_R0")),
            }
        )

    final_master = pd.DataFrame(rows, columns=FINAL_MASTER_COLUMNS)
    final_master.to_csv(RESULTS_DIR / "final_master_results.csv", index=False)
    return final_master


def clean_local_pycache() -> list[str]:
    removed: list[str] = []
    for path in sorted(PROJECT_ROOT.rglob("__pycache__")):
        shutil.rmtree(path)
        removed.append(str(path.relative_to(PROJECT_ROOT)))
    return removed

