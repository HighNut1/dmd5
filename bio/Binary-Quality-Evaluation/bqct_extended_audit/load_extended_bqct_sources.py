from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "bqct_extended_config.json"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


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
    if isinstance(value, (np.floating,)):
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return "NaN"
        return repr(numeric)
    if isinstance(value, (np.integer,)):
        return int(value)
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
    if value in (None, "", "NaN", "nan", "N/A", "n/a", "unavailable", "missing"):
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
    if lowered in {"true", "yes", "1", "pass"}:
        return True
    if lowered in {"false", "no", "0", "fail"}:
        return False
    return None


def rows_by_key(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if key in row:
            out[str(row[key])] = row
    return out


def rows_by_keys(rows: list[dict[str, str]], key_a: str, key_b: str) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if key_a in row and key_b in row:
            out[(str(row[key_a]), str(row[key_b]))] = row
    return out


def metric_rows_by_name(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {str(row["metric_name"]): row for row in rows}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    return read_json(config_path or CONFIG_PATH)


def method_specs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(key): dict(value) for key, value in config["methods"].items()}


def alias_to_method_id(config: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for method_id, spec in method_specs(config).items():
        mapping[method_id] = method_id
        mapping[method_id.lower()] = method_id
        for alias in spec.get("aliases", []):
            mapping[str(alias)] = method_id
            mapping[str(alias).lower()] = method_id
    return mapping


def canonical_method_id(config: dict[str, Any], value: str | None) -> str | None:
    if value is None:
        return None
    mapping = alias_to_method_id(config)
    if value in mapping:
        return mapping[value]
    lowered = str(value).lower()
    if lowered in mapping:
        return mapping[lowered]
    return None


def audit_input_resources(config: dict[str, Any]) -> dict[str, Any]:
    resources: list[dict[str, Any]] = []
    loaded: list[str] = []
    missing: list[str] = []
    for resource_id, meta in config["inputs"].items():
        path = Path(meta["path"])
        exists = path.exists()
        resources.append(
            {
                "resource_id": resource_id,
                "path": str(path),
                "required": bool(meta.get("required", False)),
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
        "mode_line": config["mode_line"],
        "base_dir": config["base_dir"],
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resource_status": resources,
    }


def _load_optional_csv(config: dict[str, Any], key: str) -> list[dict[str, str]]:
    path = Path(config["inputs"][key]["path"])
    return read_csv_rows(path) if path.exists() else []


def _load_optional_json(config: dict[str, Any], key: str) -> Any:
    path = Path(config["inputs"][key]["path"])
    return read_json(path) if path.exists() else {}


def _load_optional_text(config: dict[str, Any], key: str) -> str:
    path = Path(config["inputs"][key]["path"])
    return read_text(path) if path.exists() else ""


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    rule_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join([header_line, rule_line, body])


def method_summary_sentence(method_id: str) -> str:
    summaries = {
        "raw1024_baseline": "Raw baseline 是原始硬二值参照，用来给后续 protected-template 与二值化改进提供统一坐标系。",
        "reliability_aware_chaotic_ctm": "Main CTM 不是所有单项都最优，但它是当前唯一同时通过完整 deploy guardrail 的方法。",
        "postprocess_correction_low_eer_unsafe": "PostLow 说明更低的认证 EER 可能伴随 unknown-key 风险和结构漂移，因此不能只看 EER。",
        "freezebn_shortstep_best": "FreezeBN/A 证明 RawBinary 线可以把 CTM EER 再压低，但 overlap 与 gate 未同时过线。",
        "light_rank_imp_tail_point": "Rank+Imp/B 证明 RawBinary 线也可以把 overlap 压得更好，但 CTM EER 会略回退。",
        "tailv2_interp_interp_ab_coarse_a400": "Mix40 说明某些二维投影接近 deploy 边界，但完整 guardrail 仍然会把它挡在 deploy 区域外。",
        "tailv2_interp_interp_ab_coarse_a500": "Mix50 进一步说明 overlap 与 all-pairs 的改善不等于最终 deploy 可行。",
        "tailv2_micro_v2_t3_batch10": "Ultra-light Tail 说明极弱微调也能带来 CTM 侧收益，但 overlap 仍然没有进入 deploy 区域。",
        "trainable_protected_template_module": "Trainable 模块 revocation 很高，但认证性能明显太差，是高 revocation 不能替代认证质量的反例。",
    }
    return summaries.get(method_id, "BQ-CT 扩展审计方法。")


def interpret_guardrail_flags(row: dict[str, Any]) -> dict[str, Any]:
    flags = [
        ("unknown", row["unknown_pass"]),
        ("revocation", row["revocation_pass"]),
        ("bit_flip", row["bit_flip_pass"]),
        ("stolen_key", row["stolen_key_pass"]),
        ("gate", row["gate_pass"]),
        ("allpairs", row["allpairs_pass"]),
        ("overlap", row["overlap_pass"]),
    ]
    failed = [name for name, value in flags if value == "fail"]
    missing = [name for name, value in flags if value == "missing"]
    if row.get("method_id") == "raw1024_baseline":
        failed.append("raw_reference_not_protected_method")
    if row["deploy_feasible"]:
        interpretation = "通过当前完整 deploy guardrail。"
    elif row["safe_feasible"]:
        interpretation = "通过安全门禁，但仍未满足完整 deploy guardrail。"
    else:
        interpretation = "未通过当前 BQ-CT 安全或部署门禁。"
    return {
        "failed_guardrails": "|".join(failed) if failed else "",
        "missing_guardrails": "|".join(missing) if missing else "",
        "guardrail_interpretation": interpretation,
    }


def compute_guardrail_flags(config: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    g = config["guardrails"]
    method_id = str(row.get("method_id", ""))
    method_family = str(row.get("method_family", "")).lower()

    def lower_pass(value: Any, threshold: float) -> str:
        numeric = parse_float(value)
        if math.isnan(numeric):
            return "missing"
        return "pass" if numeric <= threshold else "fail"

    def higher_pass(value: Any, threshold: float) -> str:
        numeric = parse_float(value)
        if math.isnan(numeric):
            return "missing"
        return "pass" if numeric >= threshold else "fail"

    unknown_pass = lower_pass(row.get("unknown_key_eer"), float(g["unknown_guardrail"]))
    revocation_pass = higher_pass(row.get("revocation"), float(g["revocation_guardrail"]))
    bit_flip_value = parse_float(row.get("bit_flip_vs_baseline"))
    if math.isnan(bit_flip_value):
        if method_id == "trainable_protected_template_module" or "protected transform" in method_family:
            bit_flip_pass = "pass"
        else:
            bit_flip_pass = "missing"
    else:
        bit_flip_pass = "pass" if bit_flip_value <= float(g["bit_flip_guardrail"]) else "fail"
    stolen_key_pass = lower_pass(row.get("stolen_key_eer"), float(g["main_ctm_stolen_key_eer"]))
    gate_pass = lower_pass(row.get("full1024_gate_eer"), float(g["raw_full1024_gate_eer"]))
    allpairs_pass = lower_pass(row.get("allpairs_eer"), float(g["raw_allpairs_eer"]))
    overlap_pass = lower_pass(row.get("overlap_proxy"), float(g["raw_overlap_proxy"]))

    safe_feasible = unknown_pass == "pass" and revocation_pass == "pass" and bit_flip_pass == "pass"
    if method_id == "raw1024_baseline":
        safe_feasible = False
        deploy_feasible = False
    else:
        deploy_feasible = (
            safe_feasible
            and stolen_key_pass == "pass"
            and gate_pass == "pass"
            and allpairs_pass == "pass"
            and overlap_pass == "pass"
            and bit_flip_pass == "pass"
        )
    payload = {
        "method_id": method_id,
        "paper_name": row.get("paper_name", ""),
        "unknown_pass": unknown_pass,
        "revocation_pass": revocation_pass,
        "bit_flip_pass": bit_flip_pass,
        "stolen_key_pass": stolen_key_pass,
        "gate_pass": gate_pass,
        "allpairs_pass": allpairs_pass,
        "overlap_pass": overlap_pass,
        "safe_feasible": safe_feasible,
        "deploy_feasible": deploy_feasible,
    }
    payload.update(interpret_guardrail_flags(payload))
    return payload


def lookup_method_row(indexed_rows: dict[str, dict[str, str]], config: dict[str, Any], method_id: str) -> dict[str, str] | None:
    aliases = [method_id] + list(method_specs(config).get(method_id, {}).get("aliases", []))
    for alias in aliases:
        if alias in indexed_rows:
            return indexed_rows[alias]
    for alias in aliases:
        lowered = str(alias).lower()
        for key, row in indexed_rows.items():
            if str(key).lower() == lowered:
                return row
    return None


def load_context(config_path: str | Path | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    input_audit = audit_input_resources(config)

    baseline_schema_rows = _load_optional_csv(config, "baseline_bqct_schema_csv")
    baseline_metric_rows = _load_optional_csv(config, "baseline_bqct_metrics_csv")
    best_metric_rows = _load_optional_csv(config, "best_ctm_bqct_metrics_csv")
    baseline_vs_best_comparison_rows = _load_optional_csv(config, "baseline_vs_best_comparison_csv")
    global_selected_rows = _load_optional_csv(config, "global_vs_selected_quality_csv")
    baseline_dimension_rows = _load_optional_csv(config, "baseline_vs_best_dimension_summary_csv")
    baseline_decision_report = _load_optional_json(config, "baseline_vs_best_decision_report_json")
    baseline_report_text = _load_optional_text(config, "baseline_vs_best_report_md")

    pareto_master_rows = _load_optional_csv(config, "pareto_master_table_v1_2_csv")
    final_candidate_v12_rows = _load_optional_csv(config, "final_candidate_table_v1_2_csv")
    tail_v2_tradeoff_rows = _load_optional_csv(config, "tail_v2_tradeoff_summary_csv")
    pareto_v12_report = _load_optional_json(config, "pareto_v1_2_decision_report_json")
    pareto_report_text = _load_optional_text(config, "pareto_report_v1_2_md")

    unknown_summary_rows = _load_optional_csv(config, "unknown_audit_summary_csv")
    fixed_threshold_rows = _load_optional_csv(config, "fixed_threshold_audit_csv")
    bootstrap_unknown_rows = _load_optional_csv(config, "bootstrap_unknown_ci_csv")
    unknown_decision_report = _load_optional_json(config, "unknown_audit_decision_report_json")
    unknown_report_text = _load_optional_text(config, "unknown_key_audit_report_md")

    final_master_rows = _load_optional_csv(config, "final_master_results_csv")
    final_candidate_rows = _load_optional_csv(config, "final_candidate_table_csv")
    main_ctm_comparison_rows = _load_optional_csv(config, "main_ctm_comparison_table_csv")
    pareto_key_points_rows = _load_optional_csv(config, "pareto_key_points_table_csv")
    unknown_key_audit_table_rows = _load_optional_csv(config, "unknown_key_audit_table_csv")
    rawbinary_tradeoff_rows = _load_optional_csv(config, "rawbinary_tradeoff_table_csv")
    final_results_report_text = _load_optional_text(config, "final_results_report_md")
    paper_storyline_text = _load_optional_text(config, "paper_storyline_md")

    tail_v2_append_rows = _load_optional_csv(config, "tail_v2_append_csv")
    stageb_tail_v2_summary_rows = _load_optional_csv(config, "stageB_refine_tail_v2_summary_csv")
    stageb_tail_v2_decision_report = _load_optional_json(config, "stageB_refine_tail_v2_decision_report_json")
    stageb_tail_v2_report_text = _load_optional_text(config, "stageB_refine_tail_v2_report_md")

    return {
        "config": config,
        "input_audit": input_audit,
        "baseline_schema_rows": baseline_schema_rows,
        "baseline_metric_rows": baseline_metric_rows,
        "best_metric_rows": best_metric_rows,
        "baseline_metric_by_name": metric_rows_by_name(baseline_metric_rows),
        "best_metric_by_name": metric_rows_by_name(best_metric_rows),
        "baseline_vs_best_comparison_rows": baseline_vs_best_comparison_rows,
        "global_selected_rows": global_selected_rows,
        "baseline_dimension_rows": baseline_dimension_rows,
        "baseline_decision_report": baseline_decision_report,
        "baseline_report_text": baseline_report_text,
        "pareto_master_rows": pareto_master_rows,
        "pareto_master_by_id": rows_by_key(pareto_master_rows, "method_id"),
        "final_candidate_v12_rows": final_candidate_v12_rows,
        "final_candidate_v12_by_id": rows_by_key(final_candidate_v12_rows, "method_id"),
        "tail_v2_tradeoff_rows": tail_v2_tradeoff_rows,
        "tail_v2_tradeoff_by_id": rows_by_key(tail_v2_tradeoff_rows, "method_id"),
        "pareto_v12_report": pareto_v12_report,
        "pareto_report_text": pareto_report_text,
        "unknown_summary_rows": unknown_summary_rows,
        "unknown_summary_by_id": rows_by_key(unknown_summary_rows, "method_id"),
        "fixed_threshold_rows": fixed_threshold_rows,
        "fixed_threshold_by_id": rows_by_key(fixed_threshold_rows, "method_id"),
        "bootstrap_unknown_rows": bootstrap_unknown_rows,
        "bootstrap_unknown_by_method_metric": rows_by_keys(bootstrap_unknown_rows, "method_id", "metric"),
        "unknown_decision_report": unknown_decision_report,
        "unknown_report_text": unknown_report_text,
        "final_master_rows": final_master_rows,
        "final_master_by_id": rows_by_key(final_master_rows, "internal_method_id"),
        "final_candidate_rows": final_candidate_rows,
        "final_candidate_by_method": rows_by_key(final_candidate_rows, "Method"),
        "main_ctm_comparison_rows": main_ctm_comparison_rows,
        "main_ctm_comparison_by_method": rows_by_key(main_ctm_comparison_rows, "Method"),
        "pareto_key_points_rows": pareto_key_points_rows,
        "pareto_key_points_by_method": rows_by_key(pareto_key_points_rows, "Method"),
        "unknown_key_audit_table_rows": unknown_key_audit_table_rows,
        "unknown_key_audit_by_method": rows_by_key(unknown_key_audit_table_rows, "Method"),
        "rawbinary_tradeoff_rows": rawbinary_tradeoff_rows,
        "rawbinary_tradeoff_by_method": rows_by_key(rawbinary_tradeoff_rows, "Method"),
        "final_results_report_text": final_results_report_text,
        "paper_storyline_text": paper_storyline_text,
        "tail_v2_append_rows": tail_v2_append_rows,
        "tail_v2_append_by_id": rows_by_key(tail_v2_append_rows, "method_id"),
        "stageb_tail_v2_summary_rows": stageb_tail_v2_summary_rows,
        "stageb_tail_v2_summary_by_group_tag": rows_by_keys(stageb_tail_v2_summary_rows, "group_name", "checkpoint_tag"),
        "stageb_tail_v2_decision_report": stageb_tail_v2_decision_report,
        "stageb_tail_v2_report_text": stageb_tail_v2_report_text,
    }
