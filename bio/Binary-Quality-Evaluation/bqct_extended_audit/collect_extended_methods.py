from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_extended_bqct_sources import (
    ROOT,
    canonical_method_id,
    compute_guardrail_flags,
    load_context,
    lookup_method_row,
    method_specs,
    method_summary_sentence,
    parse_bool,
    parse_float,
    write_csv_rows,
    write_json,
)


MASTER_FIELDS = [
    "method_id",
    "paper_name",
    "method_family",
    "source_stage",
    "bqct_role",
    "stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "full1024_gate_eer",
    "allpairs_eer",
    "genuine_p95",
    "impostor_p5",
    "overlap_proxy",
    "bit_flip_vs_baseline",
    "high_conf_bit_flip_020",
    "selected_bit_drift",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "abs_z_mean",
    "bit_balance_deviation_mean",
    "bit_entropy_mean",
    "effective_bit_count",
    "quality_gap_mean",
    "selected_bit_quality_gap",
    "selected_bit_genuine_flip",
    "selected_bit_impostor_diff",
    "weighted_hamming_gap",
    "safe_feasible",
    "deploy_feasible",
    "guardrail_failed_reasons",
    "paper_usage",
    "bqct_interpretation",
    "source_file",
    "notes",
]


def _metric_value(metric_rows: dict[str, dict[str, str]], metric_name: str) -> Any:
    row = metric_rows.get(metric_name)
    return math.nan if row is None else row.get("metric_value", math.nan)


def _summary_lookup_value(row: dict[str, str] | None, key: str) -> Any:
    return math.nan if row is None else row.get(key, math.nan)


def _stageb_summary_row(context: dict[str, Any], method_id: str) -> dict[str, str] | None:
    lookup = context["config"]["stageb_summary_lookup"].get(method_id)
    if lookup is None:
        return None
    return context["stageb_tail_v2_summary_by_group_tag"].get((lookup["group_name"], lookup["checkpoint_tag"]))


def _baseline_or_best_row(context: dict[str, Any], method_id: str) -> dict[str, Any]:
    config = context["config"]
    specs = method_specs(config)[method_id]
    metric_rows = context["baseline_metric_by_name"] if method_id == "raw1024_baseline" else context["best_metric_by_name"]
    row = {
        "method_id": method_id,
        "paper_name": specs["paper_name"],
        "method_family": specs["method_family"],
        "source_stage": specs["source_stage"],
        "bqct_role": specs["default_role"],
        "stolen_key_eer": parse_float(_metric_value(metric_rows, "stolen_key_eer")),
        "unknown_key_eer": parse_float(_metric_value(metric_rows, "unknown_key_eer")),
        "fixed_unknown_far": parse_float(_metric_value(metric_rows, "fixed_unknown_far")),
        "revocation": parse_float(_metric_value(metric_rows, "revocation")),
        "full1024_gate_eer": parse_float(_metric_value(metric_rows, "full1024_gate_eer")),
        "allpairs_eer": parse_float(_metric_value(metric_rows, "allpairs_eer")),
        "genuine_p95": parse_float(_metric_value(metric_rows, "genuine_p95")),
        "impostor_p5": parse_float(_metric_value(metric_rows, "impostor_p5")),
        "overlap_proxy": parse_float(_metric_value(metric_rows, "overlap_proxy")),
        "bit_flip_vs_baseline": parse_float(_metric_value(metric_rows, "bit_flip_vs_baseline")),
        "high_conf_bit_flip_020": 0.0,
        "selected_bit_drift": parse_float(_metric_value(metric_rows, "selected_bit_drift")),
        "near_zero_ratio_010": parse_float(_metric_value(metric_rows, "near_zero_ratio_010")),
        "selected_bit_near_zero_ratio_010": parse_float(_metric_value(metric_rows, "selected_bit_near_zero_ratio_010")),
        "abs_z_mean": parse_float(_metric_value(metric_rows, "abs_z_mean")),
        "bit_balance_deviation_mean": parse_float(_metric_value(metric_rows, "bit_balance_deviation_mean")),
        "bit_entropy_mean": parse_float(_metric_value(metric_rows, "bit_entropy_mean")),
        "effective_bit_count": parse_float(_metric_value(metric_rows, "effective_bit_count")),
        "quality_gap_mean": parse_float(_metric_value(metric_rows, "quality_gap_mean")),
        "selected_bit_quality_gap": parse_float(_metric_value(metric_rows, "selected_bit_quality_gap")),
        "selected_bit_genuine_flip": parse_float(_metric_value(metric_rows, "selected_bit_genuine_flip")),
        "selected_bit_impostor_diff": parse_float(_metric_value(metric_rows, "selected_bit_impostor_diff")),
        "weighted_hamming_gap": parse_float(_metric_value(metric_rows, "weighted_hamming_gap")),
        "paper_usage": specs["paper_usage"],
        "bqct_interpretation": method_summary_sentence(method_id),
        "source_file": config["inputs"]["baseline_bqct_metrics_csv"]["path"] if method_id == "raw1024_baseline" else config["inputs"]["best_ctm_bqct_metrics_csv"]["path"],
        "notes": "from baseline_vs_best_bqct detailed metric table",
    }
    flags = compute_guardrail_flags(config, row)
    row["safe_feasible"] = flags["safe_feasible"]
    row["deploy_feasible"] = flags["deploy_feasible"] if method_id != "raw1024_baseline" else False
    row["guardrail_failed_reasons"] = flags["failed_guardrails"]
    return row


def _extended_method_row(context: dict[str, Any], method_id: str) -> tuple[dict[str, Any], bool]:
    config = context["config"]
    specs = method_specs(config)[method_id]
    final_row = context["final_master_by_id"].get(method_id)
    pareto_row = context["pareto_master_by_id"].get(method_id)
    tail_row = context["tail_v2_tradeoff_by_id"].get(method_id)
    unknown_row = context["unknown_summary_by_id"].get(method_id)
    fixed_row = context["fixed_threshold_by_id"].get(method_id)
    stageb_row = _stageb_summary_row(context, method_id)

    if final_row is None and pareto_row is None:
        row = {
            "method_id": method_id,
            "paper_name": specs["paper_name"],
            "method_family": specs["method_family"],
            "source_stage": specs["source_stage"],
            "bqct_role": specs["default_role"],
            "paper_usage": specs["paper_usage"],
            "bqct_interpretation": f"{specs['paper_name']} 缺少主表来源，本轮只保留占位并记录 missing。",
            "source_file": "",
            "notes": "missing_method_in_primary_sources",
        }
        for key in MASTER_FIELDS:
            row.setdefault(key, math.nan if key not in {"method_id", "paper_name", "method_family", "source_stage", "bqct_role", "paper_usage", "bqct_interpretation", "source_file", "notes"} else row.get(key, ""))
        row["safe_feasible"] = False
        row["deploy_feasible"] = False
        row["guardrail_failed_reasons"] = "missing_method"
        return row, True

    paper_usage = specs["paper_usage"]
    if final_row is not None and final_row.get("paper_usage") not in (None, ""):
        paper_usage = str(final_row["paper_usage"])

    source_file = ""
    notes = ""
    if final_row is not None:
        source_file = str(final_row.get("source_file", ""))
        notes = str(final_row.get("notes", ""))
    elif pareto_row is not None:
        source_file = str(pareto_row.get("source_file", ""))
        notes = str(pareto_row.get("notes", ""))

    row = {
        "method_id": method_id,
        "paper_name": specs["paper_name"],
        "method_family": str(final_row.get("method_family", specs["method_family"])) if final_row is not None else specs["method_family"],
        "source_stage": str(final_row.get("stage_internal", final_row.get("stage", specs["source_stage"]))) if final_row is not None else specs["source_stage"],
        "bqct_role": specs["default_role"],
        "stolen_key_eer": parse_float(final_row.get("stolen_key_eer") if final_row is not None else pareto_row.get("stolen_key_eer")),
        "unknown_key_eer": parse_float(unknown_row.get("unknown_key_eer_observed", unknown_row.get("unknown_key_eer_reference")) if unknown_row is not None else (final_row.get("unknown_key_eer") if final_row is not None else pareto_row.get("unknown_key_eer"))),
        "fixed_unknown_far": parse_float(fixed_row.get("fixed_unknown_far") if fixed_row is not None else (final_row.get("fixed_unknown_far") if final_row is not None else pareto_row.get("fixed_unknown_far"))),
        "revocation": parse_float(final_row.get("revocation") if final_row is not None else pareto_row.get("revocation")),
        "full1024_gate_eer": parse_float(final_row.get("full1024_gate_eer") if final_row is not None else pareto_row.get("full1024_gate_eer")),
        "allpairs_eer": parse_float(final_row.get("allpairs_eer") if final_row is not None else pareto_row.get("allpairs_eer")),
        "genuine_p95": parse_float(_summary_lookup_value(stageb_row, "genuine_p95")),
        "impostor_p5": parse_float(_summary_lookup_value(stageb_row, "impostor_p5")),
        "overlap_proxy": parse_float(final_row.get("overlap_proxy") if final_row is not None else pareto_row.get("overlap_proxy")),
        "bit_flip_vs_baseline": parse_float(final_row.get("bit_flip_vs_R0") if final_row is not None else pareto_row.get("bit_flip_vs_R0")),
        "high_conf_bit_flip_020": parse_float(
            pareto_row.get("high_conf_bit_flip_020")
            if pareto_row is not None and pareto_row.get("high_conf_bit_flip_020") not in (None, "")
            else _summary_lookup_value(stageb_row, "high_conf_bit_flip_020_vs_R0")
        ),
        "selected_bit_drift": parse_float(
            pareto_row.get("d4_selected_bit_flip_vs_R0")
            if pareto_row is not None and pareto_row.get("d4_selected_bit_flip_vs_R0") not in (None, "")
            else _summary_lookup_value(stageb_row, "d4_selected_bit_flip_vs_R0")
        ),
        "near_zero_ratio_010": math.nan,
        "selected_bit_near_zero_ratio_010": math.nan,
        "abs_z_mean": math.nan,
        "bit_balance_deviation_mean": math.nan,
        "bit_entropy_mean": math.nan,
        "effective_bit_count": math.nan,
        "quality_gap_mean": math.nan,
        "selected_bit_quality_gap": math.nan,
        "selected_bit_genuine_flip": math.nan,
        "selected_bit_impostor_diff": math.nan,
        "weighted_hamming_gap": math.nan,
        "paper_usage": paper_usage,
        "bqct_interpretation": method_summary_sentence(method_id),
        "source_file": source_file,
        "notes": notes if notes else (tail_row.get("interpretation", "") if tail_row is not None else ""),
    }
    flags = compute_guardrail_flags(config, row)
    row["safe_feasible"] = flags["safe_feasible"]
    row["deploy_feasible"] = flags["deploy_feasible"]
    row["guardrail_failed_reasons"] = flags["failed_guardrails"]
    return row, False


def build_master_rows(context: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    missing_methods: list[str] = []

    for method_id in method_specs(context["config"]).keys():
        if method_id in {"raw1024_baseline", "reliability_aware_chaotic_ctm"}:
            row = _baseline_or_best_row(context, method_id)
            missing = False
        else:
            row, missing = _extended_method_row(context, method_id)
        if missing:
            missing_methods.append(method_id)
        rows.append(row)
        summary_rows.append(
            {
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "bqct_role": row["bqct_role"],
                "safe_feasible": row["safe_feasible"],
                "deploy_feasible": row["deploy_feasible"],
                "stolen_key_eer": row["stolen_key_eer"],
                "unknown_key_eer": row["unknown_key_eer"],
                "revocation": row["revocation"],
                "headline": method_summary_sentence(method_id),
            }
        )
    return rows, summary_rows, missing_methods


def write_master_outputs(context: dict[str, Any], output_dir: str | Path | None = None) -> dict[str, Any]:
    rows, summary_rows, missing_methods = build_master_rows(context)
    root = Path(output_dir) if output_dir is not None else ROOT / "results"
    write_csv_rows(root / "bqct_extended_master_table.csv", rows, MASTER_FIELDS)
    write_csv_rows(
        root / "bqct_method_summary.csv",
        summary_rows,
        ["method_id", "paper_name", "bqct_role", "safe_feasible", "deploy_feasible", "stolen_key_eer", "unknown_key_eer", "revocation", "headline"],
    )
    write_json(root / "missing_methods.json", {"missing_methods": missing_methods})
    return {"master_rows": rows, "summary_rows": summary_rows, "missing_methods": missing_methods}


def main() -> None:
    context = load_context()
    write_master_outputs(context)


if __name__ == "__main__":
    main()
