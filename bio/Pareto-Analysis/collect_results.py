from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from manual_key_results import write_manual_key_results
from metric_schema import MASTER_TABLE_COLUMNS, canonicalize_row
from safety_utils import (
    CONFIGS_DIR,
    RESULTS_DIR,
    append_note,
    parse_float,
    read_csv,
    read_json,
    resolve_candidate,
    utc_now_iso,
    write_csv,
    write_json,
)


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    target = config_path or (CONFIGS_DIR / "pareto_config.json")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _index_rows(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row.get(key)
        if value:
            indexed[value] = row
    return indexed


def _append_source(row: dict[str, Any], source_name: str, source_file: str) -> None:
    existing_sources = [part for part in row["source_name"].split("|") if part]
    if source_name not in existing_sources:
        existing_sources.append(source_name)
    row["source_name"] = "|".join(existing_sources)

    existing_files = [part for part in row["source_file"].split("|") if part]
    if source_file not in existing_files:
        existing_files.append(source_file)
    row["source_file"] = "|".join(existing_files)

    row["replaced_from_source"] = True
    row["manual_value"] = False
    row["notes"] = append_note(row["notes"], "replaced_from_source=true")
    row["notes"] = append_note(row["notes"], f"source_file={source_file}")


def _override_metrics(
    row: dict[str, Any],
    source_name: str,
    source_file: str,
    updates: dict[str, Any],
) -> None:
    touched = False
    for key, value in updates.items():
        if key in {"method_id", "method_name", "short_label", "method_family", "stage", "candidate_status"}:
            continue
        if key in {"notes"}:
            row["notes"] = append_note(row["notes"], str(value))
            touched = True
            continue
        try:
            numeric_value = parse_float(value)
            if numeric_value != numeric_value:
                continue
            row[key] = numeric_value
            touched = True
        except (TypeError, ValueError):
            if value is None or value == "":
                continue
            row[key] = value
            touched = True
    if touched:
        _append_source(row, source_name, source_file)


def _select_source_row(
    source_rows: dict[str, dict[str, str]] | None,
    key: str,
) -> dict[str, str] | None:
    if not source_rows:
        return None
    return source_rows.get(key)


def _load_sources(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, str]]:
    missing_sources: list[dict[str, str]] = []
    source_paths: dict[str, str] = {}
    sources: dict[str, Any] = {}

    for label, candidates in config.get("source_candidates", {}).items():
        path = resolve_candidate(candidates, missing_sources, label)
        if path is None:
            sources[label] = None
            continue
        source_paths[label] = str(path)
        if path.suffix == ".json":
            sources[label] = read_json(path, missing_sources)
        elif path.suffix == ".csv":
            rows = read_csv(path, missing_sources)
            if label.endswith("_summary_csv") or label.endswith("_metrics_csv") or label.endswith("_results_csv"):
                sources[label] = rows
            else:
                sources[label] = rows
        elif path.is_dir():
            sources[label] = {"path": str(path)}
        else:
            sources[label] = str(path)
    return sources, missing_sources, source_paths


def _load_manual_rows() -> list[dict[str, Any]]:
    manual_path = RESULTS_DIR / "manual_key_results.csv"
    if not manual_path.exists():
        return write_manual_key_results(manual_path)
    rows = read_csv(manual_path, [])
    return [canonicalize_row(row) for row in rows]


def _apply_source_overrides(
    rows: list[dict[str, Any]],
    sources: dict[str, Any],
    source_paths: dict[str, str],
) -> list[dict[str, Any]]:
    main_results = _index_rows(sources.get("ctm_main_results_csv") or [], "method_id")
    stage1_rows = _index_rows(sources.get("stage1_summary_csv") or [], "group_name")
    stage2_rows = _index_rows(sources.get("stage2_summary_csv") or [], "group_name")
    stage2_refine_rows = _index_rows(sources.get("stage2_refine_summary_csv") or [], "group_name")
    stagea_rows = _index_rows(sources.get("stageA_summary_csv") or [], "stage")

    freezebn_rows = {
        f"{row.get('group_name')}::{row.get('checkpoint_tag')}": row
        for row in (sources.get("stageB_freezebn_v3_summary_csv") or [])
        if row.get("group_name")
    }
    refine_tail_rows = {
        f"{row.get('group_name')}::{row.get('checkpoint_tag')}": row
        for row in (sources.get("stageB_refine_tail_summary_csv") or [])
        if row.get("group_name")
    }

    final_d4_results = sources.get("final_d4_results_json") or {}
    main_results_path = source_paths.get("ctm_main_results_csv", "")
    stage1_path = source_paths.get("stage1_summary_csv", "")
    stage2_path = source_paths.get("stage2_summary_csv", "")
    stage2_refine_path = source_paths.get("stage2_refine_summary_csv", "")
    stagea_path = source_paths.get("stageA_summary_csv", "")
    freezebn_path = source_paths.get("stageB_freezebn_v3_summary_csv", "")
    refine_tail_path = source_paths.get("stageB_refine_tail_summary_csv", "")
    final_d4_path = source_paths.get("final_d4_results_json", "")

    for row in rows:
        method_id = row["method_id"]

        if method_id == "raw_full1024_baseline":
            source_row = stagea_rows.get("StageA")
            if source_row:
                _override_metrics(
                    row,
                    "stageA_summary",
                    stagea_path,
                    {
                        "stolen_key_eer": source_row.get("full1024_gate_eer_observed"),
                        "unknown_key_eer": source_row.get("unknown_key_eer"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer_observed"),
                        "allpairs_eer": source_row.get("allpairs_eer_observed"),
                        "overlap_proxy": source_row.get("overlap_proxy_observed"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_eer_observed"),
                    },
                )

        elif method_id == "random_ctm":
            source_row = _select_source_row(main_results, "random_ctm_baseline")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "prng_ctm":
            source_row = _select_source_row(main_results, "prng_ctm_control")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "pure_chaos_ctm":
            source_row = _select_source_row(main_results, "a_best_pure_chaos")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "train_confidence_ctm":
            source_row = _select_source_row(main_results, "train_confidence_mean_ctm")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "train_conf_stability_ctm":
            source_row = _select_source_row(main_results, "r7_confidence_stability")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "main_reliability_chaotic_ctm":
            if final_d4_results:
                _override_metrics(
                    row,
                    "final_d4_results",
                    final_d4_path,
                    {
                        "stolen_key_eer": final_d4_results.get("stability_large100_stolen_key_eer"),
                        "unknown_key_eer": final_d4_results.get("stability_unknown_key_eer"),
                        "revocation": final_d4_results.get("stability_revocation_unlinkability"),
                        "full1024_gate_eer": final_d4_results.get("full1024_eer"),
                    },
                )
            source_row = stagea_rows.get("StageA")
            if source_row:
                _override_metrics(
                    row,
                    "stageA_summary",
                    stagea_path,
                    {
                        "allpairs_eer": source_row.get("allpairs_eer_observed"),
                        "overlap_proxy": source_row.get("overlap_proxy_observed"),
                    },
                )

        elif method_id == "trainable_protected_template_module":
            source_row = _select_source_row(main_results, "kcnct_ctm")
            if source_row:
                _override_metrics(
                    row,
                    "ctm_main_results",
                    main_results_path,
                    {
                        "stolen_key_eer": source_row.get("stolen_key_EER"),
                        "unknown_key_eer": source_row.get("unknown_key_EER"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_EER"),
                    },
                )

        elif method_id == "postprocess_correction_low_eer_unsafe":
            source_row = stage2_rows.get("C2")
            if source_row:
                _override_metrics(
                    row,
                    "stage2_summary",
                    stage2_path,
                    {
                        "stolen_key_eer": source_row.get("recomputed_d4_stolen_key_eer"),
                        "unknown_key_eer": source_row.get("recomputed_d4_unknown_key_eer"),
                        "revocation": source_row.get("recomputed_d4_revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("full1024_allpairs_eer"),
                        "overlap_proxy": source_row.get("full1024_overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_rate_vs_identity"),
                    },
                )

        elif method_id == "postprocess_correction_safe_refine":
            source_row = stage2_refine_rows.get("C2_preserve03")
            if source_row:
                _override_metrics(
                    row,
                    "stage2_refine_summary",
                    stage2_refine_path,
                    {
                        "stolen_key_eer": source_row.get("recomputed_d4_stolen_key_eer"),
                        "unknown_key_eer": source_row.get("max_unknown_key_eer"),
                        "max_unknown_key_eer": source_row.get("max_unknown_key_eer"),
                        "revocation": source_row.get("recomputed_d4_revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("full1024_allpairs_eer"),
                        "overlap_proxy": source_row.get("full1024_overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_rate_vs_identity"),
                    },
                )

        elif method_id == "threshold_ranking_best_local":
            source_row = stage1_rows.get("T3")
            if source_row:
                _override_metrics(
                    row,
                    "stage1_summary",
                    stage1_path,
                    {
                        "stolen_key_eer": source_row.get("frozen_d4_abs_q_stolen_key_eer"),
                        "unknown_key_eer": source_row.get("frozen_d4_abs_q_unknown_key_eer"),
                        "revocation": source_row.get("frozen_d4_abs_q_revocation"),
                        "full1024_gate_eer": source_row.get("full1024_eer"),
                        "allpairs_eer": source_row.get("full1024_eer"),
                        "overlap_proxy": source_row.get("full1024_overlap_proxy"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_stolen_key_eer"),
                    },
                )

        elif method_id == "freezebn_shortstep_best":
            source_row = freezebn_rows.get("Trace_S4_like::batch20")
            if source_row:
                _override_metrics(
                    row,
                    "stageB_freezebn_v3_summary",
                    freezebn_path,
                    {
                        "stolen_key_eer": source_row.get("frozen_d4_stolen_eer"),
                        "unknown_key_eer": source_row.get("unknown_key_eer"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("allpairs_eer"),
                        "overlap_proxy": source_row.get("overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_vs_R0"),
                        "high_conf_bit_flip_020": source_row.get("high_conf_bit_flip_020_vs_R0"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_stolen_eer"),
                    },
                )

        elif method_id == "light_rank_tail_point":
            source_row = refine_tail_rows.get("T2_b20_rank_light::last")
            if source_row:
                _override_metrics(
                    row,
                    "stageB_refine_tail_summary",
                    refine_tail_path,
                    {
                        "stolen_key_eer": source_row.get("frozen_d4_stolen_eer"),
                        "unknown_key_eer": source_row.get("unknown_key_eer"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("allpairs_eer"),
                        "overlap_proxy": source_row.get("overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_vs_R0"),
                        "high_conf_bit_flip_020": source_row.get("high_conf_bit_flip_020_vs_R0"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_stolen_eer"),
                        "d4_selected_bit_flip_vs_R0": source_row.get("d4_selected_bit_flip_vs_R0"),
                    },
                )

        elif method_id == "light_rank_imp_tail_point":
            source_row = refine_tail_rows.get("T5_b20_rank_imp005::last")
            if source_row:
                _override_metrics(
                    row,
                    "stageB_refine_tail_summary",
                    refine_tail_path,
                    {
                        "stolen_key_eer": source_row.get("frozen_d4_stolen_eer"),
                        "unknown_key_eer": source_row.get("unknown_key_eer"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("allpairs_eer"),
                        "overlap_proxy": source_row.get("overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_vs_R0"),
                        "high_conf_bit_flip_020": source_row.get("high_conf_bit_flip_020_vs_R0"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_stolen_eer"),
                        "d4_selected_bit_flip_vs_R0": source_row.get("d4_selected_bit_flip_vs_R0"),
                    },
                )

        elif method_id == "selected_bit_preserve_recomputed_point":
            source_row = refine_tail_rows.get("P2_b20_tail_d4_preserve::batch5")
            if source_row:
                _override_metrics(
                    row,
                    "stageB_refine_tail_summary",
                    refine_tail_path,
                    {
                        "stolen_key_eer": source_row.get("frozen_d4_stolen_eer"),
                        "unknown_key_eer": source_row.get("unknown_key_eer"),
                        "revocation": source_row.get("revocation"),
                        "full1024_gate_eer": source_row.get("full1024_gate_eer"),
                        "allpairs_eer": source_row.get("allpairs_eer"),
                        "overlap_proxy": source_row.get("overlap_proxy"),
                        "bit_flip_vs_R0": source_row.get("bit_flip_vs_R0"),
                        "high_conf_bit_flip_020": source_row.get("high_conf_bit_flip_020_vs_R0"),
                        "recomputed_stolen_key_eer": source_row.get("recomputed_d4_stolen_eer"),
                        "d4_selected_bit_flip_vs_R0": source_row.get("d4_selected_bit_flip_vs_R0"),
                    },
                )

    return rows


def collect_results(config_path: Path | None = None) -> dict[str, Any]:
    config = _load_config(config_path)
    sources, missing_sources, source_paths = _load_sources(config)
    rows = _load_manual_rows()
    rows = _apply_source_overrides(rows, sources, source_paths)
    rows = [canonicalize_row(row) for row in rows]
    rows.sort(key=lambda item: item["method_id"])

    master_csv_path = RESULTS_DIR / "pareto_master_table.csv"
    master_json_path = RESULTS_DIR / "pareto_master_table.json"
    write_csv(master_csv_path, MASTER_TABLE_COLUMNS, rows)
    write_json(
        master_json_path,
        {
            "generated_utc": utc_now_iso(),
            "num_rows": len(rows),
            "missing_sources": missing_sources,
            "source_paths": source_paths,
            "rows": rows,
        },
    )

    return {
        "rows": rows,
        "missing_sources": missing_sources,
        "source_paths": source_paths,
        "master_csv_path": str(master_csv_path),
        "master_json_path": str(master_json_path),
    }


def main() -> None:
    result = collect_results()
    print(f"pareto_master_table rows: {len(result['rows'])}")
    print(f"missing_sources: {len(result['missing_sources'])}")


if __name__ == "__main__":
    main()
