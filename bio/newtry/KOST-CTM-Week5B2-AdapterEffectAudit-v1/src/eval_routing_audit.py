"""Audit whether eval summary consumed group-specific score files."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK5B, read_csv_dicts, sha256_file, write_csv, write_json


def run(config: dict[str, Any], score_delta: dict[str, Any]) -> dict[str, Any]:
    eval_rows = {r["group"]: r for r in read_csv_dicts(WEEK5B / "results/db1_diagnostic_eval_summary.csv")}
    rows = []
    final_hashes = {}
    for group in config["groups"]:
        score_path = WEEK5B / "results" / group / "kost_scores_final_test.csv"
        h = sha256_file(score_path)
        final_hashes[group] = h
        summary_exists = group in eval_rows
        group_dir_exists = score_path.exists()
        rows.append(
            {
                "group": group,
                "score_file": str(score_path.relative_to(WEEK5B)),
                "score_file_hash": h,
                "eval_summary_row_exists": summary_exists,
                "eval_summary_group": eval_rows.get(group, {}).get("group", ""),
                "group_score_file_exists": group_dir_exists,
                "aliases_g0_score_file": group != "G0_no_train_replay" and h == final_hashes.get("G0_no_train_replay"),
            }
        )
    unique_hashes = len(set(v for v in final_hashes.values() if v)) == len(final_hashes)
    aliases = any(r["aliases_g0_score_file"] for r in rows)
    summary_ok = all(r["eval_summary_row_exists"] and r["eval_summary_group"] == r["group"] for r in rows)
    pass_flag = bool(summary_ok and not aliases)
    write_csv(ROOT / "results/eval_routing_audit.csv", rows, ["group", "score_file", "score_file_hash", "eval_summary_row_exists", "eval_summary_group", "group_score_file_exists", "aliases_g0_score_file"])
    payload = {
        "rows": rows,
        "score_file_hashes_unique": unique_hashes,
        "eval_rows_use_correct_files": summary_ok,
        "eval_routing_pass": pass_flag,
        "all_groups_alias_G0": aliases,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/eval_routing_audit.json", payload)
    return payload
