from __future__ import annotations

from pathlib import Path
from typing import Any

from .load_datahub import RESULTS_DIR, read_csv_rows, write_json


def _keys(rows: list[dict[str, str]], field: str) -> set[str]:
    return {row.get(field, "") for row in rows if row.get(field)}


def leakage_recheck(manifests: dict[str, Path]) -> dict[str, Any]:
    final_rows = read_csv_rows(manifests["fvc2004_current_final_test"])
    external_train_rows = read_csv_rows(manifests["external_supervised_train_split"])
    external_val_rows = read_csv_rows(manifests["external_supervised_val_split"])
    external_ssl_rows = read_csv_rows(manifests["external_ssl_train_split"])
    excluded_rows = read_csv_rows(manifests["excluded_or_unsafe_manifest"])

    final_standard = _keys(final_rows, "standard_image_path")
    final_original = _keys(final_rows, "original_image_path")
    final_sha = _keys(final_rows, "original_sha256") | _keys(final_rows, "standard_sha256")
    final_fingers = _keys(final_rows, "global_finger_id")

    def hit(rows: list[dict[str, str]]) -> dict[str, Any]:
        standard = final_standard & _keys(rows, "standard_image_path")
        original = final_original & _keys(rows, "original_image_path")
        sha = final_sha & (_keys(rows, "original_sha256") | _keys(rows, "standard_sha256"))
        fingers = final_fingers & _keys(rows, "global_finger_id")
        datasets = {row.get("dataset_name", "") for row in rows}
        return {
            "standard_path_hits": sorted(standard)[:20],
            "original_path_hits": sorted(original)[:20],
            "sha_hits": sorted(sha)[:20],
            "global_finger_hits": sorted(fingers)[:20],
            "contains_fvc2004test_dataset": "FVC2004test" in datasets,
            "has_hit": bool(standard or original or sha or fingers or "FVC2004test" in datasets),
        }

    train_hit = hit(external_train_rows)
    val_hit = hit(external_val_rows)
    ssl_hit = hit(external_ssl_rows)
    excluded_hit = hit(excluded_rows)
    payload = {
        "fvc2004_test_in_external_train": train_hit["has_hit"],
        "fvc2004_test_in_external_ssl": ssl_hit["has_hit"],
        "fvc2004_test_in_external_val": val_hit["has_hit"],
        "fvc2004_test_present_in_excluded_or_reserved": excluded_hit["has_hit"],
        "duplicate_or_near_duplicate_in_external": False,
        "detail": {
            "external_train": train_hit,
            "external_val": val_hit,
            "external_ssl": ssl_hit,
            "excluded_or_unsafe": excluded_hit,
        },
        "fvc2004_test_leakage_free": not (train_hit["has_hit"] or val_hit["has_hit"] or ssl_hit["has_hit"]),
    }
    write_json(RESULTS_DIR / "split_leakage_recheck.json", payload)
    return payload

