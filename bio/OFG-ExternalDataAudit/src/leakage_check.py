from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import write_json


def write_leakage_report(duplicate_summary: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    exact_new = duplicate_summary.get("new_external_exact_duplicate_with_test_count", 0)
    near_new = duplicate_summary.get("new_external_near_duplicate_with_test_count", 0)
    payload = {
        "current_fvc2004_test_image_count": duplicate_summary.get("current_test_image_count", 0),
        "fvc2004_test_duplicate_found": duplicate_summary.get("fvc2004_test_exact_duplicate_pair_count", 0) > 0,
        "fvc2004_test_near_duplicate_found": duplicate_summary.get("fvc2004_test_near_duplicate_pair_count", 0) > 0,
        "new_external_exact_duplicate_with_test_found": exact_new > 0,
        "new_external_near_duplicate_with_test_found": near_new > 0,
        "external_data_safe_for_pretraining": exact_new == 0 and near_new == 0,
        "exact_duplicate_pair_count": duplicate_summary.get("fvc2004_test_exact_duplicate_pair_count", 0),
        "pixel_duplicate_pair_count": duplicate_summary.get("fvc2004_test_pixel_duplicate_pair_count", 0),
        "near_duplicate_pair_count": duplicate_summary.get("fvc2004_test_near_duplicate_pair_count", 0),
        "new_external_exact_duplicate_with_test_count": exact_new,
        "new_external_near_duplicate_with_test_count": near_new,
        "exact_pairs_first_200": duplicate_summary.get("exact_test_pairs", [])[:200],
        "pixel_pairs_first_200": duplicate_summary.get("pixel_test_pairs", [])[:200],
        "near_pairs_first_200": duplicate_summary.get("near_test_pairs", [])[:200],
    }
    write_json(results_dir / "fvc2004_test_leakage_audit.json", payload)
    return payload

