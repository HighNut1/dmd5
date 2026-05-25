"""Pre-register Week3C candidates before any evaluation."""

from __future__ import annotations

from typing import Any

from . import ROOT, candidate_specs, write_json


def run() -> dict[str, Any]:
    rows = []
    for spec in candidate_specs():
        rows.append(
            {
                "candidate": spec.candidate,
                "fusion": spec.fusion,
                "norm": spec.norm,
                "threshold": spec.threshold,
                "soft_weight": spec.soft_weight,
                "ternary_weight": spec.ternary_weight,
                "dynamic": spec.dynamic,
                "quality_norm": spec.quality_norm,
                "active_bin_threshold": spec.active_bin_threshold,
            }
        )
    payload = {
        "registry_written_before_eval": True,
        "no_DB2": True,
        "no_candidate_added_after_eval": True,
        "threshold_from_DB1_calibration_validation_only": True,
        "DB1_final_diagnostic_only": True,
        "final_test_used_for_selection": False,
        "candidates": rows,
    }
    write_json(ROOT / "results/pre_registered_week3c_candidates.json", payload)
    write_json(ROOT / "candidates/pre_registered_week3c_candidates.json", payload)
    return payload

