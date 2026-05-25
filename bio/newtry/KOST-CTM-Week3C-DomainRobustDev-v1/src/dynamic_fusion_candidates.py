"""Generate pre-registered dynamic/static fusion candidate scores."""

from __future__ import annotations

from typing import Any

from . import ROOT, candidate_specs, write_csv, write_json
from .score_component_builder import build_score_rows, fit_active_median, score_candidate


def run() -> dict[str, Any]:
    splits = ("calibration", "validation", "final_test")
    fit_split = "calval"
    selected = [s for s in candidate_specs() if s.candidate.startswith(("C1_", "C2_", "C3_", "C4_"))]
    manifest: dict[str, Any] = {
        "fit_split": fit_split,
        "active_overlap_median_from_calibration_validation_only": fit_active_median(fit_split),
        "DB1_final_used_for_fitting": False,
        "DB2_used": False,
        "candidates": [s.candidate for s in selected],
    }
    fieldnames = ["candidate", "pair_id", "left_index", "right_index", "label", "score", "split"]
    for split in splits:
        rows = []
        for spec in selected:
            result = score_candidate(spec, fit_split, split)
            for row in build_score_rows(result):
                rows.append({"candidate": spec.candidate, **row})
        out_name = "final_diagnostic" if split == "final_test" else split
        write_csv(ROOT / f"results/dynamic_fusion_scores_{out_name}.csv", rows, fieldnames)
    write_json(ROOT / "results/dynamic_fusion_manifest.json", manifest)
    return manifest
