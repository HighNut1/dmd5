"""Fit and export quality/active-conditioned normalization candidates."""

from __future__ import annotations

from typing import Any

from . import ROOT, candidate_specs, write_csv, write_json
from .score_component_builder import build_score_rows, fit_quality_params, score_candidate


def run() -> dict[str, Any]:
    fit_split = "calval"
    selected = [s for s in candidate_specs() if s.quality_norm]
    manifest: dict[str, Any] = {
        "fit_split": fit_split,
        "fit_data": "DB1 calibration+validation only",
        "DB1_final_used_for_fitting": False,
        "DB2_used": False,
        "method": "active-overlap tertile bin-wise impostor median/IQR correction",
        "candidates": {},
    }
    for spec in selected:
        manifest["candidates"][spec.candidate] = fit_quality_params(spec, fit_split)
    fieldnames = ["candidate", "pair_id", "left_index", "right_index", "label", "score", "split"]
    for split in ("calibration", "validation", "final_test"):
        rows = []
        for spec in selected:
            result = score_candidate(spec, fit_split, split)
            for row in build_score_rows(result):
                rows.append({"candidate": spec.candidate, **row})
        out_name = "final_diagnostic" if split == "final_test" else split
        write_csv(ROOT / f"results/quality_norm_scores_{out_name}.csv", rows, fieldnames)
    write_json(ROOT / "results/quality_norm_manifest.json", manifest)
    return manifest
