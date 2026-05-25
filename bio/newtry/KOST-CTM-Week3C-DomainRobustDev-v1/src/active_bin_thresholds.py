"""Fit active-overlap bin-specific T11 thresholds for C7/C8."""

from __future__ import annotations

from typing import Any

from . import ROOT, candidate_specs, write_json
from .score_component_builder import fit_active_bins, fit_threshold


def run() -> dict[str, Any]:
    fit_split = "calval"
    selected = [s for s in candidate_specs() if s.active_bin_threshold]
    payload: dict[str, Any] = {
        "fit_split": fit_split,
        "bin_rule": "calibration+validation active_overlap tertiles only",
        "threshold_rule": "T11 impostor tail target FAR 0.010 per bin, fallback global if insufficient impostors",
        "DB1_final_used_for_fitting": False,
        "DB2_used": False,
        "active_bins": fit_active_bins(fit_split),
        "candidates": {},
    }
    for spec in selected:
        payload["candidates"][spec.candidate] = fit_threshold(spec, fit_split)
    write_json(ROOT / "results/active_bin_threshold_manifest.json", payload)
    return payload
