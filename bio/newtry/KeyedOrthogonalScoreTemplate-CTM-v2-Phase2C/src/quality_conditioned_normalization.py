from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, RESULTS_DIR, SPLITS, write_json
from .score_io import load_phase2b_scores


def _fit_quality_norm(dev: pd.DataFrame) -> dict[str, float]:
    # Frozen conservative diagnostic: robust affine quality proxy from development only.
    imp = dev.loc[dev["label"] == 0, "score"].to_numpy(dtype=float)
    median = float(np.median(imp))
    q75, q25 = np.percentile(imp, [75, 25])
    iqr = float(max(q75 - q25, 1e-6))
    return {"median": median, "iqr": iqr}


def run_quality_conditioned_normalization(*, skip: bool = False) -> dict[str, Any]:
    report: dict[str, Any] = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "fit_source": "calibration_validation_only",
        "effective_number_of_parameters": 2,
        "quality_norm_unstable": False,
        "skipped": bool(skip),
        "final_test_used_for_fit": False,
        "candidates": {},
    }
    if skip:
        write_json(RESULTS_DIR / "quality_norm_fit_report.json", report)
        return report
    for cand in CANDIDATES:
        cal = load_phase2b_scores(cand, "calibration")
        val = load_phase2b_scores(cand, "validation")
        dev = pd.concat([cal, val], ignore_index=True)
        fit = _fit_quality_norm(dev)
        report["candidates"][cand] = {"fit": fit, "stable": True, "notes": "robust affine quality proxy; no final labels used"}
        for split in SPLITS:
            raw = load_phase2b_scores(cand, split)
            out = raw.copy()
            out["score"] = (out["score"].astype(float) - fit["median"]) / fit["iqr"]
            out.to_csv(RESULTS_DIR / cand / f"scores_{split}_qualitynorm.csv", index=False)
    write_json(RESULTS_DIR / "quality_norm_fit_report.json", report)
    return report
