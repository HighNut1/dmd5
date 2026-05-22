from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, RESULTS_DIR, SPLITS, write_json
from .score_io import load_phase2b_scores


def _iqr(values: pd.Series) -> float:
    arr = values.to_numpy(dtype=float)
    if arr.size == 0:
        return 1.0
    q75, q25 = np.percentile(arr, [75, 25])
    return float(max(q75 - q25, 1e-6))


def _fit_maps(dev: pd.DataFrame) -> dict[str, Any]:
    impostor = dev[dev["label"] == 0]
    global_med = float(impostor["score"].median())
    global_iqr = _iqr(impostor["score"])
    enroll_stats = impostor.groupby("enroll_id")["score"].agg(median="median", iqr=_iqr).reset_index()
    probe_stats = impostor.groupby("probe_id")["score"].agg(median="median", iqr=_iqr).reset_index()
    return {"global_median": global_med, "global_iqr": global_iqr, "enroll": enroll_stats, "probe": probe_stats}


def _apply_norm(df: pd.DataFrame, maps: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    emap = maps["enroll"].rename(columns={"median": "median_e", "iqr": "iqr_e"})
    pmap = maps["probe"].rename(columns={"median": "median_p", "iqr": "iqr_p"})
    out = out.merge(emap, on="enroll_id", how="left").merge(pmap, on="probe_id", how="left")
    out["median_e"] = out["median_e"].fillna(maps["global_median"])
    out["median_p"] = out["median_p"].fillna(maps["global_median"])
    out["iqr_e"] = out["iqr_e"].fillna(maps["global_iqr"]).clip(lower=1e-6)
    out["iqr_p"] = out["iqr_p"].fillna(maps["global_iqr"]).clip(lower=1e-6)
    out["score_z_norm"] = (out["score"] - out["median_e"]) / out["iqr_e"]
    out["score_t_norm"] = (out["score"] - out["median_p"]) / out["iqr_p"]
    out["score_zt_norm"] = 0.5 * out["score_z_norm"] + 0.5 * out["score_t_norm"]
    return out


def run_cohort_normalization() -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "cohort_source": "calibration_validation_only",
        "final_test_used_for_normalization_fit": False,
        "candidates": {},
    }
    for cand in CANDIDATES:
        cal = load_phase2b_scores(cand, "calibration")
        val = load_phase2b_scores(cand, "validation")
        dev = pd.concat([cal, val], ignore_index=True)
        maps = _fit_maps(dev)
        manifest["candidates"][cand] = {
            "global_impostor_median": maps["global_median"],
            "global_impostor_iqr": maps["global_iqr"],
            "num_enroll_cohort_rows": int(len(maps["enroll"])),
            "num_probe_cohort_rows": int(len(maps["probe"])),
        }
        for split in SPLITS:
            raw = load_phase2b_scores(cand, split)
            normed = _apply_norm(raw, maps)
            base_cols = ["pair_id", "split", "label", "enroll_id", "probe_id", "finger_id_enroll", "finger_id_probe"]
            for col, suffix in (("score_z_norm", "znorm"), ("score_t_norm", "tnorm"), ("score_zt_norm", "ztnorm")):
                out = normed[base_cols].copy()
                out["score"] = normed[col].astype(float)
                out.to_csv(RESULTS_DIR / cand / f"scores_{split}_{suffix}.csv", index=False)
    write_json(RESULTS_DIR / "cohort_normalization_manifest.json", manifest)
    return manifest
