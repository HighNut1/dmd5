from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATE, PHASE2C_RESULTS, RESULTS_DIR, write_csv
from .io import load_raw, load_znorm


def _iqr(values: pd.Series) -> float:
    arr = values.to_numpy(dtype=float)
    q75, q25 = np.percentile(arr, [75, 25])
    return float(max(q75 - q25, 1e-6))


def _fit_maps(dev: pd.DataFrame) -> dict[str, Any]:
    impostor = dev[dev["label"] == 0]
    return {
        "global_median": float(impostor["score"].median()),
        "global_iqr": _iqr(impostor["score"]),
        "enroll": impostor.groupby("enroll_id")["score"].agg(median="median", iqr=_iqr).reset_index(),
    }


def _apply_z(raw: pd.DataFrame, maps: dict[str, Any]) -> pd.DataFrame:
    out = raw.merge(maps["enroll"].rename(columns={"median": "median_e", "iqr": "iqr_e"}), on="enroll_id", how="left")
    out["median_e"] = out["median_e"].fillna(maps["global_median"])
    out["iqr_e"] = out["iqr_e"].fillna(maps["global_iqr"]).clip(lower=1e-6)
    cols = ["pair_id", "split", "label", "enroll_id", "probe_id", "finger_id_enroll", "finger_id_probe"]
    replay = out[cols].copy()
    replay["score"] = (out["score"] - out["median_e"]) / out["iqr_e"]
    return replay


def run_znorm_replay() -> dict[str, Any]:
    manifest = json.loads((PHASE2C_RESULTS / "cohort_normalization_manifest.json").read_text(encoding="utf-8"))
    cal = load_raw("calibration")
    val = load_raw("validation")
    maps = _fit_maps(pd.concat([cal, val], ignore_index=True))
    cand_manifest = manifest["candidates"][CANDIDATE]
    cohort_hash_match = bool(
        abs(maps["global_median"] - float(cand_manifest["global_impostor_median"])) <= 1e-12
        and abs(maps["global_iqr"] - float(cand_manifest["global_impostor_iqr"])) <= 1e-12
        and len(maps["enroll"]) == int(cand_manifest["num_enroll_cohort_rows"])
    )
    rows: list[dict[str, Any]] = []
    maes: list[float] = []
    maxes: list[float] = []
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        replay = _apply_z(load_raw(split), maps)
        expected = load_znorm(split)
        diff = replay["score"].to_numpy(float) - expected["score"].to_numpy(float)
        row = {
            "split": split,
            "znorm_score_mae_vs_phase2c": float(np.mean(np.abs(diff))),
            "znorm_score_max_abs_diff": float(np.max(np.abs(diff))),
            "num_pairs": int(len(replay)),
        }
        rows.append(row)
        maes.append(row["znorm_score_mae_vs_phase2c"])
        maxes.append(row["znorm_score_max_abs_diff"])
    summary = {
        "split": "all",
        "znorm_score_mae_vs_phase2c": float(max(maes)),
        "znorm_score_max_abs_diff": float(max(maxes)),
        "cohort_hash_match": cohort_hash_match,
        "znorm_replay_pass": bool(cohort_hash_match and max(maes) <= 1e-8 and max(maxes) <= 1e-8),
        "final_test_used_for_norm_fit": False,
    }
    write_csv(RESULTS_DIR / "znorm_replay_summary.csv", rows + [summary])
    return summary
