from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import RESULTS_DIR, write_json


def _fit_from_dev(candidate: str) -> dict[str, Any]:
    frames = []
    for split in ("calibration", "validation"):
        path = RESULTS_DIR / candidate / f"scores_{split}.csv"
        df = pd.read_csv(path)
        df["split"] = split
        frames.append(df)
    dev = pd.concat(frames, ignore_index=True)
    global_impostor = dev.loc[dev["label"] == 0, "ksp_score"].to_numpy(dtype=np.float64)
    global_med = float(np.median(global_impostor))
    global_iqr = max(float(np.percentile(global_impostor, 75) - np.percentile(global_impostor, 25)), 1e-6)
    by_enroll: dict[str, tuple[float, float]] = {}
    for key, grp in dev[dev["label"] == 0].groupby("finger_id_enroll"):
        vals = grp["ksp_score"].to_numpy(dtype=np.float64)
        if vals.size >= 4:
            med = float(np.median(vals))
            iqr = max(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 1e-6)
            by_enroll[str(key)] = (med, iqr)
    return {"global_median": global_med, "global_iqr": global_iqr, "by_enroll": by_enroll}


def apply_cohort_norm(candidate: str) -> dict[str, Any]:
    params = _fit_from_dev(candidate)
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        path = RESULTS_DIR / candidate / f"scores_{split}.csv"
        if not path.exists():
            continue
        tmp = path.with_suffix(".tmp.csv")
        with path.open("r", encoding="utf-8", newline="") as handle, tmp.open("w", encoding="utf-8", newline="") as out:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            if "ksp_score_pre_cohort" not in fields:
                fields.append("ksp_score_pre_cohort")
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                raw = float(row["ksp_score"])
                med, iqr = params["by_enroll"].get(str(row["finger_id_enroll"]), (params["global_median"], params["global_iqr"]))
                row["ksp_score_pre_cohort"] = raw
                row["ksp_score"] = 0.5 + (raw - med) / iqr
                writer.writerow(row)
        tmp.replace(path)
    payload = {
        "candidate": candidate,
        "normalization": "z_norm_proxy_by_enrollment_impostor_median_iqr",
        "cohort_source": "calibration_validation_only",
        "num_enrollment_profiles": len(params["by_enroll"]),
        "global_median": params["global_median"],
        "global_iqr": params["global_iqr"],
        "final_test_used_for_cohort": False,
    }
    write_json(RESULTS_DIR / candidate / "cohort_norm_manifest.json", payload)
    return payload

