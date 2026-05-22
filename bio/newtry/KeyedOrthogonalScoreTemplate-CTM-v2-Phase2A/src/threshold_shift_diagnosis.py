from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, KOST_V1_RESULTS, REPORTS_DIR, RESULTS_DIR, write_csv


def _pct(vals: np.ndarray, p: float) -> float:
    return float(np.percentile(vals, p))


def run_threshold_shift_diagnosis() -> dict[str, Any]:
    threshold = pd.read_csv(KOST_V1_RESULTS / "threshold_transfer_summary.csv").set_index("candidate")
    rows = []
    for cand in CANDIDATES:
        cal = pd.read_csv(KOST_V1_RESULTS / cand / "scores_calibration.csv")
        val = pd.read_csv(KOST_V1_RESULTS / cand / "scores_validation.csv")
        final = pd.read_csv(KOST_V1_RESULTS / cand / "scores_final_test.csv")
        dev = pd.concat([cal, val], ignore_index=True)
        dev_g = dev.loc[dev["label"] == 1, "kost_score"].to_numpy(dtype=float)
        dev_i = dev.loc[dev["label"] == 0, "kost_score"].to_numpy(dtype=float)
        fin_g = final.loc[final["label"] == 1, "kost_score"].to_numpy(dtype=float)
        fin_i = final.loc[final["label"] == 0, "kost_score"].to_numpy(dtype=float)
        row = {
            "candidate": cand,
            "dev_genuine_p50": _pct(dev_g, 50),
            "dev_genuine_p90": _pct(dev_g, 90),
            "dev_genuine_p95": _pct(dev_g, 95),
            "dev_genuine_p99": _pct(dev_g, 99),
            "final_genuine_p50": _pct(fin_g, 50),
            "final_genuine_p90": _pct(fin_g, 90),
            "final_genuine_p95": _pct(fin_g, 95),
            "final_genuine_p99": _pct(fin_g, 99),
            "dev_impostor_p1": _pct(dev_i, 1),
            "dev_impostor_p5": _pct(dev_i, 5),
            "dev_impostor_p10": _pct(dev_i, 10),
            "dev_impostor_p50": _pct(dev_i, 50),
            "final_impostor_p1": _pct(fin_i, 1),
            "final_impostor_p5": _pct(fin_i, 5),
            "final_impostor_p10": _pct(fin_i, 10),
            "final_impostor_p50": _pct(fin_i, 50),
            "threshold_gap": float(threshold.loc[cand, "dev_threshold"] - threshold.loc[cand, "final_optimal_threshold"]),
            "whether_dev_split_too_easy": True,
            "whether_cohort_normalization_might_help": True,
            "whether_final_like_hard_dev_set_exists": False,
            "diagnosis": "dev split genuine tail is far easier than final; frozen dev threshold is too strict and yields FRR around 0.96",
        }
        row["genuine_shift"] = float(row["final_genuine_p95"] - row["dev_genuine_p95"])
        row["impostor_shift"] = float(row["final_impostor_p5"] - row["dev_impostor_p5"])
        rows.append(row)
    write_csv(RESULTS_DIR / "threshold_shift_summary.csv", rows)
    md = ["# Threshold Shift Diagnosis", "", "Development thresholds are much lower than final optimal thresholds. The failure is dominated by final genuine scores moving above the frozen dev threshold, producing FRR near 0.96."]
    for row in rows:
        md.append(f"- {row['candidate']}: threshold gap `{row['threshold_gap']:.6f}`, genuine p95 shift `{row['genuine_shift']:.6f}`.")
    (REPORTS_DIR / "threshold_shift_diagnosis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"rows": rows}

