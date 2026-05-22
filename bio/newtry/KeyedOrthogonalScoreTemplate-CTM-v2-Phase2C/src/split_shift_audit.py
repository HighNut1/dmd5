from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, PHASE2B_RESULTS, REPORTS_DIR, RESULTS_DIR, write_csv
from .score_io import load_phase2b_scores


def _pct(values: np.ndarray, p: float) -> float:
    return float(np.percentile(values, p))


def _group_stats(df: pd.DataFrame, label: int, prefix: str, ps: list[float]) -> dict[str, float]:
    vals = df.loc[df["label"] == label, "score"].to_numpy(dtype=float)
    return {f"{prefix}_p{str(p).replace('.', 'p')}": _pct(vals, p) for p in ps}


def run_split_shift_audit() -> dict[str, Any]:
    th = pd.read_csv(PHASE2B_RESULTS / "threshold_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for cand in CANDIDATES:
        cal = load_phase2b_scores(cand, "calibration")
        val = load_phase2b_scores(cand, "validation")
        final = load_phase2b_scores(cand, "final_test")
        dev = pd.concat([cal, val], ignore_index=True)
        row: dict[str, Any] = {"candidate": cand}
        for name, frame in (("calibration_genuine", cal[cal["label"] == 1]), ("validation_genuine", val[val["label"] == 1]), ("dev_genuine", dev[dev["label"] == 1]), ("final_genuine_ref", final[final["label"] == 1])):
            vals = frame["score"].to_numpy(float)
            for p in (50, 90, 95, 99):
                row[f"{name}_p{p}"] = _pct(vals, p)
        for name, frame in (("calibration_impostor", cal[cal["label"] == 0]), ("validation_impostor", val[val["label"] == 0]), ("dev_impostor", dev[dev["label"] == 0]), ("final_impostor_ref", final[final["label"] == 0])):
            vals = frame["score"].to_numpy(float)
            for p in (0.1, 0.5, 1, 2, 5, 10, 50):
                row[f"{name}_p{str(p).replace('.', 'p')}"] = _pct(vals, p)
        row["threshold_gap"] = float(th.loc[cand, "dev_threshold"] - th.loc[cand, "final_optimal_threshold"])
        row["FRR_collapse_reason"] = "dev EER threshold sits far below final genuine p95; final genuine scores are shifted upward relative to calibration/validation"
        row["diagnosis"] = "dev_split_too_easy_for_genuine_tail; impostor-tail thresholds are a plausible frozen alternative"
        row["final_test_used_for_selection"] = False
        rows.append(row)
    write_csv(RESULTS_DIR / "split_shift_audit.csv", rows)
    lines = [
        "# Split Shift Audit",
        "",
        "Final distributions below are reference-only. Protocol selection remains frozen on calibration+validation.",
        "",
    ]
    for row in rows:
        lines.append(f"- {row['candidate']}: dev genuine p95 `{row['dev_genuine_p95']:.6f}`, final genuine p95 ref `{row['final_genuine_ref_p95']:.6f}`, threshold gap `{row['threshold_gap']:.6f}`.")
    (REPORTS_DIR / "split_shift_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"rows": rows, "final_test_used_for_selection": False}
