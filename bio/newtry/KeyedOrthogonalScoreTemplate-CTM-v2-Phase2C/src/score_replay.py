from __future__ import annotations

from typing import Any

import pandas as pd

from . import CANDIDATES, PHASE2B_RESULTS, RESULTS_DIR, write_csv


def run_score_replay() -> dict[str, Any]:
    eq = pd.read_csv(PHASE2B_RESULTS / "correct_key_equivalence_summary.csv").set_index("candidate")
    th = pd.read_csv(PHASE2B_RESULTS / "threshold_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for cand in CANDIDATES:
        row = {
            "candidate": cand,
            "EER": float(eq.loc[cand, "KG_EER"]),
            "allpairs": float(eq.loc[cand, "KG_allpairs"]),
            "dev_threshold": float(th.loc[cand, "dev_threshold"]),
            "final_opt_threshold": float(th.loc[cand, "final_optimal_threshold"]),
            "FAR_at_dev": float(th.loc[cand, "FAR_at_dev"]),
            "FRR_at_dev": float(th.loc[cand, "FRR_at_dev"]),
            "balanced": float(th.loc[cand, "balanced_error"]),
            "replay_pass": bool(eq.loc[cand, "equivalence_pass"]),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "score_replay_summary.csv", rows)
    return {"rows": rows, "score_replay_pass": bool(all(row["replay_pass"] for row in rows)), "final_test_used_for_selection": False}
