from __future__ import annotations

from typing import Any

import pandas as pd

from . import DROP_KG, RESULTS_DIR, write_csv


def run_dropout_ablation() -> dict[str, Any]:
    stolen = pd.read_csv(RESULTS_DIR / "stolen_key_summary.csv").set_index("candidate")
    unknown = pd.read_csv(RESULTS_DIR / "unknown_key_summary.csv").set_index("candidate")
    leakage = pd.read_csv(RESULTS_DIR / "leakage_summary.csv").set_index("candidate")
    rev = pd.read_csv(RESULTS_DIR / "revocation_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for candidate in DROP_KG:
        row = {
            "candidate": candidate,
            "dropout": 0.10,
            "EER": float(stolen.loc[candidate, "stolen_key_EER"]),
            "allpairs": float(stolen.loc[candidate, "allpairs"]),
            "unknown": float(unknown.loc[candidate, "unknown_key_EER"]),
            "numeric_unknown": float(unknown.loc[candidate, "numeric_wrong_key_EER"]),
            "leakage": float(leakage.loc[candidate, "KG_no_key_NN_top1"]),
            "revocation": float(rev.loc[candidate, "revocation"]),
            "status": "diagnostic_only_pre_registered_drop10",
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "dropout_ablation_summary.csv", rows)
    return {"rows": rows, "final_test_used_for_selection": False}
