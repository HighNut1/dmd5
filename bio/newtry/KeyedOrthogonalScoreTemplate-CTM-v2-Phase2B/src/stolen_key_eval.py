from __future__ import annotations

from typing import Any

import pandas as pd

from . import ALLPAIRS_GUARDRAIL, KG_CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, write_csv, write_json
from .correct_key_equivalence import eer_threshold


def run_stolen_key_eval() -> dict[str, Any]:
    v1 = pd.read_csv(KOST_V1_RESULTS / "security_stolen_key_summary.csv").set_index("candidate")
    eval_v1 = pd.read_csv(KOST_V1_RESULTS / "kost_eval_summary.csv").set_index("candidate")
    rows: list[dict[str, Any]] = []
    for candidate, spec in KG_CANDIDATES.items():
        base = spec["base"]
        if spec["dropout"]:
            final = pd.read_csv(RESULTS_DIR / candidate / "scores_final_test.csv")
            allp = pd.read_csv(RESULTS_DIR / candidate / "scores_final_allpairs.csv")
            stolen_eer, _, far, frr = eer_threshold(final["score_correct_key"].to_numpy(float), final["label"].to_numpy(int))
            allpairs, _, _, _ = eer_threshold(allp["score_correct_key"].to_numpy(float), allp["label"].to_numpy(int))
        else:
            stolen_eer = float(v1.loc[base, "stolen_key_EER"])
            far = float(v1.loc[base, "FAR_at_EER"])
            frr = float(v1.loc[base, "FRR_at_EER"])
            allpairs = float(eval_v1.loc[base, "allpairs"])
        row = {
            "candidate": candidate,
            "base": base,
            "stolen_key_EER": stolen_eer,
            "allpairs": allpairs,
            "FAR_at_EER": far,
            "FRR_at_EER": frr,
            "stolen_key_sub7_pass": bool(stolen_eer < 0.070 and allpairs <= ALLPAIRS_GUARDRAIL),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
        write_json(RESULTS_DIR / candidate / "stolen_key_eval.json", row)
    payload = {"rows": rows, "any_stolen_sub7_pass": bool(any(row["stolen_key_sub7_pass"] for row in rows)), "final_test_used_for_selection": False}
    write_csv(RESULTS_DIR / "stolen_key_summary.csv", rows)
    return payload
