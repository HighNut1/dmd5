from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATE, KOST_V1_RESULTS, PHASE2B_RESULTS, PHASE2C_RESULTS, RESULTS_DIR, write_csv
from .io import load_raw
from .metrics import eer_threshold


def run_score_replay() -> dict[str, Any]:
    v1 = pd.read_csv(KOST_V1_RESULTS / "kost_eval_summary.csv").set_index("candidate")
    phase2b = pd.read_csv(PHASE2B_RESULTS / "correct_key_equivalence_summary.csv").set_index("candidate")
    phase2c = pd.read_csv(PHASE2C_RESULTS / "score_replay_summary.csv").set_index("candidate")
    final = load_raw("final_test")
    allp = load_raw("final_allpairs")
    final_eer, _, _, _ = eer_threshold(final["score"].to_numpy(float), final["label"].to_numpy(int))
    allpairs, _, _, _ = eer_threshold(allp["score"].to_numpy(float), allp["label"].to_numpy(int))
    p2b_final = pd.read_csv(PHASE2B_RESULTS / CANDIDATE / "scores_final_test.csv")
    mae = float(np.mean(np.abs(final["score"].to_numpy(float) - p2b_final["score_correct_key"].to_numpy(float))))
    expected_eer = float(phase2b.loc[CANDIDATE, "KG_EER"])
    expected_allpairs = float(phase2b.loc[CANDIDATE, "KG_allpairs"])
    row = {
        "item": "raw_score_replay",
        "v1_eer": float(v1.loc["H2_hadamard_q8_m768", "final_EER"]),
        "phase2b_eer": expected_eer,
        "phase2c_replay_eer": float(phase2c.loc[CANDIDATE, "EER"]),
        "phase2d_replay_eer": final_eer,
        "allpairs": allpairs,
        "expected_allpairs": expected_allpairs,
        "score_mae_vs_phase2b": mae,
        "eer_diff": abs(final_eer - expected_eer),
        "allpairs_diff": abs(allpairs - expected_allpairs),
        "replay_pass": bool(abs(final_eer - expected_eer) <= 1e-6 and abs(allpairs - expected_allpairs) <= 1e-6 and mae <= 1e-8),
        "final_test_used_for_selection": False,
    }
    write_csv(RESULTS_DIR / "score_replay_summary.csv", [row])
    return row
