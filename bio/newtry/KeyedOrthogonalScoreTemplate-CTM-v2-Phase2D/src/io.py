from __future__ import annotations

import pandas as pd

from . import CANDIDATE, PHASE2B_RESULTS, PHASE2C_RESULTS


def load_raw(split: str) -> pd.DataFrame:
    df = pd.read_csv(PHASE2B_RESULTS / CANDIDATE / f"scores_{split}.csv")
    return pd.DataFrame(
        {
            "pair_id": df["pair_id"],
            "split": df["split"],
            "label": df["label"].astype(int),
            "enroll_id": df["enroll_id"],
            "probe_id": df["probe_id"],
            "finger_id_enroll": df["finger_id_enroll"],
            "finger_id_probe": df["finger_id_probe"],
            "score": df["score_correct_key"].astype(float),
        }
    )


def load_znorm(split: str) -> pd.DataFrame:
    return pd.read_csv(PHASE2C_RESULTS / CANDIDATE / f"scores_{split}_znorm.csv")
