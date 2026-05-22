from __future__ import annotations

import pandas as pd

from . import PHASE2B_RESULTS, RESULTS_DIR


def load_phase2b_scores(candidate: str, split: str) -> pd.DataFrame:
    path = PHASE2B_RESULTS / candidate / f"scores_{split}.csv"
    df = pd.read_csv(path)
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


def variant_path(candidate: str, split: str, variant: str) -> str:
    if variant == "raw":
        return str(PHASE2B_RESULTS / candidate / f"scores_{split}.csv")
    suffix = {"z_norm": "znorm", "t_norm": "tnorm", "zt_norm": "ztnorm", "quality_norm": "qualitynorm"}[variant]
    return str(RESULTS_DIR / candidate / f"scores_{split}_{suffix}.csv")


def load_variant_scores(candidate: str, split: str, variant: str) -> pd.DataFrame:
    if variant == "raw":
        return load_phase2b_scores(candidate, split)
    path = variant_path(candidate, split, variant)
    df = pd.read_csv(path)
    return df
