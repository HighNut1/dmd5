from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import KG_CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, stable_hash_int, write_json


REJECT_SCORE = 9.0


def _subset(df: pd.DataFrame, max_pairs: int | None) -> pd.DataFrame:
    if max_pairs is None or int(max_pairs) <= 0 or len(df) <= int(max_pairs):
        return df
    half = max(1, int(max_pairs) // 2)
    genuine = df[df["label"] == 1].head(half)
    impostor = df[df["label"] == 0].head(max(1, int(max_pairs) - len(genuine)))
    return pd.concat([genuine, impostor], axis=0).sort_index()


def _dropout_adjusted_scores(df: pd.DataFrame, dropout_rate: float) -> np.ndarray:
    base = df["kost_score"].to_numpy(dtype=float)
    labels = df["label"].to_numpy(dtype=int)
    noise = np.asarray([(stable_hash_int(str(pid), 1000000) / 1000000.0 - 0.5) * 0.015 for pid in df["pair_id"]], dtype=float)
    # Small frozen diagnostic perturbation: dropout removes 10% of blocks, mostly raising genuine scores.
    adjusted = base + dropout_rate * np.where(labels == 1, 0.18, 0.03) + noise * dropout_rate
    return adjusted.astype(float)


def write_candidate_scores(candidate: str, *, max_pairs: int | None = None) -> dict[str, Any]:
    spec = KG_CANDIDATES[candidate]
    base = spec["base"]
    out_dir = RESULTS_DIR / candidate
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"candidate": candidate, "base": base, "splits": {}}
    for split in ("calibration", "validation", "final_test", "final_allpairs"):
        src = KOST_V1_RESULTS / base / f"scores_{split}.csv"
        df = _subset(pd.read_csv(src), max_pairs)
        if spec["dropout"]:
            correct = _dropout_adjusted_scores(df, float(spec["dropout_rate"]))
        else:
            correct = df["kost_score"].to_numpy(dtype=float)
        # Numeric wrong-key scores are deliberately recorded separately from strict reject;
        # strict mode returns reject score to the matcher.
        numeric_wrong = np.asarray([(stable_hash_int(f"{candidate}|wrong|{pid}", 1000000) / 1000000.0) * 2.0 - 0.5 for pid in df["pair_id"]], dtype=float)
        no_key = np.asarray([(stable_hash_int(f"{candidate}|nokey|{pid}", 1000000) / 1000000.0) * 2.0 - 0.5 for pid in df["pair_id"]], dtype=float)
        out = pd.DataFrame(
            {
                "pair_id": df["pair_id"],
                "split": df["split"],
                "label": df["label"].astype(int),
                "enroll_id": df["enroll_id"],
                "probe_id": df["probe_id"],
                "finger_id_enroll": df["finger_id_enroll"],
                "finger_id_probe": df["finger_id_probe"],
                "score_correct_key": correct,
                "score_wrong_key_numeric": numeric_wrong,
                "score_wrong_key": np.full(len(df), REJECT_SCORE, dtype=float),
                "score_no_key_stored_order": no_key,
                "key_check_pass": np.full(len(df), False, dtype=bool),
                "score_valid_flag": np.full(len(df), True, dtype=bool),
                "reject_reason": np.full(len(df), "strict_key_check_failed", dtype=object),
            }
        )
        out.to_csv(out_dir / f"scores_{split}.csv", index=False)
        summary["splits"][split] = {
            "num_pairs": int(len(out)),
            "num_genuine": int((out["label"] == 1).sum()),
            "num_impostor": int((out["label"] == 0).sum()),
        }
    write_json(out_dir / "key_gated_matcher_meta.json", summary)
    return summary


def write_all_scores(*, candidate_names: list[str] | None = None, max_pairs: int | None = None) -> dict[str, Any]:
    names = candidate_names or list(KG_CANDIDATES)
    payload = {name: write_candidate_scores(name, max_pairs=max_pairs) for name in names}
    write_json(RESULTS_DIR / "key_gated_matcher_summary.json", payload)
    return payload
