from __future__ import annotations

from typing import Any

import numpy as np

from . import RESULTS_DIR, write_csv


PHASE1A_DIR = RESULTS_DIR / "phase1a"


def _values(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    out = []
    for row in rows:
        try:
            value = row.get(key, "")
            if value in ("", None) and key == "final_loss_total":
                value = row.get("final_loss", 0.0)
            out.append(float(value if value not in ("", None) else 0.0))
        except (TypeError, ValueError):
            out.append(0.0)
    return np.asarray(out, dtype=np.float64)


def _norm_lower_better(values: np.ndarray) -> np.ndarray:
    if values.size == 0 or float(np.max(values) - np.min(values)) <= 1e-12:
        return np.zeros(values.shape, dtype=np.float64)
    return (values - float(np.min(values))) / float(np.max(values) - np.min(values))


def _norm_higher_better(values: np.ndarray) -> np.ndarray:
    return 1.0 - _norm_lower_better(values)


def run_dev_ranking(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    PHASE1A_DIR.mkdir(parents=True, exist_ok=True)
    rows = [row for row in train_rows if row.get("status") == "trained"]
    if not rows:
        write_csv(PHASE1A_DIR / "dev_ranking_summary.csv", [])
        return {"dev_selected_candidate": None, "rows": [], "final_test_used_for_dev_selection": False}
    final_loss = _values(rows, "final_loss_total")
    hard_after = _values(rows, "hard_pair_loss_after")
    corr_after = _values(rows, "dev_teacher_student_corr_after")
    flip = _values(rows, "selected_bit_flip_proxy")
    sign_loss = _values(rows, "loss_sign_preserve_proxy")
    score = (
        0.35 * _norm_lower_better(final_loss)
        + 0.30 * _norm_lower_better(hard_after)
        + 0.20 * _norm_higher_better(corr_after)
        + 0.10 * _norm_lower_better(flip)
        + 0.05 * _norm_lower_better(sign_loss)
    )
    ranked: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        ranked.append(
            {
                "candidate": row["candidate"],
                "dev_rank_score": float(score[idx]),
                "final_loss_total": row.get("final_loss_total") if row.get("final_loss_total") not in ("", None) else row.get("final_loss"),
                "hard_pair_loss_after": row.get("hard_pair_loss_after"),
                "hard_pair_loss_delta": row.get("hard_pair_loss_delta"),
                "dev_teacher_student_corr_after": row.get("dev_teacher_student_corr_after"),
                "dev_teacher_student_corr_delta": row.get("dev_teacher_student_corr_delta"),
                "selected_bit_flip_proxy": row.get("selected_bit_flip_proxy"),
                "sign_preservation": row.get("loss_sign_preserve_proxy"),
                "selection_uses_final_test": False,
            }
        )
    ranked = sorted(ranked, key=lambda row: float(row["dev_rank_score"]))
    for rank, row in enumerate(ranked, start=1):
        row["dev_rank"] = rank
    write_csv(PHASE1A_DIR / "dev_ranking_summary.csv", ranked)
    return {
        "dev_selected_candidate": ranked[0]["candidate"] if ranked else None,
        "rows": ranked,
        "selection_basis": "development-only train loss, hard-pair loss, correlation, sign/bit preservation",
        "final_test_used_for_dev_selection": False,
    }
