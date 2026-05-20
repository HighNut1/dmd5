from __future__ import annotations

import math
from typing import Any

import numpy as np

from generate_quality_masks import make_mask_entry


def _score(rows: list[dict[str, Any]], weights: dict[str, float]) -> np.ndarray:
    n = len(rows)
    out = np.zeros(n, dtype=np.float64)
    denom = np.zeros(n, dtype=np.float64)
    for key, weight in weights.items():
        vals = np.asarray([float(row.get(key, math.nan) or math.nan) for row in rows], dtype=np.float64)
        finite = np.isfinite(vals)
        out[finite] += float(weight) * vals[finite]
        denom[finite] += float(weight)
    return np.divide(out, denom, out=np.full(n, np.nan), where=denom > 0)


def _top(score: np.ndarray, G: int) -> list[int]:
    order = np.argsort(-np.nan_to_num(score, nan=-1.0), kind="mergesort")
    return sorted(int(i) for i in order[: int(G)].tolist())


def generate_objective_specialized_masks(quality_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    s = _score(quality_rows, {"stability": 0.60, "balance": 0.20, "confidence": 0.20})
    d = _score(quality_rows, {"quality_gap_norm": 0.60, "balance": 0.20, "confidence": 0.20})
    h = _score(quality_rows, {"quality_score": 1.00})
    for G, name in [(512, "OS1_stability_disc_hybrid_K3_G512"), (768, "OS2_stability_disc_hybrid_K3_G768")]:
        entries.append(
            make_mask_entry(
                name,
                "objective_specialized_multimask",
                [_top(s, G), _top(d, G), _top(h, G)],
                "Mask-S uses stability, Mask-D uses discriminability, Mask-H uses composite quality_score.",
            )
        )
    return entries
