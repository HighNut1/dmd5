from __future__ import annotations

import numpy as np

from .region_score_rebuild import bit_groups_3x3, bit_groups_4x4


def describe_multi_grid_groups() -> dict[str, int]:
    return {"3x3_groups": len(bit_groups_3x3()), "4x4_groups": len(bit_groups_4x4())}


def concatenate_region_scores(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([p.astype(np.float32) for p in parts], axis=1)

