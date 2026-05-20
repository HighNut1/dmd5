from __future__ import annotations

import numpy as np

from .region_score_rebuild import soft_region_scores


def gaussian_soft_pool(block_scores: np.ndarray, sigma: float = 0.85) -> np.ndarray:
    return soft_region_scores(block_scores, sigma=sigma)

